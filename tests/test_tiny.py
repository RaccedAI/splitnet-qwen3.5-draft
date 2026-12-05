"""train.py and replay.py end to end on a tiny random Qwen3.5 (the 248,320-token vocabulary, two layers), on CPU:
the sweep's machinery on synthetic shards, checkpoints, selection, and replay's tables; an arm of run flash-3 and the
train rollouts an arm takes."""
import csv
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: E402

from draftkit import cli, replay, shards, train  # noqa: E402

PROFILES = str(Path(__file__).parents[1] / "configs/prompts.yaml")


def tiny_model(d):
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                            layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
                            num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
                            linear_key_head_dim=16, linear_value_head_dim=16, tie_word_embeddings=True,
                            eos_token_id=248044)
    Qwen3_5ForCausalLM(cfg).save_pretrained(d)
    return str(d)


def fake_rollouts(split, n, rng, profiles=("greedy", "mesh-default"), source="fake"):
    """A 'teacher' that mostly continues t -> t + 1, with its top 40 as log-probs."""
    rows = []
    for i in range(n):
        prompt = rng.integers(100, 200, 5)
        gen = [int(prompt[-1]) + 1]
        for _ in range(rng.integers(8, 20)):
            gen.append(gen[-1] + 1 if rng.random() < 0.9 else int(rng.integers(100, 300)))
        lp = np.log(np.concatenate([[0.8], np.full(39, 0.2 / 40)]))
        top_ids = np.stack([np.concatenate([[g], (g + 1 + np.arange(39)) % 248000]) for g in gen])
        profile = profiles[i % len(profiles)]
        rows.append({"sample_id": f"{split}/{source}/{i}/{profile}", "split": split, "source": source,
                     "profile": profile, "seed": i + 1, "prompt_ids": prompt.tolist(), "gen_ids": gen,
                     "gen_logp": [float(lp[0])] * len(gen), "top_ids": top_ids.ravel().tolist(),
                     "top_logp": np.tile(lp, len(gen)).tolist(), "stop": "limit", "ms": 1.0, "server_build": "test",
                     "teacher": "q4_k_m"})
    return rows


def test_every_run_reaches_its_rate():
    # the rehearsal's runs, flash-1's short ones, two epochs of 2M and of 6M tokens
    for total in (10, 21, 168, 960, 2700):
        assert max(train.lr_factor(s, total, 100) for s in range(total)) > 0.95
    assert train.lr_factor(0, 960, 100) == pytest.approx(0.01)  # a long run starts at a hundredth of its rate


def test_a_checkpoint_keeps_changes_smaller_than_a_bf16_step(tmp_path):
    model = replay.load_draft(tiny_model(tmp_path / "base"), dev="cpu")
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1 + 1e-4)  # bf16's step is 0.4 to 0.8% of a weight
    train.save(model, tmp_path / "ckpt")
    again = replay.load_draft(str(tmp_path / "ckpt"), dev="cpu")
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), again.parameters()))


def test_train_then_replay(tmp_path):
    rng = np.random.default_rng(0)
    roll = tmp_path / "rollouts"
    shards.write(shards.path(roll, "train", 0), fake_rollouts("train", 24, rng))
    shards.write(shards.path(roll, "eval", 0), fake_rollouts("eval", 6, rng))
    cfg = {"model": tiny_model(tmp_path / "base"), "revision": None, "lr": 3e-3, "warmup_steps": 1,
           "weight_decay": 0.0, "clip": 1.0, "seq_len": 20, "positions_per_micro": 48, "micro_per_step": 2,
           "logit_chunk": 32, "epochs": 2, "checkpoints_per_epoch": 2, "gradient_checkpointing": True,
           "replay_rollouts": 6, "loss": "mix",
           "losses": {"mix": {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0}, "lk-served": {"eta": 3.0}}}
    (tmp_path / "train.yaml").write_text(json.dumps(cfg))
    res = train.main(tmp_path / "train.yaml", tmp_path / "train/mix", roll, config_name="mix", profiles_file=PROFILES)
    out = tmp_path / "train/mix"
    assert len(res["checkpoints"]) >= 3 and (out / "best").resolve().name == res["best"]["ckpt"]
    first, last = res["checkpoints"][0]["score"], res["checkpoints"][-1]["score"]
    assert last > first  # the t -> t + 1 teacher is learnable: tokens per pass go up
    log = [json.loads(x) for x in open(out / "metrics.jsonl")]
    losses = [x["loss"] for x in log if "loss" in x]
    assert losses[-1] < losses[0] and all("grad_norm" in x for x in log if "loss" in x)
    # the log starts with the stock draft on the selection rollouts, and every checkpoint is read against it
    assert log[0]["checkpoint"]["step"] == 0 and log[0]["checkpoint"]["score"] == res["stock"]["score"]
    assert res["best"]["kl"] < res["stock"]["kl"] and {"tv", "agree", "fixed", "broken"} <= set(res["best"])
    assert json.loads((out / "config.json").read_text())["loss"] == cfg["losses"]["mix"]  # the run's, not the default
    assert train.main(tmp_path / "train.yaml", out, roll, config_name="mix", profiles_file=PROFILES) == res  # resumes
    # the embedding table, tied to the output layer, is frozen and the body trains
    base, best = (replay.load_draft(str(d), dev="cpu") for d in (tmp_path / "base", out / "best"))
    assert torch.equal(base.get_input_embeddings().weight, best.get_input_embeddings().weight)
    assert not all(torch.equal(a, b) for a, b in zip(base.parameters(), best.parameters()))

    scores = replay.run(str(out / "best"), roll, tmp_path / "replay/tuned", ["eval"], PROFILES)
    assert scores["eval"]["score"] == pytest.approx(res["best"]["score"], rel=1e-6)
    rows = list(csv.DictReader(open(tmp_path / "replay/tuned/tau.csv")))
    assert {r["rule"] for r in rows} >= {"G", "A", "B", "C"} and all(float(r["tau"]) >= 1 for r in rows)

    # a configuration of the sweep leaves one checkpoint, and it is the one whose score the sweep reports
    sweep = {"losses": ["mix"], "lrs": [], "embeddings": True, "seeds": [1], "served": ["lk-served"], "select": 0.4,
             "curve": [0.5]}
    (tmp_path / "train.yaml").write_text(json.dumps({**cfg, "sweep": sweep}))
    s = train.main(tmp_path / "train.yaml", tmp_path / "sweep", roll, sweep_name="pilot", profiles_file=PROFILES)
    top = s["best"]
    assert [p.name for p in (tmp_path / "sweep/mix").glob("ckpt-*")] == [Path(top["checkpoint"]).name]
    kept = replay.run(str(tmp_path / "sweep" / top["checkpoint"]), roll, tmp_path / "replay/kept", ["eval"], PROFILES)
    assert kept["eval"]["score"] == pytest.approx(top["score"], rel=1e-6)
    # the extra arms ran; half the data took as many steps as all of it, so the curve measures data
    ran = {n: json.loads((tmp_path / "sweep" / n / "config.json").read_text())
           for n in ("mix", "mix-emb", "mix-data0.5", "lk-served", "mix-top0.4")}
    assert set(s["extra"]) == {"mix-emb", "mix-seed1", "lk-served", "mix-top0.4"}
    assert ran["mix-emb"]["freeze_embeddings"] is False
    # token selection: the same batches as the plain run, the loss on the positions its checkpoint gained most on
    first = {n: json.loads(open(tmp_path / "sweep" / n / "metrics.jsonl").readlines()[1])
             for n in ("mix", "mix-top0.4")}
    assert ran["mix-top0.4"]["select"] == 0.4 and first["mix-top0.4"]["positions"] == first["mix"]["positions"]
    assert first["mix-top0.4"]["loss"] > first["mix"]["loss"]
    # the loss made for rule C learns, and its run keeps the checkpoint that scores best under C
    served = json.loads((tmp_path / "sweep/lk-served/result.json").read_text())
    assert ran["lk-served"]["loss"] == {"eta": 3.0} and served["best"]["score_c"] > served["stock"]["score_c"]
    assert served["best"]["score_c"] == max(c["score_c"] for c in served["checkpoints"])
    assert ran["mix-data0.5"]["steps"] == ran["mix"]["steps"] and ran["mix-data0.5"]["rollouts"] == 12
    assert [c["fraction"] for c in s["curve"]] == [0.5, 1.0] and "kl" in s["curve"][0]


THREE = ("greedy", "mesh-default", "thinking")


def test_a_step_in_parts_is_the_same_step(tmp_path):
    """forward_parts splits a micro-batch into forwards of similar length: the loss and every gradient stay what one
    padded tensor gives, to float32 rounding (which this loss on a random model carries to 2 parts in 10,000 of a
    tensor's largest entry; a group weighted by anything but its positions would be off by a tenth)."""
    rng = np.random.default_rng(0)
    rows = fake_rollouts("train", 9, rng)
    for i, r in enumerate(rows):  # prompts of 5 to 45 tokens: one tensor of them is mostly padding
        r["prompt_ids"] = rng.integers(100, 200, 5 + 5 * i).tolist()
    shards.write(shards.path(tmp_path, "train", 0), rows)
    rows = shards.load(shards.paths(tmp_path, ["train"]))  # as training reads them: the top 40 per position
    batch = [(r, len(r["gen_ids"])) for r in rows]
    cfg, prof = {"logit_chunk": 32}, replay.profiles(PROFILES)
    model = replay.load_draft(tiny_model(tmp_path / "base"), dev="cpu")
    model.train()
    got = {}
    for parts in (1, 3):
        model.zero_grad()
        loss, n = train.step_parts(model, batch, {"eta": 3.0}, {**cfg, "forward_parts": parts}, 1.0, prof)
        got[parts] = loss, n, [p.grad.clone() for p in model.parameters() if p.grad is not None]
    assert got[1][1] == got[3][1] == sum(len(r["gen_ids"]) for r in rows)
    assert got[3][0] == pytest.approx(got[1][0], rel=1e-5)
    assert len(got[1][2]) == len(got[3][2]) > 10
    for a, b in zip(got[1][2], got[3][2]):
        assert (a - b).abs().max() <= 1e-3 * a.abs().max()


def test_an_arm_takes_the_rollouts_it_names():
    rng = np.random.default_rng(0)
    rows = fake_rollouts("train", 30, rng, THREE, "a") + fake_rollouts("train", 30, rng, THREE, "b")
    arms = {"old": {"sources": ["a"]}, "nothink": {"drop_profiles": ["thinking"], "max_tokens_as": "old"},
            "all": {"max_tokens_as": "old"}, "some": {"max_tokens": "1.5e2"}}  # as YAML reads 1.5e2: text
    old, nothink, all_, some = (train.arm_rows(rows, arms, n) for n in arms)
    assert old == [r for r in rows if r["source"] == "a"]
    assert {(r["source"], r["profile"]) for r in nothink} == {(s, p) for s in "ab" for p in THREE[:2]}
    assert {(r["source"], r["profile"]) for r in all_} == {(s, p) for s in "ab" for p in THREE}

    def tokens(rs):
        return sum(len(r["gen_ids"]) for r in rs)
    for got, cap in (nothink, tokens(old)), (all_, tokens(old)), (some, 150):  # the cap, within one rollout
        assert cap <= tokens(got) < cap + max(len(r["gen_ids"]) for r in got) and len({id(r) for r in got}) == len(got)
    assert train.arm_rows(rows[::-1], arms, "all") == all_ != rows[:len(all_)]  # one draw, whatever the shards' order

    # the selecting half: by prompt, whatever the profile
    half = [train.selecting({"sample_id": f"eval/gsm8k/{i}/{p}"}) for i in range(200) for p in THREE[1:]]
    assert half[::2] == half[1::2] == [zlib.crc32(f"gsm8k/{i}".encode()) % 2 == 0 for i in range(200)]
    assert 80 < sum(half[::2]) < 120

    # no micro-batch has more padded input than input_tokens_per_micro, and every rollout is still in one
    cfg = {"seq_len": 20, "positions_per_micro": 48}
    free, capped = (list(train.micro_batches(rows, c, np.random.default_rng(0)))
                    for c in (cfg, {**cfg, "input_tokens_per_micro": 60}))
    assert all(len(b) * max(len(r["prompt_ids"]) + keep - 1 for r, keep in b) <= 60 for b in capped)
    assert sum(len(b) for b in capped) == len(rows) and len(capped) > len(free)


def test_an_arm_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    roll, old, out = tmp_path / "rollouts", tmp_path / "old", tmp_path / "arms"
    shards.write(shards.path(roll, "train", 0), fake_rollouts("train", 72, rng, THREE, "a"))
    shards.write(shards.path(roll, "train", 1), fake_rollouts("train", 72, rng, THREE, "b"))
    shards.write(shards.path(roll, "eval", 0), fake_rollouts("eval", 24, rng, THREE, "b"))
    shards.write(shards.path(old, "eval", 0), fake_rollouts("eval", 12, rng, THREE, "a"))
    cfg = {"model": tiny_model(tmp_path / "base"), "revision": None, "lr": 3e-3, "warmup_steps": 1,
           "weight_decay": 0.0, "clip": 1.0, "seq_len": 20, "positions_per_micro": 48, "input_tokens_per_micro": 80,
           "micro_per_step": 2, "logit_chunk": 32, "epochs": 1, "checkpoints_per_epoch": 2,
           "gradient_checkpointing": True, "ema": 0.9, "replay_rollouts": 4, "loss": "tvd-ce",
           "losses": {"tvd-ce": {"eta": 50.0, "w_ce": 0.1}},
           "arms": {"x": {"loss": "tvd-ce", "lr": 3e-3, "sources": ["a"], "keep": True},
                    "y": {"sources": ["a"], "ema": None},  # x without the average: the file's loss and rate, no keep
                    "z": {"steps": 1}}}
    (tmp_path / "train.yaml").write_text(json.dumps(cfg))

    def read(arm):  # its result, its steps and its checkpoints
        log = [json.loads(x) for x in open(out / arm / "metrics.jsonl")]
        return (json.loads((out / arm / "result.json").read_text()), [x for x in log if "loss" in x],
                [x["checkpoint"] for x in log if "checkpoint" in x])

    cli.main(["train", str(tmp_path / "train.yaml"), "--arms", "x", "--out", str(out), "--rollouts", str(roll),
              "--eval-old", str(old), "--profiles", PROFILES])
    res, steps, marks = read("x")
    assert res["rollouts"] == 72 and res["steps"] == len(steps) and all(np.isfinite(x["loss"]) for x in steps)

    # step 0 is the stock draft on the three sets; then the averaged weights, and at the last step the last as well
    kinds = [(m["step"], m["weights"]) for m in marks]
    assert kinds[0] == (0, "stock") and kinds[-2:] == [(len(steps), "ema"), (len(steps), "last")]
    assert len(kinds) > 3 and {k for _, k in kinds[1:-1]} == {"ema"}
    assert all(set(m["sets"]) == {"old", "new", "thinking"} for m in marks)
    assert all({"score", "score_c", "kl", "tv", "agree"} <= set(row) for m in marks for row in m["sets"].values())
    assert all({"fixed", "broken"} <= set(m["sets"][n]) for m in marks[1:] for n in ("old", "new"))
    assert res["stock"] == marks[0]["sets"] and res["checkpoints"] == marks[1:]
    assert res["final"] == {"ema": marks[-2]["sets"], "last": marks[-1]["sets"]}
    assert all(res["final"]["last"][n]["kl"] < res["stock"][n]["kl"] for n in res["stock"])  # it learns

    # the sets are the ones named: the old eval's first greedy and mesh-default rollouts, the selecting half of the
    # new eval, and the thinking rollouts of both
    was, new = shards.load(shards.paths(old, ["eval"])), shards.load(shards.paths(roll, ["eval"]))
    half = [r for r in new if train.selecting(r)]
    sets = {"old": [r for r in was if r["profile"] == "greedy"][:2] + [r for r in was if r["profile"] == THREE[1]][:2],
            "new": [r for r in half if r["profile"] != "thinking"],
            "thinking": [r for r in was + half if r["profile"] == "thinking"]}
    assert 0 < len(half) < len(new) and len(sets["thinking"]) > 4
    base, prof = replay.load_draft(str(tmp_path / "base"), dev="cpu"), replay.profiles(PROFILES)
    for n, row in train.evaluate(base, sets, prof)[0].items():
        assert [row[k] for k in ("score", "score_c", "kl")] == pytest.approx(
            [res["stock"][n][k] for k in ("score", "score_c", "kl")], rel=1e-5)

    # the last step's weights and their average both reload, and differ from each other and from the start
    last, ema = (replay.load_draft(str(out / "x" / d), dev="cpu") for d in ("final", "final-ema"))
    for a, b in (last, ema), (last, base), (ema, base):
        assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))

    # keep: the weights scored at each checkpoint before the last are there, and they are the ones that were scored
    early = [m for m in marks[1:] if m["step"] < len(steps)]
    assert len(early) > 1 and sorted(p.name for p in (out / "x").iterdir() if p.is_dir()) == [
        *(f"ckpt-{m['step']:06d}" for m in early), "final", "final-ema"]
    kept = replay.load_draft(str(out / f"x/ckpt-{early[-1]['step']:06d}"), dev="cpu")
    for n, row in train.evaluate(kept, sets, prof)[0].items():
        assert [row[k] for k in ("score", "kl")] == pytest.approx([early[-1]["sets"][n][k] for k in ("score", "kl")])

    # thinking text is read under rule A and under rule C: replay's own tokens per pass at 4, which differ by rule
    by_rule = replay.grouped(sets["thinking"], replay.dp(replay.acceptances(last, sets["thinking"], prof), 4), [])
    tau = {rule: float(n.sum() / P[:, 3].sum()) for (rule,), (n, P, _) in by_rule.items()}
    assert [res["final"]["last"]["thinking"][k] for k in ("score", "score_c")] == pytest.approx([tau["A"], tau["C"]])
    assert len(set(tau.values())) == 3

    # a finished arm is not trained again
    again = train.main(tmp_path / "train.yaml", out, roll, profiles_file=PROFILES, arm_names=["x", "y", "z"],
                       eval_old=old)
    assert again["x"] == res and read("x")[1:] == (steps, marks)

    # the average and its swaps leave the training alone: without it the same losses and the same last weights
    twin, twin_steps, twin_marks = read("y")
    assert {m["weights"] for m in twin_marks[1:]} == set(twin["final"]) == {"last"} and len(twin_marks) > 2
    assert [x["loss"] for x in twin_steps] == pytest.approx([x["loss"] for x in steps], rel=1e-5)
    assert twin["final"]["last"]["new"]["kl"] == pytest.approx(res["final"]["last"]["new"]["kl"], rel=1e-5)
    assert [p.name for p in (out / "y").iterdir() if p.is_dir()] == ["final"]  # no average, and nothing kept

    # after one step the average keeps min(ema, 2 / 11) of the start
    last, ema = (replay.load_draft(str(out / "z" / d), dev="cpu") for d in ("final", "final-ema"))
    moved = [(a - b, e - b) for b, a, e in zip(base.parameters(), last.parameters(), ema.parameters())]
    assert all(torch.allclose(e, 9 / 11 * a, atol=1e-6) for a, e in moved)
    assert max(a.abs().max() for a, _ in moved) > 1e-4

    # the loss's settings reach the loss: the weight of the cross-entropy changes a micro-batch's
    batch = next(train.micro_batches(shards.load(shards.paths(roll, ["train"])), cfg, rng))
    with_ce, without = (train.micro_step(base, batch, w, cfg, 1, prof)[0]
                        for w in (cfg["losses"]["tvd-ce"], {"eta": 50.0}))
    assert abs(with_ce - without) > 1e-3
