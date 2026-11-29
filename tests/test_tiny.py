"""train.py and replay.py end to end on a tiny random Qwen3.5 (the 248,320-token vocabulary, two layers), on CPU:
the sweep's machinery on synthetic shards, checkpoints, selection, and replay's tables."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: E402

from draftkit import replay, shards, train  # noqa: E402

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


def fake_rollouts(split, n, rng, profiles=("greedy", "mesh-default")):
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
        rows.append({"sample_id": f"{split}/fake/{i}/{profile}", "split": split, "source": "fake",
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
    assert {r["rule"] for r in rows} == {"G", "A", "B", "C"} and all(float(r["tau"]) >= 1 for r in rows)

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
