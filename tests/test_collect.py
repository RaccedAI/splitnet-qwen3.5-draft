"""infra/collect.sh and infra/vast.sh destroy, the guard around the rented machines: pull must reach every instance,
verify must refuse a pull that did not finish, an instance without a manifest at home, and an inventory file that is
missing or empty, and destroy must take one instance alone only once that instance is verified. And run flash-3's
trainers: rent with a numbered trainer, infra/pilot.sh with its arms on stub commands, and what infra/gate_grad.py
shows without CUDA."""
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
# One file per glob of the inventory, as an instance t and the trusted machine hold them
FILES = ["manifest/offers.jsonl", "mesh/summary.json", "mesh/project.json"] + ["t/" + f for f in (
    "manifest/prompts.jsonl", "manifest/versions.env", "manifest/pip-freeze-t.txt", "manifest/models-t.sha256",
    "rollouts/train/00000.parquet", "rollouts/eval/00000.parquet", "rollouts/transfer/00000.parquet",
    "teacher/calibration/calibration.json", "teacher/metrics.log", "train/mix/metrics.jsonl",
    "train/mix/ckpt-000001/model.safetensors", "export/draft-bf16.gguf", "export/draft-Q8_0.gguf",
    "export/draft-Q4_K_M.gguf", "export/check.json", "replay/stock/tau.csv", "bench/none/done.json")]
# vast.ai's API as destroy uses it. On the account: this run's t and u, and a mesh consumer that no run here owns
API = """while [ $# -gt 0 ]; do case $1 in -X) m=$2; shift ;; https://*) u=$1 ;; esac; shift; done
echo "$m ${u#https://console.vast.ai/api}" >> "$LOG"
[ "$m" = GET ] || { echo '{"success": true}'; exit; }
echo '{"instances": [{"id": 1, "label": "draft-r-t"}, {"id": 2, "label": "draft-r-u"}, {"id": 3, "label": "mesh"}]}'"""
# and as rent uses it: the offer search, whose filter must be JSON, the ask, the key, the instance once it runs
RENT = """while [ $# -gt 0 ]; do case $1 in -X) m=$2; shift ;; -d) d=$2; shift ;; https://*) u=$1 ;; esac; shift; done
echo "$m ${u#https://console.vast.ai/api} $d" >> "$LOG"
case "$m $u" in
  POST*/bundles/) echo "$d" | jq -e . > /dev/null || exit 22
    echo '{"offers": [{"id": 7, "num_gpus": 1, "gpu_name": "g", "gpu_ram": 48000, "cpu_ram": 64000, "disk_space": 200,
      "inet_down": 900, "inet_up": 900, "inet_down_cost": 0, "inet_up_cost": 0, "reliability2": 1, "dph_total": 1}]}' ;;
  PUT*/asks/7/) echo '{"new_contract": 9}' ;;
  GET*) echo '{"instances": {"actual_status": "running", "ssh_host": "h", "ssh_port": 1}}' ;;
esac"""


def tree(tmp_path, empty=()):
    """A checkout with the two scripts and a pulled run r of one instance t, its manifest as the instance writes it."""
    (tmp_path / "infra").mkdir()
    for f in ("infra/collect.sh", "infra/vast.sh", "versions.env"):
        shutil.copy(ROOT / f, tmp_path / f)
    d = tmp_path / "runs/r"
    for f in FILES + ["../../reports/r/report.md"]:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text("" if f in empty else "x")
    on_t = sorted(p for p in (d / "t").rglob("*") if p.is_file())
    (d / "t/MANIFEST.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d / 't')}\n" for p in on_t))
    (d / "PULLED").write_text("t\n")
    return d


def run(tmp_path, script, *args, **kw):
    """A script of infra/ in the checkout, with the stubs of bin/ before the real commands and LOG for their notes."""
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(tmp_path / "log"),
           "VAST_API_KEY": "k"}
    return subprocess.run(["bash", f"infra/{script}", *args], cwd=tmp_path, capture_output=True, text=True, env=env,
                          **kw)


def stub(tmp_path, name, body):
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
    (tmp_path / name).chmod(0o755)


def test_verify(tmp_path):
    d = tree(tmp_path)
    assert run(tmp_path, "collect.sh", "verify", "r").returncode == 0 and (d / "VERIFIED").exists()
    (d / "PULLED").write_text("t\ntrainer\n")  # an instance the pull reached, with no manifest at home
    r = run(tmp_path, "collect.sh", "verify", "r")
    assert r.returncode and "trainer" in r.stderr and not (d / "VERIFIED").exists()
    (d / "PULLED").unlink()  # the last pull did not finish
    assert run(tmp_path, "collect.sh", "verify", "r").returncode


def test_verify_wants_something_in_every_file(tmp_path):
    d = tree(tmp_path, empty=["t/teacher/metrics.log"])  # as rehearsal-1 came home: the calibration, and no scrape
    r = run(tmp_path, "collect.sh", "verify", "r")
    assert r.returncode and "metrics.log" in r.stderr and not (d / "VERIFIED").exists()


def test_pull_reaches_every_instance(tmp_path):
    d = tree(tmp_path)
    (d / "PULLED").unlink()
    stub(tmp_path, "infra/vast.sh", "echo 'teacher h1 1'; echo 'trainer h2 2'")
    stub(tmp_path, "infra/sync_pull.sh", "exit 0")
    stub(tmp_path, "bin/ssh", 'cat > /dev/null; echo "$@" >> "$LOG"')  # reads its input to the end, as ssh does
    assert run(tmp_path, "collect.sh", "pull", "r").returncode == 0
    log = (tmp_path / "log").read_text()
    assert "root@h1" in log and "root@h2" in log
    assert (d / "PULLED").read_text().split() == ["teacher", "trainer"]


@pytest.mark.skipif(not shutil.which("jq"), reason="infra/vast.sh needs jq")
def test_one_instance_is_released_alone(tmp_path):
    d = tree(tmp_path)
    (d / "mesh/project.json").unlink()  # mid-run: the run's inventory is not complete, the instance's files are
    stub(tmp_path, "bin/curl", API)
    (tmp_path / "log").touch()

    def destroy(*role):
        return run(tmp_path, "vast.sh", "destroy", "r", *role).returncode

    def deleted():
        return [x for x in (tmp_path / "log").read_text().splitlines() if x.startswith("DELETE")]

    assert destroy("t") and not deleted()  # nothing is verified yet
    assert run(tmp_path, "collect.sh", "verify", "r", "t").returncode == 0
    assert (d / "VERIFIED.t").exists() and not (d / "VERIFIED").exists()
    assert destroy("u") and destroy() and not deleted()  # u is not verified, and neither is the run
    assert run(tmp_path, "vast.sh", "stop", "r", "u").returncode == 0  # stopping needs no verification: nothing is lost
    assert "PUT /v0/instances/2/" in (tmp_path / "log").read_text() and not deleted()
    assert destroy("t") == 0 and deleted() == ["DELETE /v0/instances/1/"]


@pytest.mark.skipif(not shutil.which("jq"), reason="infra/vast.sh needs jq")
def test_a_numbered_trainer_is_rented_as_a_trainer(tmp_path, monkeypatch):
    """rent trainer2: the trainer's offer filter with GPU_RAM as its floor of memory per GPU, the label
    draft-<run>-trainer2 and the trainer's bootstrap. A name that only begins like one is no role."""
    d = tree(tmp_path)
    for f in (d / "manifest/prompts.jsonl", tmp_path / "tokenizer.json", tmp_path / "key.pub"):
        f.write_text("x")
    stub(tmp_path, "bin/curl", RENT)
    stub(tmp_path, "bin/ssh", 'cat > /dev/null; echo "ssh $*" >> "$LOG"')
    stub(tmp_path, "bin/tar", "exit 0")
    for k, v in {"SSH_KEY": str(tmp_path / "key"), "TARGET_MODEL_DIR": str(tmp_path), "GPU_RAM": "46000"}.items():
        monkeypatch.setenv(k, v)
    for k in ("MACHINE", "MAX_DPH"):
        monkeypatch.delenv(k, raising=False)
    r = run(tmp_path, "vast.sh", "rent", "trainer2", "r", input="y\n")
    log = (tmp_path / "log").read_text()
    assert r.returncode == 0, r.stderr
    assert '"num_gpus": {"eq": 1}, "gpu_ram": {"gte": 46000}' in log and '"label":"draft-r-trainer2"' in log
    assert "infra/bootstrap_trainer.sh" in log and "bootstrap_teacher" not in log
    (tmp_path / "log").write_text("")
    r = run(tmp_path, "vast.sh", "rent", "trainer2b", "r", input="y\n")
    assert r.returncode and "not trainer2b" in r.stderr and not (tmp_path / "log").read_text()
    monkeypatch.setenv("GPU_RAM", "48")  # GB where MB are meant would rent any card
    r = run(tmp_path, "vast.sh", "rent", "trainer", "r", input="y\n")
    assert r.returncode and "GPU_RAM" in r.stderr and not (tmp_path / "log").read_text()


def test_release_destroys_only_what_verify_passed(tmp_path):
    (tmp_path / "infra").mkdir()
    shutil.copy(ROOT / "infra/release.sh", tmp_path / "infra/release.sh")
    stub(tmp_path, "infra/vast.sh", 'echo "vast $1 $2 $3" >> "$LOG"')  # ssh answers: the pilot's last line is there
    for rc in (1, 0):
        stub(tmp_path, "infra/collect.sh", f'echo "collect $*" >> "$LOG"; [ "$1" != verify ] || exit {rc}')
        (tmp_path / "log").write_text("")
        r = run(tmp_path, "release.sh", "r", "t")
        log = (tmp_path / "log").read_text().splitlines()
        assert (r.returncode == 0) == (rc == 0) and ("vast destroy r t" in log) == (rc == 0)
        assert log.index("collect pull r") < log.index("collect verify r t")


def test_release_by_the_clock(tmp_path, monkeypatch):
    """A budget as two times. STOP_AT releases a machine whose pilot has not ended, verified. HARD_AT stops one whose
    release keeps failing, and does not destroy it: its disk holds what did not come home. Without HARD_AT that
    machine stays up."""
    (tmp_path / "infra").mkdir()
    (tmp_path / "runs/r").mkdir(parents=True)
    shutil.copy(ROOT / "infra/release.sh", tmp_path / "infra/release.sh")
    stub(tmp_path, "infra/vast.sh", 'echo "vast $1 $2 $3" >> "$LOG"; [ "$1" != ssh ]')  # the pilot never ends
    stub(tmp_path, "infra/sync_pull.sh", 'echo "sync $*" >> "$LOG"')

    def release(verify_rc, **env):
        stub(tmp_path, "infra/collect.sh", f'echo "collect $*" >> "$LOG"; [ "$1" != verify ] || exit {verify_rc}')
        (tmp_path / "log").write_text("")
        for k in ("STOP_AT", "HARD_AT"):
            monkeypatch.setenv(k, env[k]) if k in env else monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("EVERY", "0")
        return run(tmp_path, "release.sh", "r", "t").returncode, (tmp_path / "log").read_text().splitlines()

    rc, log = release(0, STOP_AT="1")  # its time has come: pulled, verified, destroyed
    assert rc == 0 and log.index("collect verify r t") < log.index("vast destroy r t")
    assert not (tmp_path / "runs/r/VERIFIED.t").exists()
    rc, log = release(1, STOP_AT="1")  # a verify that fails and no hard stop: the machine stays up
    assert rc and "vast destroy r t" not in log
    rc, log = release(1, HARD_AT="1")  # the hard stop: one more pull, then stopped, never destroyed unverified
    assert rc == 0 and log.index("sync r once") < log.index("vast stop r t") and "vast destroy r t" not in log
    assert not (tmp_path / "runs/r/VERIFIED.t").exists()


def test_fetch_resumes_in_ranges_and_checks_the_sum(tmp_path, monkeypatch):
    (tmp_path / "infra").mkdir()
    shutil.copy(ROOT / "infra/fetch.sh", tmp_path / "infra/fetch.sh")
    data = os.urandom(100_000)
    (tmp_path / "remote").write_bytes(data)
    # curl as fetch.sh calls it: -I for the size and the sum, -r first-last -o out for a range
    stub(tmp_path, "bin/curl", r"""while [ $# -gt 0 ]; do case $1 in -r) r=$2; shift ;; -o) o=$2; shift ;; -*I*) head=1 ;; esac; shift; done
if [ -n "$head" ]; then printf 'HTTP/2 302\r\nx-linked-size: 100000\r\nx-linked-etag: "%s"\r\n' "$SUM"; exit; fi
a=${r%-*} b=${r#*-}
dd if="$REMOTE" of="$o" bs=1 skip="$a" count=$((b - a + 1)) 2> /dev/null""")
    for k, v in {"REMOTE": str(tmp_path / "remote"), "PART": "30000", "N": "4", "SUM": "0" * 64}.items():
        monkeypatch.setenv(k, v)
    (tmp_path / "out/.parts").mkdir(parents=True)
    (tmp_path / "out/.parts/d_f.gguf.pre").write_bytes(data[:10_000])  # what an earlier run left: not on a boundary
    r = run(tmp_path, "fetch.sh", "o/r", "rev", "out", "d/f.gguf")
    assert r.returncode and "sha256" in r.stderr and not (tmp_path / "out/d/f.gguf").exists()
    monkeypatch.setenv("SUM", hashlib.sha256(data).hexdigest())
    r = run(tmp_path, "fetch.sh", "o/r", "rev", "out", "d/f.gguf")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out/d/f.gguf").read_bytes() == data and not (tmp_path / "out/.parts").exists()


# draftkit as infra/pilot.sh calls it: a replay leaves its score.json, train its sweep's choice or its arms' weights,
# and a1-lk, the arm that keeps them, two checkpoints. A replay of a checkpoint needs its weights; FAIL names one
# that fails, or with EXIT=0 one that ends well and leaves no score.json
DRAFTKIT = """echo "${TRITON_F32_DEFAULT:-} draftkit $*" >> "$LOG"
cmd=$1
while [ $# -gt 0 ]; do case $1 in --out) out=$2 ;; --arms) arms=$2 ;; --draft) draft=$2 ;; esac; shift; done
case "$cmd $draft" in "replay /"*) [ -f "$draft/model.safetensors" ] || exit 1 ;; esac
[ "${out##*/}" != "${FAIL:-}" ] || exit "${EXIT:-1}"
mkdir -p "$out"
[ "$cmd" != replay ] || touch "$out/score.json"
[ "$cmd" != train ] || echo '{"best": {"checkpoint": "mix/ckpt-000001"}}' > "$out/sweep.json"
[ "$cmd" != train ] || [ -n "$arms" ] || kept=mix/ckpt-000001
for a in $(echo "$arms" | tr , ' '); do
  kept="$kept $a/final $a/final-ema"
  [ "$a" != a1-lk ] || kept="$kept $a/ckpt-000002 $a/ckpt-000004"
done
for d in $kept; do mkdir -p "$out/$d" && touch "$out/$d/model.safetensors"; done
for a in $(echo "$arms" | tr , ' '); do touch "$out/$a/result.json"; done"""


FINAL = ("final", "final-ema")


def test_the_pilot_trains_the_arms_and_resumes(tmp_path, monkeypatch):
    """infra/pilot.sh on a trainer whose /workspace is tmp_path. With ARMS: the gate-gradient check, which may fail,
    the baselines, the arms and each arm's replays, all under TRITON_F32_DEFAULT=ieee; a second run makes what is
    missing and nothing twice. A checkpoint an arm kept is replayed like its last weights and then deleted, and
    never before both of its replays are there. Without ARMS: the pilot of flash-1 and flash-2."""
    w, R = tmp_path / "draft", tmp_path / "run"
    (w / "infra").mkdir(parents=True)
    (w / ".venv").mkdir()
    (w / "infra/pilot.sh").write_text((ROOT / "infra/pilot.sh").read_text().replace("/workspace", str(tmp_path)))
    shutil.copy(ROOT / "versions.env", w / "versions.env")
    stub(w, ".venv/bin/draftkit", DRAFTKIT)
    stub(w, ".venv/bin/python", f'[ "$1" != -c ] || exec "{sys.executable}" "$@"\necho "python $*" >> "$LOG"; exit 1')

    def pilot(role):
        (w / "log").write_text("")
        r = run(w, "pilot.sh", role)
        assert r.returncode == 0 and r.stdout.splitlines()[-1].endswith(f" pilot {role} done"), r.stderr
        return (w / "log").read_text().replace(str(R), "R").splitlines()

    for k, v in {"ARMS": "a1-lk,a7-old6", "BASELINES": "1", "TRAIN_CONFIG": None, "TRITON_F32_DEFAULT": None}.items():
        monkeypatch.setenv(k, v) if v else monkeypatch.delenv(k, raising=False)
    log = pilot("trainer2")
    assert log[0] == "python infra/gate_grad.py configs/train.flash3.yaml --rollouts R/rollouts --out R/gate_grad.json"
    assert all(x.startswith("ieee draftkit ") for x in log[1:])
    assert [x.rsplit("/", 1)[1] for x in log[1:]] == [
        "stock-old", "stock-new", "stock2b-old", "stock2b-new", "train",
        "a1-lk-last-old", "a1-lk-last-new", "a1-lk-ema-old", "a1-lk-ema-new",
        "a1-lk-000002-old", "a1-lk-000002-new", "a1-lk-000004-old", "a1-lk-000004-new", "train",
        "a7-old6-last-old", "a7-old6-last-new", "a7-old6-ema-old", "a7-old6-ema-new"]
    old = " --rollouts R/rollouts-old --split eval,transfer --profiles configs/prompts.yaml --out R/replay/"
    new = " --rollouts R/rollouts --split eval,test,transfer --profiles configs/prompts.flash3.yaml --out R/replay/"
    assert all((old if x.endswith("-old") else new) in x for x in log[1:] if " replay " in x)
    assert " --draft Qwen/Qwen3.5-2B --revision " in log[3] and " --draft R/train/a7-old6/final-ema --" in log[-1]
    # each arm is trained and then replayed before the next begins: a machine the clock stops leaves whole arms
    assert [log[i] for i in (5, 14)] == [
        f"ieee draftkit train configs/train.flash3.yaml --arms {a} --rollouts R/rollouts "
        "--eval-old R/rollouts-old --profiles configs/prompts.flash3.yaml --out R/train" for a in ("a1-lk", "a7-old6")]
    # the kept checkpoints had their weights for both replays (the stub wants them) and are gone; the others stay
    arm = R / "train/a1-lk"
    assert " --draft R/train/a1-lk/ckpt-000004 --" in log[13] and not list(arm.glob("ckpt-*"))
    assert all((R / f"train/{a}/{d}/model.safetensors").exists() for a in ("a1-lk", "a7-old6") for d in FINAL)
    assert pilot("trainer2") == log[:1]  # the check that failed is tried again; nothing else is made twice
    (R / "replay/a7-old6-ema-new/score.json").unlink()
    (R / "train/a1-lk/result.json").unlink()  # an arm that did not end is trained again, alone
    assert pilot("trainer2") == [log[0], log[5], log[-1]] and not list(arm.glob("ckpt-*"))
    # a pilot that died among the kept checkpoints. 000002: its delete did not end, the weights gone and both replays
    # there. 000004: one replay to go; while that one leaves no score.json or fails, the weights stay
    (arm / "ckpt-000002").mkdir()
    (arm / "ckpt-000004").mkdir()
    (arm / "ckpt-000004/model.safetensors").touch()
    (R / "replay/a1-lk-000004-new/score.json").unlink()
    monkeypatch.setenv("FAIL", "a1-lk-000004-new")
    for code in ("0", "1"):
        monkeypatch.setenv("EXIT", code)
        assert bool(run(w, "pilot.sh", "trainer2").returncode) == (code == "1")
        assert [p.name for p in arm.glob("ckpt-*/*")] == ["model.safetensors"] and not (arm / "ckpt-000002").exists()
    monkeypatch.delenv("FAIL")
    assert pilot("trainer2") == [log[0], log[13]] and not list(arm.glob("ckpt-*"))
    assert all((R / f"train/{a}/{d}/model.safetensors").exists() for a in ("a1-lk", "a7-old6") for d in FINAL)
    monkeypatch.delenv("ARMS")
    assert [x.split(" --out ")[0] for x in pilot("trainer")] == [
        " draftkit replay --draft Qwen/Qwen3.5-0.8B --revision " + log[1].split(" --revision ")[1].split()[0],
        " draftkit train configs/train.yaml --sweep pilot", " draftkit replay --draft R/train/mix/ckpt-000001"]


def test_the_live_pilot_goes_on_past_an_extra_that_fails(tmp_path, monkeypatch):
    """infra/pilot.sh live on a machine whose /workspace is tmp_path, the newest release's server built already: the
    three configurations that must finish, the MTP head, then no draft and the draft again on a copy of the config
    that names the newest server. An extra that fails is noted and the pilot ends well; one of the three that fails
    ends it without its last line, so infra/release.sh leaves the machine up."""
    w, R = tmp_path / "draft", tmp_path / "run"
    newest = next(x.split("=")[1].split()[0] for x in (ROOT / "versions.env").read_text().splitlines()
                  if x.startswith("LLAMA_CPP_NEWEST="))
    for d in (w / "infra", w / "configs", w / ".venv", R, tmp_path / f"llama.cpp-{newest}/build"):
        d.mkdir(parents=True)
    for f in ("infra/pilot.sh", "configs/bench.live.yaml"):
        (w / f).write_text((ROOT / f).read_text().replace("/workspace", str(tmp_path)))
    shutil.copy(ROOT / "versions.env", w / "versions.env")
    stub(tmp_path, f"llama.cpp-{newest}/build/bin/llama-server", "exit 0")
    stub(w, ".venv/bin/draftkit", 'echo "draftkit $*" >> "$LOG"\ncase " $* " in *" --arms ${FAIL:-x} "*) exit 1 ;; esac')

    def pilot(fail=None):
        (w / "log").write_text("")
        monkeypatch.setenv("FAIL", fail) if fail else monkeypatch.delenv("FAIL", raising=False)
        r = run(w, "pilot.sh", "live")
        return r, r.stdout.splitlines()[-1:], (w / "log").read_text().replace(str(R), "R").splitlines()

    calls = ["draftkit bench configs/bench.live.yaml --arms none,draft-n4,stock-n4 --out R/bench",
             "draftkit bench configs/bench.live.yaml --arms mtp --out R/bench",
             "draftkit bench R/bench.newest.yaml --arms none,draft-n4 --out R/bench-newest"]
    r, last, log = pilot()  # the draft was not pushed: it ends before the first server starts
    assert r.returncode and not log
    (tmp_path / "models/draft").mkdir(parents=True)
    (tmp_path / "models/draft/d-Q4_K_M.gguf").touch()
    r, last, log = pilot()
    assert r.returncode == 0 and log == calls and last[0].endswith(" pilot live done"), r.stderr
    server = f"server: {tmp_path}/llama.cpp-{newest}/build/bin/llama-server"
    assert server in (R / "bench.newest.yaml").read_text() and server not in (w / "configs/bench.live.yaml").read_text()
    for fail, note in (("mtp", "the mtp arm failed"), ("none,draft-n4", "the newest release did not run")):
        r, last, log = pilot(fail)
        assert r.returncode == 0 and log == calls and note in r.stdout and last[0].endswith(" pilot live done")
    r, last, log = pilot("none,draft-n4,stock-n4")
    assert r.returncode and log == calls[:1] and "pilot live done" not in r.stdout
    # run live-2 names its config and its arms, and leaves the newest release out
    for k, v in {"BENCH": "configs/bench.live2.yaml", "ARMS": "none,draft-n8-p90", "EXTRA": "mtp,draft-n4",
                 "NEWEST": ""}.items():
        monkeypatch.setenv(k, v)
    r, last, log = pilot("draft-n4")
    assert r.returncode == 0 and "the draft-n4 arm failed" in r.stdout and last[0].endswith(" pilot live done")
    assert log == [f"draftkit bench configs/bench.live2.yaml --arms {a} --out R/bench"
                   for a in ("none,draft-n8-p90", "mtp", "draft-n4")]


def test_gate_grad_off_the_trainer(tmp_path):
    """infra/gate_grad.py where it cannot run: the comparison on made-up gradients, the groups it reads on the stock
    draft's own parameter names, and its refusal without CUDA."""
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    import yaml
    from huggingface_hub import try_to_load_from_cache
    spec = importlib.util.spec_from_file_location("gate_grad", ROOT / "infra/gate_grad.py")
    gg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gg)

    # two layers, (1, 1, 1) and (2, 2, 2) in every group; b is a but for A_log, its negative, and layer 1 of dt_bias,
    # twice a's: (1, 1, 1, 2, 2, 2) against (1, 1, 1, 4, 4, 4)
    a = {f"model.layers.{i}.{g}": torch.full((3,), i + 1.0) for i in range(2) for g in gg.GATES + gg.OTHERS}
    b = {n: -t if "A_log" in n else 2 * t if n == "model.layers.1.linear_attn.dt_bias" else t for n, t in a.items()}
    res = gg.compare(a, b)
    same = {"tensors": 2, "rel_l2": 0, "cosine": 1, "worst_rel_l2": 0}
    assert res["linear_attn.A_log"] == pytest.approx(
        {"gate": True, **same, "rel_l2": 2, "cosine": -1, "worst_rel_l2": 2})
    assert res["linear_attn.dt_bias"] == pytest.approx(
        {"gate": True, **same, "rel_l2": (12 / 51) ** 0.5, "cosine": 27 / (15 * 51) ** 0.5, "worst_rel_l2": 0.5})
    assert res["linear_attn.in_proj_a.weight"] == pytest.approx({"gate": True, **same})
    assert res["mlp.down_proj.weight"] == pytest.approx({"gate": False, **same})

    if not torch.cuda.is_available():
        with pytest.raises(SystemExit, match="needs CUDA"):
            gg.main(["configs/train.flash3.yaml", "--rollouts", str(tmp_path), "--out", str(tmp_path / "gate.json")])

    cfg = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
    path = try_to_load_from_cache(cfg["model"], "config.json", revision=cfg["revision"])
    if not isinstance(path, str):
        pytest.skip("the stock draft's config is not in the Hugging Face cache")
    with torch.device("meta"):  # its parameters' names and shapes, without its weights
        model = transformers.Qwen3_5ForCausalLM(transformers.AutoConfig.from_pretrained(path).text_config)
    gates = {n for n, _ in model.named_parameters() if gg.group(n) in gg.GATES}
    # the gates act per value head: they are the mixers' parameters with a row for each, four in each linear layer
    assert gates == {n for n, p in model.named_parameters()
                     if ".linear_attn." in n and p.shape[0] == model.config.linear_num_value_heads}
    assert len(gates) == 4 * model.config.layer_types.count("linear_attention") == 72
    assert all(sum(gg.group(n) == g for n, _ in model.named_parameters()) >= 18 for g in gg.OTHERS)
