"""infra/collect.sh and infra/vast.sh destroy, the guard around the rented machines: pull must reach every instance,
verify must refuse a pull that did not finish, an instance without a manifest at home, and an inventory file that is
missing or empty, and destroy must take one instance alone only once that instance is verified."""
import hashlib
import os
import shutil
import subprocess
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


def run(tmp_path, script, *args):
    """A script of infra/ in the checkout, with the stubs of bin/ before the real commands and LOG for their notes."""
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(tmp_path / "log"),
           "VAST_API_KEY": "k"}
    return subprocess.run(["bash", f"infra/{script}", *args], cwd=tmp_path, capture_output=True, text=True, env=env)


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
    assert destroy("t") == 0 and deleted() == ["DELETE /v0/instances/1/"]
