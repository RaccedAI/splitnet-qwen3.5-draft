"""Run live-2: Flash-Next in a stock llama-server with and without a draft on a rented machine with one card, where
the experts of most layers stay in system memory. Every figure the model card takes from it, from the files the run
brought home:
    LLAMA_CPP=/Volumes/PortableSSD/draft-runs/llama.cpp uv run python reports/live-2/analysis.py
It prints the tables and writes reports/live-2/data.json:
  bench   the 96 timed prompts (runs/live-2/live/bench), read by reports/live-1/analysis.py: tokens/s and its ratio
          to no draft and to the stock draft under the same flags, the accepted share, tokens per pass, the greedy
          replies unlike no draft's, and replay's side of the server's counts
  tune    the short benches before them (runs/live-2/live/tune/<name>, infra/livetune.sh) that chose the server's
          flags and the draft's length and threshold, on 18 prompts the bench does not time
  memory  the most the card held under each configuration (nvidia-smi.csv, MiB)
  placement  where llama.cpp's own fit put the experts, without a draft and with one (tune/fit-*.log, a server
          started with -lv 5 and stopped once it listened)
  rounds  for a draft of a fixed length (no threshold): the time of a draft round and what one not accepted whole
          adds, by least squares over the requests, beside the time of a pass without a draft
  drafts  per configuration with a separate draft: how many drafts the server made, their mean length, and the
          most of them that can have needed the second pass
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from draftkit import bench  # noqa: E402

RUN = ROOT / "runs/live-2"
spec = importlib.util.spec_from_file_location("live1", ROOT / "reports/live-1/analysis.py")
live1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live1)
live1.MANIFEST = RUN / "manifest/prompts.jsonl"  # the same 899 test prompts; replay's side reads the timed ones


def speed(d):
    """One configuration's directory: tokens/s over all its requests, their count, the accepted share, its flags."""
    rs = [{**json.loads(x), "profile": "all"} for x in open(d / "requests.jsonl")]
    s = bench.summarize(d.name, [], [r for r in rs if r["timings"]], {})["all"]
    cmd = (d / "command.txt").read_text().split()
    return {**s, "complete": (d / "done.json").exists(),
            "flags": " ".join(cmd[cmd.index("-m") + 2:cmd.index("-np")] + cmd[cmd.index("--port") + 2:])}


def memory(d):
    """The most MiB the card held while the configuration ran."""
    rows = [x.split(", ") for x in open(d / "nvidia-smi.csv").read().splitlines()[1:]]
    return max(int(r[2].split()[0]) for r in rows if len(r) == 4)


def placement(log):
    """The experts the load itself left in system memory, after the fit's own trial loads: the layers left there
    whole, the matrices of a layer left there in part, and their MiB."""
    lines = log.read_text().splitlines()
    end = max(i for i, x in enumerate(lines) if "offloaded 49/49 layers to GPU" in x)
    by = {}
    for x in reversed(lines[:end]):
        m = re.search(r"tensor blk\.(\d+)\.ffn_(\w+)_exps\.weight \((\d+) MiB \w+\) buffer type overridden to CUDA_Host", x)
        if m:
            by.setdefault(int(m[1]), {})[m[2]] = int(m[3])
        elif by and "tensor" not in x:
            break
    whole = sorted(b for b, v in by.items() if len(v) == 3)
    return {"whole_layers": len(whole), "first": whole[0], "last": whole[-1],
            "partial": {str(b): sorted(v) for b, v in sorted(by.items()) if len(v) < 3},
            "system_mib": sum(sum(v.values()) for v in by.values()),
            "card_mib": int(log.with_suffix(".mem").read_text().split()[0])}


def rounds(d, g):
    """A configuration that drafts g tokens every time: ms of a draft round and ms more when it is not accepted
    whole. A reply of n tokens with a accepted took r = drafted / g rounds, of which n - 1 - a - r wrote one token
    more through a second pass (live-1's server_loop)."""
    import numpy as np
    t = [json.loads(x)["timings"] for x in open(d / "requests.jsonl")]
    X = np.array([[x["draft_n"] / g, x["predicted_n"] - 1 - x["draft_n_accepted"] - x["draft_n"] / g] for x in t if x])
    y = np.array([x["predicted_ms"] for x in t if x])
    co = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"round_ms": round(float(co[0]), 1), "second_pass_ms": round(float(co[1]), 1),
            "rounds": round(float(X[:, 0].sum())), "not_whole_share": round(float(X[:, 1].sum() / X[:, 0].sum()), 3),
            "tokens_per_round": round(float(sum(x["predicted_n"] - 1 for x in t if x) / X[:, 0].sum()), 2),
            "fit_error": round(float(abs(X @ co - y).sum() / y.sum()), 3)}


def pass_ms(d):
    """ms of a pass of the target without a draft: generation time over the tokens after each reply's first."""
    t = [json.loads(x)["timings"] for x in open(d / "requests.jsonl")]
    return round(sum(x["predicted_ms"] for x in t if x) / sum(x["predicted_n"] - 1 for x in t if x), 2)


def drafts(d):
    """From the server's counters over a configuration: its drafts, and the most of them that can have needed the
    second pass (a draft not accepted whole has at least one token that was not accepted)."""
    m = json.loads((d / "metrics.json").read_text())
    n = lambda k: m["after"][f"llamacpp:spec_decode_num_{k}_total"] - m["before"].get(f"llamacpp:spec_decode_num_{k}_total", 0)
    return {"drafts": int(n("drafts")), "tokens_per_draft": round(n("draft_tokens") / n("drafts"), 2),
            "not_whole_at_most": round(min(1, (n("draft_tokens") - n("accepted_tokens")) / n("drafts")), 3)}


def tune():
    """{name of the short bench: {configuration: its speed}}, in the order they were run."""
    out = {}
    for t in sorted((p for p in (RUN / "live/tune").glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime):
        cs = sorted((p.parent for p in t.glob("*/requests.jsonl")), key=lambda p: p.stat().st_mtime)
        out[t.name] = {c.name: {**speed(c), "card_mib": memory(c)} for c in cs}
    return out


if __name__ == "__main__":
    dirs = sorted(p for p in (RUN / "live").glob("bench*") if p.is_dir())
    data = live1.main(dirs)
    data["memory"] = {d.name: {c.parent.name: memory(c.parent) for c in sorted(d.glob("*/nvidia-smi.csv"))} for d in dirs}
    data["tune"] = tune()
    data["placement"] = {p.stem[4:]: placement(p) for p in sorted((RUN / "live/tune").glob("fit-*.log"))}
    data["rounds"] = {str(d.relative_to(RUN / "live")): {"pass_ms": pass_ms(d.parent / "none"), **rounds(d, int(d.name[7:]))}
                      for d in sorted((RUN / "live").glob("*/draft-n[0-9]")) + sorted((RUN / "live/tune").glob("*/draft-n[0-9]"))}
    print("\n## the short benches (tokens/s over their requests; against the first configuration of the same bench)\n")
    for name, cs in data["tune"].items():
        first = next(iter(cs.values()))["tokens_per_s"]
        for c, v in cs.items():
            print(f"- {name} / {c}: {v['tokens_per_s']} tok/s (x{v['tokens_per_s'] / first:.3f}), {v['requests']} requests"
                  + (f", {100 * v['accepted_share']:.1f}% accepted, {v['tokens_per_pass']} per pass" if v["accepted_share"] else "")
                  + f", card {v['card_mib']} MiB{'' if v['complete'] else ' (cut short)'}; {v['flags']}")
    data["drafts"] = {d.name: drafts(d) for d in sorted((RUN / "live/bench").glob("*-n*")) if (d / "metrics.json").exists()}
    print("\ndrafts:", data["drafts"])
    print("\ncard, MiB:", data["memory"])
    print("\nexperts left in system memory:", data["placement"])
    print("\ndraft rounds:", data["rounds"])
    (Path(__file__).parent / "data.json").write_text(json.dumps(data, indent=1) + "\n")
