"""Level 2: the same requests against llama-server started once per configuration, with and without a draft.

Per request: the returned ids and the server's timings.
Per configuration: the /metrics counters before and after, the server log, nvidia-smi memory and power each second.
The none configuration also records its requests with their top 40 (rollouts/bench/), so replay can predict the
accepted share the server reports for the same requests (G1); record: false in the config leaves that out.
"""
import asyncio
import collections
import itertools
import json
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import yaml

from . import prompts, shards
from .render import Renderer
from .teacher import Teacher


def configs(cfg):
    """(name, extra server flags) per configuration."""
    out = []
    for a in cfg["arms"]:
        if "draft" in a:
            # p_min 0 always drafts n, replay's gamma; above it a draft ends before its first token less sure than that
            for n, p in itertools.product(a["n_max"], a.get("p_min", [0])):
                out.append((f"{a['name']}-n{n}" + (f"-p{round(100 * p)}" if p else ""),
                            ["--spec-type", "draft-simple", "-md", a["draft"], "--spec-draft-ngl", "all",
                             "--spec-draft-n-max", str(n), "--spec-draft-p-min", str(p)]))
        else:
            out.append((a["name"], [str(f) for f in a.get("flags", [])]))
    return out


def metrics(client):
    text = client.get("/metrics").text
    return {k: float(v) for k, v in (line.split()[:2] for line in text.splitlines()
                                     if line.startswith("llamacpp:") and len(line.split()) >= 2)}


def request(client, line, ids, max_tokens):
    """One request: the ids written and the server's timings. Not streamed: a stream leaves out the ids of tokens
    that end in the middle of a character."""
    greedy = line["temperature"] <= 0
    body = {"prompt": ids, "n_predict": max_tokens, "return_tokens": True, "cache_prompt": False,
            "samplers": ["top_k", "temperature", "top_p"], "top_k": line["top_k"],
            "temperature": -1 if greedy else line["temperature"], "top_p": line["top_p"], "min_p": 0,
            "seed": line["seed"]}
    r = client.post("/completion", json=body)
    r.raise_for_status()
    js = r.json()
    return {"ids": js["tokens"], "timings": js.get("timings"), "stop_type": js.get("stop_type")}


def run_config(name, flags, cfg, lines, ren, out):
    d = out / name
    if (d / "done.json").exists():
        return json.loads((d / "done.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    port = cfg.get("port", 8090)
    cmd = [cfg.get("server", "llama-server"), "-m", cfg["target"], *map(str, cfg["server_flags"]), "--port", str(port),
           *flags]
    (d / "command.txt").write_text(" ".join(cmd) + "\n")
    log = open(d / "server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    smi = None
    if shutil.which("nvidia-smi"):
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,power.draw", "--format=csv",
                                "-l", "1"], stdout=open(d / "nvidia-smi.csv", "w"))
    client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=600)
    try:
        for _ in range(3600):  # loading 120 GB takes minutes
            if srv.poll() is not None:
                raise SystemExit(f"{name}: llama-server exited, see {d / 'server.log'}")
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        slots = client.get("/slots")  # a draft that cannot be set up is logged, and the server serves without it
        if "-md" in flags and slots.status_code == 200 and not slots.json()[0].get("speculative"):
            raise SystemExit(f"{name}: llama-server runs without its draft, see {d / 'server.log'}")
        before = metrics(client)
        with open(d / "requests.jsonl", "w") as f:
            for line in lines:
                rec = request(client, line, ren.ids(line["messages"], line["thinking"], line["effort"]),
                              cfg["prompts"]["max_tokens"])
                f.write(json.dumps({"config": name, "profile": line["profile"], "sample_id": line["sample_id"],
                                    "seed": line["seed"], **rec}) + "\n")
                f.flush()  # a configuration the clock stops keeps what it measured
        after = metrics(client)
        # the same requests with their top 40, for replay's prediction of the accepted share
        if name == "none" and cfg.get("record", True):
            rows = asyncio.run(_record(f"http://127.0.0.1:{port}", cfg, lines))
            shards.write(shards.path(out / "rollouts", "bench", 0), rows)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=120)
        except subprocess.TimeoutExpired:  # a server that hangs on its way out would hold every arm after it
            srv.kill()
        if smi:
            smi.terminate()
        client.close()
    (d / "metrics.json").write_text(json.dumps({"before": before, "after": after}, indent=1))
    delta = {k.split(":", 1)[1]: after[k] - before.get(k, 0) for k in after if "spec_decode" in k}
    summary = summarize(name, flags, [json.loads(x) for x in open(d / "requests.jsonl")], delta)
    (d / "done.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


def summarize(name, flags, recs, delta):
    """Per profile: tokens/s, the share of drafted tokens the server accepted, and tokens per pass of the target. A
    reply of n tokens of which a were accepted from drafts took n - a passes, each yielding one token of the
    target's own; the prompt's pass and its token are left out, as replay leaves them out and as the server's
    generation time does (predicted_ms starts once the first token is there)."""
    summary = {"config": name, "flags": flags, "spec": delta}
    for prof in sorted({r["profile"] for r in recs}):
        t = [r["timings"] for r in recs if r["profile"] == prof and r["timings"]]
        n, ms = sum(x["predicted_n"] for x in t), sum(x["predicted_ms"] for x in t)
        acc, drafted = sum(x.get("draft_n_accepted", 0) for x in t), sum(x.get("draft_n", 0) for x in t)
        summary[prof] = {"requests": len(t), "tokens": n,
                         "tokens_per_s": round(1000 * (n - len(t)) / ms, 2) if ms else None,
                         "accepted_share": round(acc / drafted, 4) if drafted else None,
                         "tokens_per_pass": round((n - len(t)) / (n - acc - len(t)), 4) if n - acc > len(t) else None}
    drafted = delta.get("spec_decode_num_draft_tokens_total", 0)
    summary["accepted_share"] = delta.get("spec_decode_num_accepted_tokens_total", 0) / drafted if drafted else None
    return summary


async def _record(server, cfg, lines):
    async with Teacher(server, cfg["model_dir"], "llamacpp", 40, cfg["prompts"]["max_tokens"]) as t:
        rows = await t.many(lines, 1)
    for r in rows:
        r["split"] = "bench"
    return rows


def pick(lines, profiles, count=None, per_source=None):
    """Each profile's own lines of the manifest, in its order, with their sampler, thinking and seed: the first
    count of them, or with per_source the first that many of every source."""
    out = []
    for name in profiles:
        seen, own = collections.Counter(), []
        for x in lines:
            if x["profile"] == name:
                seen[x["source"]] += 1
                if per_source is None or seen[x["source"]] <= per_source:
                    own.append(x)
        out += own[:count]
    return out


def main(config, out, arms=None):
    """arms: the configurations to run, by name (none, stock-n4, ...); every one of the config if not given."""
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(out)
    p = cfg["prompts"]
    lines = pick(prompts.load(p["manifest"], [p["split"]]), p["profiles"], p.get("count"), p.get("per_source"))
    ren = Renderer(cfg["model_dir"])
    unknown = set(arms or []) - {name for name, _ in configs(cfg)}
    if unknown:  # a name that runs nothing would end a pilot well with nothing measured
        raise SystemExit(f"{config} has no configuration {sorted(unknown)}")
    return [run_config(name, flags, cfg, lines, ren, out) for name, flags in configs(cfg) if not arms or name in arms]
