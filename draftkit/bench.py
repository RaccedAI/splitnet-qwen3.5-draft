"""Level 2: the same requests against llama-server started once per configuration, with and without a draft.

Per request: the returned ids, the server's timings, time to first token and every token's arrival from the stream.
Per configuration: the /metrics counters before and after, the server log, nvidia-smi memory and power each second.
The none configuration also records its requests with their top 40 (rollouts/bench/), so replay can predict the
accepted share the server reports for the same requests (G1).
"""
import asyncio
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
            for n in a["n_max"]:
                out.append((f"{a['name']}-n{n}", ["--spec-type", "draft-simple", "-md", a["draft"],
                                                  "--spec-draft-ngl", "all", "--spec-draft-n-max", str(n),
                                                  "--spec-draft-p-min", "0"]))  # always n: replay's gamma
        else:
            out.append((a["name"], [str(f) for f in a.get("flags", [])]))
    return out


def metrics(client):
    text = client.get("/metrics").text
    return {k: float(v) for k, v in (line.split()[:2] for line in text.splitlines()
                                     if line.startswith("llamacpp:") and len(line.split()) >= 2)}


def request(client, line, ids, max_tokens):
    """One streamed request: ids, timings, time to first token and the arrival of every token in ms."""
    greedy = line["temperature"] <= 0
    body = {"prompt": ids, "n_predict": max_tokens, "stream": True, "return_tokens": True, "cache_prompt": False,
            "samplers": ["top_k", "temperature", "top_p"], "top_k": line["top_k"],
            "temperature": -1 if greedy else line["temperature"], "top_p": line["top_p"], "min_p": 0,
            "seed": line["seed"]}
    t0, got, arrive, last = time.monotonic(), [], [], {}
    with client.stream("POST", "/completion", json=body) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw.startswith("data: "):
                continue
            last = json.loads(raw[6:])
            new = last.get("tokens") or []
            got += new
            arrive += [round((time.monotonic() - t0) * 1000, 2)] * len(new)
    return {"ids": got, "token_ms": arrive, "ttft_ms": arrive[0] if arrive else None,
            "timings": last.get("timings"), "stop_type": last.get("stop_type")}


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
        before = metrics(client)
        with open(d / "requests.jsonl", "w") as f:
            for line in lines:
                rec = request(client, line, ren.ids(line["messages"], line["thinking"], line["effort"]),
                              cfg["prompts"]["max_tokens"])
                f.write(json.dumps({"config": name, "profile": line["profile"], "sample_id": line["sample_id"],
                                    "seed": line["seed"], **rec}) + "\n")
        after = metrics(client)
        if name == "none":  # the same requests with their top 40, for replay's prediction of the accepted share
            rows = asyncio.run(_record(f"http://127.0.0.1:{port}", cfg, lines))
            shards.write(shards.path(out / "rollouts", "bench", 0), rows)
    finally:
        srv.terminate()
        srv.wait()
        if smi:
            smi.terminate()
        client.close()
    (d / "metrics.json").write_text(json.dumps({"before": before, "after": after}, indent=1))
    delta = {k.split(":", 1)[1]: after[k] - before.get(k, 0) for k in after if "spec_decode" in k}
    recs = [json.loads(x) for x in open(d / "requests.jsonl")]
    summary = {"config": name, "flags": flags, "spec": delta}
    for prof in sorted({r["profile"] for r in recs}):
        rs = [r for r in recs if r["profile"] == prof and r["timings"]]
        n, ms = sum(r["timings"]["predicted_n"] for r in rs), sum(r["timings"]["predicted_ms"] for r in rs)
        summary[prof] = {"requests": len(rs), "tokens": n, "tokens_per_s": round(1000 * n / ms, 2) if ms else None}
    drafted = delta.get("spec_decode_num_draft_tokens_total", 0)
    summary["accepted_share"] = delta.get("spec_decode_num_accepted_tokens_total", 0) / drafted if drafted else None
    (d / "done.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


async def _record(server, cfg, lines):
    async with Teacher(server, cfg["model_dir"], "llamacpp", 40, cfg["prompts"]["max_tokens"]) as t:
        rows = await t.many(lines, 1)
    for r in rows:
        r["split"] = "bench"
    return rows


def main(config, out):
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(out)
    p = cfg["prompts"]
    prof = yaml.safe_load(Path(p.get("profiles_file", "configs/prompts.yaml")).read_text())["profiles"]
    base = [x for x in prompts.load(p["manifest"], [p["split"]]) if x["profile"] == "mesh-default"][:p["count"]]
    lines = [{**x, "profile": name, "sample_id": f"bench/{x['source']}/{x['row']}/{name}", "thinking": False,
              "effort": None, **{k: prof[name][k] for k in ("temperature", "top_p", "top_k")}}
             for name in p["profiles"] for x in base]
    ren = Renderer(cfg["model_dir"])
    return [run_config(name, flags, cfg, lines, ren, out) for name, flags in configs(cfg)]
