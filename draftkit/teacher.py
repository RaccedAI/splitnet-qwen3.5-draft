"""Rollouts: the target writes answers, and the recorder keeps, for every token it writes, its top K ids and log-probs.

llama-server's /completion serves the Q4_K_M the mesh serves. On the fast path vLLM's /v1/completions serves the FP8
weights, for train shards only. As many requests are in flight as the server has slots; a shard is written whole, so
a run resumes by shard, and machine i of N writes the shards whose index mod N is i.
"""
import asyncio
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import httpx

from . import prompts, shards
from .render import Renderer

# Every llama-server flag and value this plan names: G2 checks them against the built server's --help
FLAGS = ["--spec-type", "draft-simple", "draft-mtp", "ngram-mod", "--spec-draft-model", "--spec-draft-ngl",
         "--spec-draft-n-max", "--spec-draft-p-min", "--metrics", "--parallel", "--split-mode", "--n-gpu-layers"]


class Refused(Exception):
    """A response the recorder will not keep."""


def body(backend, line, ids, n_predict, k, model=None):
    greedy = line["temperature"] <= 0
    if backend == "vllm":
        return {"model": model, "prompt": ids, "max_tokens": n_predict, "logprobs": k, "seed": line["seed"],
                "temperature": 0 if greedy else line["temperature"], "top_k": -1 if greedy else line["top_k"],
                "top_p": line["top_p"], "skip_special_tokens": False}
    # samplers puts temperature before top_p, the order of the mesh's Pick; temperature -1 is greedy, and llama.cpp
    # still computes the probabilities then
    return {"prompt": ids, "n_predict": n_predict, "n_probs": k, "return_tokens": True, "cache_prompt": False,
            "samplers": ["top_k", "temperature", "top_p"], "top_k": line["top_k"],
            "temperature": -1 if greedy else line["temperature"], "top_p": line["top_p"], "min_p": 0,
            "repeat_penalty": 1.0, "presence_penalty": 0, "seed": line["seed"]}


def parse(backend, js, k):
    """(written ids, their log-probs, top ids [T][K], top log-probs [T][K], stop) of a response, checked."""
    if backend == "vllm":
        c = js["choices"][0]
        lp = c["logprobs"]
        tid = lambda s: int(s.split(":", 1)[1])  # --return-tokens-as-token-ids: "token_id:<id>"
        gen = [tid(t) for t in lp["tokens"]]
        top = [sorted(((tid(t), v) for t, v in d.items()), key=lambda x: -x[1])[:k] for d in lp["top_logprobs"]]
        out = gen, lp["token_logprobs"], [[i for i, _ in r] for r in top], [[v for _, v in r] for r in top]
        stop = "eos" if c["finish_reason"] == "stop" else "limit"
    else:
        probs = js["completion_probabilities"]
        gen = [p["id"] for p in probs]
        if list(js.get("tokens") or []) != gen:
            raise Refused("the ids of tokens and of the probability list disagree")
        out = (gen, [p["logprob"] for p in probs], [[t["id"] for t in p["top_logprobs"]] for p in probs],
               [[t["logprob"] for t in p["top_logprobs"]] for p in probs])
        stop = "eos" if js.get("stop_type") == "eos" else "limit"
    gen, _, top_ids, top_lp = out
    if not gen:
        raise Refused("nothing written")
    for t, (ids, lps) in enumerate(zip(top_ids, top_lp)):
        if len(ids) != k:
            raise Refused(f"position {t}: {len(ids)} log-probs, not {k}")
        if any(a < b - 1e-6 for a, b in zip(lps, lps[1:])):
            raise Refused(f"position {t}: log-probs not in descending order")
        if sum(math.exp(x) for x in lps) > 1 + 1e-3:
            raise Refused(f"position {t}: probabilities sum above 1")
    return (*out, stop)


class Teacher:
    def __init__(self, server, model_dir, backend="llamacpp", k=40, n_predict=1024):
        self.backend, self.k, self.n_predict = backend, k, n_predict
        self.ren = Renderer(model_dir)
        self.client = httpx.AsyncClient(base_url=server, timeout=httpx.Timeout(3600, connect=30))
        self.path = "/v1/completions" if backend == "vllm" else "/completion"
        self.build = self.model = None

    async def __aenter__(self):
        if self.backend == "vllm":
            self.build = "vllm-" + (await self.client.get("/version")).json()["version"]
            self.model = (await self.client.get("/v1/models")).json()["data"][0]["id"]
        else:
            self.build = (await self.client.get("/props")).json().get("build_info", "?")
        return self

    async def __aexit__(self, *_):
        await self.client.aclose()

    async def one(self, line, **over):
        """One rollout as a shard row. over: sampler settings that replace the line's (the raw-log-prob check)."""
        line = {**line, **over}
        ids = self.ren.ids(line["messages"], line["thinking"], line["effort"])
        req = body(self.backend, line, ids, over.get("n_predict", self.n_predict), self.k, self.model)
        for attempt in range(5):  # a busy or restarting server; a bad request fails the same way five times
            try:
                t0 = time.monotonic()
                r = await self.client.post(self.path, json=req)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 4:
                    raise
                await asyncio.sleep(10 * (attempt + 1))
        gen, glp, tid, tlp, stop = parse(self.backend, r.json(), self.k)
        return {"sample_id": line["sample_id"], "split": line["split"], "source": line["source"],
                "profile": line["profile"], "seed": line["seed"], "prompt_ids": ids, "gen_ids": gen, "gen_logp": glp,
                "top_ids": [i for row in tid for i in row], "top_logp": [v for row in tlp for v in row],
                "stop": stop, "ms": (time.monotonic() - t0) * 1000, "server_build": self.build,
                "teacher": "fp8" if self.backend == "vllm" else "q4_k_m"}

    async def many(self, lines, slots, **over):
        sem = asyncio.Semaphore(slots)

        async def go(line):
            async with sem:
                return await self.one(line, **over)
        return await asyncio.gather(*(go(x) for x in lines))

    async def raw_check(self, lines):
        """The recorded log-probs must be the raw ones. On the same prompt, temperature 0.5 and 1.0 give the first
        written position's top 10; their gaps to the top token, (lp_i - lp_0), must be the same at both. A temperature
        applied before recording would scale the gaps at 0.5 by two: the fitted slope says which. Batching moves
        single values by a few hundredths, so values are not compared one by one."""
        lines = ([x for x in lines if x["temperature"] > 0] or lines)[:20]  # all greedy: the temperatures are set here
        a = await self.many(lines, 8, temperature=1.0, n_predict=4)
        b = await self.many(lines, 8, temperature=0.5, n_predict=4)
        g1, g2, worst = [], [], 0.0
        for x, y in zip(a, b):
            px = dict(zip(x["top_ids"][:self.k], x["top_logp"][:self.k]))
            py = dict(zip(y["top_ids"][:self.k], y["top_logp"][:self.k]))
            top = x["top_ids"][0]
            for i in x["top_ids"][1:10]:
                if i in py and top in py:
                    g1.append(px[i] - px[top])
                    g2.append(py[i] - py[top])
                    worst = max(worst, abs(px[i] - py[i]))
        slope = sum(u * v for u, v in zip(g1, g2)) / max(sum(u * u for u in g1), 1e-12)
        return {"prompts": len(lines), "pairs": len(g1), "slope": round(slope, 4), "max_logp_diff": round(worst, 4),
                "ok": len(g1) >= 20 and abs(slope - 1) < 0.1}


def check_flags(server_bin="/workspace/llama.cpp/build/bin/llama-server"):
    exe = server_bin if Path(server_bin).exists() else shutil.which("llama-server")
    if not exe:
        return {"ok": None, "missing": [], "note": f"{server_bin} not found"}
    text = subprocess.run([exe, "--help"], capture_output=True, text=True).stdout
    missing = [f for f in FLAGS if not re.search(rf"(^|[\s,]){re.escape(f)}([\s,=]|$)", text, re.M)]
    return {"ok": not missing, "missing": missing}


def written(out, split):
    return sum(shards.tokens(p) for p in shards.paths(out, [split]))


async def rollout(manifest, splits, out, server, model_dir, tokens=None, slots=16, k=40, n_predict=1024,
                  shard_size=500, machine=(0, 1), backend="llamacpp", until=None):
    """until: a time (epoch seconds) by which the last shard must be written; a shard that would end later, judging by
    the one before it, is not started."""
    out, last = Path(out), 0.0
    async with Teacher(server, model_dir, backend, k, n_predict) as t:
        for split in splits:
            if backend == "vllm" and split != "train":
                raise SystemExit("vLLM writes train shards only: eval, transfer and level 2 stay on the served file")
            lines = prompts.load(manifest, [split])
            if not shards.paths(out, [split]):
                check = await t.raw_check(lines)
                (out / split).mkdir(parents=True, exist_ok=True)
                (out / split / "raw_check.json").write_text(json.dumps(check))
                if not check["ok"]:
                    raise Refused(f"recorded log-probs move with the temperature: {check}")
            for s in range(math.ceil(len(lines) / shard_size)):
                p = shards.path(out, split, s)
                if s % machine[1] != machine[0] or p.exists():
                    continue
                if tokens is not None and (have := written(out, split)) >= tokens:
                    print(f"{split}: {have} tokens written, the budget of {tokens:.0f} is reached")
                    break
                if until is not None and time.time() + last > until:
                    print(f"{split}: stopped before shard {s}, which would end after {until:.0f} (the last took "
                          f"{last:.0f} s)", flush=True)
                    return
                t0 = time.monotonic()
                rows = await t.many(lines[s * shard_size:(s + 1) * shard_size], slots)
                shards.write(p, rows)
                n, last = sum(len(r["gen_ids"]) for r in rows), time.monotonic() - t0
                print(f"{p}: {len(rows)} rollouts, {n} tokens, {n / last:.0f} tokens/s", flush=True)


async def calibrate(manifest, out, server, model_dir, slots_list, k=40, n_predict=256, backend="llamacpp",
                    server_bin="/workspace/llama.cpp/build/bin/llama-server"):
    """Tokens per second with 1, 4, 8... requests in flight (the server started with the most slots), the raw
    log-prob check, and the flags: what G2 decides on."""
    lines = prompts.load(manifest, ["train"])
    res = []
    async with Teacher(server, model_dir, backend, k, n_predict) as t:
        for c in slots_list:
            t0 = time.monotonic()
            rows = await t.many(lines[:2 * c], c)
            dt = time.monotonic() - t0
            n = sum(len(r["gen_ids"]) for r in rows)
            res.append({"slots": c, "requests": len(rows), "tokens": n, "seconds": round(dt, 2),
                        "tokens_per_s": round(n / dt, 1)})
            print(res[-1], flush=True)
        raw = await t.raw_check(lines)
        build = t.build
    flags = check_flags(server_bin) if backend == "llamacpp" else {"ok": None, "missing": []}
    best = max(res, key=lambda r: r["tokens_per_s"])
    need = 600 if backend == "vllm" else 100
    g2 = best["tokens_per_s"] >= need and raw["ok"] and flags["ok"] is not False
    report = {"build": build, "backend": backend, "throughput": res, "best": best, "raw_check": raw, "flags": flags,
              "g2": g2, "g2_needs_tokens_per_s": need}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "calibration.json").write_text(json.dumps(report, indent=1))
    print(f"best {best['tokens_per_s']} tokens/s at {best['slots']} slots; raw log-probs {raw}; flags {flags}; "
          f"G2 {'passes' if g2 else 'FAILS'}")
    return report
