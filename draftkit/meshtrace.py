"""Level 3's two measurements, on the mesh as it is, from its server's trace chunks (stream with "trace": true).

T_ring(k): a pass of k rows round the ring. Start a bridge with -pass k (and -hidden fp4: ten rows of Flash-Next fit a
64 KiB link that way) and its server, and send a prompt of about 400 tokens: the first token's trace chunk holds the
hops of every pass of the prompt. A pass's hops share pos; its time is the sum of each hop's link_ns and ns, and the
first hop's link is the trip back from the head, so the prompt's first pass (which came from the bridge) is left out,
and so is a last pass shorter than k.
t_draft: the draft GGUF as the only consumer of a bridge; the median compute_ns of its decode steps.
"""
import json
import statistics
from pathlib import Path

import httpx

PROMPT = ("Read the following notes and then answer the question at the end.\n\n" + " ".join(
    f"Note {i}: the relay in district {i} was inspected on day {i * 3 % 31 + 1}, its load was {40 + i * 7 % 50} "
    f"percent, and the crew reported {['no faults', 'a worn bearing', 'a loose cable', 'water damage'][i % 4]}."
    for i in range(1, 15)) + "\n\nWhich districts reported a fault, and which of them ran above 70 percent load?")


def trace(server, max_tokens=32):
    """The trace steps of one greedy answer."""
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "trace": True}
    steps = []
    with httpx.stream("POST", server.rstrip("/") + "/v1/chat/completions", json=body, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                js = json.loads(line[6:])
                if "error" in js:
                    raise SystemExit(f"{server}: {js['error']}")
                if "trace" in js:
                    steps.append(js["trace"])
    return steps


def ring_passes(step):
    """The passes of a step's hops: [{pos, t, hops, ms}]."""
    out = []
    for h in step["hops"]:
        if not out or out[-1]["pos"] != h["pos"]:
            out.append({"pos": h["pos"], "t": h["t"], "hops": 0, "ms": 0.0, "first_link": h["link_ns"]})
        out[-1]["hops"] += 1
        out[-1]["ms"] += (h["link_ns"] + h["ns"]) / 1e6
    return out


def measure(servers, draft_server, out, max_tokens=32):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "summary.json"
    summary = json.loads(f.read_text()) if f.exists() else {"T_ring_ms": {}, "passes": {}, "decode_step_ms": {}}
    for s in servers:
        steps = trace(s, max_tokens)
        ps = ring_passes(steps[0])
        k = max(p["t"] for p in ps)
        full = [p for p in ps[1:] if p["t"] == k and p["first_link"] > 0]
        if not full:
            raise SystemExit(f"{s}: no full pass of {k} rows after the first; send a longer prompt or a smaller -pass")
        (out / f"trace-pass{k}.json").write_text(json.dumps(steps))
        summary["T_ring_ms"][str(k)] = round(statistics.median(p["ms"] for p in full), 3)
        summary["passes"][str(k)] = len(full)
        summary["decode_step_ms"][str(k)] = round(statistics.median(x["step_ns"] for x in steps[1:]) / 1e6, 3)
        print(f"{s}: k = {k}, {len(full)} passes, T_ring = {summary['T_ring_ms'][str(k)]} ms, "
              f"decode step {summary['decode_step_ms'][str(k)]} ms", flush=True)
    if draft_server:
        steps = trace(draft_server, max_tokens)
        (out / "trace-draft.json").write_text(json.dumps(steps))
        summary["t_draft_ms"] = round(statistics.median(h["compute_ns"] for x in steps[1:] for h in x["hops"]) / 1e6, 3)
        print(f"{draft_server}: one draft step computes in {summary['t_draft_ms']} ms", flush=True)
    f.write_text(json.dumps(summary, indent=1))
    return summary
