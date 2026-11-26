"""Rollout shards: one Parquet file (zstd) of about 500 rollouts, <rollouts>/<split>/<index>.parquet.

A shard holds manifest lines [index * size, (index + 1) * size) of its split, in manifest order, so every machine
knows which shards are whose (index mod N) and a lost one is written again by index.
"""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("split", pa.string()), ("source", pa.string()), ("profile", pa.string()),
    ("seed", pa.int64()),
    ("prompt_ids", pa.list_(pa.int32())),             # what the server was sent
    ("gen_ids", pa.list_(pa.int32())),                # the T tokens the target wrote
    ("gen_logp", pa.list_(pa.float32())),             # the log-probability of each
    ("top_ids", pa.list_(pa.int32())),                # T x K, row-major, descending probability
    ("top_logp", pa.list_(pa.float32())),
    ("stop", pa.string()),                            # eos or limit
    ("ms", pa.float32()),                             # wall time of the request
    ("server_build", pa.string()),                    # llama.cpp build, or vLLM version
    ("teacher", pa.string()),                         # q4_k_m (llama.cpp) or fp8 (vLLM)
])


def path(root, split, index):
    return Path(root) / split / f"{index:05d}.parquet"


def paths(root, splits):
    return sorted(p for s in splits for p in (Path(root) / s).glob("*.parquet"))


def write(p, rows):
    """Write atomically: a shard either exists whole or not at all."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, SCHEMA), tmp, compression="zstd")
    tmp.rename(p)


def tokens(p):
    """Tokens the target wrote in a shard."""
    c = pq.read_table(p, columns=["gen_ids"]).column("gen_ids").combine_chunks()
    return int(c.offsets[-1].as_py() - c.offsets[0].as_py())


def load(ps, columns=None):
    """Every rollout of the shards as a dict; list columns as numpy arrays, top_ids and top_logp as [T, K]."""
    out = []
    for p in ps:
        t = pq.read_table(p, columns=columns)
        cols = {}
        for name in t.column_names:
            c = t.column(name).combine_chunks()
            if pa.types.is_list(c.type):
                off, val = c.offsets.to_numpy(), c.values.to_numpy(zero_copy_only=False)
                cols[name] = [val[off[i]:off[i + 1]] for i in range(len(c))]
            else:
                cols[name] = c.to_pylist()
        for i in range(t.num_rows):
            r = {k: v[i] for k, v in cols.items()}
            n = len(r.get("gen_ids", ()))
            for k in ("top_ids", "top_logp"):
                if k in r and n:
                    r[k] = r[k].reshape(n, -1)
            out.append(r)
    return out
