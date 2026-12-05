"""teacher.rollout's deadline: no shard is started that would end after --until, judging by the one before it."""
import asyncio
import json

from draftkit import teacher


def test_rollout_stops_before_a_shard_that_would_miss_the_deadline(tmp_path, monkeypatch, capsys):
    clock = {"t": 1000.0}
    monkeypatch.setattr(teacher.time, "time", lambda: clock["t"])
    monkeypatch.setattr(teacher.time, "monotonic", lambda: clock["t"])

    class Fake:  # each shard takes 100 s
        def __init__(self, *a):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def raw_check(self, lines):
            return {"ok": True}

        async def many(self, lines, slots):
            clock["t"] += 100
            return [{"gen_ids": [1, 2]} for _ in lines]
    monkeypatch.setattr(teacher, "Teacher", Fake)
    monkeypatch.setattr(teacher.shards, "write", lambda p, rows: (p.parent.mkdir(parents=True, exist_ok=True),
                                                                  p.write_text("x")))
    man = tmp_path / "m.jsonl"
    man.write_text("".join(json.dumps({"split": "train", "n": i}) + "\n" for i in range(10)))
    # shards end at 1100, 1200, 1300; the 4th would end at 1400 > 1350
    asyncio.run(teacher.rollout(man, ["train"], tmp_path / "out", None, None, shard_size=2, until=1350))
    assert len(list((tmp_path / "out/train").glob("*.parquet"))) == 3
    assert "stopped before shard 3" in capsys.readouterr().out
    # past the deadline nothing starts, even with no shard timed yet
    asyncio.run(teacher.rollout(man, ["train"], tmp_path / "out2", None, None, shard_size=2, until=999))
    assert not list((tmp_path / "out2/train").glob("*.parquet"))
