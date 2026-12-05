"""draftkit bench without a server: which prompts a configuration sends, and what its summary counts."""
from draftkit import bench


def test_each_profile_sends_its_own_lines():
    lines = [{"profile": p, "source": s, "row": i} for i, (p, s) in enumerate(
        [("greedy", "a"), ("greedy", "a"), ("thinking", "a"), ("greedy", "b"), ("thinking", "b"), ("greedy", "b")])]
    rows = lambda **kw: [x["row"] for x in bench.pick(lines, ["thinking", "greedy"], **kw)]
    assert rows() == [2, 4, 0, 1, 3, 5]  # in the order the profiles are named, each in the manifest's
    assert rows(count=2) == [2, 4, 0, 1]
    assert rows(per_source=1) == [2, 4, 0, 3]  # one of every source


def test_a_draft_arm_is_one_configuration_per_length_and_threshold():
    arms = [{"name": "none"}, {"name": "draft", "draft": "d.gguf", "n_max": [4, 8], "p_min": [0, 0.9]}]
    got = dict(bench.configs({"arms": arms}))
    assert list(got) == ["none", "draft-n4", "draft-n4-p90", "draft-n8", "draft-n8-p90"]  # p_min 0 keeps its old name
    assert got["none"] == [] and got["draft-n8-p90"][-4:] == ["--spec-draft-n-max", "8", "--spec-draft-p-min", "0.9"]
    assert bench.configs({"arms": [{"name": "d", "draft": "d.gguf", "n_max": [4]}]})[0][1][-1] == "0"  # no p_min: 0


def test_the_summary_counts_passes_as_the_server_makes_them():
    """Two replies of 10 tokens in 100 ms each, 6 tokens drafted and 3 accepted in each: 14 passes wrote the 20
    tokens. Without the two prompt passes and their tokens, which the 100 ms do not cover either, that is 18 tokens
    in 12 passes and 200 ms."""
    t = {"predicted_n": 10, "predicted_ms": 100.0, "draft_n": 6, "draft_n_accepted": 3}
    s = bench.summarize("draft-n4", [], [{"profile": "greedy", "timings": t}] * 2, {})
    assert s["greedy"] == {"requests": 2, "tokens": 20, "tokens_per_s": 90.0, "accepted_share": 0.5,
                           "tokens_per_pass": 1.5}
    plain = {"predicted_n": 10, "predicted_ms": 100.0}  # no draft: the timings carry no draft counts
    s = bench.summarize("none", [], [{"profile": "greedy", "timings": plain}], {})
    assert s["greedy"]["tokens_per_pass"] == 1.0 and s["greedy"]["accepted_share"] is None
