"""project.py against the plan's orientation table (section 8.3): 69 ms of links, 23 ms of compute, 5 ms a draft step,
each extra row half a single-token step, every proposal accepted independently with probability alpha."""
import csv
import json

import pytest

from draftkit import project

PLAN = {0.5: (2, 1.75, 14.0, 1.29), 0.6: (2, 1.96, 15.7, 1.44), 0.7: (3, 2.53, 17.9, 1.65), 0.8: (4, 3.36, 21.3, 1.96),
        0.9: (7, 5.70, 27.5, 2.52)}


@pytest.mark.parametrize("alpha", PLAN)
def test_matches_the_plans_table(tmp_path, alpha):
    mesh = tmp_path / "mesh"
    mesh.mkdir()
    ring = {str(k): 69 + 23 * (1 + 0.5 * (k - 1)) for k in (1, 2, 3, 4, 5, 8, 10)}  # interpolation must fill 6, 7, 9
    (mesh / "summary.json").write_text(json.dumps({"T_ring_ms": ring, "t_draft_ms": 5}))
    (tmp_path / "replay/tuned").mkdir(parents=True)
    with open(tmp_path / "replay/tuned/tau.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["split", "source", "profile", "rule", "gamma", "tau"])
        w.writeheader()
        for g in range(1, 17):
            w.writerow({"split": "eval", "source": "all", "profile": "mesh-default", "rule": "A", "gamma": g,
                        "tau": (1 - alpha ** (g + 1)) / (1 - alpha)})
    res = project.project(tmp_path / "replay", mesh)
    b = res["best"]["tuned mesh-default/A"]
    gamma, tau, tps, speed = PLAN[alpha]
    assert (b["gamma"], round(b["tau"], 2), round(b["speed"], 2)) == (gamma, tau, speed)
    assert b["tokens_per_s"] == pytest.approx(tps, abs=0.06)  # 0.9: 27.447, which the plan rounds to 27.5
    assert res["no_draft"]["tokens_per_s"] == pytest.approx(10.87, abs=0.01)
