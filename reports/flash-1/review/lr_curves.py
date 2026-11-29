"""Per-step losses of the three learning rates on identical batches, and checkpoint scores, for the report's charts."""
import json, sys
from pathlib import Path
import numpy as np
root = Path("runs/flash-1/trainer/train")
runs = {"1e-5": "mix-lr1e-05", "2e-5": "mix", "5e-5": "mix-lr5e-05", "kl": "kl", "tv": "tv", "mix-ce": "mix-ce"}
out = {}
for k, d in runs.items():
    steps, cks = [], []
    for line in open(root / d / "metrics.jsonl"):
        j = json.loads(line)
        (cks if "checkpoint" in j else steps).append(j)
    out[k] = {"loss": [s["loss"] for s in steps], "lr": [s["lr"] for s in steps], "epoch": [s["epoch"] for s in steps],
              "ck": [(c["checkpoint"]["step"], c["checkpoint"]["score"], c["checkpoint"]["parts"]["greedy/G"], c["checkpoint"]["parts"]["mesh-default/A"]) for c in cks]}
a, b, c = (np.array(out[k]["loss"]) for k in ("1e-5", "2e-5", "5e-5"))
ep = np.array(out["1e-5"]["epoch"])
print("identical batches? first-step losses:", a[0], b[0], c[0])
print("\nepoch 0 (text never seen before): mean loss per 10 steps, and each run relative to the 1e-5 run")
for lo in range(0, 60, 10):
    m = slice(lo, lo + 10)
    print(f"  steps {lo+1:>2}-{lo+10:<3} 1e-5 {a[m].mean():.4f}  2e-5 {b[m].mean():.4f} ({b[m].mean()/a[m].mean()-1:+.1%})  5e-5 {c[m].mean():.4f} ({c[m].mean()/a[m].mean()-1:+.1%})")
print("\nper epoch: loss relative to the 1e-5 run")
for e in range(3):
    m = ep == e
    print(f"  epoch {e}: 1e-5 {a[m].mean():.4f}  2e-5 {b[m].mean():.4f} ({b[m].mean()/a[m].mean()-1:+.1%})  5e-5 {c[m].mean():.4f} ({c[m].mean()/a[m].mean()-1:+.1%})")
# the lr actually applied at each step (the log writes the next step's)
lr = [0.0] + out["5e-5"]["lr"][:-1]
print("\n5e-5 run: lr applied at steps 1, 5, 10, 22, 30:", [f"{out['5e-5']['lr'][i-2] if i > 1 else 5e-5/22:.2e}" for i in (1, 5, 10, 22, 30)])
stock = 2.7418
print("\ncheckpoint score against stock (2.7418 on the same 300 rollouts):")
for k in runs:
    print(f"  {k:7}", "  ".join(f"{s}: {sc/stock-1:+.2%}" for s, sc, g, d in out[k]["ck"]))
json.dump(out, open(sys.argv[1], "w"))
