"""Where the loss mass sits against where the fine-tune's gain came from, and the calibration of the draft's own
confidence. Reads stock.npz and pilot.npz written by heldout_eval.py.
usage: loss_mass_calibration.py HELDOUT_DIR   (the directory heldout_eval.py wrote; h_bins.json is written beside it)"""
import json, sys, glob
from pathlib import Path
import numpy as np
SP = Path(sys.argv[1])
s, p = np.load(SP / "stock.npz"), np.load(SP / "pilot.npz")
prof = np.repeat(s["profile"], s["n"])
BINS = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0000001]
out = {"bins": [], "calib": {}}
print(f"{'teacher p1':>12} {'share':>7} | {'KL share':>8} {'TV share':>8} | {'agree stock':>11} {'pilot':>7} {'net gain share':>14} | {'KL stock':>8} {'pilot':>7} {'KL drop':>8}")
gain_tot = (p["agree"] - s["agree"]).sum()
for lo, hi in zip(BINS, BINS[1:]):
    m = (s["p1"] >= lo) & (s["p1"] < hi)
    b = dict(lo=lo, hi=min(hi, 1), share=m.mean(), kl_share=s["kl"][m].sum() / s["kl"].sum(), tv_share=s["tv"][m].sum() / s["tv"].sum(),
             agree_stock=s["agree"][m].mean(), agree_pilot=p["agree"][m].mean(), gain_share=(p["agree"][m] - s["agree"][m]).sum() / gain_tot,
             kl_stock=s["kl"][m].mean(), kl_pilot=p["kl"][m].mean())
    out["bins"].append(b)
    print(f"{lo:5.2f}-{min(hi,1):<6.2f} {b['share']:7.4f} | {b['kl_share']:8.4f} {b['tv_share']:8.4f} | {b['agree_stock']:11.4f} {b['agree_pilot']:7.4f} {b['gain_share']:14.4f} | {b['kl_stock']:8.4f} {b['kl_pilot']:7.4f} {b['kl_pilot']/b['kl_stock']-1:8.2%}")
print("\nper profile: KL stock -> pilot, TV, top-1 agreement, teacher top-1 in the draft's top 2 / top 4")
for pr in ("greedy", "mesh-default", "thinking", "card-instruct"):
    m = prof == pr
    f = lambda d, k: d[k][m].mean()
    print(f"  {pr:14} KL {f(s,'kl'):.4f} -> {f(p,'kl'):.4f} ({f(p,'kl')/f(s,'kl')-1:+.1%}) | TV {f(s,'tv'):.4f} -> {f(p,'tv'):.4f} ({f(p,'tv')/f(s,'tv')-1:+.1%}) | agree {f(s,'agree'):.4f} -> {f(p,'agree'):.4f} | top2 {(s['rank_t1'][m]<=2).mean():.4f} -> {(p['rank_t1'][m]<=2).mean():.4f} | top4 {(s['rank_t1'][m]<=4).mean():.4f} -> {(p['rank_t1'][m]<=4).mean():.4f}")
print("\ncalibration: the draft's own top probability against whether its proposal is the written token")
QB = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0000001]
for name, d in (("stock", s), ("pilot", p)):
    rowsc = []
    for lo, hi in zip(QB, QB[1:]):
        m = (d["qmax"] >= lo) & (d["qmax"] < hi)
        rowsc.append(dict(lo=lo, hi=min(hi, 1), share=m.mean(), mean_conf=d["qmax"][m].mean(), hit=d["hitA"][m].mean(), agree=d["agree"][m].mean()))
    out["calib"][name] = rowsc
    ece = sum(r["share"] * abs(r["mean_conf"] - r["hit"]) for r in rowsc)
    print(f"  {name}: " + " | ".join(f"{r['lo']:.2f}-{r['hi']:.2f}: {r['share']:.3f} conf {r['mean_conf']:.3f} hit {r['hit']:.3f}" for r in rowsc) + f" | ECE {ece:.4f}")
json.dump(out, open(SP.parent / "loss_mass_calibration.json", "w"), indent=1, default=float)
