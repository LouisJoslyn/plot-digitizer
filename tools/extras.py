"""What are the extra (unmatched) predicted series? Size, kind, where they lie."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.score import _series_cost, to_frac  # noqa: E402

truth_dir, pred_dir = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for tp in sorted(truth_dir.glob("fig_*.json")):
    t = json.loads(tp.read_text()); pp = pred_dir / tp.name
    if not pp.exists(): continue
    p = json.loads(pp.read_text())
    ps = p.get("series", [])
    if not ps or not p.get("axes"): continue
    tf = [to_frac(s["points"], t) for s in t["series"]]
    pf = [to_frac(s["points"], t) for s in ps]
    C = np.array([[_series_cost(a, b, ts["kind"]) for a in pf] for b, ts in zip(tf, t["series"])])
    r, c = linear_sum_assignment(C)
    matched = {cc for rr, cc in zip(r, c) if C[rr, cc] < 0.25}
    for j, s in enumerate(ps):
        if j in matched: continue
        # nearest true series cost: is it a fragment of a real one?
        best = C[:, j].min() if len(C) else 9
        f = pf[j]
        span = float(np.ptp(f[:, 0])) if len(f) else 0
        lb = t["truth"].get("legend_box")
        inleg = float(np.mean((f[:, 0] >= lb[0]) & (f[:, 0] <= lb[2]) & (f[:, 1] >= lb[1]) & (f[:, 1] <= lb[3]))) if lb and len(f) else 0.0
        rows.append((tp.stem, s["kind"], len(s["points"]), round(span, 3), round(float(best), 3), s["color"], round(inleg, 2)))
print(len(rows), "extra series")
print("kind", Counter(r[1] for r in rows))
n = np.array([r[2] for r in rows]); print("points: <=2", (n <= 2).sum(), " 3-5", ((n > 2) & (n <= 5)).sum(), " >5", (n > 5).sum())
b = np.array([r[4] for r in rows]); print("cost to nearest true: <0.05", (b < .05).sum(), " <0.25", ((b >= .05) & (b < .25)).sum(), " >=0.25", (b >= .25).sum())
L = np.array([r[6] for r in rows]); print("in legend: all", (L >= .99).sum(), " partly", ((L > 0) & (L < .99)).sum(), " none", (L == 0).sum())
if "-v" in sys.argv:
    for r in rows[:: max(1, len(rows) // 25)]: print(r)
