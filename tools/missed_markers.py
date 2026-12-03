"""Where are line-with-marker vertices missed? Splits misses into crowded
(overlapping another marker) and free, by point index along the series.
  python tools/missed_markers.py TRUTH_DIR PRED_DIR
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digitizer.calibration import AxisCal  # noqa: E402

truth_dir, pred_dir = sys.argv[1:3]
tot = 0
miss = collections.Counter()
by_idx = collections.Counter()
figs = collections.Counter()
for tp in sorted(glob.glob(f"{truth_dir}/fig_*.json")):
    t = json.load(open(tp))
    pp = Path(pred_dir) / Path(tp).name
    if not pp.exists():
        continue
    p = json.load(open(pp))
    if not p.get("axes"):
        continue
    cx, cy = AxisCal.from_dict(p["axes"]["x"]), AxisCal.from_dict(p["axes"]["y"])
    P = [np.column_stack([cx.to_pixel(np.array(s["points"])[:, 0]), cy.to_pixel(np.array(s["points"])[:, 1])])
         for s in p["series"] if s["markers"] and len(s["points"])]
    P = np.vstack(P) if P else np.zeros((0, 2))
    allpx = np.vstack([np.array(u["pixels"]) for u in t["series"] if u.get("markers")] or [np.zeros((0, 2))])
    dpi = t["truth"]["tags"]["dpi"]
    for s in t["series"]:
        if not s.get("markers") or not s["style"]["marker"]:
            continue
        ms = s["style"]["marker_size"] * dpi / 72
        for k, v in enumerate(np.array(s["pixels"])):
            tot += 1
            if len(P) and np.min(np.linalg.norm(P - v, axis=1)) < 0.4 * ms:
                continue
            d = np.linalg.norm(allpx - v, axis=1)
            d = d[d > 0]
            kind = "crowded" if d.size and d.min() < 0.8 * ms else "free"
            miss[kind] += 1
            by_idx[(kind, min(k, 5))] += 1
            figs[Path(tp).stem] += 1
print("vertices", tot, dict(miss))
print("by index (5 = 5+)", sorted(by_idx.items()))
print("worst figures", figs.most_common(10))
