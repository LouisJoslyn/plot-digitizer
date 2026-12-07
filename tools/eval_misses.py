"""List the late truth points an eval run missed, with the agent's nearest point."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digitizer.workspace import Workspace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from grade import norm  # noqa: E402
c = sys.argv[1]
T = json.load(open(f"evals/cases/{c}/truth.json"))
A = {}
for pj in Path(f"evals/runs/{c}_sonnet").rglob("project.json"):
    ws = Workspace(pj.parent)
    for pid in ws.state["panels"]:
        for s in ws.values(pid):
            A.setdefault(norm(s["name"]), []).append((pid, np.array(s["points"]).reshape(-1, 2)))
for g in T["groups"]:
    for s in g["series"]:
        t = np.array(s["points"]); late = t[t[:, 0] >= np.median(t[:, 0])]
        cands = A.get(norm(s["name"]), []) if g.get("match_names", True) else [x for L in A.values() for x in L]
        for x, y in late:
            best = None
            for pid, P in cands:
                if not len(P): continue
                dy = abs(np.log10(np.clip(P[:, 1], 1e-12, None) / y)) if g["y_scale"] == "log" else abs(P[:, 1] - y)
                d = np.maximum(abs(P[:, 0] - x) / g["x_tol"], dy / g["y_tol"]); i = d.argmin()
                if best is None or d[i] < best[0]: best = (d[i], pid, P[i])
            if best is None or best[0] > 1:
                print(g["panel"], s["name"], "missed", (round(x, 3), round(y, 4)), "nearest",
                      None if best is None else (best[1], np.round(best[2], 4).tolist(), round(best[0], 2)))
