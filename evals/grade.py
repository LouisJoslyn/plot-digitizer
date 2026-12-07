"""Grade an agent's digitization against truth, in data space.

usage: grade.py <run_dir> <truth.json>

truth.json: {"figure": ..., "groups": [{"panel": "B", "x_tol": 0.6, "y_scale": "log", "y_tol": 0.03,
   "series": [{"name": "...", "points": [[x, y], ...], "unrecoverable": [[x, y], ...]}]}]}
  x_tol: absolute, in x units; y_tol: in decades for a log axis, else absolute.
Pass: late-half recall >= 0.95, overall recall >= 0.85, every truth series named as in the
legend, unmatched agent points in the later half <= max(3, 10%). Tolerances are at least
3 figure pixels (careful manual digitizing precision). Groups marked "approximate" (truth
uncertain: overlapping or fused markers) get 1.5x tolerance and no extras count; the result
lists them.
The agent's project.json (any panel names) is read from <run_dir>; series are matched by
name (case, spaces and punctuation ignored). A truth point is found when the matched series
has a point within tolerance (one-to-one). Prints one JSON line."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digitizer.workspace import Workspace  # noqa: E402


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", s.lower())


def main(run_dir: str, truth_path: str) -> dict:
    truth = json.loads(Path(truth_path).read_text())
    projs = sorted(Path(run_dir).rglob("project.json"))
    agent = {}
    links = {}
    for pj in projs:
        ws = Workspace(pj.parent)
        for pid in ws.state["panels"]:
            for s in ws.values(pid):
                agent.setdefault(norm(s["name"]), []).append((pid, np.asarray(s["points"], float).reshape(-1, 2)))
            links[pid] = set(ws.state["panels"][pid].get("linked", [])) | {pid}
    res = {"run": str(run_dir), "projects": len(projs), "series": []}
    tot = found = late_tot = late_found = extra = 0
    used = set()
    for g in truth["groups"]:
        log = g.get("y_scale") == "log"
        if g.get("unrecoverable"):  # the figure does not resolve these markers: reported, not graded
            res.setdefault("unrecoverable_groups", []).append(g.get("panel"))
            continue
        if "ignore_y_below" in g:  # markers on the axis floor that overlap across series
            yb = g["ignore_y_below"]
            g = dict(g, series=[dict(s, points=[q for q in s["points"] if q[1] >= yb]) for s in g["series"]])
            g["series"] = [s for s in g["series"] if s["points"]]
        if g.get("approximate"):  # truth itself uncertain (overlapping markers): wider tolerance, no extras
            g = dict(g, x_tol=1.5 * g["x_tol"], y_tol=1.5 * g["y_tol"], extras_not_counted=True)
            res.setdefault("approximate_groups", []).append(g.get("panel"))
        for ts in g["series"]:
            T = np.asarray(ts["points"], float).reshape(-1, 2)
            if g.get("match_names", True):
                # legend title: equal, or one contains the other ("Gottlieb et al 2002" vs
                # "Gottlieb et al 2002 (16)" with the reference number of the legend text)
                tn = norm(ts["name"])
                cands = [((nm, k), P) for nm, L in agent.items() if nm == tn or (min(len(nm), len(tn)) >= 3 and (nm in tn or tn in nm))
                         for k, (pid, P) in enumerate(L)]
                # linked panels (linear and log views of the same data) may hold one
                # series split between them: their union is also a candidate
                # only panels the agent linked show the same data
                groups_l = []
                for nm, L in agent.items():
                    if not (nm == tn or (min(len(nm), len(tn)) >= 3 and (nm in tn or tn in nm))):
                        continue
                    for pid, P in L:
                        for G in groups_l:
                            if pid in links.get(G[0][0], {G[0][0]}):
                                G.append((pid, P)); break
                        else:
                            groups_l.append([(pid, P)])
                same = max(groups_l, key=len) if groups_l else []
                same = [P for pid, P in same]
                if len(same) > 1:
                    U = np.vstack(same)
                    keep = []
                    for q in U[np.argsort(U[:, 0])]:
                        if not any(abs(q[0] - k[0]) <= 0.5 * g["x_tol"] and abs(q[1] - k[1]) <= 1e-6 + 0.02 * abs(k[1]) for k in keep):
                            keep.append(q)
                    cands.append(((tn, "union"), np.array(keep)))
            else:  # no legend: any series may be this one; best overlap wins
                cands = [((nm, k), P) for nm, L in agent.items() for k, (pid, P) in enumerate(L)]
            best = None
            if "ignore_y_below" in g:
                cands = [(key, P[P[:, 1] >= g["ignore_y_below"]]) for key, P in cands]
            for key, P in cands:
                if key in used or len(P) == 0:
                    continue
                dx = np.abs(T[:, None, 0] - P[None, :, 0]) / g["x_tol"]
                if log:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dy = np.abs(np.log10(np.clip(T[:, None, 1], 1e-300, None)) - np.log10(np.clip(P[None, :, 1], 1e-300, None))) / g["y_tol"]
                else:
                    dy = np.abs(T[:, None, 1] - P[None, :, 1]) / g["y_tol"]
                D = np.maximum(dx, dy)
                r, c = linear_sum_assignment(np.where(D <= 1, D, 1e6))
                ok = D[r, c] <= 1
                score = ok.sum()
                if best is None or score > best[0]:
                    # extras: agent points not matched, counted in the later half only
                    # (truth leaves out early markers that cannot be resolved)
                    unm = np.setdiff1d(np.arange(len(P)), c[ok])
                    late_extra = int((P[unm, 0] >= np.median(T[:, 0])).sum())
                    best = (score, key, r[ok], late_extra)
            n = len(T)
            xs = T[:, 0]
            late = xs >= np.median(xs)
            hit = np.zeros(n, bool)
            if best is not None:
                used.add(best[1])
                hit[best[2]] = True
                extra += 0 if g.get("extras_not_counted") else best[3]
            tot += n; found += hit.sum(); late_tot += late.sum(); late_found += (hit & late).sum()
            res["series"].append({"group": g.get("panel"), "name": ts["name"], "named": bool(cands),
                                  "truth": n, "found": int(hit.sum()), "late_found": f"{int((hit & late).sum())}/{int(late.sum())}"})
    res.update(points=tot, found=int(found), recall=round(found / max(tot, 1), 3),
               late_recall=round(late_found / max(late_tot, 1), 3), extra_points=int(extra),
               named=sum(s["named"] for s in res["series"]), n_series=len(res["series"]))
    # later time points matter most (elimination); early crowded ones are often ambiguous
    res["pass"] = bool(res["late_recall"] >= 0.95 and res["recall"] >= 0.85 and res["named"] == res["n_series"]
                       and extra <= max(3, 0.10 * tot))
    return res


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2])))
