"""Score digitizer output on the real panels against hand truth (pixels).

usage: real_score.py [panel ...]   (default: every panel with a truth file)
For each panel: true / predicted series counts, marker recall (true markers
matched within tol px by any predicted point), and grouped recall (true
markers matched by a point of the predicted series paired to their true
series, pairing by Hungarian on matched counts). Extra = predicted points
not within tol of any true marker."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from digitizer.pipeline import digitize  # noqa: E402

TRUTH = ROOT / "data/real_v1/truth"
TEST = {"r06", "r08a", "r08b"}


def match(T, P, tol):
    if len(T) == 0 or len(P) == 0:
        return np.zeros(len(T), bool), np.zeros(len(P), bool)
    D = cdist(T, P)
    big = 1e6
    r, c = linear_sum_assignment(np.where(D <= tol, D, big))
    ok = D[r, c] <= tol
    mt = np.zeros(len(T), bool); mp = np.zeros(len(P), bool)
    mt[r[ok]] = True; mp[c[ok]] = True
    return mt, mp


def score(pred, truth):
    tol = truth.get("tol", 5.0)
    TS = [np.asarray(s["pixels"], float) for s in truth["series"]]
    PS = [np.asarray(s["pixels"], float).reshape(-1, 2) for s in pred["series"]]
    Tall = np.vstack(TS); Pall = np.vstack(PS) if PS else np.zeros((0, 2))
    mt, mp = match(Tall, Pall, tol)
    # series pairing
    G = np.zeros((len(TS), len(PS)))
    for i, T in enumerate(TS):
        for j, P in enumerate(PS):
            G[i, j] = match(T, P, tol)[0].sum()
    hit = 0
    if len(PS):
        r, c = linear_sum_assignment(-G)
        hit = int(G[r, c].sum())
    n = len(Tall)
    return dict(n_true=len(TS), n_pred=len(PS), markers=n, found=int(mt.sum()), grouped=hit,
                extra=int((~mp).sum()), recall=mt.mean(), grouped_recall=hit / n)


def main(names):
    rows = []
    for tp in sorted(TRUTH.glob("*.json")):
        name = tp.stem
        if names and name not in names:
            continue
        truth = json.loads(tp.read_text())
        pred = digitize(ROOT / f"data/real_v1/panels/{name}.png", partial=True)
        s = score(pred, truth)
        rows.append((name, s))
        tag = "test " if name in TEST else "train"
        print(f"{tag} {name:5s} series {s['n_pred']}/{s['n_true']}  found {s['found']}/{s['markers']} "
              f"({s['recall']:.0%})  right series {s['grouped']}/{s['markers']} ({s['grouped_recall']:.0%})  extra {s['extra']}")
    for tag, keep in (("train", lambda n: n not in TEST), ("test", lambda n: n in TEST)):
        R = [s for n, s in rows if keep(n)]
        if R:
            m = sum(s["markers"] for s in R)
            print(f"{tag}: series right {sum(s['n_pred'] == s['n_true'] for s in R)}/{len(R)} panels, "
                  f"found {sum(s['found'] for s in R) / m:.0%}, right series {sum(s['grouped'] for s in R) / m:.0%}, "
                  f"extra {sum(s['extra'] for s in R)}")


if __name__ == "__main__":
    main(set(sys.argv[1:]))


def missed(name):
    """True markers no predicted point is within tol of, and extra predictions."""
    truth = json.loads((TRUTH / f"{name}.json").read_text())
    pred = digitize(ROOT / f"data/real_v1/panels/{name}.png", partial=True)
    tol = truth.get("tol", 5.0)
    T = np.vstack([np.asarray(s["pixels"], float) for s in truth["series"]])
    names = [s["name"] for s in truth["series"] for _ in s["pixels"]]
    P = np.vstack([np.asarray(s["pixels"], float).reshape(-1, 2) for s in pred["series"]])
    mt, mp = match(T, P, tol)
    print("missed:", [(names[i], tuple(T[i].round())) for i in np.flatnonzero(~mt)])
    print("extra:", [tuple(p.round()) for p in P[~mp]])


def misgrouped(name):
    """True markers found but put in a predicted series paired with another true series."""
    truth = json.loads((TRUTH / f"{name}.json").read_text())
    pred = digitize(ROOT / f"data/real_v1/panels/{name}.png", partial=True)
    tol = truth.get("tol", 5.0)
    TS = [np.asarray(s["pixels"], float) for s in truth["series"]]
    PS = [np.asarray(s["pixels"], float).reshape(-1, 2) for s in pred["series"]]
    G = np.array([[match(T, P, tol)[0].sum() for P in PS] for T in TS])
    r, c = linear_sum_assignment(-G)
    pair = dict(zip(c, r))
    for j, P in enumerate(PS):
        for p in P:
            d = [np.min(np.hypot(*(T - p).T)) for T in TS]
            i = int(np.argmin(d))
            if d[i] <= tol and pair.get(j) != i:
                print(f"  {tuple(p.round())} true {truth['series'][i]['name']!r} -> pred {j} (= {truth['series'][pair[j]]['name'] if j in pair else 'unpaired'!r})")
