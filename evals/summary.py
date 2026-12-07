"""Summarise graded eval runs: one row per case."""
import json
import sys
from pathlib import Path

out, model, cases = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
print(f"{'case':18s} {'pass':5s} {'recall':>7s} {'late':>6s} {'named':>7s} {'extra':>6s}  cost  turns")
for c in cases:
    g = out / f"{c}_{model}.grade.json"
    if not g.exists():
        print(f"{c:18s} (no grade)"); continue
    jl = out / f"{c}_{model}.jsonl"
    if jl.exists() and "hit your" in jl.read_text()[-3000:]:
        print(f"{c:18s} (hit usage limit: not a result)"); continue
    r = json.loads(g.read_text().strip().splitlines()[-1])
    cost = turns = ""
    if jl.exists():
        for line in jl.read_text().splitlines():
            e = json.loads(line)
            if e.get("type") == "result":
                cost, turns = f"{e.get('total_cost_usd', 0):.2f}", e.get("num_turns", "")
    print(f"{c:18s} {str(r['pass']):5s} {r['recall']:7.2f} {r['late_recall']:6.2f} {r['named']:>3d}/{r['n_series']:<3d} {r['extra_points']:6d}  {cost:>5s} {turns}")
