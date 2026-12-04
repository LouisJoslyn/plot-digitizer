"""Print a spec-run panel as a time x series table of values (and pixel y)."""
import json, sys
import numpy as np
f = json.load(open(sys.argv[1]))
xs = sorted({round(p[0], 1) for s in f["series"] for p in s["points"] if p[0] is not None})
print("t".rjust(7), *[s["name"][:14].rjust(15) for s in f["series"]])
for x in xs:
    row = []
    for s in f["series"]:
        v = [(p, q) for p, q in zip(s["points"], s["pixels"]) if p[0] is not None and round(p[0], 1) == x]
        row.append(f"{v[0][0][1]:8.4g}@{v[0][1][1]:5.1f}" if v else "".rjust(14))
    print(f"{x:7.2f}", *[r.rjust(15) for r in row])
