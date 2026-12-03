"""Per-figure differences between two prediction runs (pass, point edits)."""
import json, sys
from pathlib import Path
from bench.score import score_figure


def edits(r):
    e = 0
    for s in r["series"]:
        if s.get("kind") == "scatter":
            e += s["edits"] if s.get("matched") else s.get("n_true", 0)
        elif s.get("vertex"):
            e += s["vertex"]["edits"]
    return e


td, a, b = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tot = [0, 0]
for tp in sorted(td.glob("fig_*.json")):
    t = json.loads(tp.read_text())
    ra = score_figure(json.loads((a / tp.name).read_text()), t)
    rb = score_figure(json.loads((b / tp.name).read_text()), t)
    ea, eb = edits(ra), edits(rb)
    if ra["passed"] != rb["passed"] or ea != eb:
        print(tp.stem, ra["passed"], "->", rb["passed"], "edits", ea, "->", eb, "npred", ra["n_pred_series"], "->", rb["n_pred_series"])
