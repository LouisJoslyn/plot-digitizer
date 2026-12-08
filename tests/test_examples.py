"""The public eval cases and the grader agree: a project holding the true values passes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from digitizer.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
from grade import main as grade  # noqa: E402

CASES = sorted(p.name for p in (ROOT / "evals/examples").iterdir())


@pytest.mark.parametrize("case", CASES)
def test_truth_passes_its_own_grading(case, tmp_path):
    d = ROOT / "evals/examples" / case
    truth = json.loads((d / "truth.json").read_text())
    ws = Workspace.create(d / "figure.png", tmp_path / "project")
    for g in truth["groups"]:
        ws.add_panel(g["panel"])
        y = [0, 1, 1000, 1000, "log"]  # any invertible calibration will do
        ws.set_axes(g["panel"], x=[0, 0, 1000, 1000, "linear", "exact"], y=y + ["exact"])
        p = ws.panel(g["panel"])
        for s in g["series"]:
            P = np.array(s["points"])
            py = np.log10(P[:, 1]) / 3 * 1000
            p["series"].append({"name": s["name"], "color": "#000000", "symbol": None, "replicates": False,
                                "points": np.column_stack([P[:, 0], py]).tolist()})
    ws.save("oracle")
    assert grade(str(tmp_path), str(d / "truth.json"))["pass"]
