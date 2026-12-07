"""Workspace / MCP tool layer on a figure made with matplotlib (known values)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from digitizer.workspace import Workspace


def _figure(path):
    t = np.array([1, 2, 4, 8, 12, 24])
    a = 100 * np.exp(-0.15 * t)
    b = 3 * np.exp(-0.02 * t)  # never within a marker of `a`
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=100)
    ax.semilogy(t, a, "o", color="tab:blue", ms=7, label="high")
    ax.semilogy(t, b, "s", color="tab:red", ms=7, label="low")
    ax.set_xlim(0, 30)
    ax.set_ylim(0.1, 1000)
    ax.legend(loc="upper right")
    fig.savefig(path)
    # pixel positions of data and legend handles (figure pixels, top-left origin)
    H = fig.get_size_inches()[1] * fig.dpi
    to_px = lambda x, y: (lambda p: (p[0], H - p[1]))(ax.transData.transform((x, y)))
    leg = ax.get_legend()
    fig.canvas.draw()
    handles = [h.get_window_extent() for h in leg.legend_handles]
    sym = [((e.x0 + e.x1) / 2, H - (e.y0 + e.y1) / 2) for e in handles]
    ax_px = {"x": (to_px(0, 1)[0], to_px(30, 1)[0]), "y": (to_px(1, 0.1)[1], to_px(1, 1000)[1])}
    plt.close(fig)
    return t, a, b, sym, ax_px


def test_workspace_end_to_end(tmp_path):
    png = tmp_path / "fig.png"
    t, a, b, sym, ax_px = _figure(png)
    ws = Workspace.create(png, tmp_path / "proj")
    W, H = ws.state["size"]
    ws.add_panel("main", [0, 0, W, H])
    ws.set_axes("main", x=[ax_px["x"][0], 0, ax_px["x"][1], 30, "linear"],
                y=[ax_px["y"][0], 0.1, ax_px["y"][1], 1000, "log"])
    r1 = ws.define_series("main", "high", symbol_xy=sym[0], r=6)
    ws.define_series("main", "low", symbol_xy=sym[1], r=6)
    assert r1["warnings"] == []
    out = ws.auto_extract("main", times=list(t))
    assert out["points"] == {"high": 6, "low": 6}
    vals = {s["name"]: np.array(s["points"]) for s in ws.values("main")}
    assert np.allclose(vals["high"][:, 1], a, rtol=0.05)
    assert np.allclose(vals["low"][:, 1], b, rtol=0.05)
    # edits: delete, re-add with snapping, undo
    px = ws.series("main", "low")["points"][-1]
    ws.delete_points("main", [px])
    assert len(ws.series("main", "low")["points"]) == 5
    r = ws.add_points("main", "low", [[px[0] + 2, px[1] - 2]])
    assert max(r["moved_by_snap_px"]) > 1.5
    assert abs(ws.series("main", "low")["points"][-1][1] - px[1]) < 1.0
    ws.undo()
    assert len(ws.series("main", "low")["points"]) == 5
    assert ws.validate()["ok"]
    assert ws.view("main").exists() and ws.replot("main").exists()
    assert ws.export("csv").read_text().count("\n") == 12
