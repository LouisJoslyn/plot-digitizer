"""MCP server: plot digitization driven by an agent that can see.

Run with ``plot-digitizer-mcp`` (stdio). The agent reads the structure of a
figure (panels, axis tick values, legend titles and symbols); the tools do
the pixel work (marker detection constrained to the legend's series,
time-column snapping, snapping clicks to marker centres) and render views so
the agent can check every step. Start with digitizer_guide("workflow").
"""
from __future__ import annotations

from pathlib import Path

try:  # MCP Python SDK >= 2.0
    from mcp.server.mcpserver import Image, MCPServer as _Server
except ImportError:  # 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image

INSTRUCTIONS = """Digitize scatter data (observed markers) from plot images, for model calibration.
Start with digitizer_guide("workflow") and follow it. You supply what you can read: panels,
axis tick values, legend titles and where each legend symbol is. The tools supply pixel
precision. Look at every result with digitizer_view (zoom in) before trusting it, get later
time points right first, name every series exactly as its legend title, and record anything
you could not recover with digitizer_note instead of guessing."""

mcp = _Server("plot-digitizer", instructions=INSTRUCTIONS)

GUIDES = {"workflow": "workflow.md", "axes": "axes.md", "series": "series.md",
          "review": "review.md", "pitfalls": "pitfalls.md"}


def _ws(project_dir: str):
    from .workspace import Workspace
    return Workspace(project_dir)


def _guide_dir() -> Path:
    here = Path(__file__).resolve().parent
    for d in (here / "guides", here.parent / "skills" / "plot-digitizer" / "references"):
        if d.exists():
            return d
    raise FileNotFoundError("guides not found")


@mcp.tool()
def digitizer_guide(topic: str = "workflow") -> str:
    """How to digitize a figure with these tools. Topics: workflow (start here), axes,
    series, review, pitfalls."""
    if topic not in GUIDES:
        return f"Unknown topic '{topic}'. Available: {', '.join(GUIDES)}"
    return (_guide_dir() / GUIDES[topic]).read_text()


@mcp.tool()
def digitizer_open(figure_path: str, project_dir: str = "") -> dict:
    """Open (or resume) a digitization project for a figure image (PNG/JPG). Returns the
    project directory to pass to every other tool, the image size, and any panels so far."""
    from .workspace import Workspace
    ws = Workspace.create(figure_path, project_dir or None)
    return {"project_dir": str(ws.dir), "size": ws.state["size"], "panels": list(ws.state["panels"]),
            "next_step": "digitizer_view(project_dir) to see the whole figure with a pixel grid"}


@mcp.tool()
def digitizer_view(project_dir: str, panel: str = "", region: list[float] | None = None,
                   zoom: float = 0, grid: float = 0, show_points: bool = True) -> Image:
    """See the figure (panel="" : figure pixels) or one panel (panel pixels) with a labelled
    pixel grid and the digitized points (ring per point; the number is the series index in
    the key below the image). region=[x0, y0, x1, y1] zooms in. Coordinates you read off
    the grid are the ones the other tools take. Use it after every change."""
    ws = _ws(project_dir)
    p = ws.view(panel or None, region, zoom or None, grid or None, show_points)
    return Image(path=str(p))


@mcp.tool()
def digitizer_add_panel(project_dir: str, panel: str, crop: list[float] | None = None,
                        linked_to: str = "") -> dict:
    """Define a panel: its id (e.g. "A", or "main" for a single plot) and its box in figure
    pixels [x0, y0, x1, y1], including its tick labels. linked_to: another panel showing the
    same observations on other axes (a linear and a log view). Redefining keeps its series."""
    return _ws(project_dir).add_panel(panel, crop, linked_to or None)


@mcp.tool()
def digitizer_delete_panel(project_dir: str, panel: str) -> dict:
    """Remove a panel (and its series) from the project."""
    return _ws(project_dir).delete_panel(panel)


@mcp.tool()
def digitizer_axis_suggestions(project_dir: str, panel: str) -> dict:
    """What the automatic reader finds in a panel: plot area, tick mark positions (panel
    pixels), tick labels it read, and a calibration if the labels were readable. Check it
    against the labels you can see before accepting it."""
    return _ws(project_dir).axis_suggestions(panel)


@mcp.tool()
def digitizer_set_axes(project_dir: str, panel: str, x: list | None = None, y: list | None = None) -> dict:
    """Calibrate a panel's axes with two anchors each, in panel pixels:
    x=[pixel_a, value_a, pixel_b, value_b, "linear"|"log"], same for y (pixel = row).
    Use tick marks far apart (first and last labelled tick)."""
    return _ws(project_dir).set_axes(panel, x, y)


@mcp.tool()
def digitizer_set_area(project_dir: str, panel: str, box: list[float]) -> dict:
    """Give a panel's plot area (the axes box) in panel pixels, when it is not found."""
    return _ws(project_dir).set_area(panel, box)


@mcp.tool()
def digitizer_define_series(project_dir: str, panel: str, name: str, symbol_xy: list[float] | None = None,
                            r: int = 7, color: str = "", like: str = "", replicates: bool = False) -> dict:
    """Define one observed series of a panel, named exactly as its legend title. symbol_xy:
    the centre of its legend symbol in FIGURE pixels (it may be in another panel; it is
    refined to the symbol's blob). r: half-size of the symbol patch. Without a legend give
    color="#rrggbb" (and/or like=<series name> to borrow a symbol). replicates=True for
    individual-subject data (several markers per time). The colour and shape found are
    reported: check them."""
    return _ws(project_dir).define_series(panel, name, symbol_xy, r, color or None, like or None, replicates)


@mcp.tool()
def digitizer_rename_series(project_dir: str, panel: str, old: str, new: str) -> dict:
    """Rename a series (use the exact legend title)."""
    return _ws(project_dir).rename_series(panel, old, new)


@mcp.tool()
def digitizer_delete_series(project_dir: str, panel: str, name: str) -> dict:
    """Remove a series and its points."""
    return _ws(project_dir).delete_series(panel, name)


@mcp.tool()
def digitizer_auto_extract(project_dir: str, panel: str, times: list[float] | None = None,
                           auto_times: bool = False, series: list[str] | None = None) -> dict:
    """Find the markers of the panel's defined series (replaces their points). With times
    (the sampling times, x values) or auto_times=True, every series of a distinct colour is
    read at each time column (best for profiles; markers of one series that overlap are
    still separated). Series of one colour are told apart by legend symbol shape."""
    return _ws(project_dir).auto_extract(panel, "auto" if auto_times and not times else times, series)


@mcp.tool()
def digitizer_add_points(project_dir: str, panel: str, series: str, points: list[list[float]],
                         snap: bool = True) -> dict:
    """Add points to a series at approximate positions (panel pixels, read off a zoomed
    view). snap=True moves each to the marker's centre (filled: its deepest point; hollow:
    the legend ring's best match) within about half a marker; the shift is reported. Keep
    snap=True; turn it off only for markers fused with others, in a separate call."""
    return _ws(project_dir).add_points(panel, series, points, snap)


@mcp.tool()
def digitizer_delete_points(project_dir: str, panel: str, points: list[list[float]], tol: float = 4.0,
                            series: str = "") -> dict:
    """Delete the point nearest each given position (panel pixels) within tol px."""
    return _ws(project_dir).delete_points(panel, points, tol, series or None)


@mcp.tool()
def digitizer_move_point(project_dir: str, panel: str, from_xy: list[float], to_xy: list[float],
                         snap: bool = True) -> dict:
    """Move the point nearest from_xy to to_xy (panel pixels), snapped to the marker centre."""
    return _ws(project_dir).move_point(panel, from_xy, to_xy, snap)


@mcp.tool()
def digitizer_reassign_points(project_dir: str, panel: str, points: list[list[float]], to_series: str,
                              tol: float = 4.0) -> dict:
    """Move the points nearest the given positions into another series."""
    return _ws(project_dir).reassign_points(panel, points, to_series, tol)


@mcp.tool()
def digitizer_clear_points(project_dir: str, panel: str, series: str) -> dict:
    """Remove all points of a series (to re-enter them)."""
    return _ws(project_dir).clear_points(panel, series)


@mcp.tool()
def digitizer_note(project_dir: str, panel: str, text: str) -> dict:
    """Record something the user should know: points not recoverable (fused markers,
    hidden behind others), approximate times, assumptions."""
    return _ws(project_dir).note(panel, text)


@mcp.tool()
def digitizer_table(project_dir: str, panel: str) -> str:
    """The digitized values of a panel, per series, with their pixel positions."""
    return _ws(project_dir).table(panel)


@mcp.tool()
def digitizer_replot(project_dir: str, panel: str) -> Image:
    """The digitized values replotted on the panel's own axis scales, beside the panel:
    the two should look alike (same shapes, levels, number of points)."""
    return Image(path=str(_ws(project_dir).replot(panel)))


@mcp.tool()
def digitizer_combine_linked(project_dir: str, panel_a: str, panel_b: str) -> dict:
    """Two panels with the same observations on different axes (linear and log): keep, per
    point, the more precise reading, and write the combined data into both."""
    return _ws(project_dir).combine_linked(panel_a, panel_b)


@mcp.tool()
def digitizer_validate(project_dir: str) -> dict:
    """Check the project: axes set, series named and non-empty, suspicious tails, log-axis
    values, duplicates."""
    return _ws(project_dir).validate()


@mcp.tool()
def digitizer_undo(project_dir: str) -> str:
    """Undo the last change."""
    return _ws(project_dir).undo()


@mcp.tool()
def digitizer_export(project_dir: str, fmt: str = "csv", path: str = "") -> dict:
    """Write the data: fmt="csv" (panel, series, x, y) or "json" (the project with values)."""
    return {"path": str(_ws(project_dir).export(fmt, path or None))}


@mcp.tool()
def digitizer_to_editor(project_dir: str, panel: str, editor_root: str = "") -> dict:
    """Put a panel into the browser editor (dashboard) as a project, for a person to review."""
    root = editor_root or str(Path(__file__).resolve().parent.parent / "projects")
    eid = _ws(project_dir).to_editor(panel, root)
    return {"editor_project": eid, "url": f"http://127.0.0.1:8770/#p={eid}"}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
