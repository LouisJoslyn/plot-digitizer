"""Plot-area and tick-mark detection.

Plot area, two strategies:
  panel  - the axes has a filled background (ggplot / bmh gray). The panel is
           the dominant non-background colour; its box is the outermost rows
           and columns that are mostly panel colour, so grid lines and data
           crossing the panel do not matter.
  spines - otherwise, the outermost long straight lines on the left and bottom
           (their centre is the axes edge). A missing top/right (despined) is
           taken from where the left/bottom line ends.

Tick positions, in order of preference:
  out  - short strokes in a thin band just outside the left/bottom edge
  in   - the same, just inside
  grid - grid lines spanning the plot (some styles draw no tick marks)
Each is located to sub-pixel precision with an ink-weighted centroid; tick
lengths are kept so major and minor ticks can be told apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .image import border_background, dominant_color, group_indices, ink, longest_run

INK_T = 0.07  # min difference from background to count as ink
LONG = 0.30  # a spine must span this share of the image
THIN = 6  # a long-run group thicker than this is not a spine
PANEL_TOL = 0.045  # colour tolerance for "panel colour" (JPEG-safe)
PANEL_MIN = 0.12  # panel must cover this share of the image
TICK_T = 0.2  # min ink for a tick stroke
CORNER = 2.5  # ignore strokes this close (px) to the perpendicular edges


@dataclass
class Edge:
    pos: float  # continuous coordinate of the axes edge
    r0: int  # first pixel row/col of the edge line (panel: the boundary pixel)
    r1: int  # last pixel row/col (inclusive)
    lo: int  # extent along the edge, pixel range [lo, hi)
    hi: int
    kind: str  # "spine" | "panel"


@dataclass
class Tick:
    pos: float  # sub-pixel centre along the axis (x for x-axis, y for y-axis)
    length: int  # px (0 for grid-derived)
    source: str  # "out" | "in" | "grid"


@dataclass
class PlotArea:
    x0: float
    y0: float
    x1: float
    y1: float
    left: Edge
    bottom: Edge
    fig_bg: np.ndarray
    panel_bg: np.ndarray
    style: str  # "panel" | "spines"
    xticks: list[Tick] = field(default_factory=list)
    yticks: list[Tick] = field(default_factory=list)

    @property
    def box(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


# --------------------------------------------------------------------------
# plot area
# --------------------------------------------------------------------------
def find_plot_area(img: np.ndarray) -> PlotArea | None:
    fig_bg = border_background(img)
    area = _panel_area(img, fig_bg) or _spine_area(img, fig_bg)
    if area is None:
        return None
    area.xticks = find_ticks(img, area, "x")
    area.yticks = find_ticks(img, area, "y")
    return area


def _panel_area(img: np.ndarray, fig_bg: np.ndarray) -> PlotArea | None:
    H, W = img.shape[:2]
    diff = np.abs(img - fig_bg).max(axis=2)
    cand = diff > 0.03
    if cand.mean() < PANEL_MIN:
        return None
    color = dominant_color(img[cand])
    pm = np.abs(img - color).max(axis=2) < PANEL_TOL
    if pm.mean() < PANEL_MIN or np.abs(color - fig_bg).max() < 0.05:
        return None
    colf = pm.mean(axis=0)
    rowf = pm.mean(axis=1)
    cols = np.flatnonzero(colf > 0.5 * colf.max())
    rows = np.flatnonzero(rowf > 0.5 * rowf.max())
    if len(cols) < 0.2 * W or len(rows) < 0.2 * H:
        return None
    c0, c1, r0, r1 = int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])
    if c0 < 3 or r0 < 3 or c1 > W - 4 or r1 > H - 4:  # an axes panel never touches the image edge
        return None
    # the panel must be a solid block: most of its interior is panel colour
    if pm[r0:r1 + 1, c0:c1 + 1].mean() < 0.5:
        return None

    # sub-pixel edges: partial coverage of the pixel just outside each edge
    span = max(np.abs(color - fig_bg).max(), 1e-6)

    def cov(block):
        return float(np.clip((np.abs(block - fig_bg).max(axis=-1) / span).mean(), 0, 1))
    rs, cs = slice(r0 + 2, r1 - 1), slice(c0 + 2, c1 - 1)
    x0 = c0 - (cov(img[rs, c0 - 1]) if c0 > 0 else 0)
    x1 = c1 + 1 + (cov(img[rs, c1 + 1]) if c1 + 1 < W else 0)
    y0 = r0 - (cov(img[r0 - 1, cs]) if r0 > 0 else 0)
    y1 = r1 + 1 + (cov(img[r1 + 1, cs]) if r1 + 1 < H else 0)

    left = Edge(x0, c0, c0, r0, r1 + 1, "panel")
    bottom = Edge(y1, r1, r1, c0, c1 + 1, "panel")
    return PlotArea(x0, y0, x1, y1, left, bottom, fig_bg, color, "panel")


def _line_edge(D, group, starts, stops, axis: int, thin: int = THIN) -> Edge | None:
    r0, r1 = int(group[0]), int(group[-1])
    if r1 - r0 + 1 > thin:
        return None
    mid = group[len(group) // 2]
    lo, hi = int(starts[mid]), int(stops[mid])
    prof = (D[r0:r1 + 1, lo:hi] if axis == 1 else D[lo:hi, r0:r1 + 1].T).mean(axis=1)
    idx = np.arange(r0, r1 + 1)
    return Edge(float((prof * idx).sum() / prof.sum()) + 0.5, r0, r1, lo, hi, "spine")


def _spine_groups(L: np.ndarray, min_len: float, thin: int) -> list:
    """Thin groups of long runs. Rotated axis titles and other text can form a
    long-ish run too, but a spine spans the whole axis: keep only groups whose
    run is at least 80% of the longest one."""
    groups = [g for g in group_indices(np.flatnonzero(L >= min_len)) if len(g) <= thin]
    if not groups:
        return groups
    best = max(int(L[g].max()) for g in groups)
    return [g for g in groups if L[g].max() >= 0.8 * best]


def _spine_area(img: np.ndarray, fig_bg: np.ndarray) -> PlotArea | None:
    H, W = img.shape[:2]
    D = ink(img, fig_bg)
    # Thin anti-aliased lines spread over two pixels: sum neighbour pairs across
    # the line, and bridge 1-2 px gaps along it (JPEG noise).
    Dh = np.clip(D + np.roll(D, 1, axis=0), 0, 1)  # for horizontal lines
    Dv = np.clip(D + np.roll(D, 1, axis=1), 0, 1)  # for vertical lines
    mh = ndi.binary_closing(Dh > INK_T, structure=np.ones((1, 3), bool))
    mv = ndi.binary_closing(Dv > INK_T, structure=np.ones((3, 1), bool))
    Lr, Sr, Er = longest_run(mh, axis=1)
    Lc, Sc, Ec = longest_run(mv, axis=0)
    thin = max(THIN, int(0.012 * min(H, W)))  # spines thicken with dpi (1.25 pt = 5+ px at 300 dpi)
    rgroups = _spine_groups(Lr, LONG * W, thin)
    cgroups = _spine_groups(Lc, LONG * H, thin)
    if not rgroups or not cgroups:
        return None
    bottom = _line_edge(D, rgroups[-1], Sr, Er, 1, thin)
    left = _line_edge(D, cgroups[0], Sc, Ec, 0, thin)

    y0 = float(left.lo)
    if len(rgroups) > 1:
        top = _line_edge(D, rgroups[0], Sr, Er, 1, thin)
        if abs(top.pos - left.lo) <= 4:
            y0 = top.pos
    x1 = float(bottom.hi)
    if len(cgroups) > 1:
        right = _line_edge(D, cgroups[-1], Sc, Ec, 0, thin)
        if abs(right.pos - bottom.hi) <= 4:
            x1 = right.pos
    x0, y1 = left.pos, bottom.pos
    if not (x1 - x0 > 0.2 * W and y1 - y0 > 0.2 * H):
        return None
    inner = img[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2]
    panel_bg = dominant_color(inner) if inner.size else fig_bg
    return PlotArea(x0, y0, x1, y1, left, bottom, fig_bg, panel_bg, "spines")


# --------------------------------------------------------------------------
# ticks
# --------------------------------------------------------------------------
def _strokes(prof: np.ndarray, offset: int, thresh: float, max_width: int = 6):
    out = []
    for g in group_indices(np.flatnonzero(prof > thresh)):
        if len(g) > max_width:
            continue
        w = prof[g]
        out.append((float((w * g).sum() / w.sum()) + 0.5 + offset, int(g[0]) + offset, int(g[-1]) + offset))
    return out


def _starts_near(D, axis, lo, hi, row, edge_row, step, faint=0.06, max_gap=1) -> bool:
    """Walk from `row` back toward the edge while faint ink continues; the
    stroke must begin within max_gap lines of the first line past the edge."""
    pos = row
    while (pos - step - edge_row) * step >= 0:
        v = D[pos - step, lo:hi + 1] if axis == "x" else D[lo:hi + 1, pos - step]
        if v.max() <= faint:
            break
        pos -= step
    return abs(pos - edge_row) <= max_gap


def _length(D, axis, lo, hi, start, step, limit) -> int:
    n, pos = 0, start
    size = D.shape[0] if axis == "x" else D.shape[1]
    while 0 <= pos < size and n < limit:
        v = D[pos, lo:hi + 1] if axis == "x" else D[lo:hi + 1, pos]
        if v.max() <= TICK_T:
            break
        n += 1
        pos += step
    return n


def find_ticks(img: np.ndarray, area: PlotArea, axis: str) -> list[Tick]:
    """Tick positions along the bottom (axis='x') or left (axis='y') edge.

    From the edge, walk outward (then inward), skipping lines that are inked
    along the whole edge (spines, anti-aliased panel borders); the next 2
    lines should hold the tick strokes. Short ticks (inout ticks stick out
    ~1 px at low dpi) fall back to a single line.
    """
    H, W = img.shape[:2]
    if getattr(area, "_ink", None) is None:  # shared by both axes
        area._ink = (ink(img, area.fig_bg), ink(img, area.panel_bg))
    D_out, D_in = area._ink
    e = area.bottom if axis == "x" else area.left
    size = H if axis == "x" else W
    limit = int(0.05 * size) + 3
    if axis == "x":
        a, b = max(0, int(area.x0) - 2), min(W, int(np.ceil(area.x1)) + 3)
        lo_edge, hi_edge = area.x0, area.x1
    else:
        a, b = max(0, int(area.y0) - 2), min(H, int(np.ceil(area.y1)) + 3)
        lo_edge, hi_edge = area.y0, area.y1
    # profile strip used to judge "inked along the whole edge": the plot range only
    pa = max(a, int(lo_edge) + 4) - a
    pb = min(b, int(hi_edge) - 3) - a

    def line(D, r):
        return D[r, a:b] if axis == "x" else D[a:b, r]

    def keep(c):  # drop the perpendicular edges themselves (corners)
        return lo_edge + CORNER < c < hi_edge - CORNER

    if axis == "x":  # outside = below the bottom edge (+1), inside = above (-1)
        sides = (("out", D_out, e.r1 + 1, 1), ("in", D_in, (e.r0 if e.kind == "spine" else e.r1) - 1, -1))
    else:  # outside = left (-1), inside = right (+1)
        sides = (("out", D_out, e.r0 - 1, -1), ("in", D_in, (e.r1 if e.kind == "spine" else e.r0) + 1, 1))

    edges = [Tick(lo_edge, 0, "edge"), Tick(hi_edge, 0, "edge")]  # ticks can sit on a corner
    for src, D, r, step in sides:
        skipped = 0
        while 0 <= r < size and skipped < 4 and np.median(line(D, r)[pa:pb]) > 0.15:
            r += step
            skipped += 1
        best = None  # ticks may start after a small gap: try the next few lines
        for off in range(4):
            r0 = r + off * step
            if not (0 <= r0 < size and 0 <= r0 + step < size):
                break
            two = np.minimum(line(D, r0), line(D, r0 + step))
            for prof in (two, line(D, r0)):
                # a tick starts at the edge (<= 1 px gap); label glyphs start further out
                found = [st for st in _strokes(prof, a, TICK_T)
                         if keep(st[0]) and _starts_near(D, axis, st[1], st[2], r0, r, step)]
                if len(found) >= 2 and (best is None or len(found) > len(best[1])):
                    best = (r0, found)
                if len(found) >= 2:
                    break
        if best:
            r0, found = best
            return [Tick(c, _length(D, axis, lo, hi, r0, step, limit), src) for c, lo, hi in found] + edges
    return _grid_ticks(D_in, area, axis, keep) + edges


def _grid_ticks(D_in: np.ndarray, area: PlotArea, axis: str, keep) -> list[Tick]:
    """Grid lines across the plot area, as tick positions."""
    y0, y1 = int(np.ceil(area.y0)) + 2, int(area.y1) - 2
    x0, x1 = int(np.ceil(area.x0)) + 2, int(area.x1) - 2
    if axis == "x":  # vertical grid lines: columns inked over most of the height
        block = D_in[y0:y1, x0:x1]
        frac = (block > INK_T).mean(axis=0)
        strength = np.where(frac > 0.6, block.mean(axis=0), 0)
        off = x0
    else:
        block = D_in[y0:y1, x0:x1]
        frac = (block > INK_T).mean(axis=1)
        strength = np.where(frac > 0.6, block.mean(axis=1), 0)
        off = y0
    return [Tick(c, 0, "grid") for c, _, _ in _strokes(strength, off, 1e-6, max_width=5) if keep(c)]
