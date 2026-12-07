"""Read marker series at known sampling times ("time-grid snapping").

PK profiles share sampling times across the series of a panel. With the
times known (read off the figure, or typed by the user), each series is read
column by column: at the time's x position, the series' colour mask (lines
removed) has a run of ink; the marker centre is the middle of that run.
Markers of one series that overlap (crowded early times) merge into one
blob, but its slice at each time column still centres near that time's
marker. Later times are read first and each earlier pick continues the
curve, so isolated late points anchor the crowded early ones.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .series import _disk, _fill_small_holes, color_layers


def marker_diameter(patch: np.ndarray, bg: np.ndarray, color: np.ndarray) -> float:
    """Diameter of the legend symbol in a patch (equivalent-area disk)."""
    v = color - bg
    a = np.clip(((patch - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.3)
    res = np.abs(patch - (bg + a[..., None] * v)).max(axis=-1)
    m = (res < 0.15) & (a > 0.35)
    m |= _fill_small_holes(m, m.size)
    lab, n = ndi.label(ndi.binary_opening(m, structure=_disk(1)))
    if n == 0:
        return 0.0
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    return float(2 * np.sqrt(sizes.max() / np.pi))


SNAP_DEPTH = 0.22  # marker centre: distance-transform peak >= this x diameter (half-hidden markers on the axis)


def _ring_template(patch: np.ndarray, color: np.ndarray, bg: np.ndarray, tol: float, filled_ok: bool = False):
    """The legend symbol as a float mask (its own colour), when it is
    hollow (or any symbol with filled_ok): None otherwise."""
    m = np.abs(patch - color).max(axis=2) <= max(tol, 0.12)
    v = color - bg
    a = np.clip(((patch - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.3)
    m |= (np.abs(patch - (bg + a[..., None] * v)).max(axis=-1) < 0.12) & (a > 0.35)
    filled = ndi.binary_fill_holes(ndi.binary_closing(m, structure=np.ones((2, 2))))
    if filled.sum() < 6 or (not filled_ok and (filled & ~m).sum() < 0.3 * filled.sum()):
        return None
    if filled_ok:
        # the largest symbol-like blob: the marker, not a line stub beside it
        lab, n = ndi.label(ndi.binary_opening(filled, structure=np.ones((2, 2))))
        if n:
            k = 1 + int(np.argmax(ndi.sum(filled, lab, range(1, n + 1))))
            ys, xs = np.nonzero(lab == k)
            return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    ys, xs = np.nonzero(filled)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)


def symbol_offset(patch: np.ndarray | None, color: np.ndarray, bg: np.ndarray, tol: float = 0.15) -> tuple[float, float]:
    """(dx, dy) from a filled symbol's deepest point to its bounding-box
    centre, measured on the legend symbol. Plotting software puts the data
    point at the box centre; a triangle's deepest point (its incentre) sits
    a sixth of its height towards the base. Zero for circles and squares."""
    if patch is None:
        return 0.0, 0.0
    v = color - bg
    a = np.clip(((patch - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.3)
    m = (np.abs(patch - color).max(axis=2) <= max(tol, 0.12)) | (
        (np.abs(patch - (bg + a[..., None] * v)).max(axis=-1) < 0.12) & (a > 0.5))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(ndi.binary_opening(m, structure=np.ones((2, 2))))
    if n == 0:
        return 0.0, 0.0
    k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    blob = lab == k
    # strip a legend line through the symbol: rows/columns much thinner than the symbol
    dt = ndi.distance_transform_edt(blob)
    core = ndi.binary_dilation(dt >= 0.5 * dt.max(), iterations=int(np.ceil(0.5 * dt.max())) + 1) & blob
    ys, xs = np.nonzero(core)
    if len(xs) < 4:
        return 0.0, 0.0
    cy, cx = 0.5 * (ys.min() + ys.max()), 0.5 * (xs.min() + xs.max())
    py, px = np.nonzero(dt >= dt.max() - 0.5)
    dy, dx = cy - py.mean(), cx - px.mean()
    return (float(dx), float(dy)) if np.hypot(dx, dy) < 0.4 * (ys.max() - ys.min() + 1) else (0.0, 0.0)


RING_THR = 0.33  # normalised correlation of a hollow marker with its legend symbol


def snap_columns(img: np.ndarray, bg: np.ndarray, colors: list, diam: float, xs: list[float],
                 valid: np.ndarray | None = None, replicates: bool = False,
                 patches: list | None = None) -> list[np.ndarray]:
    """For each series colour, y (image pixels, nan = no marker) at each x in xs.

    A series' pixels are those within a tolerance of its legend colour (under
    half the distance to the nearest other series colour, at most 0.15): an
    opaque marker matches its colour wherever it is not covered. Marker
    centres are peaks of the distance transform of that mask (holes filled):
    a disk's centre is its deepest point, overlapping disks keep one peak
    each, and lines are too thin to reach a third of a marker. Times whose
    columns lie within a marker of each other form one group; the group's
    peaks go to its times in curve order. Groups are read from the latest
    time back, each continuing the curve.

    With replicates (individual animals: several markers of one series per
    time), every marker peak in a time column is kept: the result per series
    is then an (n, 2) array of (x, y) points instead of y per time."""
    h, w = img.shape[:2]
    cols = [np.asarray(c, float) for c in colors]
    xs = np.asarray(xs, float)
    out = []
    reach = max(1.5, 0.35 * diam)
    # columns: times closer than ~0.6 marker share one
    order = np.argsort(xs)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if xs[i] - xs[cur[-1]] <= 0.6 * diam:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    layers = {L.seed: L for L in color_layers(img, bg, np.ones((h, w), bool) if valid is None else valid,
                                              seeds=cols) if L.seed >= 0}
    for k, c in enumerate(cols):
        others = [np.abs(c - q).max() for j, q in enumerate(cols) if j != k] + [2 * np.abs(c - bg).max()]
        tol = min(0.15, 0.45 * min(others))
        m = np.abs(img - c).max(axis=2) <= tol
        if k in layers:  # anti-aliased edges (thin rings of hollow markers) unmix to the colour
            m |= layers[k].mask
        if valid is not None:
            m &= valid
        m = ndi.binary_closing(m, structure=np.ones((2, 2)))
        m_ink = m.copy()
        # hollow markers: rings broken by a pixel or two still enclose
        mc = ndi.binary_closing(m, structure=_disk(max(1, int(round(0.12 * diam)))))
        m |= _fill_small_holes(mc, 2 * diam * diam + 10)
        dt = ndi.distance_transform_edt(m)
        pk = (dt >= max(1.2, SNAP_DEPTH * diam)) & (dt >= ndi.maximum_filter(dt, size=3) - 1e-6)
        T = _ring_template(patches[k], c, bg, tol) if patches is not None else None
        if T is not None and T.std() > 1e-3:
            # hollow markers: a ring broken where another marker covers it
            # still correlates with the legend's ring
            th, tw = T.shape
            pad = np.pad(m_ink.astype(np.float32), ((th // 2, th - th // 2), (tw // 2, tw - tw // 2)))
            R = cv2.matchTemplate(pad, T, cv2.TM_CCOEFF_NORMED)[:h, :w]
            pk = (R >= RING_THR) & (R >= ndi.maximum_filter(R, size=max(3, int(0.6 * diam)) | 1) - 1e-6)
            # a ring: ink around most of the circle, an empty middle (a line
            # through the point fails the middle)
            near = ndi.binary_dilation(m_ink, structure=np.ones((3, 3)))
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            rr = 0.42 * diam
            for yy, xx in zip(*np.nonzero(pk)):
                py = np.clip((yy + rr * np.sin(ang)).astype(int), 0, h - 1)
                px = np.clip((xx + rr * np.cos(ang)).astype(int), 0, w - 1)
                c0 = max(1, int(0.15 * diam))
                mid = m_ink[max(0, yy - c0):yy + c0 + 1, max(0, xx - c0):xx + c0 + 1]
                if near[py, px].mean() < 0.6 or mid.mean() > 0.34:
                    pk[yy, xx] = False
            dt = np.maximum(R, 0) * diam  # peak strength for ranking
        lab, n = ndi.label(pk, structure=np.ones((3, 3)))
        P = np.array(ndi.center_of_mass(pk, lab, range(1, n + 1))) if n else np.zeros((0, 2))
        P = P[:, ::-1] + 0.5 if n else P  # (x, y), continuous coordinates
        D = np.array([dt[int(y), int(x)] for x, y in P]) if n else np.zeros(0)
        if T is None and patches is not None and n:
            P = P + np.array(symbol_offset(patches[k], c, bg, tol))  # deepest point -> box centre
        if replicates:
            pts = []
            for g in groups:
                gx = xs[g]
                near = np.flatnonzero((P[:, 0] >= gx.min() - 2 * reach) & (P[:, 0] <= gx.max() + 2 * reach)) if len(P) else []
                kept = []
                for j in near[np.argsort(-D[near])] if len(near) else []:
                    if all(np.hypot(*(P[j] - P[q])) >= 0.7 * diam for q in kept):
                        kept.append(j)
                pts += [(float(np.median(gx)), float(P[j, 1])) for j in kept]
            out.append(np.array(pts).reshape(-1, 2))
            continue
        ys = np.full(len(xs), np.nan)
        prev = None
        taken = np.zeros(len(P), bool)  # a marker belongs to one time column
        for g in groups[::-1]:
            gx = xs[g]
            near = np.flatnonzero((P[:, 0] >= gx.min() - reach) & (P[:, 0] <= gx.max() + reach) & ~taken) if len(P) else []
            if len(near) == 0:
                continue
            if prev is not None:
                pick = near[np.argsort(np.abs(P[near, 1] - prev))][:len(g)]
            else:
                pick = near[np.argsort(-D[near])][:len(g)]
            # nearest column wins a marker standing between two
            pick = [j for j in pick if all(abs(P[j, 0] - gx).min() <= abs(P[j, 0] - xs[q]) + 1e-9
                                           for gg in groups if gg is not g for q in gg)] or list(pick[:1])
            taken[pick] = True
            cand = P[pick]
            cand = cand[np.argsort(cand[:, 1])]
            tg = np.array(g)[np.argsort(xs[g])]  # earliest first
            declining = prev is None or prev >= cand[:, 1].mean()
            if not declining:
                cand = cand[::-1]
            for t_i, (_, y) in zip(tg, cand):
                ys[t_i] = y
            prev = float(np.nanmin(ys[g])) if declining else float(np.nanmax(ys[g]))
        # the latest pick had nothing to continue: on a declining tail, a
        # last point standing clearly higher than the one before is stray ink
        while True:
            ok = np.flatnonzero(np.isfinite(ys))
            if len(ok) < 3:
                break
            o = ok[np.argsort(xs[ok])]
            y_l, y_p, y_pp = ys[o[-1]], ys[o[-2]], ys[o[-3]]
            if y_p > y_pp and y_l < y_p - 0.5 * diam:
                ys[o[-1]] = np.nan
            else:
                break
        out.append(ys)
    return out


def refine_clicks(img: np.ndarray, bg: np.ndarray, color: np.ndarray, diam: float,
                  pts: list, tol: float = 0.15, patch: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Snap approximate marker positions (a user's clicks) to the marker's
    centre: mean shift over pixels of the series colour (anti-aliased edges
    included) within ~0.6 marker of the current estimate, twice. A hollow
    ring's pixels centre on its middle, as a filled disk's do."""
    h, w = img.shape[:2]
    v = color - bg
    a = np.clip(((img - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.3)
    m = (np.abs(img - color).max(axis=2) <= tol) | ((np.abs(img - (bg + a[..., None] * v)).max(axis=-1) < 0.1) & (a > 0.4))
    out = []
    T = _ring_template(patch, color, bg, tol) if patch is not None else None
    if T is None and patch is not None:
        # filled symbols: the deepest point of the marker (distance to its
        # edge) near the click; lines and error bars are too thin to move it
        mf = m | _fill_small_holes(m, 2 * diam * diam + 10)
        dt = ndi.distance_transform_edt(mf)
        rr = max(1, int(round(0.6 * diam)))
        ox, oy = symbol_offset(patch, color, bg, tol)
        for x, y in pts:
            xi, yi = int(x), int(y)
            y0, x0 = max(0, yi - rr), max(0, xi - rr)
            win = dt[y0:yi + rr + 1, x0:xi + rr + 1]
            if win.size == 0 or win.max() < 0.25 * diam:
                out.append((float(x), float(y)))
                continue
            yy, xx = np.nonzero(win >= win.max() - 0.5)
            out.append((float(xx.mean() + x0 + 0.5 + ox), float(yy.mean() + y0 + 0.5 + oy)))
        return out
    if T is not None and T.std() > 1e-3:
        # hollow symbols: the ring's correlation peak near the click (each
        # of two stacked rings has its own; a mean of their pixels would not)
        th, tw = T.shape
        pad = np.pad(m.astype(np.float32), ((th // 2, th - th // 2), (tw // 2, tw - tw // 2)))
        R = cv2.matchTemplate(pad, T, cv2.TM_CCOEFF_NORMED)[:h, :w]
        rr = max(1, int(round(0.5 * diam)))
        for x, y in pts:
            xi, yi = int(x), int(y)
            y0, x0 = max(0, yi - rr), max(0, xi - rr)
            win = R[y0:yi + rr + 1, x0:xi + rr + 1]
            if win.size == 0 or win.max() < 0.2:
                out.append((float(x), float(y)))
                continue
            top = win >= win.max() - 0.03
            yy, xx = np.nonzero(top)
            out.append((float(xx.mean() + x0 + 0.5), float(yy.mean() + y0 + 0.5)))
        return out
    r = max(2.0, 0.6 * diam)
    for x, y in pts:
        cx, cy = float(x), float(y)
        for _ in range(3):
            x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
            y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
            yy, xx = np.nonzero(m[y0:y1, x0:x1])
            if len(xx) < 4:
                break
            d = np.hypot(xx + x0 + 0.5 - cx, yy + y0 + 0.5 - cy)
            sel = d <= r
            if sel.sum() < 4:
                break
            nx, ny = float(xx[sel].mean() + x0 + 0.5), float(yy[sel].mean() + y0 + 0.5)
            if np.hypot(nx - x, ny - y) > 0.6 * diam:  # never wander off the click
                break
            cx, cy = nx, ny
        out.append((cx, cy))
    return out
