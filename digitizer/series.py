"""Data-series extraction inside the plot area.

Pipeline (all in the plot-area crop, image pixel convention):
  1. Clean: grid lines are erased, but only at tick positions and only pixels
     of the grid colour, so data crossing a grid line survives. The legend is
     masked (rows of aligned text glyphs inside the plot; see find_legend).
  2. Colours: series colours are clustered from line-centre pixels (local ink
     maxima), then every inked pixel is "unmixed" against the background:
     pixel = bg + alpha * (colour - bg). Anti-aliased edges get partial alpha
     instead of a wrong colour.
  3. Per colour layer:
       markers - morphological opening (radius > half the line width) keeps
                 marker blobs and removes thin lines. A marker's position is its
                 sub-pixel bounding-box centre (matplotlib centres markers on
                 their box; a triangle's centroid would be biased). Blobs much
                 larger than one marker are overlapping markers, split by
                 template matching against a typical single marker.
       lines   - traced column by column; runs in each column are linked into
                 tracks (several same-colour lines stay separate), tolerating
                 gaps (dashes, markers, crossings).
     Markers lying on a traced line make it a line-with-markers series whose
     vertices are the marker centres; other markers form a scatter series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from .axes import PlotArea
from .image import ink


@dataclass
class RawSeries:
    kind: str  # "scatter" | "line"
    markers: bool
    color: np.ndarray
    pixels: np.ndarray  # (n, 2) image coords (x, y), drawing order
    score: float = 1.0
    yerr_px: np.ndarray | None = None  # (n, 2) error-bar ends (top y, bottom y), image coords; nan = none
    name: str | None = None  # legend title, when the series was named by a hint


@dataclass
class Layer:
    color: np.ndarray
    alpha: np.ndarray  # (h, w) coverage of this colour
    mask: np.ndarray = field(default=None)
    seed: int = -1  # index of the hinted series colour this layer was seeded with


# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------
def _erase_grid(I: np.ndarray, area: PlotArea, ox: int, oy: int) -> np.ndarray:
    """Erase grid-coloured pixels on grid lines located at tick positions."""
    I = I.copy()
    h, w = I.shape[:2]
    bg = area.panel_bg
    D = ink(I, bg)
    for axis, ticks in (("x", area.xticks), ("y", area.yticks)):
        for t in ticks:
            c = int(np.floor(t.pos)) - (ox if axis == "x" else oy)
            for k in range(c - 2, c + 3):
                if not (0 <= k < (w if axis == "x" else h)):
                    continue
                line = I[:, k] if axis == "x" else I[k, :]
                d = D[:, k] if axis == "x" else D[k, :]
                inked = d > 0.04
                if inked.mean() < 0.35:
                    continue
                gc = np.median(line[inked], axis=0)
                if np.abs(gc - bg).max() < 0.02:
                    continue
                # pixels along this line that look like (a blend of) the grid colour
                v = gc - bg
                a = np.clip(((line - bg) @ v) / max(v @ v, 1e-9), 0, 1.2)
                resid = np.abs(line - (bg + a[:, None] * v)).max(axis=1)
                erase = inked & (resid < 0.06)
                line[erase] = bg
    return I


def _texty(chain, text_h: float) -> bool:
    """A run of glyph-sized components that reads like text, not like a row
    of dashes or markers: mostly full-height glyphs of varied widths on one
    baseline."""
    hs = np.array([c[3] for c in chain], float)
    ws = np.array([c[2] for c in chain], float)
    bottoms = np.array([c[1] + c[3] for c in chain], float)
    tall = np.mean(hs >= 0.55 * text_h) >= 0.6
    varied = (np.std(ws) / max(np.mean(ws), 1e-6) >= 0.12) or (np.std(hs) / max(np.mean(hs), 1e-6) >= 0.12)
    # one baseline; descenders (g, y, p) may hang below it
    tol = max(1.5, 0.12 * text_h)
    rel = bottoms - np.median(bottoms)
    baseline = (np.mean(np.abs(rel) <= tol) >= 0.7
                or (np.mean(np.abs(rel) <= tol) >= 0.5 and np.mean((rel >= -tol) & (rel <= 0.5 * text_h)) >= 0.9))
    return bool(tall and varied and baseline)


def find_legend(I: np.ndarray, bg: np.ndarray, text_h: float, entries: bool = False):
    """Legend boxes inside the plot crop: rows of >= 4 glyph-sized components,
    similar height, aligned bottoms, small gaps, low-saturation (text) colour.
    Returns boxes (x0, y0, x1, y1) in crop coords, extended left over the
    legend handles. With entries=True also the handle box of every legend
    row (the symbol left of its text): (boxes, handles)."""
    D = ink(I, bg)
    sat = I.max(axis=2) - I.min(axis=2)
    textish = (D > 0.35) & (sat < 0.25)
    n, lab, st, _ = cv2.connectedComponentsWithStats(textish.astype(np.uint8), connectivity=8)
    glyphs = [tuple(st[i, :4]) for i in range(1, n)
              if 0.3 * text_h <= st[i, 3] <= 1.6 * text_h and st[i, 2] <= 1.5 * text_h]
    if len(glyphs) < 4:
        return ([], []) if entries else []
    glyphs.sort(key=lambda g: (g[1] + g[3], g[0]))
    words = []  # chains of horizontally adjacent glyphs sharing a baseline
    used = set()
    for i, g in enumerate(glyphs):
        if i in used:
            continue
        chain = [g]
        used.add(i)
        cur = g
        while True:
            nxt = None
            for j, q in enumerate(glyphs):
                if j in used:
                    continue
                gap = q[0] - (cur[0] + cur[2])
                if -1 <= gap <= 0.6 * text_h and abs((q[1] + q[3]) - (cur[1] + cur[3])) <= 0.5 * text_h:
                    if nxt is None or q[0] < nxt[1][0]:
                        nxt = (j, q)
            if nxt is None:
                break
            used.add(nxt[0])
            chain.append(nxt[1])
            cur = nxt[1]
        if len(chain) >= 4 and _texty(chain, text_h):
            words.append((min(c[0] for c in chain), min(c[1] for c in chain),
                          max(c[0] + c[2] for c in chain), max(c[1] + c[3] for c in chain)))
    if not words:
        return ([], []) if entries else []
    # stack words into legend blocks (left-aligned lines close together)
    words.sort(key=lambda b: b[1])
    blocks = []
    members = []
    for b in words:
        for bi, blk in enumerate(blocks):
            if abs(b[0] - blk[0]) <= 1.5 * text_h and b[1] - blk[3] <= 1.2 * text_h:
                blk[1], blk[2], blk[3] = min(blk[1], b[1]), max(blk[2], b[2]), max(blk[3], b[3])
                blk[0] = min(blk[0], b[0])
                members[bi].append(b)
                break
        else:
            blocks.append(list(b))
            members.append([b])
    out = []
    handles = []
    ink_any = D > 0.25
    H = I.shape[0]
    for x0, y0, x1, y1 in blocks:
        lh = text_h
        # text rows: runs of inked rows in the (left-aligned) text column;
        # rows whose words were not read as text (a lone "1" before "mg/kg")
        # still count when they continue the block
        col = ink_any[:, x0:x1].any(axis=1)
        runs, y = [], 0
        while y < H:
            if col[y]:
                e = y
                while e + 1 < H and col[e + 1]:
                    e += 1
                runs.append((y, e + 1))
                y = e + 1
            else:
                y += 1
        runs = [r for r in runs if 0.4 * lh <= r[1] - r[0] <= 1.8 * lh]
        rows = [r for r in runs if r[1] > y0 and r[0] < y1]
        if rows:
            lo, hi = min(r[0] for r in rows), max(r[1] for r in rows)
            for r in sorted(runs, key=lambda r: -r[0]):  # upwards
                if r[1] <= lo and lo - r[1] <= 1.0 * lh and ink_any[r[0]:r[1], x0:x0 + int(lh)].any():
                    rows.append(r); lo = r[0]
            for r in sorted(runs):  # downwards
                if r[0] >= hi and r[0] - hi <= 1.0 * lh and ink_any[r[0]:r[1], x0:x0 + int(lh)].any():
                    rows.append(r); hi = r[1]
            y0, y1 = min(y0, lo), max(y1, hi)
        # the legend handles (markers, line samples) sit left of the text:
        # follow ink in the text rows leftwards, across gaps under 3.5 lines
        left = x0 - 3.2 * lh
        cols = ink_any[max(0, y0):y1].any(axis=0)
        x, gap = x0 - 1, 0
        while x >= max(0, int(x0 - 8 * lh)) and gap <= 3.5 * lh:
            if cols[x]:
                left, gap = min(left, x - 0.3 * lh), 0
            else:
                gap += 1
            x -= 1
        out.append((int(max(0, left)), int(max(0, y0 - 0.8 * lh)),
                    int(min(I.shape[1], x1 + 0.8 * lh)), int(min(I.shape[0], y1 + 0.8 * lh))))
        if entries and x0 - left > 0.8 * lh:
            for r0, r1 in sorted(set(rows)):
                pad = 0.3 * lh
                handles.append((int(max(0, left)), int(max(0, r0 - pad)),
                                int(x0 - 0.2 * lh), int(min(H, r1 + pad))))
    return (out, handles) if entries else out


# --------------------------------------------------------------------------
# colours
# --------------------------------------------------------------------------
def color_layers(I: np.ndarray, bg: np.ndarray, valid: np.ndarray, seeds=None) -> list[Layer]:
    D = ink(I, bg)
    cand = (D > 0.15) & valid
    if cand.sum() < 10:
        return []
    core = cand & (D >= 0.9 * ndi.maximum_filter(D, size=3))
    px = I[core]
    if len(px) < 10:
        return []
    # histogram peaks of core colours, merged greedily
    q = 12
    keys = np.clip((px * (q - 1)).round().astype(int), 0, q - 1)
    code = keys[:, 0] * q * q + keys[:, 1] * q + keys[:, 2]
    counts = np.bincount(code, minlength=q ** 3)
    order = np.argsort(counts)[::-1]
    min_count = max(15, 0.01 * len(px))
    centers = []
    for b in order:
        if counts[b] < min_count:
            break
        c = np.array([b // (q * q), (b // q) % q, b % q]) / (q - 1)
        if all(np.abs(c - cc).max() > 0.17 for cc in centers):
            centers.append(c)
    # refine each centre to the mean of nearby core pixels; drop near-background ones
    colors = []
    for c in centers:
        near = np.abs(px - c).max(axis=1) < 0.12
        if near.sum() < min_count:
            continue
        m = px[near].mean(axis=0)
        if np.abs(m - bg).max() < 0.12:
            continue
        if all(np.abs(m - cc).max() > 0.12 for cc in colors):
            colors.append(m)
    n_seed = 0
    if seeds:
        # hinted series colours (read from the legend symbols) come first;
        # found colours close to one of them are that colour
        seeds = [np.asarray(c, float) for c in seeds]
        colors = seeds + [c for c in colors if all(np.abs(c - q).max() > 0.12 for q in seeds)]
        n_seed = len(seeds)
    if not colors:
        return []

    # Unmix every candidate pixel against each colour. Colours on one ray
    # from the background (black, dark and mid grays) fit a pixel equally
    # well (dark gray = black at partial alpha), so the choice is made where
    # it is unambiguous: a stroke's core is opaque, so cores take the colour
    # that explains them at alpha near 1; every other pixel (anti-aliased
    # edges) takes the colour of the strongest core next to it.
    P = I[cand] - bg
    K = len(colors)
    RES = np.full((K, len(P)), np.inf)
    AL = np.zeros((K, len(P)))
    for k, c in enumerate(colors):
        v = c - bg
        a = np.clip((P @ v) / max(v @ v, 1e-9), 0, 1.3)
        RES[k] = np.where(a > 0.25, np.abs(P - a[:, None] * v).max(axis=1), np.inf)
        AL[k] = a
    fit = RES + 0.1 * np.abs(1.0 - np.minimum(AL, 1.0))  # opaque fit preferred
    k_core = np.argmin(fit, axis=0)
    ys, xs = np.nonzero(cand)
    is_core = core[ys, xs]
    lab = np.zeros(I.shape[:2], np.int64)
    good = is_core & (RES[k_core, np.arange(len(P))] < 0.12)
    lab[ys[good], xs[good]] = (np.round(D[ys[good], xs[good]] * 1000).astype(np.int64) << 5) | (k_core[good] + 1)
    near = ndi.maximum_filter(lab, size=5) & 31  # label of the strongest core within 2 px
    k_near = near[ys, xs] - 1
    idx = np.arange(len(P))
    k_best = np.argmin(RES, axis=0)
    use_near = (k_near >= 0) & np.isfinite(RES[np.maximum(k_near, 0), idx]) & (RES[np.maximum(k_near, 0), idx] < 0.12)
    best_k = np.where(use_near, k_near, k_best)
    best_res = RES[best_k, idx]
    best_a = AL[best_k, idx]
    ok = best_res < 0.12
    layers = []
    ys, xs = np.nonzero(cand)
    for k, c in enumerate(colors):
        sel = ok & (best_k == k)
        A = np.zeros(I.shape[:2], np.float32)
        A[ys[sel], xs[sel]] = np.clip(best_a[sel], 0, 1)
        if (A > 0.35).sum() >= 8:
            layers.append(Layer(c, A, A > 0.35, k if k < n_seed else -1))
        elif k < n_seed:
            layers.append(Layer(c, A, A > 0.35, k))
    return _absorb_outlines(_merge_fringe(layers, bg))


def _absorb_outlines(layers: list[Layer]) -> list[Layer]:
    """Markers filled with one colour and outlined in another (black, or the
    darker shade the fit line is drawn in) split into a fill layer and an
    outline layer; the outline layer then reads as hollow markers of a
    series of its own. When most of a layer's compact blobs (lines removed
    by an opening) are ringed by another layer's ink, the ring pixels are
    given to the fill layer."""
    if len(layers) < 2:
        return layers
    st = np.ones((3, 3), bool)
    for a in range(len(layers)):
        A = layers[a]
        core = ndi.binary_opening(A.mask, structure=_disk(2))
        lab, n = ndi.label(core, structure=st)
        if n < 3:
            continue
        objs = ndi.find_objects(lab)
        blobs = [i + 1 for i, sl in enumerate(objs) if (lab[sl] == i + 1).sum() >= 12]
        if len(blobs) < 3:
            continue
        for b in range(len(layers)):
            if b == a:
                continue
            B = layers[b]
            ringed = []
            for i in blobs:
                sl = objs[i - 1]
                y0, y1 = max(sl[0].start - 4, 0), sl[0].stop + 4
                x0, x1 = max(sl[1].start - 4, 0), sl[1].stop + 4
                m = lab[y0:y1, x0:x1] == i
                ring = ndi.binary_dilation(m, structure=st, iterations=3) & ~A.mask[y0:y1, x0:x1]
                if ring.sum() >= 4 and B.mask[y0:y1, x0:x1][ring].mean() >= 0.4:
                    ringed.append(i)
            if len(ringed) < 3 or len(ringed) < 0.4 * len(blobs):
                continue
            zone = ndi.binary_dilation(np.isin(lab, ringed), structure=st, iterations=4) & B.mask
            alpha = A.alpha.copy()
            alpha[zone] = 1.0
            layers[a] = A = Layer(A.color, alpha, alpha > 0.35, A.seed)
            Ba = B.alpha.copy()
            Ba[zone] = 0.0
            layers[b] = Layer(B.color, Ba, Ba > 0.35, B.seed)
    return [L for L in layers if L.mask.sum() >= 8]


def _touch_share(m: np.ndarray, other: np.ndarray) -> float:
    """Share of m's ink in components that touch `other`. A thin black line
    between black markers never reaches full black, so it reads as a darker
    gray layer whose pieces all end on black markers; a genuine gray series
    connects its own markers."""
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return 0.0
    near = ndi.binary_dilation(other, structure=np.ones((3, 3)), iterations=1)
    hit = np.unique(lab[near & m])
    hit = hit[hit > 0]
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    return float(sizes[hit].sum()) / max(float(sizes[1:].sum()), 1.0)


def _merge_fringe(layers: list[Layer], bg: np.ndarray) -> list[Layer]:
    """Merge a lighter layer into a darker one of the same hue when it is
    the darker one's anti-aliased fringe (its pixels hug the darker layer).

    Colours on one ray from the background (black and dark gray) cannot be
    separated by unmixing: a dark gray pixel is also black at partial alpha.
    A genuinely different gray series draws its own lines; a fringe does not."""
    if len(layers) < 2:
        return layers
    order = sorted(range(len(layers)), key=lambda k: -np.abs(layers[k].color - bg).max())
    gone = set()
    for a_i, k in enumerate(order):
        if k in gone:
            continue
        vk = layers[k].color - bg
        for j in order[a_i + 1:]:
            if j in gone or layers[j].seed >= 0:
                continue  # a hinted series colour is never merged away
            vj = layers[j].color - bg
            cos = float(vk @ vj / max(np.linalg.norm(vk) * np.linalg.norm(vj), 1e-9))
            if cos < 0.99:
                continue
            near = ndi.binary_dilation(layers[k].mask, structure=np.ones((3, 3)), iterations=2)
            if near[layers[j].mask].mean() < 0.6 and _touch_share(layers[j].mask, layers[k].mask) < 0.7:
                continue  # neither a fringe nor thin connecting lines of the darker layer's markers
            scale = float(np.linalg.norm(vj) / max(np.linalg.norm(vk), 1e-9))
            A = np.maximum(layers[k].alpha, layers[j].alpha * scale)
            layers[k] = Layer(layers[k].color, A, A > 0.35, layers[k].seed)
            gone.add(j)
    return [L for i, L in enumerate(layers) if i not in gone]


# --------------------------------------------------------------------------
# markers
# --------------------------------------------------------------------------
def _line_width(mask: np.ndarray) -> float:
    dt = ndi.distance_transform_edt(mask)
    ridge = mask & (dt >= ndi.maximum_filter(dt, size=3) - 1e-6)
    v = dt[ridge]
    return float(2 * np.median(v)) if v.size else 1.0


def _subpixel_center(A: np.ndarray) -> tuple[float, float]:
    """Centre of the bounding box of an alpha blob, edges at fractional coverage."""
    colmax = A.max(axis=0)
    rowmax = A.max(axis=1)
    cs = np.flatnonzero(colmax > 0.05)
    rs = np.flatnonzero(rowmax > 0.05)
    l = cs[0] + 1 - min(1, colmax[cs[0]] / max(colmax.max(), 1e-6))
    r = cs[-1] + min(1, colmax[cs[-1]] / max(colmax.max(), 1e-6))
    t = rs[0] + 1 - min(1, rowmax[rs[0]] / max(rowmax.max(), 1e-6))
    b = rs[-1] + min(1, rowmax[rs[-1]] / max(rowmax.max(), 1e-6))
    return 0.5 * (l + r), 0.5 * (t + b)


def find_markers(A: np.ndarray, blobs: np.ndarray, min_rel: float = 0.3,
                 clip: tuple | None = None, pairs: bool = False,
                 split_k: float = 1.05, typical_hint: float | None = None) -> tuple[list[tuple[float, float]], float]:
    """Marker centres (crop coords) from a blob mask; overlapping markers split by
    template matching. Returns centres and typical marker area. With pairs,
    blobs of >= split_k typical areas are split by covering them with copies
    of the typical marker."""
    lab, n = ndi.label(blobs, structure=np.ones((3, 3)))
    if n == 0:
        return [], 0.0
    objs = ndi.find_objects(lab)
    areas = np.array(ndi.sum(blobs, lab, index=np.arange(1, n + 1)))
    keep = areas >= 4
    if not keep.any():
        return [], 0.0
    typical = float(np.median(areas[keep]))
    keep &= areas >= min_rel * typical  # line crossings and junction specks are not markers
    typical = float(np.median(areas[keep]))
    # When many markers touch, the median blob is a pair: take the single
    # marker from the small end of the distribution.
    q = float(np.percentile(areas[keep], 25))
    small = keep & (areas <= 1.35 * q) & (areas >= 0.6 * q)
    if pairs and split_k < 1.5 and small.sum() >= 2 and typical > 1.45 * q:  # scatter only: caps and clipped markers fool it on lines
        typical = float(np.median(areas[small]))
    if split_k >= 1.5 and keep.sum() >= 3:
        # stacked replicates make the median blob a pair; a marker is as
        # wide as it is tall, so a blob of n markers in a row is n times
        # longer than wide: scale each blob's area by short / long side
        bh_ = np.array([o[0].stop - o[0].start for o in objs], float)
        bw_ = np.array([o[1].stop - o[1].start for o in objs], float)
        typical = float(np.median((areas * np.minimum(bh_, bw_) / np.maximum(np.maximum(bh_, bw_), 1))[keep]))
    if typical_hint is not None and keep.sum() < 3:  # too few blobs to tell one marker from several
        typical = float(typical_hint)
        keep = areas >= min_rel * typical
        if not keep.any():
            return [], typical
    # template: the blob closest to the typical area
    ti = int(np.argmin(np.where(keep, np.abs(areas - typical), np.inf)))
    sl = objs[ti]
    tmpl = (A[sl] * (lab[sl] == ti + 1)).astype(np.float32)
    th, tw = tmpl.shape
    H, W = blobs.shape
    side = np.sqrt(typical)  # rough marker extent
    # Markers cut off at the plot edge (matplotlib clips at the axes box) or
    # the crop edge are smaller; their intact side still fixes the centre
    # (markers are as wide as they are tall).
    cl, ct, cr, cb = clip if clip is not None else (0, 0, W, H)
    cl, ct = max(0, int(np.floor(cl + 0.5))), max(0, int(np.floor(ct + 0.5)))
    cr, cb = min(W, int(np.ceil(cr - 0.5))), min(H, int(np.ceil(cb - 0.5)))

    def cut(sl):
        return (sl[1].start <= cl + 1, sl[1].stop >= cr - 1, sl[0].start <= ct + 1, sl[0].stop >= cb - 1)

    for i, sl in enumerate(objs):
        at_edge = any(cut(sl))
        if at_edge and not keep[i] and areas[i] >= 0.25 * typical:
            keep[i] = True
    centres = []
    for i, sl in enumerate(objs):
        if not keep[i]:
            continue
        sub = A[sl] * (lab[sl] == i + 1)
        k = areas[i] / typical
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        cL, cR, cT, cB = cut(sl)
        if k < 1.6 and (cL or cR) and bh > bw + 1 and bh <= 1.6 * side:
            cx = (sl[1].stop - bh / 2) if cL else (sl[1].start + bh / 2)
            _, cy = _subpixel_center(sub)
            centres.append((cx, sl[0].start + cy))
            continue
        if k < 1.6 and (cT or cB) and bw > bh + 1 and bw <= 1.6 * side:
            cy = (sl[0].stop - bw / 2) if cT else (sl[0].start + bw / 2)
            cx, _ = _subpixel_center(sub)
            centres.append((sl[1].start + cx, cy))
            continue
        if i == ti and k >= split_k and typical_hint is not None and keep.sum() < 3:
            # the template is this blob itself: split its pixels into
            # round(k) compact groups
            ys_, xs_ = np.nonzero(sub > 0)
            from scipy.cluster.vq import kmeans2
            pts = np.column_stack([xs_, ys_]).astype(float)
            n_k = int(round(k))
            cents, _ = kmeans2(pts, pts[np.linspace(0, len(pts) - 1, n_k).astype(int)], minit="matrix", seed=0)
            for x, y in cents:
                centres.append((sl[1].start + x + 0.5, sl[0].start + y + 0.5))
            continue
        wide = pairs and (bw > 1.4 * tw or bh > 1.4 * th) and k >= max(1.2, split_k)  # two markers side by side
        if pairs and k >= split_k and min(sub.shape) >= 3:
            many = _cover(sub, tmpl, int(np.ceil(k)) + 1)  # overlapping markers of one shape
            if many is not None:
                for x, y in many:
                    centres.append((sl[1].start + x, sl[0].start + y))
                continue
        if (k < 1.6 and not wide) or min(sub.shape) < 3:
            cx, cy = _subpixel_center(sub)
            centres.append((sl[1].start + cx, sl[0].start + cy))
            continue
        # overlapping markers: greedy template-matching peaks
        pad = max(th, tw)
        region = np.pad(sub.astype(np.float32), pad)
        res = cv2.matchTemplate(region, tmpl, cv2.TM_CCORR_NORMED)
        n_max = int(np.ceil(k)) + 1
        found = []
        for _ in range(n_max):
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv < 0.75:
                break
            found.append(ml)
            x, y = ml
            res[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = 0
        tcx, tcy = _subpixel_center(tmpl)
        for x, y in found:
            centres.append((sl[1].start + x - pad + tcx, sl[0].start + y - pad + tcy))
    return centres, typical


def _cover(sub: np.ndarray, tmpl: np.ndarray, n_max: int):
    """Split a blob of overlapping copies of the template: add placements
    (best template matches) while each explains a clear share of ink that the
    others leave, until nearly all ink is explained. Returns centres (blob
    coords) or None when one placement already explains the blob."""
    th, tw = tmpl.shape
    pad = max(th, tw)
    region = np.pad(sub.astype(np.float32), pad)
    ink = region > 0.3
    total = max(float(ink.sum()), 1.0)
    foot = cv2.dilate((tmpl > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCORR_NORMED)
    ys, xs = np.nonzero(res > 0.45)
    if len(xs) == 0:
        return None
    order = np.argsort(-res[ys, xs])[:400]
    cand = list(zip(xs[order], ys[order]))
    m = np.zeros_like(ink)
    locs, cov = [], 0.0
    for _ in range(n_max):
        best, bg = None, 0.0
        for x, y in cand:
            win = ink[y:y + th, x:x + tw] & foot & ~m[y:y + th, x:x + tw]
            g = win.sum() / total
            if g > bg + 1e-9:
                best, bg = (x, y), g
        if best is None or (locs and bg < 0.06):
            break
        x, y = best
        m[y:y + th, x:x + tw] |= foot
        locs.append(best)
        cov += bg
        if cov >= 0.97:
            break
    if len(locs) < 2 or cov < 0.93:
        return None
    tcx, tcy = _subpixel_center(tmpl)
    return [(x - pad + tcx, y - pad + tcy) for x, y in locs]


# --------------------------------------------------------------------------
# lines
# --------------------------------------------------------------------------
def trace_lines(A: np.ndarray, mask: np.ndarray, lw: float, max_gap: int) -> list[np.ndarray]:
    """Column-wise multi-track tracing. Returns tracks as (n, 2) crop coords."""
    h, w = mask.shape
    tracks = []  # each: dict(pts=[(x, y)], last=x, slope)
    for x in range(w):
        col = mask[:, x]
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
        starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        runs = []
        for s0, s1 in zip(starts, stops):
            wgt = A[s0:s1, x]
            yc = float((wgt * np.arange(s0, s1)).sum() / max(wgt.sum(), 1e-9)) + 0.5
            runs.append((yc, s1 - s0))
        active = [t for t in tracks if x - t["last"] <= max_gap]
        claimed = {}
        for ri, (yc, ln) in enumerate(runs):
            best, bd = None, None
            for t in active:
                px, py = t["pts"][-1]
                pred = py + t["slope"] * (x + 0.5 - px)
                dist = abs(pred - yc)
                tol = max(4.0, 2.5 * lw) + 0.5 * ln + 0.5 * (x - t["last"])
                if dist <= tol and (bd is None or dist < bd):
                    best, bd = t, dist
            if best is not None:
                claimed.setdefault(id(best), []).append((bd, ri, best))
            else:
                tracks.append({"pts": [(x + 0.5, yc)], "last": x, "slope": 0.0})
        for lst in claimed.values():
            bd, ri, t = min(lst)  # a track takes its closest run in this column
            yc, _ = runs[ri]
            px, py = t["pts"][-1]
            dx = x + 0.5 - px
            if dx > 0:
                t["slope"] = 0.6 * t["slope"] + 0.4 * (yc - py) / dx
            t["pts"].append((x + 0.5, yc))
            t["last"] = x
            for bd2, ri2, _ in lst:  # other runs claimed by the same track start new tracks
                if ri2 != ri:
                    tracks.append({"pts": [(x + 0.5, runs[ri2][0])], "last": x, "slope": 0.0})
    return [np.array(t["pts"]) for t in tracks]


# --------------------------------------------------------------------------
def _trim_edges(img, area, xa, xb, ya, yb):
    """Shrink the crop past border lines that are mostly ink (spine remnants)."""
    D = ink(img, area.panel_bg)
    for _ in range(4):
        changed = False
        if (D[ya, xa:xb] > 0.15).mean() > 0.5:
            ya += 1; changed = True
        if (D[yb - 1, xa:xb] > 0.15).mean() > 0.5:
            yb -= 1; changed = True
        if (D[ya:yb, xa] > 0.15).mean() > 0.5:
            xa += 1; changed = True
        if (D[ya:yb, xb - 1] > 0.15).mean() > 0.5:
            xb -= 1; changed = True
        if not changed:
            break
    return xa, xb, ya, yb


def _mask_ticks(I, area, xa, ya, bg, depth=12, half=3):
    """Blank small windows at tick positions along all four spines (inward
    and mirrored ticks live there). Only neutral ink is blanked: coloured
    markers sitting on an axis at a tick keep their shape."""
    h, w = I.shape[:2]
    # only inward ticks (and their mirrors) are drawn inside the plot; outward
    # ticks leave the inside alone, and blanking there would cut markers
    # sitting on the axes (PK profiles start right at the left spine)
    if not any(t.source == "in" for t in area.xticks + area.yticks):
        return I
    neutral = (I.max(axis=2) - I.min(axis=2)) < 0.2
    L, R = int(area.x0) - xa, int(np.ceil(area.x1)) - xa
    T, B = int(area.y0) - ya, int(np.ceil(area.y1)) - ya

    def blank(ys, xs):
        win = np.zeros((h, w), bool)
        win[ys, xs] = True
        I[win & neutral] = bg
    for t in area.xticks:
        if t.source == "edge":
            continue
        c = int(round(t.pos)) - xa
        if 0 <= c < w:
            sl = slice(max(0, c - half), min(w, c + half + 1))
            blank(slice(max(0, T), max(0, T + depth)), sl)
            blank(slice(max(0, B - depth), max(0, B + 1)), sl)
    for t in area.yticks:
        if t.source == "edge":
            continue
        r = int(round(t.pos)) - ya
        if 0 <= r < h:
            sl = slice(max(0, r - half), min(h, r + half + 1))
            blank(sl, slice(max(0, L), max(0, L + depth)))
            blank(sl, slice(max(0, R - depth), max(0, R + 1)))
    return I


def _postprocess(series: list[RawSeries], cw: float) -> list[RawSeries]:
    """Clean-ups across the whole figure."""
    def sat(c):
        return float(np.max(c) - np.min(c))
    out = []
    for s in series:
        P = s.pixels
        # very light grays are legend frames and grid remnants (matplotlib's
        # frame is 0.8 gray); data drawn that light would be unreadable anyway
        if sat(s.color) < 0.08 and float(np.mean(s.color)) > 0.78:
            continue
        # straight, axis-aligned gray lines are frames / grid remnants, not data
        if s.kind == "line" and not s.markers and sat(s.color) < 0.08 and len(P) > 5:
            if np.std(P[:, 1]) < 1.0 and np.ptp(P[:, 0]) > 0.15 * cw:
                continue
        out.append(s)
    # duplicate scatter across colour layers (marker edge vs fill): keep the
    # more saturated one
    keep = [True] * len(out)
    for a in range(len(out)):
        for b in range(len(out)):
            if a == b or not keep[a] or not keep[b] or out[a].kind != "scatter" or out[b].kind != "scatter":
                continue
            A, B = out[a].pixels, out[b].pixels
            if len(A) == 0 or len(B) == 0:
                continue
            d = np.min(np.linalg.norm(A[:, None] - B[None], axis=2), axis=1)
            if np.mean(d <= 3) >= 0.8 and len(A) <= len(B) * 1.25:
                if sat(out[a].color) < sat(out[b].color):
                    keep[a] = False
    out = [s for s, k in zip(out, keep) if k]
    out = _drop_duplicates(out, cw)
    # same-colour plain-line fragments that do not overlap in x: one series
    merged = []
    used = [False] * len(out)
    for a, s in enumerate(out):
        if used[a]:
            continue
        if s.kind == "line" and not s.markers:
            group = [s]
            used[a] = True
            for b in range(a + 1, len(out)):
                t = out[b]
                if used[b] or t.kind != "line" or t.markers or np.abs(t.color - s.color).max() > 0.06:
                    continue
                ok = True
                for g in group:
                    lo = max(g.pixels[0, 0], t.pixels[0, 0])
                    hi = min(g.pixels[-1, 0], t.pixels[-1, 0])
                    if hi - lo > 0.02 * cw:
                        ok = False
                if ok:  # must continue the group: nearest ends close in x and y
                    G = np.vstack([g.pixels for g in group])
                    a_end = G[np.argmax(G[:, 0])] if t.pixels[0, 0] >= G[:, 0].max() - 0.02 * cw else G[np.argmin(G[:, 0])]
                    b_end = t.pixels[0] if t.pixels[0, 0] >= G[:, 0].max() - 0.02 * cw else t.pixels[-1]
                    if abs(a_end[0] - b_end[0]) > 0.25 * cw or abs(a_end[1] - b_end[1]) > 0.15 * cw:
                        ok = False
                if ok:
                    group.append(t)
                    used[b] = True
            P = np.vstack([g.pixels for g in group])
            merged.append(RawSeries("line", False, s.color, P[np.argsort(P[:, 0], kind="stable")]))
        else:
            used[a] = True
            merged.append(s)
    return merged


def _drop_fragments(series: list[RawSeries], max_n: int = 3) -> list[RawSeries]:
    """Series of <= 3 points next to much longer ones are almost always pieces
    of a real curve cut off at a crossing, or junk (benchmark: dropping them
    gains more figures than it loses). The editor's add tool recovers a
    genuinely short series faster than deleting junk."""
    if len(series) < 2:
        return series
    longest = max(len(s.pixels) for s in series)
    return [s for s in series if len(s.pixels) > max_n or longest < 2 * max(len(s.pixels), 1)]


def _drop_duplicates(series: list[RawSeries], cw: float) -> list[RawSeries]:
    """A series lying on top of a longer one is the same data seen twice:
    light marker faces form their own colour layer, a marker chain and the
    line under it are traced separately. Drop the shorter copy."""
    if len(series) < 2:
        return series

    def polys(s):
        P = s.pixels
        return [P] if s.kind == "line" and len(P) > 1 else [p[None] for p in P]

    def length(s):
        P = s.pixels
        return float(np.ptp(P[:, 0])) + 1e-3 * len(P)

    order = sorted(range(len(series)), key=lambda i: -length(series[i]))
    kept: list[int] = []
    tol = max(2.5, 0.006 * cw)
    for i in order:
        t = series[i]
        P = t.pixels
        dup = False
        for j in kept:
            s = series[j]
            Q = s.pixels
            if len(P) == 0 or P[:, 0].min() < Q[:, 0].min() - tol or P[:, 0].max() > Q[:, 0].max() + tol:
                continue
            d = _polyline_dist(P, polys(s))
            if np.mean(d <= tol) >= 0.85 and len(P) <= max(len(Q), 3) * 1.5:
                dup = True
                if t.yerr_px is not None and s.yerr_px is None and len(P) == len(Q):
                    s.yerr_px = t.yerr_px
                break
        if not dup:
            kept.append(i)
    return [series[i] for i in sorted(kept)]


def prepare_crop(img: np.ndarray, area: PlotArea, text_h: float = 10.0):
    """The plot-area crop the series are read from: (I, valid, xa, xb, ya, yb,
    legends, raw_ink) with grid and ticks erased and legends masked out of
    `valid`; raw_ink is the ink before erasing (axis lines through markers);
    None when the area is too small."""
    xa, xb = int(np.ceil(area.x0)) + 2, int(np.floor(area.x1)) - 2
    ya, yb = int(np.ceil(area.y0)) + 2, int(np.floor(area.y1)) - 2
    if xb - xa < 10 or yb - ya < 10:
        return None
    xa, xb, ya, yb = _trim_edges(img, area, xa, xb, ya, yb)
    bg = area.panel_bg
    # PK profiles start at t = 0 on the left spine and fall to the bottom one:
    # markers straddle the axes. The crop reaches a few pixels past both
    # spines; there neutral ink (spine, outward ticks, labels) is blanked,
    # so coloured markers on the axes keep their full shape.
    m = int(max(10, round(0.025 * max(img.shape[:2]))))
    xe, ye = max(0, xa - m), min(img.shape[0], yb + m)
    I = img[ya:ye, xe:xb].copy()
    raw_ink = ink(I, bg) > 0.15
    edge = np.zeros(I.shape[:2], bool)
    edge[:, :xa - xe + 1] = True
    edge[yb - ya - 1:, :] = True
    neutral = (I.max(axis=2) - I.min(axis=2)) < 0.2
    I[edge & neutral] = bg
    xa, yb = xe, ye
    I = _erase_grid(I, area, xa, ya)
    I = _mask_ticks(I, area, xa, ya, bg)
    valid = np.ones(I.shape[:2], bool)
    # legends may sit above the plot area (no top spine): search from the
    # top of the figure to the right edge; boxes in crop coords (y may be < 0)
    E = img[:ye, xe:].copy()
    E[ya:ye, :xb - xe] = I
    legends, handles = find_legend(E, bg, text_h, entries=True)
    legends = [(x0, y0 - ya, x1, y1 - ya) for x0, y0, x1, y1 in legends]
    legends = [b for b in legends if b[3] > 0 and b[0] < xb - xe]
    uniq = []
    for h in handles:  # overlapping legend blocks repeat their rows
        if not any(min(h[3], u[3]) - max(h[1], u[1]) > 0.5 * (h[3] - h[1]) and
                   min(h[2], u[2]) - max(h[0], u[0]) > 0 for u in uniq):
            uniq.append(h)
    handles = [(x0, y0 - ya, x1, y1 - ya) for x0, y0, x1, y1 in uniq]
    for x0, y0, x1, y1 in legends:
        valid[max(0, y0):max(0, y1), x0:x1] = False
    return I, valid, xa, xb, ya, yb, legends, raw_ink, (handles, E, ya)


def extract_series(img: np.ndarray, area: PlotArea, text_h: float = 10.0,
                   markers_only: bool = False, hints=None) -> tuple[list[RawSeries], list]:
    r = prepare_crop(img, area, text_h)
    if r is None:
        return [], []
    I, valid, xa, xb, ya, yb, legends, raw_ink, handles = r
    bg = area.panel_bg
    out = []
    cw = xb - xa
    if markers_only:
        seeds = None
        if hints:
            # one layer per distinct hinted colour; hints of one colour (black
            # and white figures) share it and are told apart by shape
            seeds = []
            for h in hints:
                j = next((i for i, c in enumerate(seeds) if np.abs(c - h["color"]).max() < 0.1), None)
                if j is None:
                    seeds.append(np.asarray(h["color"], float)); j = len(seeds) - 1
                h["seed"] = j
        out = _marker_series(color_layers(I, bg, valid, seeds=seeds), raw_ink, cw, xa, ya, I, bg, handles,
                             (area.x0 - xa, area.y0 - ya, area.x1 - xa, area.y1 - ya), hints=hints)
        legends_img = [(x0 + xa, y0 + ya, x1 + xa, y1 + ya) for x0, y0, x1, y1 in legends]
        return out, legends_img
    for L in color_layers(I, bg, valid):
        mask = L.mask
        lab, n = ndi.label(mask, structure=np.ones((3, 3)))
        if n:
            sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
            for i in np.flatnonzero(sizes < 3):
                mask[lab == i + 1] = False
        if mask.sum() < 8:
            continue
        A = L.alpha * mask
        clip = (area.x0 - xa, area.y0 - ya, area.x1 - xa, area.y1 - ya)  # axes box, crop coords
        out.extend(_layer_series(A, mask, L.color, cw, xa, ya, valid, clip, L.alpha))
    out = _postprocess(out, cw)
    out = _drop_fragments(out)
    legends_img = [(x0 + xa, y0 + ya, x1 + xa, y1 + ya) for x0, y0, x1, y1 in legends]
    return out, legends_img


def link_tracks(tracks: list[np.ndarray], lw: float, max_link: float) -> list[np.ndarray]:
    """Join tracks that continue one another (across markers, crossings, the
    legend, dash gaps): the next one starts after this one ends, within
    max_link px, where the end slope predicts it."""
    tracks = sorted(tracks, key=lambda t: t[0, 0])
    chains: list[list[np.ndarray]] = []
    for t in tracks:
        best, bd = None, None
        for ch in chains:
            e = ch[-1]
            gap = t[0, 0] - e[-1, 0]
            if gap < -3 or gap > max_link:
                continue
            k = min(len(e), 8)
            slope = (e[-1, 1] - e[-k, 1]) / max(e[-1, 0] - e[-k, 0], 1e-6) if k > 1 else 0.0
            pred = e[-1, 1] + slope * max(gap, 0)
            d = abs(pred - t[0, 1])
            if d <= 3 * lw + 4 + 0.35 * max(gap, 0) and (bd is None or d < bd):
                best, bd = ch, d
        if best is None:
            chains.append([t])
        else:
            best.append(t)
    out = []
    for ch in chains:
        pts = np.vstack(ch)
        out.append(pts[np.argsort(pts[:, 0], kind="stable")])
    return out


def _classify(mask, cw):
    """Label components as line pieces (solid lines, dashes, dots of a dotted
    line) or others (markers / fragments)."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    line_ids, other = [], []
    info = []
    for i, sl in enumerate(objs):
        sub = lab[sl] == i + 1
        ys, xs = np.nonzero(sub)
        area = len(xs)
        hh, ww = sub.shape
        extent = max(hh, ww)
        if area >= 3:
            cov = np.cov(np.vstack([xs, ys]))
            ev = np.linalg.eigvalsh(cov)
            ratio = float(np.sqrt(ev[1] / max(ev[0], 0.05)))
        else:
            ratio = 1.0
        # thin and large: a line piece, unless it is isotropic and short (x / + markers)
        solid = extent >= max(15, 0.05 * cw) and extent * extent / max(area, 1) >= 5 and (ratio >= 2.0 or extent >= 0.12 * cw)
        dash = extent >= 4 and ratio >= 3.0
        if solid or dash:
            line_ids.append(i + 1)
        else:
            other.append(i + 1)
        info.append((area, (sl[1].start + sl[1].stop) / 2, (sl[0].start + sl[0].stop) / 2))
    # dotted lines: many similar tiny dots at tight spacing
    if len(other) >= 12:
        A = np.array([info[k - 1][0] for k in other], float)
        P = np.array([info[k - 1][1:] for k in other], float)
        med = np.median(A)
        if med <= 40:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(P).query(P, k=2)
            similar = (A >= 0.5 * med) & (A <= 2.0 * med)
            if similar.mean() > 0.7 and np.median(d[:, 1]) <= 4.0 * np.sqrt(med):
                dots = [k for k, sm in zip(other, similar) if sm]
                line_ids += dots
                other = [k for k in other if k not in dots]
    return lab, line_ids, other


def trace_components(A: np.ndarray, mask: np.ndarray, lw: float, max_gap: int) -> list[np.ndarray]:
    """Trace each connected line piece. A piece with one run per column (the
    usual case, steep stretches included) is one track: the run centroid in
    every column. Pieces with several runs per column (two same-colour lines
    touching, a curve doubling back) go through the multi-track tracer."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    tracks = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        sub = lab[sl] == i + 1
        a = A[sl] * sub
        d = np.diff(np.vstack([np.zeros((1, sub.shape[1]), np.int8), sub.astype(np.int8),
                               np.zeros((1, sub.shape[1]), np.int8)]), axis=0)
        runs_per_col = (d == 1).sum(axis=0)
        present = runs_per_col > 0
        if present.sum() == 0:
            continue
        if (runs_per_col[present] == 1).mean() >= 0.85:
            pts = []
            prev = None
            for x in np.flatnonzero(present):
                col = a[:, x]
                if runs_per_col[x] > 1 and prev is not None:  # keep the run nearest the previous point
                    on = sub[:, x]
                    dd = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
                    st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
                    cs = [((col[s0:s1] * np.arange(s0, s1)).sum() / max(col[s0:s1].sum(), 1e-9), s0, s1)
                          for s0, s1 in zip(st, en)]
                    yc = min(cs, key=lambda c: abs(c[0] + 0.5 - prev))[0]
                else:
                    yc = (col * np.arange(len(col))).sum() / max(col.sum(), 1e-9)
                prev = yc + 0.5
                pts.append((sl[1].start + x + 0.5, sl[0].start + prev))
            tracks.append(np.array(pts))
        else:
            for t in trace_lines(a, sub, lw, max_gap):
                tracks.append(t + [sl[1].start, sl[0].start])
    return tracks


def bump_markers(chain: np.ndarray, M: np.ndarray, lw: float) -> np.ndarray:
    """Markers along a traced line, found as bumps in the line's vertical
    extent. A bare line is lw*sqrt(1+slope^2) tall in each column; any marker
    (filled, hollow, x, +) makes it taller over about its own width.
    Returns (n, 2) marker centres in crop coords (may be empty)."""
    h, w = M.shape
    x0, x1 = int(np.floor(chain[0, 0])), int(np.ceil(chain[-1, 0]))
    xs = np.arange(max(0, x0), min(w, x1 + 1))
    if len(xs) < 8:
        return np.zeros((0, 2))
    yl = np.interp(xs + 0.5, chain[:, 0], chain[:, 1])
    k = max(3, int(round(2 * lw)))
    ys = np.convolve(np.pad(yl, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    slope = np.abs(np.gradient(ys))
    R = max(8.0, 4 * lw)
    E = np.zeros(len(xs))
    top = np.zeros(len(xs))
    bot = np.zeros(len(xs))
    for i, x in enumerate(xs):
        lo, hi = int(max(0, yl[i] - R - slope[i])), int(min(h, yl[i] + R + slope[i] + 1))
        rows = np.flatnonzero(M[lo:hi, x])
        if rows.size:
            top[i], bot[i] = lo + rows[0], lo + rows[-1] + 1
            E[i] = bot[i] - top[i]
    base = lw * np.sqrt(1 + slope ** 2)
    excess = E - base
    on = excess > max(1.5, 0.7 * lw)
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    ivs = [(a, b) for a, b in zip(starts, stops) if b - a >= 2]
    if len(ivs) < 3:
        return np.zeros((0, 2))
    widths = np.array([b - a for a, b in ivs])
    wm = np.median(widths)
    centres = []
    for (a, b), wd in zip(ivs, widths):
        if wd < 0.4 * wm:
            continue
        n_split = max(1, int(round(wd / wm))) if wd > 1.6 * wm else 1  # touching markers
        for j in range(n_split):
            sa = a + (b - a) * j / n_split
            sb = a + (b - a) * (j + 1) / n_split
            xc = 0.5 * (sa + sb)
            ic = int(np.clip(round(xc - 0.5), 0, len(xs) - 1))
            xpix = xs[0] + xc  # interval [a, b) in columns -> centre at (a+b)/2 in pixel coords
            if base[ic] < 0.7 * E[ic]:
                yc = 0.5 * (top[ic] + bot[ic])  # marker's own vertical extent
            else:
                yc = yl[ic]  # steep line: trust the line
            centres.append((xpix, yc))
    return np.array(centres)


_NA = 48  # rays per marker outline
_TH = np.arange(_NA) * 2 * np.pi / _NA


def _signatures(F: np.ndarray, C: np.ndarray, rm: float) -> np.ndarray:
    """Radial outline r(theta) of each marker: rays from the centre through
    the filled marker (coverage F, holes filled) to where coverage drops
    below 0.5, sub-pixel, capped at 2*rm (a line leaving the marker reads as
    long). Computed for centres shifted on a +-2 px half-pixel grid, since
    centres found on blobs with lines through them are off by a pixel or two.
    Returns (n, n_shifts, _NA); the middle shift is the unshifted one."""
    steps = np.arange(0.0, 2.0 * rm + 0.25, 0.25)
    dx, dy = np.cos(_TH), -np.sin(_TH)
    sh = np.arange(-2, 2.01, 0.5)
    shifts = [(a, b) for a in sh for b in sh]
    sig = np.zeros((len(C), len(shifts), _NA))
    for k, (sx, sy) in enumerate(shifts):
        X = C[:, 0, None, None] + sx + dx[None, :, None] * steps[None, None, :] - 0.5
        Y = C[:, 1, None, None] + sy + dy[None, :, None] * steps[None, None, :] - 0.5
        v = ndi.map_coordinates(F, [Y.ravel(), X.ravel()], order=1, mode="constant").reshape(X.shape)
        out = v < 0.5
        first = np.where(out.any(-1), out.argmax(-1), len(steps) - 1)
        f1 = np.take_along_axis(v, first[..., None], -1)[..., 0]
        f0 = np.take_along_axis(v, np.maximum(first - 1, 0)[..., None], -1)[..., 0]
        frac = np.clip((f0 - 0.5) / np.maximum(f0 - f1, 1e-6), 0, 1)
        sig[:, k] = np.where(first > 0, steps[np.maximum(first - 1, 0)] + 0.25 * frac, 0.0)
    return sig


def _hollowness(holes: np.ndarray, C: np.ndarray, rm: float) -> np.ndarray:
    r = max(1, int(0.5 * rm))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    hol = np.zeros(len(C))
    for i, (x, y) in enumerate(C):
        y0, x0 = int(round(y - 0.5)), int(round(x - 0.5))
        sub = holes[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1]
        if sub.shape == disk.shape:
            hol[i] = sub[disk].mean()
    return hol


def _shape_dist(F: np.ndarray, holes: np.ndarray, C: np.ndarray, rm: float, trim: float = 0.3) -> np.ndarray:
    """Pairwise marker-shape distance: trimmed mean |r_i(theta) - r_j(theta)|
    / rm over the rays (the 30% most different rays dropped: lines and error
    bars leaving the marker), best over centre shifts; +1 when one marker is
    hollow and the other filled."""
    sig = _signatures(F, C, rm)
    n, c, keep = len(C), sig.shape[1] // 2, int(round(_NA * (1 - trim)))
    D = np.zeros((n, n))
    for i in range(n):
        diff = np.abs(sig - sig[i, c][None, None]) / rm
        D[i] = np.sort(diff, axis=-1)[..., :keep].mean(-1).min(1)
    D = np.minimum(D, D.T)
    hol = _hollowness(holes, C, rm)
    return D + (np.abs(hol[:, None] - hol[None]) > 0.5)


def _shape_clusters(D: np.ndarray, cut: float = 0.06, min_n: int = 3) -> np.ndarray:
    """Shape groups from a shape-distance matrix: tight clusters (average
    linkage cut at `cut`) of >= min_n markers are the prototypes; every other
    marker (overlapping its neighbours, half hidden) joins the prototype it is
    closest to on median distance. Returns labels 1..k (0 if no prototype)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    if len(D) < 2:
        return np.zeros(len(D), int)
    cl = fcluster(linkage(squareform(D, checks=False), "average"), cut, "distance")
    ids, cnt = np.unique(cl, return_counts=True)
    big = [k for k, m in zip(ids, cnt) if m >= min_n]
    lab = np.zeros(len(D), int)
    for j, k in enumerate(big):
        lab[cl == k] = j + 1
    if big:
        for i in np.flatnonzero(lab == 0):
            lab[i] = 1 + int(np.argmin([np.median(D[i, lab == j + 1]) for j in range(len(big))]))
    return lab


def _split_same_shape(P: np.ndarray, rm: float) -> list[np.ndarray]:
    """One shape group may hold several series drawn with the same marker
    (dose groups sampled at the same times). Columns of markers at one x
    with several markers stacked: split by vertical order, the k-th from the
    top in every full column is series k; a column with fewer markers gives
    each to the series whose neighbouring full columns it continues best."""
    P = P[np.argsort(P[:, 0], kind="stable")]
    cols, cur = [], [0]
    for i in range(1, len(P)):
        if P[i, 0] - P[cur[0], 0] <= 0.5 * rm:
            cur.append(i)
        else:
            cols.append(cur)
            cur = [i]
    cols.append(cur)
    k = max(len(c) for c in cols)
    full = [c for c in cols if len(c) == k]
    if k < 2 or len(full) < 2 or len(full) < 0.3 * len(cols):
        return [P]
    # stacked series sit apart (dose groups a decade or more apart); two
    # detections of one marker, or overlapping replicates, do not
    gaps = [np.diff(np.sort(P[c, 1])).min() for c in full]
    if np.median(gaps) < 2.5 * rm:
        return [P]
    lab = np.full(len(P), -1)
    fx, fy = [], []
    for c in full:
        o = sorted(c, key=lambda i: P[i, 1])
        for r, i in enumerate(o):
            lab[i] = r
        fx.append(P[o, 0].mean())
        fy.append(P[o, 1])
    fx, fy = np.array(fx), np.array(fy)
    for c in cols:
        if len(c) == k:
            continue
        ref = np.array([np.interp(P[c[0], 0], fx, fy[:, r]) for r in range(k)])
        free = list(range(k))
        for i in sorted(c, key=lambda i: P[i, 1]):
            r = min(free, key=lambda r: abs(ref[r] - P[i, 1]))
            lab[i] = r
            free.remove(r)
    return [P[lab == r] for r in range(k) if (lab == r).any()]


def _shape_series(A, mask, color, cw, xa, ya, clip=None, alpha=None):
    """Same-colour series told apart only by marker shape (black-and-white
    journal figures: filled/open circles, triangles), with model fit lines
    that need not pass through the markers. One scatter series per shape
    cluster (several when one shape holds stacked series); None unless the
    layer has >= 2 well-populated clusters. Shapes are compared by their
    radial outline (_shape_dist), robust to lines and error bars through
    the marker."""
    r = markers_and_lines(A, mask, cw, clip)
    if r is None:
        return None
    C, rm, lw, tracks, blobs, holes = r
    if len(C) < 8 or len(C) > 400 or rm < 1.5 * lw or rm < 3:
        return None
    # the marker outline without the lines through it; corners the opening
    # rounded off come back within its radius
    full = (mask | holes) & ndi.binary_dilation(blobs, structure=_disk(int(np.ceil(lw / 2)) + 1))
    D = _shape_dist(np.maximum(A, holes.astype(A.dtype)), holes, C, rm)
    lab = _shape_clusters(D)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    big = [int(k) for k, m in zip(ids, counts) if m >= 4]
    if len(big) < 2 or counts[np.isin(ids, big)].sum() < 0.6 * len(C):
        return None
    # markers of a small group (misreads) join the big group they are
    # closest to in shape
    for i in np.flatnonzero(~np.isin(lab, big)):
        lab[i] = big[int(np.argmin([np.median(D[i, lab == k]) for k in big]))]
    out = []
    L_alpha = alpha if alpha is not None else A
    groups = [Q for k in big for Q in _split_same_shape(C[lab == k], rm)]
    for P in groups:
        P = P[np.argsort(P[:, 0], kind="stable")]
        E = error_bars(L_alpha, full, P, rm, lw, stem=True)  # the whole outline: a triangle's apex is no bar
        rs = RawSeries("line", True, color, P + [xa, ya],
                       yerr_px=(E + ya) if np.isfinite(E).any() else None)
        # markers joined by their own line, or observations beside a fit
        if _link_ink([rs], mask, xa, ya) < LINK_INK:
            rs.kind = "scatter"
        out.append(rs)
    # Fit lines beside the markers are not emitted: the observations are the
    # data, and a fit's polyline is no use without its model.
    return out


def _merge_interleaved(groups: list[np.ndarray], rm: float) -> list[np.ndarray]:
    """Shape groups are separate series only when they share sampling times:
    columns where both have a marker, well apart in y. Two groups of one
    series (a marker shape distorted by the line through some of them)
    alternate along one curve and never share a column."""
    groups = [g for g in groups if len(g)]

    def shared(a, b):
        n = 0
        for x, y in a:
            near = b[np.abs(b[:, 0] - x) <= 0.5 * rm]
            n += bool(len(near)) and float(np.min(np.abs(near[:, 1] - y))) > 2 * rm
        return n
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if shared(groups[i], groups[j]) < 2:
                    groups[i] = np.vstack([groups[i], groups[j]])
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return groups


def _marker_series(layers: list[Layer], inked, cw, xa, ya, I, bg, handles, clip, hints=None) -> list[RawSeries]:
    """Markers-only extraction (observed data; fit lines and error bars are
    not wanted). Per colour layer: marker centres (lines removed by an
    opening wider than the line), grouped by marker shape, each shape split
    into stacked same-shape series. Across layers: a marker found in a dark
    neutral layer where a coloured layer has one is the coloured marker's
    outline, not a marker of its own.

    A legend names the series: each legend row's symbol is a shape prototype
    for its colour layer, and every marker joins the prototype it resembles
    most. Without a legend, shapes are clustered."""
    handles, E, ey = handles  # handle boxes (crop coords), legend search image, its row offset
    found = []  # (layer colour, centres (n, 2) crop coords, rm)
    prepared = []
    for L in layers:
        mask = L.mask.copy()
        lab, n = ndi.label(mask, structure=np.ones((3, 3)))
        if n:
            sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
            mask[np.isin(lab, 1 + np.flatnonzero(sizes < 3))] = False
        if mask.sum() >= 8:
            prepared.append((L, mask))
    if not prepared:
        return []
    # one stroke width for the figure: a layer of markers alone has no line
    # to measure, and its marker interiors would inflate the estimate
    lws, wts, own_lw = [], [], {}
    for L, m in prepared:
        lw0 = _line_width(m)
        b0 = ndi.binary_opening(m, structure=_disk(int(np.ceil(lw0 / 2)) + 1))
        rest = m & ~ndi.binary_dilation(b0, structure=np.ones((3, 3)))
        tracks = [t for t in trace_components(L.alpha * m, rest, lw0, max_gap=max(12, int(0.03 * cw)))
                  if len(t) >= 6 and np.ptp(t[:, 0]) >= 0.03 * cw]
        tw = _track_width(m, tracks)
        if tw > 0:
            lws.append(tw); wts.append(sum(len(t) for t in tracks))
            own_lw[id(L)] = tw
    if lws:
        o = np.argsort(lws)
        cum = np.cumsum(np.array(wts)[o])
        lw = float(np.array(lws)[o][np.searchsorted(cum, 0.5 * cum[-1])])
    else:
        lw = float(np.median([_line_width(m) for _, m in prepared]))
    r_open = int(np.ceil(lw / 2)) + 1
    def sat(c):
        return float(np.max(c) - np.min(c))
    # outlines: a fill layer's marker includes the darker ink (black, or a
    # darker shade of its own hue) hugging it
    grown = []
    for L, mask in prepared:
        if sat(L.color) >= 0.25:
            dark = np.zeros_like(mask)
            for L2, m2 in prepared:
                if L2 is L:
                    continue
                neutral_dark = sat(L2.color) < 0.25 and float(np.mean(L2.color)) < 0.45
                shade = (np.all(L2.color <= L.color + 0.05) and float(np.sum(L2.color)) < 0.85 * float(np.sum(L.color))
                         and int(np.argmax(L2.color)) == int(np.argmax(L.color)))
                if neutral_dark or shade:
                    dark |= m2
            mask = mask | (dark & ndi.binary_dilation(mask, structure=np.ones((3, 3)), iterations=2))
        grown.append((L, mask))
    prepared = grown
    # one marker size for the figure: a layer with one or two blobs (two
    # touching markers) cannot tell a marker from a pair by itself
    all_areas, all_thick = [], []
    for L, mask in prepared:
        gap = ndi.binary_closing(mask, structure=_disk(int(np.ceil(lw)) + 1)) & ~mask & inked
        Fq = (mask | gap) | _fill_small_holes(mask | gap, (0.04 * cw) ** 2 + 30)
        b = ndi.binary_opening(Fq, structure=_disk(r_open))
        lab_, n_ = ndi.label(b, structure=np.ones((3, 3)))
        if n_:
            ar = ndi.sum(b, lab_, index=np.arange(1, n_ + 1))
            all_thick.extend((2 * np.asarray(ndi.maximum(ndi.distance_transform_edt(b), lab_,
                                                         index=np.arange(1, n_ + 1)))).tolist())
            ar = ar[ar >= 0.45 * np.median(ar)]
            all_areas.extend(ar.tolist())
    hint = float(np.median(all_areas)) if all_areas else None
    # markers are the thickest blobs; dashes and line pieces are as thin as
    # their line
    min_thick = 0.55 * float(np.percentile(all_thick, 90)) if all_thick else 0.0
    lw_fig = lw
    for L, mask in prepared:
        # a layer's own lines set its stroke width (a thick dashed fit and a
        # thin outline differ); a layer of markers alone takes the figure's
        lw = max(own_lw.get(id(L), lw_fig), lw_fig)
        r_open = int(np.ceil(lw / 2)) + 1
        # a line of another colour drawn over a marker cuts it in two: its
        # pixels, closed over by this layer, are the marker's own
        gap = ndi.binary_closing(mask, structure=_disk(int(np.ceil(lw)) + 1)) & ~mask & inked
        mask = mask | gap
        A = np.where(gap, 1.0, L.alpha * mask).astype(np.float32)
        holes = _fill_small_holes(mask, (0.04 * cw) ** 2 + 30)
        F = mask | holes
        blobs = ndi.binary_opening(F, structure=_disk(r_open))
        # dashes of a dashed fit line survive the opening when the line is
        # thick; they are only as thick as the line, a marker (hollow ones
        # filled) as thick as its size
        lab_b, n_b = ndi.label(blobs, structure=np.ones((3, 3)))
        if n_b:
            thick = 2 * ndi.maximum(ndi.distance_transform_edt(blobs), lab_b, index=np.arange(1, n_b + 1))
            thick = np.asarray(thick)
            if np.percentile(thick, 90) < min_thick:
                continue  # a layer of dashes (a dashed fit line), no markers
            blobs &= np.isin(lab_b, 1 + np.flatnonzero((thick >= 1.6 * lw) & (thick >= THICK_F * min_thick)))
        if DEBUG is not None:
            DEBUG.append((L.color, F, blobs))
        if not blobs.any():
            continue
        Af = np.maximum(A, holes.astype(A.dtype))
        centres, typical = find_markers(Af, blobs, min_rel=0.45, clip=clip, pairs=True, split_k=1.6,
                                        typical_hint=hint)
        if not centres:
            continue
        C = np.array(centres)
        rm = float(np.sqrt(typical / np.pi))
        if rm < 1.0 * lw or rm < 2:
            continue  # line pieces, not markers
        if SPLIT_CROWDED:
            C = _split_crowded(A, blobs, C, typical, rm)
        # one marker split twice: centres closer than ~half a radius
        merged = []
        for c in C[np.argsort(C[:, 0], kind="stable")]:
            if merged and any(np.hypot(*(c - m)) < 0.6 * rm for m in merged[-4:]):
                continue
            merged.append(c)
        C = np.array(merged)
        # hollowness from thick ink: a hollow marker's outline and a line
        # through it are thin and drop out of an opening, a solid fill stays
        Hq = F & ~ndi.binary_opening(mask, structure=_disk(r_open))
        if hints is not None:
            # the series are given (legend titles and symbols): this layer's
            # markers go to the hinted series of its colour, by symbol shape
            idx = [k for k, h in enumerate(hints) if h["seed"] == L.seed]
            if L.seed < 0 or not idx:
                continue  # a fit line's or the text's colour
            names = [hints[k]["name"] for k in idx]
            if len(idx) == 1:
                found.append((L.color, [C], rm, names))
                continue
            pats = [hints[k]["patch"] for k in idx]
            ph_ = max(p.shape[0] for p in pats)
            canvas = np.ones((ph_, sum(p.shape[1] for p in pats), 3), np.float32) * bg
            boxes, x = [], 0
            for p in pats:
                canvas[:p.shape[0], x:x + p.shape[1]] = p
                boxes.append((x, 0, x + p.shape[1], p.shape[0]))
                x += p.shape[1]
            got = _legend_protos(canvas, bg, L, boxes, r_open, rm, [Lq for Lq, _ in prepared], any_layer=True)
            by_box = {b: g for g in got for b in [g[0]]}
            h_, w_ = F.shape
            W2 = max(w_, canvas.shape[1])
            Fp = np.zeros((h_ + ph_, W2), bool)
            Hp = np.zeros((h_ + ph_, W2), bool)
            Fp[:h_, :w_] = F
            Hp[:h_, :w_] = Hq
            Cp, keep_k = [], []
            for j, b in enumerate(boxes):
                if b not in by_box:
                    continue
                (x0, y0, x1, y1), pm, phh, pc = by_box[b]
                Fp[h_ + y0:h_ + y1, x0:x1] |= pm
                Hp[h_ + y0:h_ + y1, x0:x1] |= phh
                Cp.append((pc[0], pc[1] + h_))
                keep_k.append(j)
            if len(Cp) < 2:
                found.append((L.color, [C], rm, [names[keep_k[0] if keep_k else 0]]))
                continue
            Call = np.vstack([C, np.array(Cp)])
            D = _shape_dist(Fp.astype(np.float32), Hp, Call, rm)[:len(C), len(C):]
            lab = np.argmin(D, axis=1)
            found.append((L.color, [C[lab == k] for k in range(len(Cp))], rm, [names[j] for j in keep_k]))
            continue
        protos = _legend_protos(E, bg, L, [(x0, y0 + ey, x1, y1 + ey) for x0, y0, x1, y1 in handles],
                                r_open, rm, [Lq for Lq, _ in prepared])
        groups = [C]
        if len(protos) >= 2:
            # one canvas in legend-search coords: the crop's markers and the
            # legend symbols
            Fp = np.zeros(E.shape[:2], bool)
            Hp = np.zeros(E.shape[:2], bool)
            h_, w_ = F.shape
            Fp[ey:ey + h_, :w_] = F
            Hp[ey:ey + h_, :w_] = Hq
            Cp = []
            for (x0, y0, x1, y1), pm, ph, pc in protos:
                Fp[y0:y1, x0:x1] |= pm
                Hp[y0:y1, x0:x1] |= ph
                Cp.append(pc)
            Call = np.vstack([C + [0, ey], np.array(Cp)])
            D = _shape_dist(Fp.astype(np.float32), Hp, Call, rm)[:len(C), len(C):]
            lab = np.argmin(D, axis=1)
            groups = [C[lab == k] for k in range(len(protos)) if (lab == k).any()]
        elif not protos and len(C) >= 8:
            D = _shape_dist(np.maximum(A, holes.astype(A.dtype)), Hq, C, rm)
            # shape prototypes from markers standing clear of the others:
            # overlapping markers share distorted outlines and would cluster
            # among themselves
            dc = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1])
            np.fill_diagonal(dc, np.inf)
            clear = dc.min(1) > 2.2 * rm
            lab = np.zeros(len(C), int)
            if clear.sum() >= 8:
                lab[clear] = _shape_clusters(D[np.ix_(clear, clear)])
            else:
                lab = _shape_clusters(D)
            ids, counts = np.unique(lab[lab > 0], return_counts=True)
            big = [int(k) for k, m in zip(ids, counts) if m >= 3]
            if len(big) >= 2 and counts[np.isin(ids, big)].sum() >= 0.6 * max(clear.sum(), 1):
                for i in np.flatnonzero(~np.isin(lab, big)):
                    lab[i] = big[int(np.argmin([np.median(D[i, lab == k]) for k in big]))]
                groups = _merge_interleaved([C[lab == k] for k in big], rm)
        groups = [Q for P in groups for Q in _split_same_shape(P, rm)]
        found.append((L.color, groups, rm, [None] * len(groups)))

    def sat(c):
        return float(np.max(c) - np.min(c))
    # a marker another layer also found is one marker seen twice (a fill and
    # its outline, or a marker and a darker line through it): the more
    # saturated layer keeps it (the fill)
    out = []
    for k, (c, groups, rm, names) in enumerate(found):
        rivals = [] if hints is not None else [  # hinted series may overlap: keep both
            np.vstack(g) for j, (c2, g, _, _) in enumerate(found) if j != k and (sat(c2), j) > (sat(c), k)]
        R = np.vstack(rivals) if rivals else np.zeros((0, 2))
        for P, nm in zip(groups, names):
            if len(R):
                d = np.min(np.hypot(P[:, None, 0] - R[None, :, 0], P[:, None, 1] - R[None, :, 1]), axis=1)
                P = P[d > 0.8 * rm]
            if len(P) >= (1 if nm else 2):
                P = P[np.argsort(P[:, 0], kind="stable")]
                out.append(RawSeries("scatter", True, c, P + [xa, ya], name=nm))
    if hints is not None:
        order = {h["name"]: k for k, h in enumerate(hints)}
        out.sort(key=lambda s: order.get(s.name, len(order)))
        return out
    # very light grays are frames and grid remnants (r05a's faint pink
    # squares fall here too: the layer holds the red fit's dashes, not them)
    out = [s for s in out if not (sat(s.color) < 0.08 and float(np.mean(s.color)) > 0.78)]
    out = _recolour(out, I, bg, xa, ya, float(np.median([f[2] for f in found])) if found else 0.0)
    # a short series beside a longer one of the same colour is a piece split
    # off it; a short series of its own colour is data (a low dose with few
    # samples above the LLOQ)
    keep = []
    for s in out:
        same = [t for t in out if t is not s and np.abs(t.color - s.color).max() < 0.1]
        if len(s.pixels) <= 2 and same and max(len(t.pixels) for t in same) >= 2 * len(s.pixels):
            continue
        keep.append(s)
    return keep


def _split_crowded(A, blobs, C, typical, rm, thr=0.55):
    """Markers in blobs of several overlapping markers (stacked replicates,
    crowded first time points): peaks of the normalised correlation with a
    template averaged from this layer's single, isolated markers. Lines are
    gone (A is kept only inside the marker blobs), and hollow markers keep
    their rings, so a stack of rings shows one peak per ring. Blobs of one
    marker keep their centre."""
    if len(C) < 3 or rm < 2:
        return C
    lab, n = ndi.label(blobs, structure=np.ones((3, 3)))
    areas = ndi.sum(blobs, lab, index=np.arange(1, n + 1))
    h, w = blobs.shape
    ci = np.clip(C[:, 1].astype(int), 0, h - 1), np.clip(C[:, 0].astype(int), 0, w - 1)
    owner = lab[ci]
    k = np.where(owner > 0, areas[np.maximum(owner, 1) - 1] / max(typical, 1e-6), 0)
    dc = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1])
    np.fill_diagonal(dc, np.inf)
    single = (k > 0.7) & (k < 1.3) & (dc.min(1) > 3 * rm)
    if single.sum() < 2 or not (k >= 1.3).any():
        return C
    Az = (A * ndi.binary_dilation(blobs, structure=np.ones((3, 3)), iterations=2)).astype(np.float32)
    r = int(np.ceil(1.3 * rm))
    pad = np.pad(Az, r + 1)
    crops = []
    for x, y in C[single]:
        xi, yi = int(round(x)) + r + 1, int(round(y)) + r + 1
        crops.append(pad[yi - r:yi + r + 1, xi - r:xi + r + 1])
    T = np.mean(crops, axis=0).astype(np.float32)
    if T.std() < 1e-3:
        return C
    R = cv2.matchTemplate(pad, T, cv2.TM_CCOEFF_NORMED)  # R[y, x]: template centred at (x + r + 1 - (r + 1), ...)
    peaks = (R >= thr) & (R >= ndi.maximum_filter(R, size=max(3, int(0.9 * rm)) | 1))
    py, px = np.nonzero(peaks)
    # template centred on pixel (px + r, py + r) of pad = pixel (px - 1, py - 1) of Az
    P = np.column_stack([px - 1 + 0.5, py - 1 + 0.5]).astype(float)
    inside = (P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)
    P = P[inside]
    pl = lab[P[:, 1].astype(int), P[:, 0].astype(int)]
    out = [c for c, kk in zip(C, k) if kk < 1.3]
    for b in np.unique(owner[k >= 1.3]):
        Q = P[pl == b]
        if len(Q) <= int((owner == b).sum()):  # no more markers than the cover split found
            out.extend(C[(owner == b)])
            continue
        # greedy: strongest first, at least 0.9 rm apart
        sc = R[(Q[:, 1] - 0.5 + 1).astype(int), (Q[:, 0] - 0.5 + 1).astype(int)]
        kept = []
        for i in np.argsort(-sc):
            if all(np.hypot(*(Q[i] - Q[j])) >= 0.9 * rm for j in kept):
                kept.append(i)
        if len(kept) <= int((owner == b).sum()):
            out.extend(C[(owner == b)])
        else:
            out.extend(Q[kept])
    return np.array(out)


def _recolour(out: list[RawSeries], I, bg, xa, ya, rm: float) -> list[RawSeries]:
    """Each marker's colour from its own darkest ink (the core, not the
    blurred rim): a marker a lighter, greyer layer picked up (thin dark
    outlines of a blurred scan unmix as grey) moves to the series whose
    colour explains it clearly better, when that colour has one series."""
    if len(out) < 2 or rm < 1:
        return out
    cols = [s.color for s in out]
    by_col = {}
    for i, c in enumerate(cols):
        by_col.setdefault(tuple(np.round(c, 3)), []).append(i)
    h, w = I.shape[:2]
    r = max(1, int(round(rm)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    D = ink(I, bg)

    def resid(px, c):
        v = c - bg
        a = np.clip(((px - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.2)
        return float(np.abs(px - (bg + a[:, None] * v)).max(axis=1).mean())
    moves = []
    for i, s in enumerate(out):
        for j, (x, y) in enumerate(s.pixels):
            cx, cy = int(x - xa), int(y - ya)
            if not (r <= cx < w - r and r <= cy < h - r):
                continue
            sub = I[cy - r:cy + r + 1, cx - r:cx + r + 1][disk]
            d = D[cy - r:cy + r + 1, cx - r:cx + r + 1][disk]
            if (d > 0.3).sum() < 4:
                continue
            core = sub[d >= np.percentile(d[d > 0.3], 70)]
            fits = {k: resid(core, np.array(k)) for k in by_col}
            own = fits[tuple(np.round(s.color, 3))]
            best = min(fits, key=fits.get)
            if fits[best] < RECOLOUR_F * own and len(by_col[best]) == 1 and by_col[best][0] != i:
                moves.append((i, j, by_col[best][0]))
    if not moves:
        return out
    pts = [list(map(tuple, s.pixels)) for s in out]
    drop = [set() for _ in out]
    for i, j, t in moves:
        drop[i].add(j)
        pts[t].append(tuple(out[i].pixels[j]))
    new = []
    for i, s in enumerate(out):
        P = np.array([p for k, p in enumerate(pts[i]) if k not in drop[i]])
        if len(P) >= 2:
            P = P[np.argsort(P[:, 0], kind="stable")]
            new.append(RawSeries(s.kind, s.markers, s.color, P))
    return new


def _unmix(Isub: np.ndarray, bg, c) -> np.ndarray:
    """Pixels explained as colour c over the background at alpha > 0.35."""
    v = c - bg
    a = np.clip(((Isub - bg) @ v) / max(float(v @ v), 1e-9), 0, 1.3)
    res = np.abs(Isub - (bg + a[..., None] * v)).max(axis=-1)
    return (res < 0.12) & (a > 0.35)


def _legend_protos(I, bg, L, handles, r_open, rm, layers, any_layer=False):
    """Legend symbols drawn in layer L's colour: [(box, filled mask, holes,
    centre)] with the symbol's pixels in its handle box (crop coords). The
    legend is masked out of the layers, so its pixels are unmixed here. A
    handle that is only a line sample has no symbol."""
    out = []
    for x0, y0, x1, y1 in handles:
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        sub = I[y0:y1, x0:x1]
        own = {id(L2): _unmix(sub, bg, L2.color) for L2 in layers}
        m = own[id(L)]
        if m.sum() < (0.2 if any_layer else 0.3) * np.pi * rm * rm:
            continue
        # the symbol belongs to the layer that colours most of it
        if not any_layer and max(int(v.sum()) for v in own.values()) > m.sum() and float(np.max(L.color) - np.min(L.color)) < 0.25:
            continue
        D = ink(sub, bg) > 0.35
        m = m | (D & ndi.binary_dilation(m, structure=np.ones((3, 3)), iterations=2))
        h = _fill_small_holes(m, 4 * rm * rm + 30)
        F = m | h
        b = ndi.binary_opening(F, structure=_disk(r_open))
        h = F & ~ndi.binary_opening(m, structure=_disk(r_open))  # hollowness as for the data markers
        lab, n = ndi.label(b, structure=np.ones((3, 3)))
        if n == 0:
            continue
        sizes = ndi.sum(b, lab, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < (0.25 if any_layer else 0.4) * np.pi * rm * rm or sizes[k - 1] > 3 * np.pi * rm * rm:
            continue
        sl = ndi.find_objects(lab)[k - 1]
        cx, cy = _subpixel_center((lab[sl] == k).astype(np.float32))
        keep = ndi.binary_dilation(lab == k, structure=_disk(r_open + 1))
        out.append(((x0, y0, x1, y1), F & keep, h & keep, (x0 + sl[1].start + cx, y0 + sl[0].start + cy)))
    return out


SPLIT_CROWDED = True
RECOLOUR_F = 0.9  # recolour a marker when another colour fits its core this much better
THICK_F = 0.95  # blob thickness vs the figure's markers (r05a: 0.75 keeps dashes, 1.0 drops small markers)
DEBUG = None  # set to a list to collect per-layer (colour, filled mask, blobs)
LINK_INK = 0.3  # measured: fit-style chains 0.09-0.16, drawn links >= 0.40


def _link_ink(series: list[RawSeries], mask: np.ndarray, xa: int, ya: int) -> float:
    """Share of the straight links between consecutive markers of chained
    series that are drawn (ink under >= 90% of the link's middle). A line
    drawn through the markers covers its links; a fit line beside the
    markers only roughly follows them."""
    near = mask
    h, w = mask.shape
    hit = tot = 0
    for r in series:
        if not r.markers or r.kind != "line" or len(r.pixels) < 2:
            continue
        P = r.pixels - [xa, ya]
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            if L < 4:
                continue
            t = np.linspace(0, 1, int(L) + 1)
            Q = a + t[:, None] * (b - a)
            Q = Q[(t * L > 0.35 * L) & (t * L < 0.65 * L)]  # the middle of the link, clear of both markers
            xi, yi = np.clip(Q[:, 0].astype(int), 0, w - 1), np.clip(Q[:, 1].astype(int), 0, h - 1)
            if len(Q):
                hit += float(near[yi, xi].mean() >= 0.9)
                tot += 1
    return hit / tot if tot else 0.0


def _layer_series(A, mask, color, cw, xa, ya, valid=None, clip=None, alpha=None) -> list[RawSeries]:
    """Split one colour layer into line / line-with-markers / scatter series."""
    out = []
    by_shape = _shape_series(A, mask, color, cw, xa, ya, clip, alpha)
    chained = _chain_series(A, mask, color, cw, xa, ya, valid, clip, alpha)
    if by_shape is not None:
        # markers joined by lines link into one chain per series; when the
        # lines are fits beside the markers the chains fragment: more chains
        # than marker shapes
        if chained is None or _link_ink(chained, mask, xa, ya) < LINK_INK:
            return by_shape
        # chains broken up at crossings and crowded points: more marker
        # chains than marker shapes. The shapes are the series.
        if sum(1 for r in chained if r.markers) > len(by_shape):
            return by_shape
    if chained is not None:
        return chained
    lab, line_ids, other_ids = _classify(mask, cw)
    if line_ids and other_ids:
        # a "line" piece as thick as the layer's standalone markers is a chain
        # of overlapping markers
        objs = ndi.find_objects(lab)
        msize = np.median([np.sqrt((lab[objs[k - 1]] == k).sum()) for k in other_ids])
        chains = []
        for k in line_ids:
            sub = lab[objs[k - 1]] == k
            dt = ndi.distance_transform_edt(np.pad(sub, 1))
            ridge = dt >= ndi.maximum_filter(dt, size=3) - 1e-6
            v = dt[ridge & (dt > 0)]
            # narrowest typical width: a line between markers is thin, while
            # overlapping markers stay wide even at their necks
            thin_w = 2 * np.percentile(v, 20) if v.size else 0
            if msize >= 4 and len(other_ids) >= 3 and thin_w >= 0.5 * msize:
                chains.append(k)
        line_ids = [k for k in line_ids if k not in chains]
        other_ids = other_ids + chains
    if not line_ids:
        centres, _ = find_markers(A, mask, pairs=True)  # every component is a marker
        if len(centres) >= 2:
            out.append(RawSeries("scatter", True, color, np.array(centres) + [xa, ya]))
        return out

    line_mask = np.isin(lab, line_ids)
    other = np.isin(lab, other_ids)
    # line width: first estimate is inflated by marker interiors; re-measure
    # on what remains after removing marker-sized blobs
    lw = _line_width(line_mask)
    b0 = ndi.binary_opening(line_mask, structure=_disk(int(np.ceil(lw / 2)) + 1))
    rest = line_mask & ~ndi.binary_dilation(b0, structure=np.ones((3, 3)))
    if rest.sum() > 20:
        lw = min(lw, _line_width(rest))
    r = int(np.ceil(lw / 2)) + 1
    blobs = ndi.binary_opening(line_mask, structure=_disk(r))  # markers sitting on lines
    trace_mask = line_mask & ~blobs
    tracks = trace_components(A, trace_mask, lw, max_gap=max(12, int(0.03 * cw)))
    tracks = [t for t in tracks if len(t) >= 3]
    tracks = link_tracks(tracks, lw, max_link=0.15 * cw)
    tracks = [t for t in tracks if len(t) >= 6 and (t[-1, 0] - t[0, 0]) >= 0.06 * cw]
    on_line, _ = find_markers(A, blobs) if blobs.any() else ([], 0)
    loose, _ = find_markers(A, other) if other.any() else ([], 0)
    C = np.array(list(on_line) + list(loose)) if (on_line or loose) else np.zeros((0, 2))

    # One series drawn as markers joined by a line: the traced line runs along
    # the polyline through the markers. Then the markers are the data.
    if len(C) >= 3 and tracks:
        V = C[np.argsort(C[:, 0])]
        T = np.vstack(tracks)
        inside = (T[:, 0] >= V[0, 0]) & (T[:, 0] <= V[-1, 0])
        if inside.mean() > 0.8:
            dev = np.abs(np.interp(T[inside, 0], V[:, 0], V[:, 1]) - T[inside, 1])
            # steep segments: allow vertical deviation proportional to local slope
            slope = np.abs(np.gradient(np.interp(T[inside, 0], V[:, 0], V[:, 1])))
            if np.mean(dev <= 2 * lw + 3 + 2 * slope) >= 0.85:
                out.append(RawSeries("line", True, color, V + [xa, ya]))
                return out
        # Observed markers and a model fit in one colour (real PK figures):
        # one line that does not run through the markers. The markers are one
        # series, the fit another.
        # (markers the blob step missed still show as bumps on a line drawn
        # through them: then it is a line with markers after all)
        bumps = bump_markers(tracks[0], line_mask | other, lw) if len(tracks) == 1 else np.zeros((0, 2))
        unexplained = sum(1 for b in bumps if np.min(np.hypot(*(C - b).T)) > max(4.0, 3 * lw))
        if len(tracks) == 1 and unexplained <= 1:
            return [RawSeries("scatter", True, color, V + [xa, ya]),
                    RawSeries("line", False, color, tracks[0] + [xa, ya])]

    used = np.zeros(len(C), bool)
    for t in tracks:
        on = []
        for i, (cx, cy) in enumerate(C):
            if used[i] or not (t[0, 0] - 3 <= cx <= t[-1, 0] + 3):
                continue
            if abs(np.interp(cx, t[:, 0], t[:, 1]) - cy) <= max(3.0, 2 * lw + 2):
                on.append(i)
        if len(on) >= 3 and (C[on, 0].max() - C[on, 0].min()) >= 0.6 * (t[-1, 0] - t[0, 0]):
            used[on] = True
            v = C[on]
            out.append(RawSeries("line", True, color, v[np.argsort(v[:, 0])] + [xa, ya]))
            continue
        # fallback: markers the blob step cannot isolate (hollow, x, +, or
        # barely wider than the line) show up as bumps in the line's thickness
        V = bump_markers(t, line_mask | other, lw)
        if len(V) >= 3 and (V[:, 0].max() - V[:, 0].min()) >= 0.6 * (t[-1, 0] - t[0, 0]):
            if len(C):
                d = np.min(np.linalg.norm(C[:, None] - V[None], axis=2), axis=1)
                used |= d <= max(4.0, 3 * lw)
            out.append(RawSeries("line", True, color, V + [xa, ya]))
        else:
            out.append(RawSeries("line", False, color, t + [xa, ya]))
    rest_c = C[~used]
    if len(rest_c) >= 2:
        out.append(RawSeries("scatter", True, color, rest_c + [xa, ya]))
    return out


def gap_dist(C: np.ndarray, tracks: list[np.ndarray], rm: float) -> np.ndarray:
    """Distance from each marker centre to the nearest line, bridging the gap
    the marker itself cut out of the line: the line on either side within a
    few marker radii, joined straight across."""
    d = np.full(len(C), np.inf)
    reach = 3 * rm + 4
    for t in tracks:
        t = t[np.argsort(t[:, 0], kind="stable")]
        for i, (cx, cy) in enumerate(C):
            L = t[(t[:, 0] < cx) & (t[:, 0] >= cx - reach)]
            R = t[(t[:, 0] > cx) & (t[:, 0] <= cx + reach)]
            if len(L) and len(R):
                a, b = L[-1], R[0]
            elif len(L) >= 2:
                a, b = L[-2 if len(L) < 4 else -4], L[-1]
            elif len(R) >= 2:
                a, b = R[0], R[1 if len(R) < 4 else 3]
            else:
                continue
            ab = b - a
            n = float(np.hypot(*ab))
            if n < 1e-6:
                continue
            q = np.array([cx, cy]) - a
            d[i] = min(d[i], abs(ab[0] * q[1] - ab[1] * q[0]) / n)  # distance to the infinite line
    return d


def markers_and_lines(A, mask, cw, clip=None):
    """Markers (blobs thicker than the line) and the lines left once they are
    removed: (centres, marker radius, line width, tracks, blobs, holes) or None."""
    holes = _fill_small_holes(mask, (0.04 * cw) ** 2 + 30)
    F = mask | holes
    Af = np.maximum(A, holes.astype(A.dtype))
    lw = _line_width(mask)
    tracks = []
    for _ in range(2):
        r = int(np.ceil(lw / 2)) + 1
        blobs = ndi.binary_opening(F, structure=_disk(r))
        rest = mask & ~ndi.binary_dilation(blobs, structure=np.ones((3, 3)))
        tracks = trace_components(A, rest, lw, max_gap=max(12, int(0.03 * cw)))
        tracks = [t for t in tracks if len(t) >= 6 and np.ptp(t[:, 0]) >= 0.03 * cw]
        tw = _track_width(mask, tracks)
        if tw <= 0 or abs(tw - lw) < 0.5:
            break
        lw = tw
    r = int(np.ceil(lw / 2)) + 1
    blobs = ndi.binary_opening(F, structure=_disk(r))
    if not blobs.any():
        return None
    centres, typical = find_markers(Af, blobs, min_rel=0.45, clip=clip)
    C = np.array(centres) if len(centres) else np.zeros((0, 2))
    rm = float(np.sqrt(typical / np.pi)) if typical else 0.0
    return C, rm, lw, tracks, blobs, holes


# --------------------------------------------------------------------------
# markers joined by lines: link markers into series by the ink between them
# --------------------------------------------------------------------------
def _fill_small_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
    """Holes the size of a hollow marker's interior (compact, small)."""
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    lab, n = ndi.label(holes)
    if n == 0:
        return holes
    sizes = ndi.sum(holes, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    for i, (sz, sl) in enumerate(zip(sizes, ndi.find_objects(lab))):
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        keep[i + 1] = sz <= max_area and max(hh, ww) <= 2.0 * min(hh, ww) + 2
    return keep[lab]


def _marker_shape(F: np.ndarray, holes: np.ndarray, c, rm: float) -> np.ndarray:
    """Shape descriptor of the marker at centre c: fill ratio of its box,
    hollowness, vertical centroid offset (triangle up vs down), log size."""
    h, w = F.shape
    R = int(np.ceil(rm + 2))
    x0, x1 = max(0, int(c[0]) - R), min(w, int(c[0]) + R + 1)
    y0, y1 = max(0, int(c[1]) - R), min(h, int(c[1]) + R + 1)
    sub = F[y0:y1, x0:x1]
    if not sub.any():
        return np.zeros(4)
    lab, _ = ndi.label(sub)
    k = lab[min(int(c[1]) - y0, sub.shape[0] - 1), min(int(c[0]) - x0, sub.shape[1] - 1)]
    blob = lab == k if k else sub
    ys, xs = np.nonzero(blob)
    bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
    fill = len(ys) / (bh * bw)
    hollow = holes[y0:y1, x0:x1][blob].mean()
    off = (ys.mean() - (ys.min() + ys.max()) / 2) / bh
    return np.array([fill, hollow, 4 * off, 0.5 * np.log(len(ys))])


def link_markers(C: np.ndarray, M: np.ndarray, rm: float, shapes: np.ndarray | None = None,
                 min_cov: float = 0.15, F: np.ndarray | None = None,
                 V: np.ndarray | None = None, V0: np.ndarray | None = None,
                 lw: float = 2.0) -> list[np.ndarray]:
    """Chains of markers joined by straight inked segments.

    A line-with-markers series draws straight segments between consecutive
    markers, so the share of the segment between two markers that is inked
    (outside the markers themselves) says whether they are neighbours in one
    series. Coverage is judged where a line would be visible (V: outside
    markers and error-bar strips); markers so close that nothing between them
    is visible are judged on the filled ink F along the whole segment
    (touching markers joined by their line). Each marker gets at most one
    successor and one predecessor; the
    assignment maximises total coverage, less a penalty for shape disagreement
    (one series uses one marker shape); a path through a middle marker beats a
    link skipping it (two well-covered links outweigh one). Returns index arrays.
    """
    n = len(C)
    if n < 2:
        return [[i] for i in range(n)]
    order = np.argsort(C[:, 0])
    C = C[order]
    Md = ndi.binary_dilation(M, structure=np.ones((3, 3)))
    Md0 = ndi.binary_dilation(F & V0, structure=np.ones((3, 3))) if (V0 is not None and F is not None) else None
    h, w = M.shape
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dx = C[j, 0] - C[i, 0]
            if dx < max(0.5, 0.3 * rm):  # stacked markers (same time point) are never neighbours
                continue
            if dx > 0.5 * w:
                break
            d = C[j] - C[i]
            L = float(np.hypot(*d))
            ts = np.linspace(0, 1, max(3, int(L) + 1))
            q = C[i] + ts[:, None] * d
            xi = np.clip(q[:, 0].astype(int), 0, w - 1)
            yi = np.clip(q[:, 1].astype(int), 0, h - 1)
            vis = (ts * L > rm + 1) & ((1 - ts) * L > rm + 1)
            if V is not None:
                vis &= V[yi, xi]
            vis0 = None
            if vis.sum() < 3 and V0 is not None and dx >= lw + 1.5:
                # steep segment inside the error-bar strips: bars sit exactly at
                # the markers' x, so the segment's middle is still telling
                mid = (q[:, 0] > C[i, 0] + lw / 2 + 0.5) & (q[:, 0] < C[j, 0] - lw / 2 - 0.5)
                vis0 = mid & (ts * L > rm + 1) & ((1 - ts) * L > rm + 1) & V0[yi, xi]
            if vis.sum() >= 3:
                cov = float(Md[yi[vis], xi[vis]].mean())
            elif vis0 is not None and vis0.sum() >= 3:
                cov = float(Md0[yi[vis0], xi[vis0]].mean())
            elif F is not None:  # nothing visible between them: are they joined by ink?
                cov = float(F[yi, xi].mean()) if L <= 3 * rm + 4 else 0.0
            else:
                continue
            if cov < min_cov:
                continue
            wgt = cov
            if shapes is not None:
                sd = float(np.abs(shapes[order[i]] - shapes[order[j]]).sum())
                wgt -= 0.3 * min(sd, 1.5)
            W[i, j] = max(wgt, 0.02)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-W)
    nxt = {i: j for i, j in zip(r, c) if W[i, j] > 0}
    has_prev = set(nxt.values())
    chains = []
    for i in range(n):
        if i in has_prev:
            continue
        ch = [i]
        while ch[-1] in nxt:
            ch.append(nxt[ch[-1]])
        chains.append(order[ch])
    return chains


def extend_back(chain: np.ndarray, A: np.ndarray, rm: float, taken: np.ndarray,
                thr: float = 0.8) -> np.ndarray:
    """Recover a chain's first markers hidden in a crowded cluster (early time
    points of a PK profile overlap each other).

    The chain's own isolated markers give its template; stepping back from
    the first marker, the best template match up to ~3 marker radii to the
    left is taken while it matches well and is not another chain's marker."""
    h, w = A.shape
    R = int(np.ceil(rm)) + 2
    # template: the chain marker with the most room around it
    best, room = None, -1.0
    for k, (x, y) in enumerate(chain):
        d = np.min(np.linalg.norm(np.delete(chain, k, axis=0) - (x, y), axis=1)) if len(chain) > 1 else 99
        if R <= x < w - R and R <= y < h - R and d > room:
            best, room = k, d
    if best is None or room < 2.5 * rm:
        return chain
    tx, ty = chain[best]
    T = A[int(ty) - R:int(ty) + R + 1, int(tx) - R:int(tx) + R + 1].astype(np.float32)
    fx, fy = tx - int(tx), ty - int(ty)  # sub-pixel offset of the centre inside the template
    pts = [tuple(p) for p in chain]
    for _ in range(6):
        sx, sy = pts[0]
        x0, x1 = int(max(0, sx - 3 * rm - R - 1)), int(sx + R)
        y0, y1 = int(max(0, sy - 3 * rm - R)), int(min(h, sy + 3 * rm + R + 1))
        region = A[y0:y1, x0:x1].astype(np.float32)
        if region.shape[0] <= T.shape[0] or region.shape[1] <= T.shape[1]:
            break
        res = cv2.matchTemplate(region, T, cv2.TM_CCORR_NORMED)
        peak = res >= ndi.maximum_filter(res, size=3) - 1e-6  # distinct markers only, not the slope of one
        res = np.where(peak, res, -1)
        cy, cx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
        px = x0 + cx + R + fx
        py = y0 + cy + R + fy
        # a new marker, not the same one or the line beside it: at least a
        # marker radius away
        dd = np.hypot(px - sx, py - sy)
        ok = (px <= sx - 0.75) & (dd >= rm) & (dd <= 3 * rm + 1)
        if len(taken):
            dt = np.min(np.hypot(px[..., None] - taken[:, 0], py[..., None] - taken[:, 1]), axis=-1)
            ok &= dt > 0.5 * rm
        res = np.where(ok, res, -1)
        k = int(np.argmax(res))
        if res.flat[k] < thr:
            break
        pts.insert(0, (float(px.flat[k]), float(py.flat[k])))
    return np.array(pts)


def error_bars(A: np.ndarray, B: np.ndarray, P: np.ndarray, rm: float, lw: float,
               stem: bool = False) -> np.ndarray:
    """Vertical error-bar ends at each marker centre in P (crop coords).

    From the marker's edge, walk up (and down) a narrow strip at the marker's
    x while ink continues (faint ink counts: bars are often thinner than the
    lines); the first gap ends the bar (its cap, if any, is the last inked
    row). A bar shorter than a quarter marker radius is none.
    stem=True (fit lines beside the markers): the bar must also be a thin
    stem, not a line passing just above or below the marker.
    Returns (n, 2): top y, bottom y; nan where no bar."""
    h, w = A.shape
    half = max(1, int(np.ceil(lw / 2)))
    out = np.full((len(P), 2), np.nan)
    for k, (cx, cy) in enumerate(P):
        c0, c1 = int(np.floor(cx)) - half, int(np.floor(cx)) + half + 1
        if c0 < 0 or c1 > w:
            continue
        col = (A[:, c0:c1] > 0.15).any(axis=1)
        body = B[:, c0:c1].any(axis=1)  # the marker itself (opened blobs), not its bar
        for side, step in ((0, -1), (1, 1)):
            y = int(np.clip(cy, 0, h - 1))
            while 0 <= y + step < h and body[y + step] and abs(y + step - cy) <= 1.5 * rm:
                y += step  # leave the marker
            edge = y
            gap = 0
            end = y
            while 0 <= y + step < h and gap <= 1:
                y += step
                if col[y]:
                    end, gap = y, 0
                else:
                    gap += 1
            if abs(end - edge) >= max(2, 0.25 * rm) and (not stem or _stem(A, cx, edge, end, max(2 * lw + 2, rm))):
                out[k, side] = end + (0.0 if step < 0 else 1.0)
    return out


def _stem(A: np.ndarray, cx: float, edge: int, end: int, max_w: float) -> bool:
    """An error bar is a thin vertical stem (its cap aside); a line crossing
    the marker's column is wide in its rows."""
    h, w = A.shape
    x = int(np.clip(np.floor(cx), 0, w - 1))
    lo, hi = sorted((edge, end))
    rows = list(range(lo + 1, hi + 1)) if end > edge else list(range(lo, hi))
    if end > edge:
        rows = rows[:-3] if len(rows) > 4 else rows  # the cap
    else:
        rows = rows[3:] if len(rows) > 4 else rows
    narrow = 0
    for y in rows:
        ink = A[y] > 0.15
        if not ink[x]:
            narrow += 1  # stem off by a pixel; gaps were bridged
            continue
        a = b = x
        while a > 0 and ink[a - 1]:
            a -= 1
        while b < w - 1 and ink[b + 1]:
            b += 1
        narrow += (b - a + 1) <= max_w
    return narrow >= max(1, 0.5 * len(rows))


def _polyline_dist(points: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """Distance from each point to the nearest of several polylines."""
    from scipy.spatial import cKDTree
    dense = []
    for P in polys:
        for a, b in zip(P[:-1], P[1:]):
            k = max(2, int(np.hypot(*(b - a))) + 1)
            dense.append(a + np.linspace(0, 1, k)[:, None] * (b - a))
    if not dense:
        return np.full(len(points), np.inf)
    d, _ = cKDTree(np.vstack(dense)).query(points)
    return d


def _track_width(mask: np.ndarray, tracks: list[np.ndarray]) -> float:
    """Median stroke width along traced lines: the column run through each
    track point, foreshortened by the local slope."""
    h, w = mask.shape
    ws = []
    for t in tracks:
        if len(t) < 5:
            continue
        sl = np.gradient(t[:, 1], t[:, 0] + 1e-9 * np.arange(len(t)))
        for (x, y), s in zip(t[::2], sl[::2]):
            xi, yi = int(x), int(np.clip(y, 0, h - 1))
            if not (0 <= xi < w) or not mask[yi, xi] or abs(s) > 1.5:
                continue
            col = mask[:, xi]
            a = yi
            while a > 0 and col[a - 1]:
                a -= 1
            b = yi
            while b < h - 1 and col[b + 1]:
                b += 1
            ws.append((b - a + 1) / np.sqrt(1 + s * s))
    return float(np.median(ws)) if len(ws) >= 10 else 0.0


def _chain_series(A, mask, color, cw, xa, ya, valid=None, clip=None, alpha=None):
    """Line-with-markers series by linking markers; None if it does not
    explain the layer (then the track-based path is used).

    Self-contained: the line width comes from the traced lines between the
    markers (the whole-layer estimate is pulled down by thin error bars and
    up by marker interiors)."""
    h, w = mask.shape
    holes = _fill_small_holes(mask, (0.04 * cw) ** 2 + 30)
    F = mask | holes
    Af = np.maximum(A, holes.astype(A.dtype))
    lw = _line_width(mask)
    tracks = []
    for _ in range(2):
        r = int(np.ceil(lw / 2)) + 1
        blobs = ndi.binary_opening(F, structure=_disk(r))
        rest = mask & ~ndi.binary_dilation(blobs, structure=np.ones((3, 3)))
        tracks = trace_components(A, rest, lw, max_gap=max(12, int(0.03 * cw)))
        tracks = [t for t in tracks if len(t) >= 6 and np.ptp(t[:, 0]) >= 0.03 * cw]
        tw = _track_width(mask, tracks)
        if tw <= 0 or abs(tw - lw) < 0.5:
            break
        lw = tw
    r = int(np.ceil(lw / 2)) + 1
    blobs = ndi.binary_opening(F, structure=_disk(r))
    if not blobs.any():
        return None
    centres, typical = find_markers(Af, blobs, min_rel=0.45, clip=clip)  # dots of dotted lines are smaller
    if len(centres) < 4:
        return None
    C = np.array(centres)
    rm = float(np.sqrt(typical / np.pi))
    if rm < lw:  # "markers" no thicker than the line: not a marker plot
        return None
    shapes = np.array([_marker_shape(blobs, holes, c, rm) for c in C])
    # Error bars are vertical strokes through the markers: blank a strip at
    # each marker's x so links cannot follow them (a data link leaves that
    # strip within a few pixels, so it loses little).
    V = ~ndi.binary_dilation(blobs, structure=np.ones((3, 3)))
    if valid is not None:  # under the legend nothing can be seen: neither for nor against a link
        V &= ndi.binary_erosion(valid, iterations=2, border_value=1)
    half = lw / 2 + 1.5
    for cx in C[:, 0]:
        V[:, max(0, int(np.floor(cx - half))):min(w, int(np.ceil(cx + half)))] = False
    V0 = ~ndi.binary_dilation(blobs, structure=np.ones((3, 3)))
    chains = link_markers(C, mask & V, rm, shapes, F=F, V=V, V0=V0, lw=lw)
    linked = [ch for ch in chains if len(ch) >= 2]
    n_linked = sum(len(ch) for ch in linked)
    if not linked or n_linked < 0.6 * len(C):
        return None
    polys = [C[ch] for ch in linked]
    # a scatter layer links touching markers but has no line ink between
    # them: the ink outside the markers must be a fair share of what lines of
    # this width along the links would leave (dashed and dotted lines too)
    links = np.array([float(np.hypot(*(P[i + 1] - P[i]))) for P in polys for i in range(len(P) - 1)])
    if np.median(links) < 2.5 * rm and float((mask & V0).sum()) < 0.15 * float(mask.sum()):
        return None  # touching markers and hardly any ink outside them: a crowded scatter
    vis = float(np.maximum(links - 2 * rm, 0).sum())
    if vis > 0 and float((mask & V0).sum()) < 0.25 * max(lw, 1.0) * vis:
        return None
    # the chains must explain the visible line ink (outside markers and
    # error-bar strips)
    ys, xs = np.nonzero(mask & V)
    if len(xs):
        d = _polyline_dist(np.column_stack([xs + 0.5, ys + 0.5]), polys)
        if np.mean(d <= 2 * lw + 3) < 0.7:
            return None
    # early markers hidden in crowded clusters
    taken = np.vstack(polys)
    ext = []
    for P in polys:
        others = np.vstack([Q for Q in polys if Q is not P]) if len(polys) > 1 else np.zeros((0, 2))
        E = extend_back(P, Af, rm, others) if len(P) >= 3 else P
        ext.append(E)
    polys = ext
    out = []
    L_alpha = alpha if alpha is not None else A
    for P in polys:
        E = error_bars(L_alpha, blobs, P, rm, lw)
        out.append(RawSeries("line", True, color, P + [xa, ya],
                             yerr_px=(E + ya) if np.isfinite(E).any() else None))
    for t in tracks:  # plain lines the markers do not account for (mixed figures)
        far = _polyline_dist(t, polys) > 2 * lw + 3
        if far.mean() > 0.8 and np.ptp(t[:, 0]) >= 0.15 * cw:
            out.append(RawSeries("line", False, color, t + [xa, ya]))
    rest = np.array([C[ch[0]] for ch in chains if len(ch) == 1])
    if len(rest) >= 3 and len(rest) > 0.3 * len(C):
        out.append(RawSeries("scatter", True, color, rest + [xa, ya]))
    return out


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r
