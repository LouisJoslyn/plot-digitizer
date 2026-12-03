"""Tick-label reading and axis calibration.

1. Segment: in the strip next to each axis (below the x-axis, left of the
   y-axis), connected components of ink are grouped into the text line
   nearest the axis (the tick labels; the axis title lies further out), then
   split into individual labels.
2. Read: each label is split into main text and superscript by geometry
   (smaller glyphs raised above the main baseline) so "10^2" is not read as
   "102". Crops are upscaled and batch-recognised with RapidOCR.
3. Parse: "1.5", "-20", "10^3", "2x10^3" -> float.
4. Locate: each label is matched to the nearest detected tick; with no tick
   nearby (styles without tick marks) the label centre is used instead.
5. Fit: RANSAC over linear and log models on (pixel, value) pairs. Tick
   values form a regular progression, so a misread label is an outlier.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations

import cv2
from scipy import ndimage as ndi
import numpy as np

from .axes import PlotArea, Tick
from .calibration import AxisCal
from .image import ink

_ENGINE = None
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def engine():
    global _ENGINE
    if _ENGINE is None:
        import os
        from rapidocr_onnxruntime import RapidOCR
        th = int(os.environ.get("PLOTDIG_OCR_THREADS", "-1"))  # 1 in parallel batch runs
        kw = dict(intra_op_num_threads=th, inter_op_num_threads=1) if th > 0 else {}
        # Recognition model: RapidOCR's bundled Chinese+Latin PP-OCRv4 model by
        # default. PLOTDIG_OCR_MODEL=en uses the English/digits model
        # (tools/fetch_models.sh); measured 2026-12-03 it calibrates fewer axes
        # (synth_v1 92.0% vs 94.2%): it drops small minus signs and decimal
        # points, which matter more than the occasional CJK misread.
        en = MODELS_DIR / "en_PP-OCRv4_rec_mobile.onnx"
        if os.environ.get("PLOTDIG_OCR_MODEL", "ch") == "en" and en.exists():
            kw["rec_model_path"] = str(en)
        _ENGINE = _setup(RapidOCR(**kw))
    return _ENGINE


_EN_ENGINE = None


def en_engine():
    """English/digits recognizer, the fallback for labels the default model
    reads as CJK glyphs (small, crowded labels on real figures). None if the
    model was not fetched."""
    global _EN_ENGINE
    en = MODELS_DIR / "en_PP-OCRv4_rec_mobile.onnx"
    if _EN_ENGINE is None and en.exists():
        engine()  # shares the thread settings
        import os
        from rapidocr_onnxruntime import RapidOCR
        th = int(os.environ.get("PLOTDIG_OCR_THREADS", "-1"))
        kw = dict(intra_op_num_threads=th, inter_op_num_threads=1) if th > 0 else {}
        _EN_ENGINE = _setup(RapidOCR(rec_model_path=str(en), **kw))
    return _EN_ENGINE


def _setup(eng):
    # Tick labels are short. RapidOCR pads every crop to >= 320 px wide
    # (6.7:1), wasting ~80% of the compute; the model takes any width.
    # A modest minimum keeps single-digit labels readable.
    eng.text_rec.rec_image_shape = [3, 48, 80]
    eng.text_rec.rec_batch_num = 6
    return eng


@dataclass
class Label:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (pixel indices, exclusive end)
    main_box: tuple[int, int, int, int]
    sup_box: tuple[int, int, int, int] | None
    text: str = ""
    sup: str = ""
    score: float = 0.0
    value: float | None = None
    log_hint: bool = False  # written as a power of ten
    pos: float | None = None  # pixel position on the axis
    pos_source: str = ""  # "tick" | "label"
    main_ids: list | None = None  # component ids in the strip's id map
    sup_ids: list | None = None
    strip: tuple | None = None  # (id map, x offset, y offset) shared by labels of one axis
    dot_at: int | None = None  # glyph index of a likely invisible decimal point
    n_main: int = 0
    cands: list | None = None  # candidate positions [(pos, source, tick length)]

    @property
    def cx(self):
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self):
        return 0.5 * (self.main_box[1] + self.main_box[3])


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------
def _components(mask: np.ndarray, ox: int, oy: int, min_area: int = 2):
    """Connected components as (x0, y0, x1, y1, id) in image coords, plus the id map."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            comps.append((x + ox, y + oy, x + w + ox, y + h + oy, i))
    return comps, lab


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _cluster_1d(items, lo, hi, gap):
    """Group items whose [lo, hi] intervals overlap or are within gap."""
    items = sorted(items, key=lo)
    groups, cur, end = [], [], -1e9
    for it in items:
        if cur and lo(it) > end + gap:
            groups.append(cur)
            cur, end = [], -1e9
        cur.append(it)
        end = max(end, hi(it))
    if cur:
        groups.append(cur)
    return groups


def _title_like(col, hs) -> bool:
    """A rotated axis title: >= 3 glyphs stacked with small gaps over a long span."""
    if len(col) < 3:
        return False
    ys = sorted(col, key=lambda c: c[1])
    gaps = np.array([b[1] - a[3] for a, b in zip(ys[:-1], ys[1:])])
    span = ys[-1][3] - ys[0][1]
    # rotated letters are wider than tall; upright digits are taller than wide
    aspect = np.median([(c[2] - c[0]) / max(1, c[3] - c[1]) for c in col])
    return bool(np.median(gaps) < 0.5 * hs and span > 2.5 * hs and aspect > 0.9)


def _split_label(comps) -> Label:
    x0 = min(c[0] for c in comps)
    y0 = min(c[1] for c in comps)
    x1 = max(c[2] for c in comps)
    y1 = max(c[3] for c in comps)
    hs = np.array([c[3] - c[1] for c in comps])
    big = hs >= 0.75 * hs.max()
    base_bottom = max(c[3] for c, b in zip(comps, big) if b)
    main_h = hs.max()
    main, sup = [], []
    for c, b in zip(comps, big):
        raised = (base_bottom - c[3]) > 0.3 * main_h  # bottom well above the baseline
        small = (c[3] - c[1]) < 0.8 * main_h
        (sup if raised and small else main).append(c)
    # a superscript must sit to the right of the main text
    if sup and main and min(c[0] for c in sup) < max(c[2] for c in main) - 1:
        main, sup = comps, []
    mb = (min(c[0] for c in main), min(c[1] for c in main), max(c[2] for c in main), max(c[3] for c in main))
    sb = (min(c[0] for c in sup), min(c[1] for c in sup), max(c[2] for c in sup), max(c[3] for c in sup)) if sup else None
    # a gap between main glyphs much wider than usual is a decimal point too
    # faint to survive thresholding; remember where it is
    ms = sorted(main, key=lambda c: c[0])
    gaps = [b[0] - a[2] for a, b in zip(ms[:-1], ms[1:])]
    dot_at = None
    if len(gaps) >= 1:
        wide = [i for i, g in enumerate(gaps) if g >= max(3, 0.45 * main_h)]
        if len(wide) == 1:
            dot_at = wide[0] + 1  # number of glyphs before the gap
    return Label((x0, y0, x1, y1), mb, sb, main_ids=[c[4] for c in main], sup_ids=[c[4] for c in sup],
                 dot_at=dot_at, n_main=len(ms))


def find_labels(img: np.ndarray, area: PlotArea, axis: str) -> list[Label]:
    H, W = img.shape[:2]
    D = ink(img, area.fig_bg)
    if axis == "x":
        r0 = area.bottom.r1 + 1
        r1 = min(H, int(r0 + 0.2 * H))
        c0, c1 = max(0, int(area.x0 - 0.08 * W)), min(W, int(area.x1 + 0.08 * W))
    else:
        c1 = max(0, area.left.r0)
        c0 = max(0, int(c1 - 0.3 * W))
        r0, r1 = max(0, int(area.y0 - 0.05 * H)), min(H, int(area.y1 + 0.05 * H))
    if r1 - r0 < 3 or c1 - c0 < 3:
        return []
    comps, idmap = _components(D[r0:r1, c0:c1] > 0.3, c0, r0)
    # drop huge blobs, and strokes touching the axis side of the strip: tick
    # marks start at the axis, text never does
    def tick_like(c):  # a thin stroke starting at the axis: tick mark, not text
        w, h = c[2] - c[0], c[3] - c[1]
        if axis == "x":
            return c[1] <= r0 + 4 and w <= max(4, 0.4 * h)
        return c[2] >= c1 - 4 and h <= max(4, 0.4 * w)
    comps = [c for c in comps if (c[2] - c[0]) < 0.5 * W and (c[3] - c[1]) < 0.15 * H and not tick_like(c)]
    if not comps:
        return []
    # text height: upper quartile, so small glyphs (dots, minus signs) do not shrink it
    hs = float(np.percentile([c[3] - c[1] for c in comps], 75))

    if axis == "x":
        # text lines by vertical overlap; tick labels = the line nearest the axis
        lines = sorted(_cluster_1d(comps, lambda c: c[1], lambda c: c[3], gap=0.2 * hs),
                       key=lambda g: min(c[1] for c in g))
        groups = [_cluster_1d(ln, lambda c: c[0], lambda c: c[2], gap=0.8 * hs) for ln in lines]
    else:
        # Narrow glyph columns, walked from the axis outward. The rotated axis
        # title is a column of tightly stacked glyphs; tick-label glyphs repeat
        # at tick spacing with large vertical gaps. Keep columns up to the title,
        # then split them into label rows.
        cols = sorted(_cluster_1d(comps, lambda c: c[0], lambda c: c[2], gap=0.3 * hs),
                      key=lambda g: -max(c[2] for c in g))
        kept, left = [], None
        for col in cols:
            if left is not None and left - max(c[2] for c in col) > 2.0 * hs:
                break
            if _title_like(col, hs):
                break
            kept.extend(col)
            left = min(c[0] for c in col)
        rows = _cluster_1d(kept, lambda c: c[1], lambda c: c[3], gap=0.15 * hs) if kept else []
        groups = [rows] + [_cluster_1d(col, lambda c: c[1], lambda c: c[3], gap=0.15 * hs) for col in cols]
    # nearest line/column with at least two labels (a lone item is a title or
    # stray mark) and real glyphs (not just tick tips / dots)
    def texty(g):
        return len(g) >= 2 and max(c[3] - c[1] for lb in g for c in lb) >= 0.6 * hs
    labels = next((g for g in groups if texty(g)), groups[0])
    out = [_split_label(g) for g in labels]
    for lb in out:
        lb.strip = (idmap, c0, r0)
    return out


# --------------------------------------------------------------------------
# recognition
# --------------------------------------------------------------------------
def _crop(img_u8, box, target_h=40, pad=3, ids=None, strip=None, min_ratio=0.0):
    """Crop for OCR. With component ids, only those glyphs' pixels are kept
    (on white), so neighbouring glyphs (base vs exponent) cannot leak in."""
    x0, y0, x1, y1 = box
    H, W = img_u8.shape[:2]
    ya, yb, xa, xb = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
    c = img_u8[ya:yb, xa:xb].copy()
    if ids is not None and strip is not None:
        idmap, ox, oy = strip
        my0, mx0 = ya - oy, xa - ox
        m = idmap[max(0, my0):max(0, my0) + c.shape[0], max(0, mx0):max(0, mx0) + c.shape[1]]
        # blank out other glyphs only; faint unconnected pixels (a light
        # decimal point) stay
        other = np.zeros(c.shape[:2], bool)
        other[:m.shape[0], :m.shape[1]] = (m > 0) & ~np.isin(m, ids)
        own = np.zeros(c.shape[:2], bool)
        own[:m.shape[0], :m.shape[1]] = np.isin(m, ids)
        k = np.ones((3, 3), np.uint8)
        other = cv2.dilate(other.astype(np.uint8), k).astype(bool) & ~cv2.dilate(own.astype(np.uint8), k).astype(bool)
        c[other] = 255
    h = max(1, c.shape[0])
    s = max(1.0, target_h / h)
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    c = cv2.copyMakeBorder(c, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if min_ratio and c.shape[1] < min_ratio * c.shape[0]:  # widen tiny crops with white
        extra = int(min_ratio * c.shape[0]) - c.shape[1]
        c = cv2.copyMakeBorder(c, 0, 0, extra // 2, extra - extra // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return c


def read_labels(img: np.ndarray, labels: list[Label]) -> None:
    if not labels:
        return
    u8 = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    crops, idx = [], []
    for i, lb in enumerate(labels):
        crops.append(_crop(u8, lb.main_box, ids=lb.main_ids, strip=lb.strip))
        idx.append((i, "main"))
        if lb.sup_box:
            crops.append(_crop(u8, lb.sup_box, target_h=32, ids=lb.sup_ids, strip=lb.strip))
            idx.append((i, "sup"))
    # main texts with a small minimum width (fast); exponents are single tiny
    # glyphs that read better with the model's original width, and are few
    rec = engine().text_rec
    res = [("", 0.0)] * len(crops)
    for part, min_w in (("main", 80), ("sup", 320)):
        sel = [k for k, (_, pt) in enumerate(idx) if pt == part]
        if not sel:
            continue
        rec.rec_image_shape = [3, 48, min_w]
        out, _ = rec([crops[k] for k in sel])
        for k, r in zip(sel, out):
            res[k] = r
    # labels read as non-Latin glyphs: a second reading with the English model
    alien = [k for k, (i, pt) in enumerate(idx) if pt == "main" and _alien(res[k][0])]
    en = en_engine() if alien else None
    if en is not None:
        en.text_rec.rec_image_shape = [3, 48, 80]
        out, _ = en.text_rec([crops[k] for k in alien])
        for k, r in zip(alien, out):
            if parse_label(r[0])[0] is not None:
                res[k] = r
    for (i, part), (text, score) in zip(idx, res):
        lb = labels[i]
        if part == "main":
            lb.text, lb.score = text, float(score)
        else:
            lb.sup = text
    for lb in labels:
        t = lb.text.strip()
        # restore an invisible decimal point: digits only, one glyph per char, one wide gap
        if lb.dot_at and "." not in t and re.fullmatch(r"-?\d+", t) and len(t) == lb.n_main:
            t = t[:lb.dot_at] + "." + t[lb.dot_at:]
        lb.text = t
        lb.value, lb.log_hint = parse_label(t, lb.sup)
    # axis-level context: if most labels are powers of ten, "10d" is 10^d with
    # the exponent merged into the base, and a bare "10" lost its exponent
    hinted = [lb for lb in labels if lb.log_hint and lb.value is not None]
    if len(hinted) >= max(2, len(labels) // 2):
        for lb in labels:
            if lb.log_hint:
                continue
            t = lb.text.translate(_FIX).replace(" ", "")
            m = re.fullmatch(r"10(-?\d{1,2})", t)
            if m:
                lb.value, lb.log_hint = 10.0 ** int(m.group(1)), True
            elif t == "10":
                lb.value = None


def _alien(text: str) -> bool:
    """Contains a CJK or other non-Latin glyph (never part of a tick label)."""
    t = unicodedata.normalize("NFKC", text)
    return any(ord(c) >= 0x2E80 for c in t)


_FIX = str.maketrans({"−": "-", "–": "-", "—": "-", "一": "-", "~": "-", "O": "0", "o": "0", "D": "0",
                      "l": "1", "I": "1", "|": "1", "S": "5", "s": "5", "B": "8", ",": ".", "。": ".",
                      "·": ".", "X": "x", "×": "x", "*": "x"})
# exponents are tiny: round glyphs are zeros, dashes are minus signs
_FIX_SUP = str.maketrans({"。": "0", "°": "0", "o": "0", "O": "0", ".": "", "_": "-", "~": "-", "一": "-",
                          "−": "-", "–": "-", "l": "1", "I": "1", "|": "1", "'": "", "\"": ""})
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)"


def parse_label(text: str, sup: str = "") -> tuple[float | None, bool]:
    """Tick label text -> (value, written-as-power-of-ten)."""
    text = unicodedata.normalize("NFKC", text).strip()  # fullwidth digits: "88０"
    sup = unicodedata.normalize("NFKC", sup)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", text):  # thousands separators: 1,000 / 10,000
        text = text.replace(",", "")
    t = text.translate(_FIX).replace(" ", "")
    s = sup.strip().translate(_FIX_SUP).translate(_FIX).replace(" ", "")
    if sup.strip() and not s:  # an exponent was there but read as noise
        return None, True
    if s:
        t = t.rstrip(".")  # "10." : a speck between base and exponent
        if not re.fullmatch(r"[-+]?\d+", s):
            return None, True
        exp = int(s)
        m = re.fullmatch(rf"(?:({_NUM})x)?10", t)
        if m:
            coef = float(m.group(1)) if m.group(1) else 1.0
            return coef * 10.0 ** exp, True
        return None, True
    m = re.fullmatch(rf"(?:({_NUM})x)?10\^?([-+]?\d+)", t)  # "10^3" read inline
    if m and "^" in t:
        coef = float(m.group(1)) if m.group(1) else 1.0
        return coef * 10.0 ** int(m.group(2)), True
    m = re.fullmatch(rf"({_NUM})(?:e|E)([-+]?\d+)", t)  # 1e3
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2)), True
    if re.fullmatch(_NUM, t):
        return float(t), False
    return None, False


# --------------------------------------------------------------------------
# association and fitting
# --------------------------------------------------------------------------
def locate(labels: list[Label], ticks: list[Tick], axis: str) -> None:
    """Attach each label to its tick. Every tick within reach is kept as a
    candidate (fit_axis picks the mutually consistent set: inward ticks can be
    imitated by data touching the spine). The default position is the longest
    candidate (major ticks are longer than the minor ticks crowding them on
    log axes), then the nearest; without a tick, the label's own centre."""
    tp = np.array([t.pos for t in ticks]) if ticks else np.array([])
    tl = np.array([t.length for t in ticks]) if ticks else np.array([])
    for lb in labels:
        if axis == "x":
            c, reach = lb.cx, max(3.0, 0.2 * (lb.box[2] - lb.box[0]) + 2)
        else:
            c, reach = 0.5 * (lb.box[1] + lb.box[3]), max(3.0, 0.6 * (lb.box[3] - lb.box[1]))
        lb.cands = []
        if tp.size:
            near = np.flatnonzero(np.abs(tp - c) <= reach)
            near = sorted(near, key=lambda i: (-tl[i], abs(tp[i] - c)))
            lb.cands = [(float(tp[k]), "tick", float(tl[k])) for k in near]
        lb.cands.append((float(c), "label", 0.0))
        lb.pos, lb.pos_source = lb.cands[0][0], lb.cands[0][1]


@dataclass
class AxisFit:
    cal: AxisCal | None
    n_labels: int
    n_inliers: int
    rms_px: float
    labels: list[Label]


def _is_pow10(v: float) -> bool:
    return v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-6


def fit_axis(labels: list[Label], length_px: float) -> AxisFit:
    """RANSAC over label pairs, linear and log models, and each label's
    candidate positions. Score: inliers, then a scale prior, then residual."""
    lbs = [lb for lb in labels if lb.value is not None and lb.pos is not None]
    if len(lbs) < 2:
        return AxisFit(None, len(labels), 0, float("nan"), labels)
    V = np.array([lb.value for lb in lbs])
    cands = [lb.cands or [(lb.pos, lb.pos_source, 0.0)] for lb in lbs]
    # pos matrix: label x candidate (padded with nan)
    K = max(len(c) for c in cands)
    PC = np.full((len(lbs), K), np.nan)
    for i, c in enumerate(cands):
        PC[i, :len(c)] = [q[0] for q in c]
    # a tick close to the label's own centre (labels are centred on their tick):
    # separates major ticks from minor ticks one step away, which are just as
    # consistent on log axes (the minor pattern repeats every decade)
    # Cost: distance from the label centre; using the centre itself costs a
    # quarter label height (a tick nearer than that is preferred).
    DIST = np.zeros((len(lbs), K))
    for i, (lb, c) in enumerate(zip(lbs, cands)):
        centre = c[-1][0] if c[-1][1] == "label" else lb.pos
        hgt = lb.main_box[3] - lb.main_box[1] if lb.main_box else 10
        for k, q in enumerate(c):
            DIST[i, k] = abs(q[0] - centre) if q[1] == "tick" else 0.25 * hgt
    log_votes = sum(lb.log_hint for lb in lbs)
    pos_v = V[V > 0]
    # several distinct powers of ten (1, 10, 100 or 0.1, 1, 10) can only be a
    # log axis (a stray "0" is usually the other axis's corner label)
    pow10 = len(np.unique(pos_v)) >= 2 and all(_is_pow10(v) for v in pos_v) and (V <= 0).sum() <= 1
    log_prior = log_votes > len(lbs) / 2 or pow10
    tol = max(1.5, 0.004 * length_px)
    best = None
    for scale in ("linear", "log"):
        valid = V > 0 if scale == "log" else np.ones(len(V), bool)
        if valid.sum() < 2:
            continue
        T = np.where(valid, np.log10(np.where(valid, V, 1.0)), 0.0) if scale == "log" else V
        prior = (0.5 if scale == "log" else 0.0) if log_prior else (0.0 if scale == "log" else 0.1)
        idx = np.flatnonzero(valid)
        for i, j in combinations(idx, 2):
            if T[i] == T[j]:
                continue
            for a in range(len(cands[i])):
                for b in range(len(cands[j])):
                    Pi, Pj = PC[i, a], PC[j, b]
                    if abs(Pi - Pj) < 3:
                        continue
                    slope = (Pj - Pi) / (T[j] - T[i])
                    pred = Pi + (T - T[i]) * slope
                    R = np.abs(PC - pred[:, None])
                    R[~valid] = np.inf
                    R = np.where(np.isnan(R), np.inf, R)
                    ci = R.argmin(axis=1)
                    res = R[np.arange(len(lbs)), ci]
                    inl = res <= tol
                    # tick positions are exact; label centres are a fallback
                    n_tick = sum(1 for k in np.flatnonzero(inl) if cands[k][ci[k]][1] == "tick")
                    far = float(DIST[np.flatnonzero(inl), ci[inl]].sum())
                    key = (int(inl.sum()), prior, -round(far, 1), n_tick, -float(res[inl].sum()))
                    if best is None or key > best[0]:
                        best = (key, scale, inl, ci)
    if best is None:
        return AxisFit(None, len(labels), 0, float("nan"), labels)
    _, scale, inl, ci = best
    if inl.sum() < 2:
        return AxisFit(None, len(labels), int(inl.sum()), float("nan"), labels)
    for k, lb in enumerate(lbs):  # report the chosen positions
        if inl[k]:
            lb.pos, lb.pos_source = cands[k][ci[k]][0], cands[k][ci[k]][1]
    P = np.array([lb.pos for lb in lbs])
    cal = AxisCal.fit(P[inl], V[inl], scale)
    rms = float(np.sqrt(np.mean((cal.to_pixel(V[inl]) - P[inl]) ** 2)))
    return AxisFit(cal, len(labels), int(inl.sum()), rms, labels)


def _infer_exponents(labels: list[Label], axis: str) -> None:
    """Fill in unreadable exponents of "10^?" labels from their neighbours.

    Exponents are single tiny glyphs and the OCR sometimes returns noise. On
    an axis of equally spaced power-of-ten labels, each step is the same
    number of decades, so a missing exponent follows from the readable ones."""
    lbs = sorted(labels, key=lambda lb: lb.cx if axis == "x" else lb.cy)
    if len(lbs) < 2:
        return
    def base10(lb):
        return lb.text.translate(_FIX).replace(" ", "").rstrip(".") == "10"

    # a plain "10" lost its exponent when the axis is otherwise powers of ten,
    # or when another label also reads 10 (values never repeat on an axis)
    plain10 = [lb for lb in lbs if base10(lb) and not lb.log_hint]
    hinted = sum(lb.log_hint and lb.value is not None for lb in lbs)
    if plain10 and (len(plain10) >= 2 or hinted >= 1):
        for lb in plain10:
            lb.value = None
    # merged exponents ("104" for 10^4) once the axis is known to be decades
    if plain10 and len(plain10) + hinted >= max(2, len(lbs) // 2):
        for lb in lbs:
            m = re.fullmatch(r"10(-?\d)", lb.text.translate(_FIX).replace(" ", ""))
            if m and not lb.log_hint:
                lb.value, lb.log_hint = 10.0 ** int(m.group(1)), True
    unknown = [i for i, lb in enumerate(lbs) if lb.value is None and base10(lb)]
    known = [i for i, lb in enumerate(lbs) if lb.log_hint and lb.value is not None and _is_pow10(lb.value)]
    if not unknown or not known:
        return
    idx = sorted(unknown + known)
    c = np.array([lbs[i].cx if axis == "x" else lbs[i].cy for i in idx])
    gaps = np.diff(c)
    if len(gaps) and (gaps.min() <= 0 or gaps.max() > 1.2 * gaps.min()):
        return  # not one evenly spaced run of decade labels
    order = {i: r for r, i in enumerate(idx)}
    k = {i: round(np.log10(lbs[i].value)) for i in known}
    sign = 1 if axis == "x" else -1  # image y grows downward, values upward
    if len(known) >= 2:
        a, b = known[0], known[-1]
        step = (k[b] - k[a]) / max(order[b] - order[a], 1)
        if step == 0 or step != round(step):
            return
    else:
        step = sign
    a = known[0]
    for i in unknown:
        e = k[a] + step * (order[i] - order[a])
        lbs[i].value, lbs[i].log_hint = 10.0 ** e, True


def _read_missing_exponents(img: np.ndarray, labels: list[Label], bg: np.ndarray, x_limit: int | None = None) -> None:
    """A label read as a bare "10" (or "2x10") usually lost a superscript too
    faint for the ink threshold (tiny anti-aliased glyphs at 72-100 dpi), or
    taken for a tick mark. Look where an exponent sits, at a lower threshold,
    stretch its contrast and read it."""
    def norm(lb):
        return unicodedata.normalize("NFKC", lb.text or "").strip().translate(_FIX).replace(" ", "").rstrip(".")
    # only on an axis written in powers of ten: plain decades (0.1, 1, 10)
    # have no exponent to find
    for lb in labels:
        t = norm(lb)
        if not lb.sup and re.fullmatch(_NUM, t) and not re.fullmatch(r"10", t):
            return
    todo = []
    for lb in labels:
        t = norm(lb)
        if lb.sup or not re.fullmatch(rf"(?:{_NUM}x)?10", t):
            continue
        x0, y0, x1, y1 = lb.main_box
        h = y1 - y0
        wx0, wx1 = x1, int(x1 + 1.2 * h) + 1
        wy0, wy1 = max(0, int(y0 - 0.6 * h)), int(y0 + 0.55 * h) + 1
        if x_limit is not None:
            wx1 = min(wx1, x_limit)
        if wx1 > img.shape[1] or wy1 <= wy0 or wx1 - wx0 < 2:
            continue
        D = ink(img[wy0:wy1, wx0:wx1], bg)
        m = D > 0.1
        if m.sum() < 2:
            continue
        lab, n = ndi.label(m, structure=np.ones((3, 3)))
        objs = ndi.find_objects(lab)
        # glyphs: start within the window's left part, not the whole height
        keep = [i for i, sl in enumerate(objs) if sl[1].start <= 0.7 * (wx1 - wx0) and (sl[0].stop - sl[0].start) < 0.9 * h]
        if not keep:
            continue
        ys = [objs[i][0] for i in keep]
        xs = [objs[i][1] for i in keep]
        by0, by1 = min(a.start for a in ys), max(a.stop for a in ys)
        bx0, bx1 = min(a.start for a in xs), max(a.stop for a in xs)
        if by1 > 0.85 * (wy1 - wy0) + 1 and by0 > 0.3 * (wy1 - wy0):
            continue  # sits on the baseline: next label or noise, not an exponent
        sub = D[by0:by1, bx0:bx1] * np.isin(lab[by0:by1, bx0:bx1], [i + 1 for i in keep])
        g = 1.0 - np.clip(sub / max(float(sub.max()), 1e-6), 0, 1)  # stretch: faint glyph -> black
        c = (np.repeat(g[:, :, None], 3, axis=2) * 255).astype(np.uint8)
        sc = max(1.0, 32 / max(1, c.shape[0]))
        c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        c = cv2.copyMakeBorder(c, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        todo.append((lb, c, t))
    if not todo:
        return
    rec = engine().text_rec
    rec.rec_image_shape = [3, 48, 320]
    out, _ = rec([c for _, c, _ in todo])
    for (lb, _, t), (text, score) in zip(todo, out):
        v, hint = parse_label(t, text)
        if v is not None:
            lb.sup, lb.value, lb.log_hint = text, v, True


def _fix_exponent_signs(labels: list[Label], axis: str) -> None:
    """A superscript minus is one or two pixels and often lost: 10^-2 reads
    as 10^2. Pure powers of ten along an axis rise one step per equal
    distance; when the read exponents do not, flip the fewest signs that
    make them an evenly spaced, rising sequence."""
    from itertools import product
    pw = []
    for lb in labels:
        if lb.value is None or not lb.log_hint or lb.value <= 0:
            continue
        e = np.log10(lb.value)
        if abs(e - round(e)) > 1e-6:
            continue
        c = lb.cx if axis == "x" else -0.5 * (lb.main_box[1] + lb.main_box[3])  # value grows up the y axis
        pw.append((c, int(round(e)), lb))
    if len(pw) < 3:
        return
    pw.sort(key=lambda r: r[0])
    pos = np.array([r[0] for r in pw], float)
    E = np.array([r[1] for r in pw])

    def good(seq):
        d = np.diff(seq)
        if np.any(d <= 0):
            return False
        A = np.column_stack([pos, np.ones_like(pos)])
        coef, *_ = np.linalg.lstsq(A, seq.astype(float), rcond=None)
        return np.abs(A @ coef - seq).max() < 0.25
    if good(E):
        return
    best = None
    for signs in product((1, -1), repeat=len(E)):
        sg = np.array(signs)
        if np.any((sg < 0) & (E <= 0)):
            continue  # only positive readings can have lost a minus
        cand = E * sg
        if good(cand):
            flips = int((sg < 0).sum())
            if best is None or flips < best[0]:
                best = (flips, cand)
    if best is None or best[0] > len(E) // 2 + 1:
        return
    for (_, _, lb), e in zip(pw, best[1]):
        lb.value = 10.0 ** int(e)


def _infer_decimals(labels: list[Label]) -> None:
    """Tick labels of one axis share one format (matplotlib, most journals).
    When some labels clearly show d decimals, a label read as a bare integer
    with more than d digits lost its (faint) decimal point: "-890" -> -89.0,
    "04" -> 0.4."""
    norm = []
    for lb in labels:
        t = unicodedata.normalize("NFKC", lb.text or "").strip().translate(_FIX).replace(" ", "")
        norm.append(t if not lb.sup and not lb.log_hint else None)
    decs = [len(t.split(".")[1]) for t in norm if t and re.fullmatch(r"-?\d+\.\d+", t)]
    if len(decs) < 1 or max(decs) != min(decs) or decs[0] == 0:
        return
    d = decs[0]
    dec_vals = [float(t) for t in norm if t and re.fullmatch(r"-?\d+\.\d+", t)]
    if all(v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-9 for v in dec_vals):
        return  # 0.1, 1, 10: plain decades legitimately mix formats
    if len(decs) < 2 and sum(1 for t in norm if t and re.fullmatch(r"-?\d+", t)) > 3 * len(decs):
        return  # one decimal label among many integers: trust the integers
    for lb, t in zip(labels, norm):
        if t and re.fullmatch(r"-?\d+", t) and len(t.lstrip("-")) > d:
            lb.value = float(t[:len(t) - d] + "." + t[len(t) - d:])


def calibrate(img: np.ndarray, area: PlotArea) -> tuple[AxisFit, AxisFit]:
    fits = []
    for axis, ticks, length in (("x", area.xticks, area.x1 - area.x0), ("y", area.yticks, area.y1 - area.y0)):
        labels = find_labels(img, area, axis)
        read_labels(img, labels)
        _read_missing_exponents(img, labels, area.fig_bg, x_limit=int(area.left.r0) - 1 if axis == "y" else None)
        _infer_decimals(labels)
        _infer_exponents(labels, axis)
        _fix_exponent_signs(labels, axis)
        locate(labels, ticks, axis)
        fits.append(fit_axis(labels, length))
    return fits[0], fits[1]
