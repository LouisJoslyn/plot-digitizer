"""Image loading and basic colour helpers.

Images are float32 RGB arrays in [0, 1], shape (H, W, 3), using the project's
pixel convention (see calibration.py): pixel (i, j) has centre (j + 0.5, i + 0.5)
in (x, y).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: str | Path) -> np.ndarray:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def dominant_color(pixels: np.ndarray, q: int = 32) -> np.ndarray:
    """Most common colour among (N, 3) pixels, after quantising to q levels."""
    px = pixels.reshape(-1, 3)
    keys = np.clip((px * (q - 1)).round().astype(np.int32), 0, q - 1)
    code = keys[:, 0] * q * q + keys[:, 1] * q + keys[:, 2]
    best = np.bincount(code).argmax()
    sel = code == best
    return px[sel].mean(axis=0)


def border_background(img: np.ndarray, width: int = 3) -> np.ndarray:
    """Figure background: dominant colour of the image border."""
    b = np.concatenate([img[:width].reshape(-1, 3), img[-width:].reshape(-1, 3),
                        img[:, :width].reshape(-1, 3), img[:, -width:].reshape(-1, 3)])
    return dominant_color(b)


def ink(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """How different each pixel is from the background colour, in [0, 1].

    Max-channel absolute difference, normalised by the largest possible
    difference from this background, so pure black on white is 1.0.
    """
    d = np.abs(img - bg[None, None, :]).max(axis=2)
    span = np.maximum(bg, 1 - bg).max()
    return np.clip(d / max(span, 1e-6), 0, 1)


def runs_1d(mask_line: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of True runs in a 1-D boolean array."""
    m = np.concatenate([[False], mask_line, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), stops.tolist()))


def longest_run(mask: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each row (axis=1) or column (axis=0): length, start, stop of the longest True run.

    Vectorised: run length ending at each position = position count minus the
    count at the most recent False.
    """
    m = mask if axis == 1 else mask.T
    m = m.astype(bool)
    c = np.cumsum(m, axis=1, dtype=np.int32)
    reset = np.maximum.accumulate(np.where(~m, c, 0), axis=1)
    runlen = c - reset
    L = runlen.max(axis=1)
    E = runlen.argmax(axis=1) + 1
    S = E - L
    L, S, E = L.astype(int), S.astype(int), E.astype(int)
    E[L == 0] = 0
    S[L == 0] = 0
    return L, S, E


def group_indices(idx: np.ndarray, gap: int = 1) -> list[np.ndarray]:
    """Split sorted integer indices into groups of consecutive values."""
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap) + 1
    return np.split(idx, cuts)
