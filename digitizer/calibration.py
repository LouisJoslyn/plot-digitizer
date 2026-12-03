"""Axis calibration: mapping between image pixels and data values.

Pixel convention (used everywhere in this project)
--------------------------------------------------
Continuous image coordinates. The origin is the top-left corner of the top-left
pixel, x grows to the right and y grows downward. Pixel (i, j) covers
[i, i+1) x [j, j+1), so its centre is at (i + 0.5, j + 0.5).

Each axis is calibrated independently (no rotation/skew): x data depends only
on pixel x, y data only on pixel y. That holds for figures rendered by plotting
libraries and for clean screenshots. Skewed scans would need a full homography,
which can be added later without changing the file format's meaning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SCALES = ("linear", "log")


@dataclass(frozen=True)
class AxisCal:
    """Two-anchor calibration for one axis.

    Pixel p0 maps to data value v0, pixel p1 maps to v1. For a log axis the
    interpolation happens in log10(value).
    """

    scale: str
    p0: float
    v0: float
    p1: float
    v1: float

    def __post_init__(self):
        if self.scale not in SCALES:
            raise ValueError(f"unknown scale {self.scale!r}")
        if self.p0 == self.p1:
            raise ValueError("anchor pixels must differ")
        if self.scale == "log" and (self.v0 <= 0 or self.v1 <= 0):
            raise ValueError("log axis anchors must be positive")

    # -- transforms -------------------------------------------------------
    def _t(self, v):
        return np.log10(v) if self.scale == "log" else v

    def _t_inv(self, t):
        return np.power(10.0, t) if self.scale == "log" else t

    def to_data(self, p):
        p = np.asarray(p, dtype=float)
        t0, t1 = self._t(self.v0), self._t(self.v1)
        return self._t_inv(t0 + (p - self.p0) * (t1 - t0) / (self.p1 - self.p0))

    def to_pixel(self, v):
        v = np.asarray(v, dtype=float)
        t0, t1 = self._t(self.v0), self._t(self.v1)
        return self.p0 + (self._t(v) - t0) * (self.p1 - self.p0) / (t1 - t0)

    # -- io ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AxisCal":
        return cls(d["scale"], float(d["p0"]), float(d["v0"]), float(d["p1"]), float(d["v1"]))

    # -- fitting ----------------------------------------------------------
    @classmethod
    def fit(cls, pixels, values, scale: str = "linear") -> "AxisCal":
        """Least-squares fit from >= 2 (pixel, value) pairs, e.g. tick marks.

        Using every detected tick instead of two clicked anchors averages out
        per-tick localisation error.
        """
        pixels = np.asarray(pixels, dtype=float)
        values = np.asarray(values, dtype=float)
        if pixels.size < 2:
            raise ValueError("need at least two ticks")
        t = np.log10(values) if scale == "log" else values
        slope, intercept = np.polyfit(pixels, t, 1)  # t = slope * p + intercept
        p0, p1 = float(pixels.min()), float(pixels.max())
        inv = (lambda x: 10.0 ** x) if scale == "log" else (lambda x: x)
        return cls(scale, p0, float(inv(slope * p0 + intercept)), p1, float(inv(slope * p1 + intercept)))


def axis_fraction(v, lo: float, hi: float, scale: str):
    """Position of data value(s) v as a fraction of the axis range [lo, hi].

    0 = lo end, 1 = hi end, computed in log space for log axes. This is the
    unit all accuracy numbers are reported in ("% of axis range").
    """
    v = np.asarray(v, dtype=float)
    if scale == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return (v - lo) / (hi - lo)
