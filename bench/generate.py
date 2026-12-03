"""Synthetic benchmark generator.

Renders scatter and line plots with matplotlib in many styles and records the
exact ground truth: data points, their pixel positions, the axis calibration,
the plot-area box and every tick mark with its label. Each figure is written as
a raster image (PNG, or JPEG for compressed variants), a vector PDF and a JSON
truth file in the shared figure format (digitizer/schema.py).

Everything is driven by a seed, so `generate(n, seed)` is reproducible.
"""

from __future__ import annotations

import io
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from digitizer import schema  # noqa: E402

DIFFICULTIES = ("easy", "medium", "hard")

MARKERS_FILLABLE = ["o", "s", "^", "v", "D", "p", "h", "<", ">"]
MARKERS_LINEAR = ["x", "+"]  # no face to fill
LINESTYLES = ["-", "--", ":", "-."]
PALETTES = {
    "tab10": list(plt.get_cmap("tab10").colors),
    "set1": list(plt.get_cmap("Set1").colors)[:5] + list(plt.get_cmap("Set1").colors)[6:8],
    "dark2": list(plt.get_cmap("Dark2").colors),
    "gray": ["0.0", "0.45", "0.65", "0.25"],
    "black": ["k", "k", "k", "k"],
}
STYLES = ["default", "seaborn-v0_8-whitegrid", "seaborn-v0_8-ticks", "ggplot", "bmh", "classic"]
SUPERSAMPLE = 4  # raster rendered at 4x then box-downsampled (see render)
NOMINAL_TIMES = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24, 36, 48, 72, 96, 120, 168]


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass
class SeriesCfg:
    kind: str  # "scatter" | "line"
    markers: bool  # line only: markers on vertices
    smooth: bool  # line only: dense smooth curve vs. polyline through data
    color: object
    marker: str | None
    marker_size: float
    hollow: bool
    linestyle: str
    linewidth: float
    n_points: int


@dataclass
class FigCfg:
    difficulty: str
    width_px: int
    height_px: int
    dpi: int
    style: str
    xscale: str
    yscale: str
    grid: bool
    minor_ticks: bool
    despine: bool
    tick_dir: str
    font_size: float
    legend: bool
    title: bool
    jpeg_quality: int | None
    palette: str
    clustered: bool
    xlabel: str
    series: list[SeriesCfg] = field(default_factory=list)
    family: str = "general"
    ylabel: str = "Response"
    y_format: str = "default"  # log axes: default (10^n) | plain (0.1, 1, 10) | comma (1,000)
    errbars: str = "none"  # none | both | upper
    capsize: float = 0.0


def _p(rng, prob):
    return bool(rng.random() < prob)


def sample_config(rng: np.random.Generator, difficulty: str) -> FigCfg:
    if difficulty not in DIFFICULTIES:
        raise ValueError(difficulty)
    easy, hard = difficulty == "easy", difficulty == "hard"

    dpi = int(rng.choice([120, 150, 200] if easy else [100, 150, 200] if not hard else [72, 96, 100, 150]))
    # Physical size in inches, as a real figure would have; fonts, markers and
    # line widths are in points, so they scale with dpi like a real export.
    width_in = rng.uniform(4.0, 7.0) if not hard else rng.uniform(3.5, 6.5)
    width_px = int(round(width_in * dpi))
    height_px = int(round(width_px * rng.uniform(0.6, 0.85)))

    p_log = 0.0 if easy else 0.25 if not hard else 0.4
    palette = "tab10" if easy else str(rng.choice(list(PALETTES), p=(
        [0.4, 0.2, 0.2, 0.1, 0.1] if not hard else [0.2, 0.15, 0.15, 0.2, 0.3])))

    n_series = int(rng.integers(1, 3) if easy else rng.integers(1, 4) if not hard else rng.integers(1, 5))
    fig_kind = str(rng.choice(["scatter", "line", "line_markers"]))

    cfg = FigCfg(
        difficulty=difficulty,
        width_px=width_px,
        height_px=height_px,
        dpi=dpi,
        style="default" if easy else str(rng.choice(STYLES)),
        xscale="log" if _p(rng, p_log) else "linear",
        yscale="log" if _p(rng, p_log) else "linear",
        grid=False if easy else _p(rng, 0.3 if not hard else 0.5),
        minor_ticks=False if easy else _p(rng, 0.3),
        despine=_p(rng, 0.4),
        tick_dir=str(rng.choice(["out", "in", "inout"])),
        font_size=float(rng.uniform(9, 13) if not hard else rng.uniform(7, 14)),
        legend=n_series > 1 and _p(rng, 0.6),
        title=_p(rng, 0.3),
        jpeg_quality=None if easy else (int(rng.integers(80, 96)) if _p(rng, 0.3) else None) if not hard
        else (int(rng.integers(60, 91)) if _p(rng, 0.5) else None),
        palette=palette,
        clustered=hard and _p(rng, 0.4),
        xlabel=str(rng.choice(["Time (h)", "Time (days)", "Dose (mg/kg)", "Concentration (ng/mL)", "x"])),
    )

    colors = PALETTES[palette]
    used_markers = rng.permutation(MARKERS_FILLABLE + ([] if easy else MARKERS_LINEAR))
    used_ls = rng.permutation(LINESTYLES)
    for i in range(n_series):
        kind = fig_kind
        if hard and n_series > 1 and _p(rng, 0.3):  # mixed-kind figure
            kind = str(rng.choice(["scatter", "line", "line_markers"]))
        is_line = kind != "scatter"
        markers = kind != "line"
        smooth = kind == "line" and _p(rng, 0.7)
        same_color = palette == "black"
        cfg.series.append(SeriesCfg(
            kind="line" if is_line else "scatter",
            markers=markers if is_line else True,
            smooth=smooth,
            color=colors[i % len(colors)],
            marker=str(used_markers[i % len(used_markers)]) if markers else None,
            marker_size=float(rng.uniform(6, 10) if easy else rng.uniform(4, 10) if not hard else rng.uniform(3, 9)),
            hollow=False if easy else _p(rng, 0.3),
            # all-black figures distinguish lines by style; otherwise mostly solid
            linestyle=str(used_ls[i % 4]) if (same_color or _p(rng, 0.25)) else "-",
            linewidth=float(rng.uniform(1.2, 2.5) if easy else rng.uniform(0.8, 3.0)),
            n_points=int(rng.integers(5, 20) if easy else rng.integers(5, 30) if not hard else rng.integers(4, 45)),
        ))
    return cfg


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def _shape(rng, u):
    """A smooth curve on u in [0, 1], normalised to [0, 1]."""
    name = rng.choice(["exp_decay", "logistic", "biexp", "emax", "damped_osc", "power", "pk_oral", "sines"])
    if name == "exp_decay":
        s = np.exp(-rng.uniform(1, 8) * u)
    elif name == "logistic":
        s = 1 / (1 + np.exp(-rng.uniform(5, 20) * (u - rng.uniform(0.2, 0.8))))
    elif name == "biexp":
        s = np.exp(-rng.uniform(5, 20) * u) + rng.uniform(0.1, 0.5) * np.exp(-rng.uniform(0.5, 3) * u)
    elif name == "emax":
        n, ec = rng.uniform(1, 4), rng.uniform(0.1, 0.6)
        s = u ** n / (ec ** n + u ** n)
    elif name == "damped_osc":
        s = np.exp(-rng.uniform(1, 4) * u) * np.cos(rng.uniform(6, 20) * u)
    elif name == "power":
        s = u ** rng.uniform(0.3, 3)
    elif name == "pk_oral":
        ka, ke = rng.uniform(8, 30), rng.uniform(1, 5)
        s = np.exp(-ke * u) - np.exp(-ka * u)
    else:
        s = sum(rng.uniform(0.2, 1) * np.sin(rng.uniform(2, 15) * u + rng.uniform(0, 6)) for _ in range(3))
    if rng.random() < 0.3:
        s = -s
    s = np.asarray(s, dtype=float)
    return (s - s.min()) / max(s.max() - s.min(), 1e-12)


def _x_domain(rng, scale):
    if scale == "log":
        a = rng.uniform(-3, 2)
        return 10 ** a, 10 ** (a + rng.uniform(1, 4))
    span = float(rng.choice([1, 5, 10, 24, 48, 100, 168, 1000])) * rng.uniform(0.5, 2)
    lo = 0.0 if rng.random() < 0.6 else rng.uniform(-span, span)
    return lo, lo + span


def _to_x(u, lo, hi, scale):
    return 10 ** (np.log10(lo) + u * (np.log10(hi) - np.log10(lo))) if scale == "log" else lo + u * (hi - lo)


def _y_map(rng, scale):
    """Return a function mapping a [0,1] shape to y values for this figure."""
    if scale == "log":
        a = rng.uniform(-2, 3)
        span = rng.uniform(1, 5)
        return lambda s, k=1.0: 10 ** (a + span * (0.15 + 0.85 * k * s))
    lo = 0.0 if rng.random() < 0.5 else rng.uniform(-100, 100)
    span = float(10 ** rng.uniform(-1, 4))
    return lambda s, k=1.0: lo + span * k * s


def make_data(rng: np.random.Generator, cfg: FigCfg) -> list[np.ndarray]:
    """One (n, 2) array of data points per series, in drawing order."""
    xlo, xhi = _x_domain(rng, cfg.xscale)
    ymap = _y_map(rng, cfg.yscale)
    use_nominal = cfg.xscale == "linear" and xlo == 0 and rng.random() < 0.3
    out = []
    for s in cfg.series:
        k = rng.uniform(0.4, 1.0)  # series amplitude
        if s.kind == "line" and s.smooth:
            u = np.linspace(rng.uniform(0, 0.1), rng.uniform(0.9, 1.0), 300)
            y = ymap(_shape(rng, u), k)
            out.append(np.column_stack([_to_x(u, xlo, xhi, cfg.xscale), y]))
            continue
        n = s.n_points
        if use_nominal:
            t = np.array(NOMINAL_TIMES, float)
            t = t[t <= xhi][: max(n, 4)]
            u = t / xhi
        elif s.kind == "line":
            u = np.sort(rng.uniform(0, 1, n))
            u = np.unique(np.round(u, 4))
        elif cfg.clustered:
            centers = rng.uniform(0.1, 0.9, rng.integers(1, 4))
            u = np.clip(rng.choice(centers, n) + rng.normal(0, 0.03, n), 0, 1)
        else:
            u = rng.uniform(0, 1, n)
        noise = rng.normal(0, rng.uniform(0, 0.08), u.size) if s.kind == "scatter" else 0
        shape_u = np.linspace(0, 1, 512)
        shp = _shape(rng, shape_u)
        v = np.interp(u, shape_u, shp) + noise
        if v.size > 1 and np.ptp(v) > 0:  # rescale rather than clip: no pile-ups at the edges
            v = (v - v.min()) / np.ptp(v)
        y = ymap(v, k)
        x = _to_x(u, xlo, xhi, cfg.xscale)
        pts = np.column_stack([x, y])
        if s.kind == "line":
            pts = pts[np.argsort(pts[:, 0])]
        out.append(pts)
    return out


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def _hex(c) -> str:
    return mcolors.to_hex(c)


def clean_label(label: str) -> str:
    """Matplotlib tick text -> what a reader sees, e.g. '$\\mathdefault{10^{-2}}$' -> '10^-2'."""
    s = label.replace("$", "").replace("\\mathdefault", "").replace("\\times", "×")
    s = s.replace("\\minus", "-").replace("−", "-").replace("\\ ", " ")
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    return s.replace("{", "").replace("}", "").strip()


def _disp_to_img(xy_disp, height_px):
    xy = np.atleast_2d(np.asarray(xy_disp, float)).copy()
    xy[:, 1] = height_px - xy[:, 1]
    return xy


def render(cfg: FigCfg, data: list[np.ndarray], out_dir: Path, stem: str, errs=None) -> dict:
    """Draw one figure, write raster + PDF + truth JSON, return the truth dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    style = cfg.style if cfg.style == "default" else ["default", cfg.style]
    with plt.style.context(style), plt.rc_context({
        "font.size": cfg.font_size,
        "xtick.direction": cfg.tick_dir,
        "ytick.direction": cfg.tick_dir,
    }):
        fig = plt.figure(figsize=(cfg.width_px / cfg.dpi, cfg.height_px / cfg.dpi), dpi=cfg.dpi)
        ax = fig.add_subplot(111)
        ax.set_xscale(cfg.xscale)
        ax.set_yscale(cfg.yscale)

        # Markers via scatter() (legend via proxy handles). Agg places markers
        # on whole pixels (rounding or truncating depending on marker shape),
        # up to ~1 px off. The raster is therefore rendered SUPERSAMPLE x larger
        # and box-downsampled, which shrinks that error to <= 1/SUPERSAMPLE px.
        handles = []
        for i, (s, pts) in enumerate(zip(cfg.series, data)):
            hollow = s.hollow and s.marker in MARKERS_FILLABLE
            proxy = dict(color=s.color, label=f"Series {i + 1}", linestyle="none")
            if s.kind == "line":
                ax.plot(pts[:, 0], pts[:, 1], color=s.color, linestyle=s.linestyle,
                        linewidth=s.linewidth, zorder=2)
                proxy.update(linestyle=s.linestyle, linewidth=s.linewidth)
            if s.marker:
                if hollow:
                    ax.scatter(pts[:, 0], pts[:, 1], marker=s.marker, s=s.marker_size ** 2,
                               facecolors="none", edgecolors=[s.color], linewidths=1.2, zorder=2.5)
                else:
                    ax.scatter(pts[:, 0], pts[:, 1], marker=s.marker, s=s.marker_size ** 2,
                               color=[s.color], linewidths=1.0, zorder=2.5)
                proxy.update(marker=s.marker, markersize=s.marker_size,
                             markerfacecolor="none" if hollow else s.color)
            if errs is not None and errs[i] is not None:
                lo, hi = errs[i]
                ax.errorbar(pts[:, 0], pts[:, 1], yerr=[lo, hi], fmt="none", ecolor=s.color,
                            elinewidth=max(0.6, 0.7 * s.linewidth), capsize=cfg.capsize, zorder=1.5)
            handles.append(Line2D([], [], **proxy))

        # Some styles turn the grid on by default; make it match the tag exactly.
        if cfg.grid:
            ax.grid(True, which="major", alpha=0.6)
        else:
            ax.grid(False)
        if cfg.minor_ticks:
            ax.minorticks_on()
        if cfg.despine:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax.set_xlabel(cfg.xlabel)
        ax.set_ylabel(cfg.ylabel)
        if cfg.yscale == "log" and cfg.y_format != "default":
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
            fmt = "{:,g}" if cfg.y_format == "comma" else "{:g}"
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if cfg.family == "pk":
            ax.set_xlim(left=0 if cfg.xscale == "linear" else None)
        if cfg.title:
            ax.set_title("Synthetic figure")
        if cfg.legend:
            ax.legend(handles=handles, loc="best", fontsize=cfg.font_size * 0.85)
        fig.tight_layout()
        fig.canvas.draw()

        truth = _collect_truth(fig, ax, cfg, data, stem, errs)

        # raster
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=cfg.dpi * SUPERSAMPLE)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").reduce(SUPERSAMPLE)  # box filter
        assert img.size == (cfg.width_px, cfg.height_px), (img.size, cfg.width_px, cfg.height_px)
        if cfg.jpeg_quality:
            raster = f"{stem}.jpg"
            img.save(out_dir / raster, quality=cfg.jpeg_quality)
        else:
            raster = f"{stem}.png"
            img.save(out_dir / raster)
        truth["image"]["file"] = raster

        # vector
        fig.savefig(out_dir / f"{stem}.pdf", format="pdf", dpi=cfg.dpi)
        plt.close(fig)

    (out_dir / f"{stem}.json").write_text(json.dumps(truth, indent=1))
    return truth


def _collect_truth(fig, ax, cfg: FigCfg, data, stem, errs=None) -> dict:
    H = cfg.height_px
    truth = schema.new_figure(f"{stem}.png", cfg.width_px, cfg.height_px)

    bb = ax.get_window_extent()
    truth["plot_area"] = [float(bb.x0), float(H - bb.y1), float(bb.x1), float(H - bb.y0)]

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    corners = _disp_to_img(ax.transData.transform([[xlim[0], ylim[0]], [xlim[1], ylim[1]]]), H)
    truth["axes"] = {
        "x": {"scale": cfg.xscale, "p0": corners[0, 0], "v0": xlim[0], "p1": corners[1, 0], "v1": xlim[1]},
        "y": {"scale": cfg.yscale, "p0": corners[0, 1], "v0": ylim[0], "p1": corners[1, 1], "v1": ylim[1]},
    }
    truth["axes"] = {k: {kk: (float(vv) if kk != "scale" else vv) for kk, vv in v.items()}
                     for k, v in truth["axes"].items()}

    for i, (s, pts) in enumerate(zip(cfg.series, data)):
        px = _disp_to_img(ax.transData.transform(pts), H)
        truth["series"].append({
            "name": f"Series {i + 1}",
            "kind": s.kind,
            "markers": bool(s.marker) if s.kind == "line" else True,
            "color": _hex(s.color),
            "points": pts.tolist(),
            "pixels": px.tolist(),
            "style": {"marker": s.marker, "marker_size": s.marker_size, "hollow": s.hollow,
                      "linestyle": s.linestyle if s.kind == "line" else None,
                      "linewidth": s.linewidth if s.kind == "line" else None,
                      "smooth": s.smooth if s.kind == "line" else None},
        })
        if errs is not None and errs[i] is not None:  # absolute bar ends in data units
            lo, hi = errs[i]
            truth["series"][-1]["yerr"] = np.column_stack([pts[:, 1] - lo, pts[:, 1] + hi]).tolist()

    def ticks(axis, lim):
        out = []
        major = [(t, False) for t in axis.get_major_ticks()]
        minor = [(t, True) for t in axis.get_minor_ticks()]
        for t, is_minor in major + minor:
            v = t.get_loc()
            if not (min(lim) <= v <= max(lim)) or not t.label1.get_visible():
                continue
            p = _disp_to_img(ax.transData.transform([[v, ylim[0]] if axis is ax.xaxis else [xlim[0], v]]), H)[0]
            text = t.label1.get_text()
            if not text:
                continue
            out.append({"value": float(v), "pixel": float(p[0] if axis is ax.xaxis else p[1]),
                        "label": text, "text": clean_label(text), "minor": is_minor})
        return out

    tags = {k: v for k, v in vars(cfg).items() if k != "series"}
    tags["n_series"] = len(cfg.series)
    tags["kinds"] = sorted({s.kind + ("+markers" if s.kind == "line" and s.marker else "") for s in cfg.series})
    tags["palette"] = cfg.palette
    truth["truth"] = {
        "limits": {"x": [float(xlim[0]), float(xlim[1])], "y": [float(ylim[0]), float(ylim[1])]},
        "ticks": {"x": ticks(ax.xaxis, xlim), "y": ticks(ax.yaxis, ylim)},
        "pdf": {"file": f"{stem}.pdf", "points_per_pixel": 72.0 / cfg.dpi},
        "legend_box": _legend_box(ax),
        "tags": tags,
    }
    return truth


def _legend_box(ax):
    """Legend bounding box in axes-fraction coords [fx0, fy0, fx1, fy1], or None.

    Axes fractions equal the scorer's axis-fraction units (log-space on log
    axes), so data hidden under the legend can be identified directly.
    """
    leg = ax.get_legend()
    if leg is None:
        return None
    bb = leg.get_window_extent().transformed(ax.transAxes.inverted())
    return [float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)]


# --------------------------------------------------------------------------
def _one(args) -> dict:
    i, fig_seed, diff, out_dir = args
    rng = np.random.default_rng(fig_seed)
    if diff == "pk":
        cfg = sample_pk_config(rng)
        data, errs = make_pk_data(rng, cfg)
        return render(cfg, data, Path(out_dir), f"fig_{i:05d}", errs)
    cfg = sample_config(rng, diff)
    data = make_data(rng, cfg)
    return render(cfg, data, Path(out_dir), f"fig_{i:05d}")


def generate(n: int, out_dir: str | Path, seed: int = 0, difficulty: str = "mixed",
             workers: int | None = None) -> list[dict]:
    """Generate n figures. difficulty: easy | medium | hard | mixed (1/3 each) | pk.

    Each figure gets its own seed drawn up front, so the output is identical
    whether it runs serially or across `workers` processes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = np.random.default_rng(seed)
    jobs = [(i, int(root.integers(2**63)), DIFFICULTIES[i % 3] if difficulty == "mixed" else difficulty,
             str(out_dir)) for i in range(n)]
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers > 1 and n > 4:
        with ProcessPoolExecutor(workers) as ex:
            truths = list(ex.map(_one, jobs, chunksize=4))
    else:
        truths = [_one(j) for j in jobs]
    (out_dir / "manifest.json").write_text(json.dumps(
        {"n": n, "seed": seed, "difficulty": difficulty,
         "figures": [t["image"]["file"].rsplit(".", 1)[0] for t in truths]}, indent=1))
    return truths


# --------------------------------------------------------------------------
# PK family: concentration-time profiles from a dose-escalation study
# --------------------------------------------------------------------------
PK_MARKERS = ["o", "s", "^", "v", "D", "o", "s", "^"]
PK_SCHEDULES = {
    24: [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24],
    48: [0.5, 1, 2, 4, 6, 8, 12, 24, 36, 48],
    72: [0.5, 1, 2, 4, 8, 12, 24, 48, 72],
    168: [1, 2, 4, 8, 24, 48, 72, 96, 120, 168],
}


def sample_pk_config(rng: np.random.Generator) -> FigCfg:
    """Mean (+/- SD) concentration-time profiles, one series per dose cohort.

    Mostly semi-log and black/gray (journal style), so cohorts are told apart
    only by marker shape, fill and line style."""
    dpi = int(rng.choice([72, 96, 100, 150, 200, 300], p=[0.1, 0.15, 0.2, 0.25, 0.2, 0.1]))
    width_in = rng.uniform(3.5, 6.5)
    width_px = int(round(width_in * dpi))
    height_px = int(round(width_px * rng.uniform(0.65, 0.9)))
    palette = str(rng.choice(["black", "gray", "tab10", "dark2"], p=[0.5, 0.15, 0.25, 0.1]))
    n = int(rng.integers(3, 7))
    colors = PALETTES[palette]
    hollow_mode = str(rng.choice(["alternate", "none", "all"], p=[0.5, 0.3, 0.2]))
    ls_mode = str(rng.choice(["solid", "styles"], p=[0.7, 0.3]))
    errbars = str(rng.choice(["none", "both", "upper"], p=[0.4, 0.25, 0.35]))
    cfg = FigCfg(
        difficulty="pk", width_px=width_px, height_px=height_px, dpi=dpi,
        style=str(rng.choice(["default", "classic", "seaborn-v0_8-ticks", "seaborn-v0_8-whitegrid"],
                             p=[0.5, 0.15, 0.25, 0.1])),
        xscale="linear", yscale="log" if _p(rng, 0.8) else "linear",
        grid=_p(rng, 0.15), minor_ticks=False, despine=_p(rng, 0.5),
        tick_dir=str(rng.choice(["out", "in"])), font_size=float(rng.uniform(8, 13)),
        legend=_p(rng, 0.85), title=_p(rng, 0.15),
        jpeg_quality=int(rng.integers(70, 96)) if _p(rng, 0.3) else None,
        palette=palette, clustered=False, xlabel=str(rng.choice(["Time (h)", "Time post-dose (h)", "Nominal time (h)"])),
        family="pk", ylabel=str(rng.choice(["Concentration (ng/mL)", "Plasma concentration (ng/mL)", "Cp (µg/L)"])),
        y_format=str(rng.choice(["default", "plain", "comma"], p=[0.4, 0.45, 0.15])),
        errbars=errbars, capsize=float(rng.choice([0, 2, 3, 4])) if errbars != "none" else 0.0,
    )
    lw = float(rng.uniform(0.8, 1.8))
    ms = float(rng.uniform(4, 8))
    for i in range(n):
        cfg.series.append(SeriesCfg(
            kind="line", markers=True, smooth=False,
            color=colors[i % len(colors)],
            marker=PK_MARKERS[i % len(PK_MARKERS)], marker_size=ms,
            hollow=(hollow_mode == "all") or (hollow_mode == "alternate" and i % 2 == 1),
            linestyle=LINESTYLES[i % 4] if ls_mode == "styles" else "-",
            linewidth=lw, n_points=0,
        ))
    return cfg


def make_pk_data(rng: np.random.Generator, cfg: FigCfg):
    """Oral one/two-compartment means for escalating doses, censored below LLOQ."""
    tmax = int(rng.choice(list(PK_SCHEDULES)))
    t = np.array(PK_SCHEDULES[tmax], float)
    ka = rng.uniform(0.5, 3.0)
    ke = np.log(2) / rng.uniform(0.08, 0.4) / tmax * 2  # half-life a fraction of the window
    two_cmt = _p(rng, 0.4)
    base_dose = float(rng.choice([1, 3, 10, 25]))
    ratio = float(rng.choice([2, 3, 3.3]))
    scale = 10 ** rng.uniform(-0.5, 1.5)
    lloq = scale * base_dose * 10 ** rng.uniform(-2.2, -1.0)
    cv = rng.uniform(0.15, 0.5)
    dodge = _p(rng, 0.2) and cfg.errbars != "none"
    data, errs = [], []
    for i, _ in enumerate(cfg.series):
        dose = base_dose * ratio ** i
        nl = dose ** rng.uniform(-0.1, 0.15)  # mild non-proportionality
        c = scale * dose * nl * ka / (ka - ke + 1e-9) * (np.exp(-ke * t) - np.exp(-ka * t))
        if two_cmt:
            c = c + 0.3 * scale * dose * np.exp(-0.25 * ke * t) * (1 - np.exp(-ka * t))
        c = c * np.exp(rng.normal(0, 0.08, t.size))
        keep = c >= lloq
        if cfg.yscale == "log":
            keep &= c > 0
        x = t + i * 0.01 * tmax if dodge else t.copy()  # offset right: nothing before t = 0
        pts = np.column_stack([x[keep], c[keep]])
        if len(pts) < 3:
            pts = np.column_stack([x[:3], np.maximum(c[:3], lloq)])
        data.append(pts)
        if cfg.errbars == "none":
            errs.append(None)
            continue
        sd = pts[:, 1] * cv * np.exp(rng.normal(0, 0.2, len(pts)))
        hi = sd
        lo = np.minimum(sd, 0.8 * pts[:, 1]) if cfg.errbars == "both" else np.zeros(len(pts))
        errs.append((lo, hi))
    return data, errs
