"""Regenerate the public example cases (synthetic PK figures with exact truth).

    python evals/make_examples.py
writes evals/examples/<name>/{figure.png, case.json, truth.json}."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "examples"
DPI = 110
T = np.array([0.5, 1, 2, 4, 8, 12, 24, 36, 48, 72, 96], float)
REQUEST = ("Here is a figure: {FIG}. Please digitize the observed data (the markers, not the model lines) in every "
           "panel that has them, for every dose group, so I can calibrate my model. Give me a CSV with panel, group, x and y.")


def profile(dose, rng, times=T):
    c = dose * (6.0 * np.exp(-0.35 * times) + 2.5 * np.exp(-0.035 * times))
    return c * np.exp(rng.normal(0, 0.09, len(times))), c


def group(ax, panel, series, times=T):
    """Truth for one panel: tolerances of at least 3 figure pixels."""
    box = ax.get_window_extent()
    log = ax.get_yscale() == "log"
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ypp = (np.log10(y1 / y0) if log else y1 - y0) / box.height
    return {"panel": panel, "x_tol": round(max(3 * (x1 - x0) / box.width, 0.02 * T.max()), 4),
            "y_scale": "log" if log else "linear", "y_tol": round(float(max(3 * ypp, 0.04 if log else 0)), 4),
            "series": [{"name": n, "points": np.round(np.column_stack([times, v]), 5).tolist()} for n, v in series]}


def save(name, fig, groups):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "figure.png", dpi=DPI)
    plt.close(fig)
    rel = f"evals/examples/{name}/figure.png"
    (d / "case.json").write_text(json.dumps({"figure": rel, "request": REQUEST}, indent=1))
    (d / "truth.json").write_text(json.dumps({"figure": rel, "groups": groups}, indent=1))


def axes(ax, log=True):
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 109, 24))
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Concentration (µg/mL)")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(0.01, 1000)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def styled(name, styles, times=T, fit_style=None):
    """One panel, one marker style per dose, a model fit under each (in the marker's colour
    unless fit_style is given)."""
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=DPI)
    axes(ax)
    series = []
    for label, dose, kw in styles:
        obs, fit = profile(dose, rng, times)
        ax.plot(times, fit, **(fit_style or dict(color=kw["color"], lw=1.2)))
        ax.plot(times, obs, ls="none", label=label, **kw)
        series.append((label, obs))
    ax.legend()
    fig.tight_layout()
    fig.canvas.draw()
    save(name, fig, [group(ax, "main", series, times)])


def linked():
    rng = np.random.default_rng(11)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), dpi=DPI)
    axes(a, log=False)
    a.set_ylim(0, 300)
    axes(b)
    series = []
    for label, dose, color in [("3 mg/kg", 3, "#4a78b5"), ("10 mg/kg", 10, "#c8553d"), ("30 mg/kg", 30, "#3f8f5f")]:
        obs, _ = profile(dose, rng)
        for ax in (a, b):
            ax.plot(T, obs, "o-", color=color, ms=6, lw=1, label=label)
        series.append((label, obs))
    a.legend()
    a.set_title("A")
    b.set_title("B")
    fig.tight_layout()
    fig.canvas.draw()
    # the two panels show the same data: the log panel's values are graded
    save("linear_and_log", fig, [group(b, "B", series)])


if __name__ == "__main__":
    k = dict(ms=7)
    styled("colour_doses", [("1 mg/kg", 1, dict(marker="o", color="#1f77b4", **k)),
                            ("5 mg/kg", 5, dict(marker="s", color="#d62728", **k)),
                            ("25 mg/kg", 25, dict(marker="^", color="#2ca02c", **k))])
    # Black and white: series differ only by symbol. Evenly spread early times, grey fits and
    # no hollow circle: overlapping points and hollow circles are weak spots of the automatic step.
    k = dict(color="black", ms=9)
    styled("black_and_white", [("1 mg/kg", 1, dict(marker="o", **k)),
                               ("5 mg/kg", 5, dict(marker="s", mfc="white", **k)),
                               ("25 mg/kg", 25, dict(marker="^", **k))],
           times=np.array([1, 4, 8, 12, 24, 36, 48, 60, 72, 84, 96], float),
           fit_style=dict(color="#999999", lw=1, ls="--"))
    linked()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
