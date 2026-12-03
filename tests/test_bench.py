import json

import numpy as np
import pytest
from PIL import Image

from bench import baselines
from bench.generate import FigCfg, SeriesCfg, clean_label, generate, render
from bench.score import score_dir, score_figure, score_line, score_points, summarize
from digitizer.calibration import AxisCal, axis_fraction


# -- calibration -----------------------------------------------------------
@pytest.mark.parametrize("scale,v0,v1", [("linear", -5.0, 20.0), ("log", 1e-2, 1e3)])
def test_calibration_roundtrip(scale, v0, v1):
    cal = AxisCal(scale, 100.0, v0, 600.0, v1)
    p = np.linspace(50, 650, 13)
    assert np.allclose(cal.to_pixel(cal.to_data(p)), p)
    assert np.isclose(cal.to_data(100.0), v0) and np.isclose(cal.to_data(600.0), v1)


def test_calibration_fit_recovers_axis():
    true = AxisCal("log", 80.0, 1.0, 480.0, 1e4)
    vals = np.array([1, 10, 100, 1000, 10000.0])
    pix = true.to_pixel(vals) + np.array([0.3, -0.2, 0.1, -0.3, 0.2])  # tick localisation noise
    fit = AxisCal.fit(pix, vals, "log")
    assert np.allclose(fit.to_pixel(vals), true.to_pixel(vals), atol=0.4)


def test_axis_fraction_log():
    assert np.allclose(axis_fraction([1, 10, 100], 1, 100, "log"), [0, 0.5, 1])


def test_clean_label():
    assert clean_label("$\\mathdefault{10^{-2}}$") == "10^-2"
    assert clean_label("$\\mathdefault{2\\times10^{3}}$") == "2×10^3"
    assert clean_label("−5") == "-5"


# -- generator pixel truth matches the rendered image ----------------------
def test_truth_pixels_match_rendered_markers(tmp_path):
    cfg = FigCfg(difficulty="easy", width_px=600, height_px=450, dpi=100, style="default",
                 xscale="linear", yscale="log", grid=False, minor_ticks=False, despine=False,
                 tick_dir="out", font_size=10, legend=False, title=False, jpeg_quality=None,
                 palette="tab10", clustered=False, xlabel="x",
                 series=[SeriesCfg("scatter", True, False, (1.0, 0.0, 0.0), "s", 12, False, "-", 1, 4)])
    data = [np.array([[1.0, 2.0], [3.0, 30.0], [5.0, 300.0], [7.0, 3000.0]])]
    truth = render(cfg, data, tmp_path, "t")
    img = np.asarray(Image.open(tmp_path / "t.png").convert("RGB")).astype(int)
    # red marker on white: coverage = how far green/blue dropped. Weighting by
    # coverage (not thresholding) gives a sub-pixel centroid.
    w = np.clip((255 - (img[..., 1] + img[..., 2]) / 2) / 255, 0, 1) * (img[..., 0] > 150)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]] + 0.5  # pixel centres
    for px, py in truth["series"][0]["pixels"]:
        win = (np.abs(xx - px) < 14) & (np.abs(yy - py) < 14)
        ww = w * win
        cx, cy = (ww * xx).sum() / ww.sum(), (ww * yy).sum() / ww.sum()
        # supersampled rendering: marker placement error <= 1/4 px
        assert abs(cx - px) <= 0.25 and abs(cy - py) <= 0.25, (cx, cy, px, py)


# -- scorer ----------------------------------------------------------------
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    generate(15, d, seed=3)
    return d


def test_oracle_is_perfect(synth, tmp_path):
    baselines.run("oracle", synth, tmp_path)
    res = score_dir(synth, tmp_path)
    assert all(r["passed"] for r in res), [r["figure"] for r in res if not r["passed"]]
    s = summarize(res)["overall"]
    assert s["median_err_pct"] < 1e-6 and s["median_cal_err_pct"] < 1e-6


def test_missing_prediction_fails(synth, tmp_path):
    res = score_dir(synth, tmp_path)  # empty prediction dir
    assert not any(r["passed"] for r in res)


def test_noise_degrades_scores(synth, tmp_path):
    errs, rates = [], []
    for j in (0.5, 3.0, 12.0):
        out = tmp_path / f"j{j}"
        baselines.run("noisy", synth, out, seed=0, jitter_px=j)
        s = summarize(score_dir(synth, out))["overall"]
        errs.append(s["median_err_pct"])
        rates.append(s["pass_rate"])
    assert errs[0] < errs[1] < errs[2]
    assert rates[0] >= rates[1] >= rates[2] and rates[0] > 0.9 and rates[2] < 0.5


def test_dropped_and_spurious_points():
    rng = np.random.default_rng(0)
    true = rng.uniform(0, 1, (40, 2))
    pred = np.vstack([true[:30], rng.uniform(0, 1, (10, 2))])  # 10 missed, 10 junk
    m = score_points(pred, true)
    assert 0.74 <= m["recall"] <= 0.8 and 0.74 <= m["precision"] <= 0.8


def test_line_gap_reduces_coverage():
    x = np.linspace(0, 1, 200)
    true = np.column_stack([x, 0.5 + 0.3 * np.sin(6 * x)])
    full = score_line(true[np.r_[0:200:10, 199]], true)  # sparse but faithful sampling
    gappy = score_line(np.vstack([true[:30:5], true[80::5]]), true)  # chord cuts off the peak at x~0.26
    assert full["coverage"] > 0.99 and full["precision"] > 0.99 and full["mean_err"] < 0.005
    assert gappy["precision"] < 0.9


def test_swapped_series_names_still_match(synth):
    truth = json.loads(next(p for p in sorted(synth.glob("fig_*.json"))
                            if len(json.loads(p.read_text())["series"]) > 1).read_text())
    pred = baselines.oracle(truth)
    pred["series"] = pred["series"][::-1]
    assert score_figure(pred, truth)["passed"]


def test_hidden_points_are_optional():
    rng = np.random.default_rng(1)
    true = rng.uniform(0, 1, (20, 2))
    hidden = np.zeros(20, bool)
    hidden[:3] = True
    m = score_points(true[3:], true, hidden=hidden)  # did not find the hidden ones
    assert m["recall"] == 1.0 and m["precision"] == 1.0 and m["edits"] == 0
    m = score_points(true, true, hidden=hidden)  # found them anyway: no penalty
    assert m["precision"] == 1.0 and m["edits"] == 0
    junk = np.vstack([true[3:], [[0.5, 0.5]]])  # junk point (e.g. a legend marker)
    assert score_points(junk, true, hidden=hidden)["edits"] == 1


def test_score_points_far_extra_point_does_not_shift_pairs():
    # two truths share one nearby prediction; a far extra prediction must not
    # pull the correct pairs along a chain onto their neighbours
    true = np.array([[0.01, 0.171], [0.019, 0.182], [0.039, 0.175], [0.077, 0.148],
                     [0.154, 0.119], [0.231, 0.098], [0.463, 0.063]])
    pred = np.array([[0.034, 0.18], [0.078, 0.152], [0.153, 0.12], [0.232, 0.097],
                     [0.461, 0.064], [0.487, 0.137], [0.802, 0.954], [0.916, 0.051]])
    assert score_points(pred, true)["hits"] == 5
