import numpy as np
import pytest

from bench.generate import generate
from bench.score import score_figure
from digitizer.calibration import AxisCal
from digitizer.image import longest_run, runs_1d
from digitizer.labels import Label, fit_axis, parse_label
from digitizer.pipeline import digitize


# -- label parsing -----------------------------------------------------------
@pytest.mark.parametrize("text,sup,value,log", [
    ("12.5", "", 12.5, False),
    ("−3", "", -3.0, False),
    ("0.00", "", 0.0, False),
    ("10", "3", 1000.0, True),
    ("10", "-2", 0.01, True),
    ("10", "−1", 0.1, True),
    ("2x10", "3", 2000.0, True),
    ("2×10", "-1", 0.2, True),
    ("10", "。", 1.0, True),  # tiny exponent zero read as a circle
    ("1e3", "", 1000.0, True),
    ("Time", "", None, False),
])
def test_parse_label(text, sup, value, log):
    v, hint = parse_label(text, sup)
    assert (v is None and value is None) or np.isclose(v, value)
    assert hint == log


def _labels(pairs):
    out = []
    for pos, val, hint in pairs:
        lb = Label((0, 0, 1, 1), (0, 0, 1, 1), None)
        lb.pos, lb.value, lb.log_hint = pos, val, hint
        out.append(lb)
    return out


def test_fit_axis_rejects_misread_label():
    # 0, 20, 40, 60, 80 every 100 px; "60" misread as "6"
    fit = fit_axis(_labels([(100, 0, False), (200, 20, False), (300, 40, False), (400, 6, False), (500, 80, False)]), 500)
    assert fit.cal.scale == "linear" and fit.n_inliers == 4
    assert np.isclose(fit.cal.to_data(400.0), 60.0, atol=0.01)


def test_fit_axis_picks_log():
    fit = fit_axis(_labels([(400, 1, True), (300, 10, True), (200, 100, True), (100, 1000, True)]), 400)
    assert fit.cal.scale == "log"
    assert np.isclose(fit.cal.to_data(250.0), 10 ** 1.5)


def test_longest_run_matches_reference():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = rng.random((6, 30)) < rng.uniform(0.2, 0.9)
        L, S, E = longest_run(m, 1)
        for i in range(6):
            ref = max([b - a for a, b in runs_1d(m[i])], default=0)
            assert L[i] == ref


# -- end to end on easy synthetic figures -------------------------------------
@pytest.fixture(scope="module")
def easy_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("easy")
    truths = generate(9, d, seed=11, difficulty="easy", workers=1)
    return d, truths


def test_easy_figures_end_to_end(easy_set):
    d, truths = easy_set
    results = [score_figure(digitize(d / t["image"]["file"], markers_only=False), t) for t in truths]
    cal_err = [max(r["calibration"]["x_err"], r["calibration"]["y_err"]) for r in results if r["calibration"]]
    assert len(cal_err) == len(truths), "every easy figure should calibrate"
    assert np.median(cal_err) < 0.005
    assert np.mean([r["passed"] for r in results]) >= 0.5
    errs = [s["mean_err"] for r in results for s in r["series"] if s.get("mean_err") is not None]
    assert np.median(errs) < 0.005  # matched points within 0.5% of axis range


# -- log-axis labels ----------------------------------------------------------
@pytest.mark.parametrize("text,sup,value,log", [
    ("1,000", "", 1000.0, False),
    ("10,000", "", 10000.0, False),
    ("10.", "5", 1e5, True),  # speck between base and exponent
    ("10", ".", None, True),  # exponent read as noise: unknown, not 10
])
def test_parse_label_thousands_and_noise(text, sup, value, log):
    v, hint = parse_label(text, sup)
    assert (v is None and value is None) or np.isclose(v, value)
    assert hint == log


def test_fit_axis_plain_decades_is_log():
    # "1" and "10" only: two labels, but powers of ten can only be a log axis
    fit = fit_axis(_labels([(300, 1, False), (100, 10, False)]), 400)
    assert fit.cal.scale == "log"


def test_fit_axis_ignores_stray_zero_on_log_axis():
    fit = fit_axis(_labels([(100, 100, False), (200, 10, False), (300, 1, False), (390, 0, False)]), 400)
    assert fit.cal.scale == "log" and fit.n_inliers == 3


def test_fit_axis_prefers_tick_at_label_centre():
    # inward data "ticks" and minor ticks near each label are consistent too
    # (log minor pattern repeats each decade); the ticks at the label centres win
    lbs = _labels([(100, 100, False), (200, 10, False), (300, 1, False)])
    for lb, c in zip(lbs, (100, 200, 300)):
        lb.main_box = (0, c - 6, 10, c + 6)
        lb.cands = [(c + 9.0, "tick", 30.0), (c + 0.2, "tick", 6.0), (float(c), "label", 0.0)]
        lb.pos = c + 9.0
    fit = fit_axis(lbs, 400)
    assert np.isclose(fit.cal.to_pixel(10.0), 200.2, atol=0.3)


# -- same-colour series: linking markers --------------------------------------
def _draw_series(shape, polys, r=4, lw=1):
    import cv2
    M = np.zeros(shape, np.uint8)
    for P in polys:
        cv2.polylines(M, [np.round(P).astype(np.int32)], False, 1, lw)
        for x, y in P:
            cv2.circle(M, (int(round(x)), int(round(y))), r, 1, -1)
    return M.astype(bool)


def test_link_markers_separates_crossing_same_colour_lines():
    from digitizer.series import link_markers
    xs = np.arange(20, 200, 30, dtype=float)
    a = np.column_stack([xs, 40 + 0.6 * (xs - 20)])  # rising
    b = np.column_stack([xs, 150 - 0.6 * (xs - 20)])  # falling, crosses a
    M = _draw_series((200, 220), [a, b])
    C = np.vstack([a, b])
    chains = [sorted(map(int, ch)) for ch in link_markers(C, M, rm=4.0) if len(ch) > 1]
    assert sorted(chains) == [list(range(6)), list(range(6, 12))]


def test_error_bars_ends():
    from digitizer.series import error_bars
    A = np.zeros((100, 60), np.float32)
    A[50 - 4:50 + 5, 30 - 4:30 + 5] = 1  # marker
    A[20:50, 30] = 1  # upper bar to y=20
    A[20, 26:35] = 1  # cap
    B = A > 2
    B[46:55, 26:35] = True
    E = error_bars(A, B, np.array([[30.5, 50.5]]), rm=4.5, lw=1.0)
    assert np.isclose(E[0, 0], 20.0) and np.isnan(E[0, 1])


def test_infer_decimals_restores_lost_points():
    from digitizer.labels import _infer_decimals
    lbs = _labels([(0, None, False)] * 5)
    for lb, t in zip(lbs, ["-88.5", "-890", "-895", "-900", "-90.5"]):
        lb.text, lb.sup = t, ""
    _infer_decimals(lbs)
    assert [lb.value for lb in lbs[1:4]] == [-89.0, -89.5, -90.0]


def test_infer_decimals_leaves_plain_decades():
    from digitizer.labels import _infer_decimals
    lbs = _labels([(0, 10.0, False), (0, 1.0, False), (0, 0.1, False)])
    for lb, t in zip(lbs, ["10", "1", "0.1"]):
        lb.text, lb.sup = t, ""
    _infer_decimals(lbs)
    assert [lb.value for lb in lbs] == [10.0, 1.0, 0.1]


def test_fix_exponent_signs():
    from digitizer.labels import _fix_exponent_signs
    lbs = _labels([(0, 100.0, True), (0, 10.0, True), (0, 1.0, True), (0, 10.0, True)])
    for lb, x in zip(lbs, (100, 200, 300, 400)):
        lb.box = (x - 5, 0, x + 5, 10)
        lb.main_box = lb.box
    _fix_exponent_signs(lbs, "x")
    assert [lb.value for lb in lbs] == [0.01, 0.1, 1.0, 10.0]


def test_markers_only_default_drops_lines_and_errbars(easy_set):
    d, truths = easy_set
    fig = digitize(d / truths[0]["image"]["file"])
    assert fig["diagnostics"]["mode"] == "markers"
    assert all(s["kind"] == "scatter" and s["markers"] for s in fig["series"])
    assert not any("yerr" in s for s in fig["series"])
