# plot-digitizer

> Working notes kept during development, newest sections last. They refer to local figure sets
> that are not part of the repository. For how to use the tool, see the [README](../README.md).

Automated plot digitizer (WebPlotDigitizer-style, but automatic) with an
interactive editor for correcting points. Built for pulling literature data
into mechanistic-model calibration; designed so it can later be hosted
publicly.

## Scope (decided 2026-12-02)

| Topic | Decision |
|---|---|
| Plot types, v1 | scatter (markers), line / time course (with or without markers) |
| Inputs | paper PDFs (use vector paths when present) and screenshots / PNG / JPG |
| Speed | interactive: one figure, results in seconds |
| Accuracy target | within ~1% of axis range before manual correction |
| Figure understanding | offline by default (local OCR + CV); optional Claude vision API |
| Users | public eventually: Python backend + browser editor |
| Editor | drag, add/delete, reassign series, re-anchor axes, box-select |
| Output | CSV per series + re-editable JSON project file |
| Validation | synthetic benchmark with exact ground truth |

## Roadmap

0. **Benchmark and scoring**: done
1. **Raster core**: working end to end, being tuned (see Stage 1 status)
2. **Editor**: first version working (FastAPI backend + browser overlay editor, CSV/JSON export)
3. Vector-PDF path (PyMuPDF drawing paths → exact coordinates)
4. Optional Claude mode for hard figures (labels, legends, multi-panel)
5. Hosting

### To do
- [ ] **Error bars (SD) in markers-only output.** Extraction exists (full mode,
  `eb.rec` 0.64 on PK) but is switched off in markers-only mode (2026-12-03,
  user's call: markers first). Bring back once marker series are reliable.
- [ ] Crowded early time points (overlapping markers of one series)
- [ ] 45° rotated tick labels; coloured markers with black outlines

## Layout

```
digitizer/            the product
  pipeline.py         digitize(image) -> figure JSON (runs the stages below)
  axes.py             plot area (spines or filled panel) + tick marks, sub-pixel
  labels.py           tick-label segmentation, OCR (RapidOCR), RANSAC axis fit
  series.py           colour layers, markers, line tracing, legend masking
  image.py            loading, background, ink, run-length helpers
  calibration.py      pixel <-> data mapping, least-squares fit from ticks
  schema.py           the figure JSON format (truth, output, project file)
bench/                benchmark
  runner.py           run the digitizer over a truth set in parallel
  stages.py           per-stage diagnostics (plot area / ticks, calibration)
  generate.py         synthetic figures + exact ground truth
  score.py            metrics
  baselines.py        oracle / noisy reference predictors
  overlay.py          draw truth/prediction on the image, contact sheets
  __main__.py         CLI
editor/               browser editor
  server.py           FastAPI app: upload, PDF page render, crop + digitize, save, export
  project.py          project folders, pixels -> data, CSV
  static/             index.html, editor.js, editor.css (no build step)
tests/
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,editor]"
tools/fetch_models.sh        # optional: English/digits OCR model (see "OCR model" below)
```

## Benchmark usage

```bash
.venv/bin/python -m bench generate --n 300 --out data/synth_v1 --seed 0
.venv/bin/python -m bench baseline oracle --truth data/synth_v1 --out preds/oracle
.venv/bin/python -m bench score --truth data/synth_v1 --pred preds/oracle
.venv/bin/python -m bench run --truth data/synth_v1 --out preds/v9          # the real digitizer
.venv/bin/python -m bench score --truth data/synth_v1 --pred preds/v9
.venv/bin/python -m bench.stages axes --truth data/synth_v1 -v               # stage diagnostics
.venv/bin/python -m bench.stages cal --truth data/synth_v1 -v
.venv/bin/python -m bench sheet --truth data/synth_v1 --out reports/sheet.png
.venv/bin/python -m pytest -q
```

A digitizer is benchmarked by writing one figure JSON per truth file (same
name) into a prediction folder, then running `score`.

### What gets generated

Each figure has a raster (`.png`, or `.jpg` for compressed variants), a vector
`.pdf`, and a `.json` holding the truth: data points and their pixel positions,
axis calibration, plot-area box, every labelled tick (value, pixel, raw and
clean label text, major/minor), the legend box and the generator tags.

Variation across easy / medium / hard: 1–4 series; scatter, line, line+markers
and mixed figures; linear and log axes; 6 matplotlib styles (including gray
backgrounds); 5 palettes including all-black series told apart only by marker
or line style; filled and hollow markers; grids, minor ticks, despined axes;
legends; 72–200 dpi; JPEG quality 60–95; clustered/overlapping points;
PK-like curve shapes and nominal sampling times.

### Metrics

Everything is in **% of axis range** (log space on log axes); distances are 2-D.

- `pass`: every series found, recall/coverage ≥ 0.95, precision ≥ 0.95,
  mean error ≤ 1%. Effectively "needs no touch-up".
- `edits`: editor actions needed per figure (drag + add + delete) for
  scatter points and line vertices. This is the user-facing number to drive down.
- `sc.rec` / `sc.prec`: scatter recall and precision (match within 2%).
- `ln.cov` / `ln.prec`: share of the true curve found, and share of the
  predicted polyline that lies on the true curve.
- `err%`: median over series of the mean point error. `cal%`: axis
  calibration error at the axis ends.

Points under the legend are optional: not finding them costs nothing, but junk
picked up from the legend still counts as a false positive.

### Reference scores (synth_v1, 300 figures, seed 0)

| predictor | pass | edits/fig | err% | cal% |
|---|---|---|---|---|
| oracle (reads truth) | 100% | 0.00 | 0.00 | 0.00 |
| noisy: 1 px jitter, 1 px cal error, 2% missed / 2% junk | 77% | 0.71 | 0.25 | 0.30 |
| noisy: 2.5 px jitter, 3 px cal error, 5% / 5% | 45% | 4.68 | 0.68 | 0.98 |

The first noisy row is roughly a good WebPlotDigitizer session done by hand,
so it's the bar for Stage 1.

## Findings that matter for Stage 1

- **Marker centre ≠ pixel centroid for asymmetric markers.** Matplotlib
  centres markers on their bounding box. A triangle's area centroid sits
  ⅓ of its half-height away (≈2.4 px for a 10 pt marker at 100 dpi). Locate
  markers by bounding-box centre or by template matching, not by blob centroid.
- **Raster noise floor.** Agg places markers on whole pixels (up to ~1 px off;
  the direction depends on marker shape and snapping). Real matplotlib PNGs
  carry this error. The benchmark renders at 4× and box-downsamples, so its
  truth is accurate to ≤ 0.25 px.
- **Few labelled major ticks.** Log axes spanning under a decade often have one
  labelled major tick plus labelled minor ticks (`2×10^3`). Calibration must
  use minor labels too.
- Legends overlap data in a meaningful share of figures (109/300 have a legend).

## Stage 1 status (2026-12-02)

`digitize(path)` runs: plot area → ticks → tick-label OCR → RANSAC axis fit →
grid/tick/legend clean-up → colour layers → markers / line tracing → JSON.

**Benchmark (synth_v1, 300 figures):**

| | pass | edits/fig | err% | notes |
|---|---|---|---|---|
| easy | 70% | 4.3 | 0.08 | |
| medium | 40% | 19.9 | 0.08 | |
| hard | 14% | 67.1 | 0.20 | |
| overall | 41% | 30.4 | 0.11 | bar to beat: noisy_good 77% / 0.71 |

By kind: plain lines 60% pass (coverage 1.00, error 0.07%), line+markers
49%, scatter 32% (recall 0.94, precision 1.00).

**Stage diagnostics:** plot area found on 100%, median edge error 0.7 px;
ticks found 90% at 0.12 px; axis calibration within 1% on 94% of axes
(linear 99%, log 71%).

**Speed:** about 1.0 s per figure (median, one core, warm OCR), 90th percentile
2.6 s. OCR was 1.8 s until crops stopped being padded to 320 px wide.

### What fails most (in order of cost)

1. **Several series in one colour** (all-black / gray palettes): lines get
   fragmented and marker shapes are not used to tell series apart.
2. **Calibration failures** (21 figures): crowded or overlapping minor-tick
   labels on log axes, 72-dpi JPEGs, axis titles taken for tick labels.
3. **Scatter**: one or two missed points in tight clusters fail "pass" even
   at 0.94 recall.
4. **Mixed figures** (line + scatter in one plot): series assignment.

### Design notes learned on the way

- Tick strokes are confirmed by starting at the axis (≤ 1 px gap); otherwise
  tops of label digits get taken for ticks.
- seaborn "whitegrid" draws no tick marks; label centres stand in.
- OCR crops are built from each label's own glyph pixels; padding leaked the
  "0" of a base into its exponent ("10²" → "12").
- A missing decimal point (too faint at 72 dpi) is restored from the
  unusually wide gap it leaves between glyphs.
- On log axes a label is attached to the *longest* nearby tick, since minor
  ticks crowd the major one.
- Line width is measured after a first marker-removal pass; marker interiors
  otherwise inflate it and the opening erases the markers.
- Markers on lines: solid blobs from morphological opening first, then bumps
  in line thickness as a fallback (hollow, x, +, small markers).

## Stage 1, round 2: PK profiles, log axes, same-colour series (2026-12-02)

New benchmark family `--difficulty pk` (data/pk_v1, 120 figures, seed 1):
mean concentration–time profiles from a dose-escalation study. 3–6 dose
cohorts, nominal sampling times (0.25 h … 168 h), mostly semi-log (80%),
mostly black/gray (65%) so cohorts differ only by marker shape, fill and line
style; SD error bars on 60% (both sides or upper only, with/without caps),
log labels as 10^n, 0.1/1/10 or 1,000; sometimes cohorts dodged in x.
Truth includes the error-bar ends (`yerr`).

| PK set | pass | edits/fig | line coverage | calibration within 1% | error-bar ends found |
|---|---|---|---|---|---|
| before (v9 code) | 1% | 232 | 0.65 | 65% of figures | – |
| now | 21% | 68 | 0.97 | 94% of figures | 67% (err 0.24% of axis) |

Semi-log figures: 26% pass, 35 edits; black figures 25% pass, 21 edits.
General set (synth_v1) moved from 41% → 45% pass, 30.4 → 27.1 edits
(line+markers 49% → 58%).

What changed:
- **Axis fit chooses among candidate ticks.** Each label keeps every tick
  within reach; the RANSAC picks the set that fits one axis model, preferring
  ticks at the label centres. (Inward ticks are imitated by data lines
  touching the spine, and log minor ticks repeat each decade, so "longest
  tick" was wrong.)
- **Plain decade labels** (1, 10, 100 or 0.1, 1, 10) force a log axis; a stray
  "0" (the other axis's corner label) no longer vetoes the log model;
  thousands separators parse; unreadable exponents are inferred from
  evenly spaced neighbours; duplicate plain "10" labels are exponents lost.
- **Spines up to ~1.2% of the image thick** (300 dpi) are accepted.
- **Same-colour series by linking markers** (`series.link_markers`): every
  pair of markers is scored by how much of the straight segment between them
  is inked (outside markers and error-bar strips), and an assignment gives
  each marker at most one successor/predecessor. Chains are series. Works
  through crossings and dashed lines; touching markers are judged on their
  joint ink; steep segments inside the error-bar strips are judged on their
  middle. Runs first for every colour layer; falls back to the old tracker
  when the chains do not explain the layer's line ink.
- **Hollow markers**: small compact holes are filled before marker detection.
- **Anti-aliasing fringe layers** (dark gray around black) are merged back.
- **Legend detection** requires text-like glyph rows (tall, varied widths, one
  baseline): rows of dashes and markers were being masked as legends.
- **Error bars** (`series.error_bars`): from each marker's edge, walk the
  strip at its x while (faint) ink continues. Output: per-point
  `yerr: [[low, high], ...]` in data units (null where no bar).

Still failing, by cost:
1. **Crowded early time points** (0.25–2 h on a 72–168 h axis): markers of one
   cohort overlap; about 1 in 4 missed vertices. A human can't resolve these
   well either; the editor will need a fast "add point" here.
2. **Markers clipped at the axes edge** (matplotlib clips at the axes box, so
   a t = 0.25 h marker is half drawn): hollow ones are not detected.
3. **Gray palettes with several grays** (0% pass): grays on one ray from the
   background are hard to separate by colour.
4. **Linear-scale PK** (4% pass): low-dose curves pile up near zero.
5. Remaining log-axis misses in the general set: crowded minor-tick labels
   ("2×10⁻²"), 72-dpi JPEG labels.
6. One slow outlier (11 s): pairwise marker linking is O(n²) in Python.

Tools: `tools/series_sheet.py` (each predicted series in its own colour),
`tools/missed_markers.py` (where vertices are missed: crowded vs free, by
index along the series).

## Stage 2: editor (2026-12-03)

```bash
.venv/bin/python -m editor          # http://127.0.0.1:8770
```

Open a PDF or image (or paste a screenshot / drop a file) → for a PDF pick the
page → drag a box round the figure → **Digitize** → correct → **CSV** /
**Project JSON**. Projects are saved as you edit (`projects/<id>/`, git-ignored)
and listed on the start page.

- The editor edits **pixel positions**; data values are recomputed from the
  two anchors per axis on every save, so re-anchoring an axis moves the
  numbers, not the markers. A project is the figure JSON with `pixels` and
  `yerr_pixels` per series.
- Overlay colours are a distinct palette per series (all-black PK figures
  would otherwise be unreadable); "Draw in the figure's own colours" switches.
- Select / drag points (error-bar ends move with them), box select, Delete,
  1–9 or "Move to series" to reassign, "New series from selection",
  double-click or the Add tool to add (a line series inserts the point where
  it lengthens the path least), drag error-bar ends, add / remove bars, drag
  the ◆ axis anchors and type their values, linear/log per axis, undo/redo,
  arrow-key nudge, wheel zoom with pixelated view, space/right-drag pan, a 5×
  loupe while dragging.
- CSV: `series, x, y[, y_err_low, y_err_high]`, the bar ends as absolute values.
- First run: "Try an example PK profile" on the start page digitizes a bundled
  3-cohort semi-log figure with SD bars (`editor/static/examples/`), and a
  one-time tip explains drag / double-click / delete / number keys.

Checked: API tests (upload, PDF page, crop, digitize, save, export, bad
input, re-anchoring); in the browser, drag, reassign, add, delete, 4× undo
(back to the exact original), box select, error-bar end, anchor drag, zoom,
autosave, CSV.

**PDF resolution matters.** PK figures rendered from their PDFs pass 10% /
37% / 23% / 33% at 100 / 150 / 200 / 300 dpi (30 figures), and higher
resolutions split curves into more spurious series (1.4× the true count at
150 dpi, 2.1× at 300). Pages are rendered at 150 dpi. The pipeline should be
made resolution-independent (or normalise the scale) before the vector-PDF
stage.

### OCR model

RapidOCR ships PaddleOCR's PP-OCRv4 recognition model trained on Chinese +
Latin text, which occasionally returns a CJK glyph for a tiny exponent. The
English/digits PP-OCRv4 model (`tools/fetch_models.sh`, 7.7 MB, from
RapidOCR's model repository) was tried on 2026-12-03 and is **worse** here:
axes calibrated within 1% fall from 94.2% to 92.0% (synth_v1; PK 97.1% → 96.7%)
because it drops small minus signs and decimal points ("−91.3" → "91.3",
"0.4" → "04"), and it is ~20% slower. The bundled model stays the default;
`PLOTDIG_OCR_MODEL=en` selects the English one.

## Improvement loop (from 2026-12-03)

Bar: a figure **passes** when every series is found, recall/coverage ≥ 0.95,
precision ≥ 0.95 and mean error ≤ 1% of the axis range. Target: beat the
noisy_good baseline (77% pass, 0.71 edits/fig) on synth_v1 and pk_v1, then
keep going. `tools/failures.py TRUTH PRED` gives each failing figure's first
failing criterion; `tools/extras.py` describes the extra predicted series.

| run | change | synth_v1 pass / edits | pk_v1 pass / edits |
|---|---|---|---|
| v11 / pk_v21 | baseline (round 2 code) | 45% / 27.1 | 21% / 68.1 |
| v12 / pk_v22 | drop a series lying on top of a longer one (light marker faces, marker chain + its line traced twice) | 46% / 27.1 | 21% / 62.8 |
| v15 / pk_v25 | scatter layers: single-marker size from the small end of the blob sizes (when many markers touch, the median blob is a pair) and split blobs much wider/taller than one marker | 46% (138, +1) / 27.3 | 21% / 62.8 |
| v16 / pk_v26 | scatter: split overlapping markers by coverage (add template placements while each explains ≥ 8% of the blob's ink not yet explained, until ≥ 97% is) instead of greedy correlation peaks, which suppressed the hidden neighbour | 48% (145, +7) / 27.1 | 21% / 62.8 |
| v17 / pk_v27 | labels: faint superscripts read by a second look where an exponent sits (lower threshold, contrast stretched) when an axis is written as 10ⁿ; lost decimal points restored from the axis's shared format ("−890" → −89.0, not on plain-decade axes); fullwidth digits | 48% / 27.5 (calibration fails 29 → 25, series found 86% → 88%) | 21% / 62.8 |
| v18 / pk_v28 | drop series of ≤ 3 points next to series at least twice as long (crossing offcuts, junk); simulated first on saved predictions: ≤ 3 gains the most without losing real series, ≥ 5 starts losing them | 49% (147) / 27.5 | 25% (30) / 63.1 |
| v21 / pk_v31 | scatter no longer read as lines: marker chains need line ink between markers (≥ 25% of line width × visible link length; touching chains need ink outside the markers), and a large thin component counts as a line piece only if elongated or long (`x` / `+` markers are isotropic) | 50% (149) / 27.3 | 26% (31) / 63.2 |
| v24 / pk_v34 | gray palettes: colours on one ray from the background (black = dark gray at partial alpha) are assigned at stroke cores, preferring the colour that explains the core at full opacity; edge pixels follow the strongest neighbouring core. A darker-gray layer whose pieces end on the black layer (a thin black line never reaches full black) is merged back | 51% (152) / 26.6, gray 3 → 6 of 33 | 29% (35) / 59.6, gray 0 → 4 of 16 |
| v28 / pk_v38 | small figures (< 700 px): when the axis reading is weak (failed, or < 75% of labels agree), read the labels again 2–3× upscaled (bicubic) and keep it if more labels agree; series stay at the original resolution (upscaled, curves break into junk: edits 27 → 40 synth, 60 → 110 PK). Lost superscript minus signs restored: pure powers of ten must rise evenly along the axis, flip the fewest signs that make them | 53% (158) / 26.7, calibration fails 25 → 14 | 29% (35) / 62.9, series found 93% → 96% |
| v29 / pk_v39 | overlap split tuned: blobs from 1.05× a marker's area (was 1.12×), a placement must explain ≥ 6% of the ink (was 8%); 1.0× / 4% over-splits (precision fails 8 → 15, 156 pass) | 54% (161) / 26.8 | 29% (35) / 63.0 |
| v32 / pk_v42 | from real figures (below): spines must be ≥ 80% as long as the longest candidate (a rotated axis title was taken for the left spine); labels read as CJK glyphs re-read with the English model; legend rows with descenders, legend boxes reach their symbols; one-colour "observations + fit line" layers give the markers as one series; same-colour series split by marker shape when the chain links are not drawn | 55% (164) / 24.3 | 30% (36) / 59.9 |

Real figures (2026-12-03): 8 published PK figures (11 panels; kept in
`data/real_v1/`, not in git, as they are journal figures). Unlike the synthetic
sets they plot observations as markers with a model fit as a line of the same
colour that does not pass through them, and black-and-white figures tell
series apart only by marker shape. Changes from them, judged on overlays
(`tools/diag_real.py` for axes without truth):
- the y-axis title was taken for the left spine on 4 of 11 panels; now only
  spine candidates ≥ 80% as long as the longest are kept (title runs are about
  half the spine);
- small crowded tick labels read as CJK glyphs by the bundled model are read
  again with the English model, when present;
- marker-shape clusters (IoU of marker outlines, lines removed, average
  linkage) give one series per shape when chained links are not drawn: under
  30% of links have ink along their middle (fit-style chains 9–16%, drawn
  lines ≥ 40%). Fit lines beside markers are not emitted.
- the editor keeps the axis that calibrated and still extracts the series
  when the other fails (a panel sharing its x axis with the one below): the
  user sets only the missing anchors (the JSON also had a NaN that broke the
  response);
- error bars beside fit lines must be thin stems (a fit line passing just
  above a marker is no bar), and a triangle's apex is part of the marker.
Still wrong on real figures: x labels rotated 45° (not read); a panel with no
x labels of its own (shared axis); filled circles, squares and triangles of one
size merge into one cluster; coloured markers with black outlines add a black
layer; crowded first time points.

Why figures fail (v12 / pk_v22, first failing criterion): extra predicted
series 61 / 50, low recall or coverage 51 / 19, calibration 29 / 6, a true
series missed 18 / 15, low precision 4 / 5. Most extra series are pieces of
real curves: split where same-colour cohorts cross or crowd (≈100 on PK),
continuations not joined (≈60), duplicates (≈30).

Plain-line coverage misses (v29): whole stretches untraced by any series,
flat and steep alike (miss rate 36% / 48% / 52% for < 30° / 30–60° / > 60°),
half in black/gray palettes; converging curves where one hides the other.
Extending a curve that ends on top of another along it (simulated) loses
2–4 figures: many curves that end next to another really end there.

Known series count (simulated with the true count on legend figures, v28 /
pk_v38): merging same-colour pieces and dropping the smallest down to k
lifts synth only 158 → 164, PK 35 → 36. Not worth building legend-row
counting for this alone.

Pass rate by resolution (v24, synth): 120–200 dpi 60–80%, 100 dpi 38%,
96 dpi 14%, 72 dpi 9%. At 72 dpi most failures were calibration.
Nearest-neighbour upscaling of the whole figure was worse (100 dpi 22 → 14).

Pass rate by plot style (v18, synth): default 72%, every other style
26–39%, seaborn "ticks" 9%; gray palettes 3/33 (PK 0/16); 4-series figures
2/26. Joining x-disjoint curve pieces was simulated on saved predictions
and gains only ~1 figure per set: failing figures nearly always have
several problems at once.

Tried and reverted (v22): splitting same-colour scatter layers by marker
shape (size, box fill, aspect, centroid offset, hole share; clusters chosen
by silhouette). The 9 synth figures with several same-colour scatter series
(0 pass) got more series found and edits fell (synth 27.3 → 26.7, PK
63.2 → 60.6), but 5 single-series figures split falsely and pass fell
149 → 144: false splits score as well as real ones (silhouette 0.6–0.76,
gaps up to 18). Needs another cue, e.g. the legend's marker samples.

PK misses (pk_v31): of 981 missed true vertices, 294 are a curve's first
point and 357 its 2nd–4th: early samples buried in heavily overlapping
markers, often unresolvable by eye too. Attaching unlinked markers left of
a chain's start changed nothing (they are lost before linking).

Scatter misses (v12, synth): 578 true points missed; 334 overlap a neighbour
by more than half a marker, 150 touch one, 94 are isolated (whole series or
colour layer lost). Filled circles are found almost perfectly (mean recall
0.99); triangles, pentagons, hexagons and thin `+`/`x` markers are not
(0.57–0.81). Applying the marker-size rule to line layers (PK) made things
worse: error-bar caps and clipped markers sit at the small end there.

## Markers only (2026-12-03)

The figures come from other people's modelling; the observed data (markers)
are what matters, not the fit lines. So:

- `digitize()` defaults to **markers_only=True**: one scatter series of
  marker centres per marker series; plain lines (model fits) and error bars
  are left out. The editor uses this mode. `markers_only=False` is the full
  extraction, which the benchmark runner uses.
- **Markers-only score**: `python -m bench score ... --markers` keeps only
  series drawn with markers, on both sides, as scatters (figures without
  markers are left out). Pass = every marker series found, recall and
  precision >= 0.95, mean error <= 1%.

| run | synth full pass / edits | synth markers pass / edits / recall | PK full pass / edits | PK markers pass / edits / recall |
|---|---|---|---|---|
| v33 / pk_v43 | 55% / 24.3 | 21% / 15.1 / 0.92 | 30% / 59.9 | 2% / 22.7 / 0.80 |
| v34 / pk_v44 (extend_back spacing) | 55% / 24.0 | 26% / 14.7 / 0.92 | 29% / 60.8 | 4% / 22.3 / 0.80 |
| v35 / pk_v45 (radial shapes) | 55% / 23.9 | 26% / 14.8 / 0.93 | 28% / 59.3 | 4% / 21.7 / 0.80 |

The markers-only score is much **lower** than the full one: line coverage
passed figures whose markers were partly missed. On black-and-white figures
it is worst (black multi-series: synth 0/19, PK 2/69 at v33).

Changes:
- `extend_back` (hidden early markers) took steps of 1 px along the line,
  adding false markers; a new marker must now be >= 1 marker radius away.
- **Shape comparison** (`_shape_dist`): radial outline r(theta) over 48
  rays, sub-pixel edge, centre shifts +-2 px in half-pixel steps, trimmed
  mean dropping the 30% most different rays (lines and error bars leaving
  the marker), +1 for hollow vs filled. Within a shape 0.02-0.04, between
  shapes >= 0.09 (filled o/s/^/v/D). Shape-group purity on black PK figures
  0.61 (patch IoU) -> 0.88.
- Grouping: tight clusters (cut 0.06, >= 3 markers) are prototypes; the
  rest join the nearest prototype. A shape group holding stacked series
  (same marker, several doses) is split by vertical order per time point.
- Shape groups win over marker chains when the chains are more numerous
  than the shapes (chains broken at crossings).
- Real panels: the Mouse panel (filled o, filled ^, open square) now gives 3
  correct series (one stray point); before, the filled shapes merged. r01:
  late points grouped by shape correctly; the crowded first 50 h still mixed.

What limits B/W figures now is **detection**, not grouping: on black PK
figures 84% of markers are found; markers within 2 radii of another are
found 69-75%, isolated ones 93%. Tried: template matching per shape
(TM_CCOEFF_NORMED with a disk mask): recall 0.71-0.79 at precision
0.75-0.85, no better than blob detection, not adopted. Next: resolve
overlapping markers (crowded early time points, coinciding late points).

**Scorer fix (2026-12-03).** Point pairing was a plain min-sum assignment:
one far extra point (a legend symbol, say) could shift a run of correct
pairs onto their neighbours and count them as misses (fig_00113 PK: 2/7 →
5/7). Pairing now maximises the pairs within tolerance first. Benchmark data
unchanged. Rescored v35 / pk_v45: markers right 64% synth, 74% PK
(4,263/6,701 and 3,516/4,778); markers-only pass 26% / 4%, edits 14.6 / 21.0.

## Real figures, markers-only path (2026-12-03, loop)

Hand truth for the 11 real panels (`data/real_v1/truth/*.json`, not in
git: marker centres per series in pixels, with a tolerance). **Test set
(not tuned on): real_06 (r06) and real_08 (r08a, r08b)**; the rest is the
training set. `python tools/real_score.py` digitizes every panel and prints,
per panel: series found / true, markers found (any series), markers in the
right series (series paired by Hungarian on matched counts), extra points.
r05a/r05b are individual-animal plots (5 px hollow markers, 2-3 stacked per
time); their truth is approximate.

Why r01 and r03 differed: r03 is the same figure saved at 63% size
(504 x 396 vs 800 x 630). Markers of 10 px lost their shape. Markers are now
read with the figure scaled to a 1000 px side (the plot area found at the
original size is scaled, not searched again).

New markers-only extraction (`_marker_series`; full mode unchanged):
- stroke width per layer from its traced lines (the figure's for layers of
  markers alone); marker blobs by an opening wider than the line;
- a line of another colour drawn over a marker (the fit line through red
  squares) is closed over; darker ink hugging a coloured fill (black or
  dark-shade outlines, r04 and r07) joins the fill; a marker two layers find
  is kept by the more saturated one (the fill, not its outline);
- the crop reaches past the spines (markers at t = 0 straddle the y axis);
  there, and at tick positions, only neutral ink is blanked;
- **legend symbols are shape prototypes**: legend rows come from the
  left-aligned text column (also above the plot area, where r01's legend
  sits), the symbol left of each row is matched against the colour layers,
  and every marker joins the prototype it resembles most. This gave the
  right series count on every training panel. Without a legend, shapes are
  clustered (prototypes from markers clear of others), and two shape groups
  that never share a time point are one series;
- overlapping markers: the typical marker area is each blob's area scaled
  by short / long side (stacks of replicates are tall); a layer with one or
  two blobs uses the figure's marker size; blobs too thin for a marker
  (dashes of a dashed fit) are dropped;
- text height from the y tick labels (45-degree x labels made it 2.6x too
  large, and curve labels such as "12 mg/kg" were read as markers).

| panels | series right | markers found | in the right series | extra |
|---|---|---|---|---|
| train (8 panels, 422 markers), start | 1/4 of the 4 then annotated | 76% | 66% | 75 (4 panels) |
| train, now | 7/8 | 77% | 67% | 37 |
| test (3 panels, 108 markers), now | 2/3 | 80% | 64% | 6 |

Per panel now (found / right series): r01 97% / 79%, r02a 100 / 100,
r02b 88 / 88, r03 84 / 68, r04 88 / 88, r05a 52 / 44, r05b 73 / 55,
r07 81 / 81; test r06 61 / 52, r08a 97 / 79, r08b 87 / 63.

Still wrong: the crowded first time points (r01, r03, r08b: series mixed
where 5-7 markers overlap within a few pixels), individual-animal stacks in
r05 (markers barely thicker than the dashed fits), r06's orange circles
hidden behind blue triangles.

Full-mode benchmarks after these changes (shared code: crop, ticks, legend
rows, outline absorption, text height): synth v37 56% pass / 22.5 edits
(v35 55% / 23.8), PK pk_v47 27% / 61.7 (pk_v45 28% / 58.6).

Tried and dropped: a smoothness prior when assigning markers to legend
prototypes (each series' curve through its clear markers; no gain on the
training panels); template-correlation peaks to split crowded blobs (fewer
markers than the cover split on solid overlaps; no gain on hollow stacks).

**Iteration 2 (2026-12-03).** `tools/real_score.py` gained `misgrouped()`
(markers found but in another series). Most costly on r01/r03 after the
crowd: open squares crossed by the fit line read as *filled* (hollowness
0.47 against the 0.5 cut: the line filled their centre), so they joined the
filled squares. Hollowness is now the share of the marker's centre not
covered by thick ink (opening wider than the line): outlines and lines drop
out, solid fills stay. Same measure for legend symbols.

| | series right | found | right series | extra |
|---|---|---|---|---|
| train | 7/8 | 77% | 69% (r01 79 -> 87%, r03 68 -> 74%) | 37 |
| test | 2/3 | 78% | 70% (was 64%; r08a 91%, r08b 77%) | 5 |

Benchmarks unchanged (v38 56%, pk_v48 27%). Tried and dropped: matching
each legend symbol inside crowded blobs (low correlation on solid
overlaps; no gain); rejecting long sloped blobs as dashes (also removed
chains of overlapping early markers); keeping faint near-white tints (r05a's
pink layer is the red fit's dashes, not the squares).

**Iteration 3 (2026-12-03).** r07 truth re-read (the diamond on the y axis
is centred at x 71, not 66). r05b: thin dark outlines of a blurred scan
unmix as grey, so navy diamonds landed in the grey-green layer. Each
marker's colour is now read from its own darkest ink (the core, not the
blurred rim) and the marker moves to the series whose colour explains it
>= 10% better, when that colour has one series (`_recolour`).

| | series right | found | right series | extra |
|---|---|---|---|---|
| train | 8/8 | 78% | 72% | 35 |
| test | 2/3 | 78% | 70% | 5 |

Benchmarks unchanged (v39 56%, pk_v49 27%). Curve labels inside the plot
("25 mg/kg" crossed by the dashed fit) still read as markers in r05b.

## Structure-first digitization (2026-12-03, in progress)

Pixel heuristics alone kept trading one figure against another. The new flow
splits the job: **structure** (panels, legend titles + legend symbol positions,
axis anchors where tick labels are unreadable, sampling times) comes from a
reader (a person or a vision model); **localisation** is done in pixels; then
**review** with click-snapping.
- `digitize(..., hints=[{name, color, patch}], area_box=, axes=)`: legend-seeded
  colour layers, legend symbols as shape templates, series named by legend title.
- `digitizer/snap.py`: time-grid snapping (per series colour, marker centres as
  distance-transform peaks at each sampling time; replicates mode; hollow
  markers by ring correlation) and `refine_clicks` (approximate clicks snapped
  to the marker centre: ring correlation for hollow, deepest point for filled).
- `tools/run_spec.py data/real_v2/spec.json`: runs a spec (crops, series, axes,
  times, fixes), combines linked linear/log panels (keeps the more precise
  reading per point), writes overlays to `reports/spec_runs/`.

Status: new figures 1 (4 panels), 2, 6, 3A digitized and reviewed; 3B, 4, 5,
7, 8 (partly run), 9-14 and the 8 earlier figures not yet done.

## MCP server + skill: agent-driven digitization (2026-12-07)

The automatic pipeline kept failing on structure (how many series, which symbol is which,
panels, unreadable tick labels), which an agent that can see reads easily. So the tool is
now also an MCP server (`digitizer/mcp_server.py`, `digitizer_*` tools over
`digitizer/workspace.py`) with a skill (`skills/plot-digitizer/`). The agent supplies
structure (panels, axis anchors, legend titles and symbol positions); the tools do pixel
work (legend-constrained extraction, time-column snapping, snapping clicks to marker
centres) and draw views for the agent to check. Plugin manifest in `.claude-plugin/`.

**Evals** (`evals/`): a fresh headless Claude Code session gets a figure and a user-style
request, digitizes it with the plugin, and is graded against truth in data space
(`grade.py`): series matched by legend title, points within max(3 figure px, set tolerance);
pass = late-half recall >= 0.95, overall >= 0.85, all series named, few late extras.
Cases and truth are not in git (journal figures). Truth: the 8 earlier figures (hand truth,
re-centred on marker box centres) and the 14 new ones (reviewed digitizations).

Lessons that changed the code or the skill: snapping to a triangle's deepest point reads
low (box centre is the data point; offset measured on the legend symbol); a marker must
belong to one time column; axis anchors snap to detected ticks; keep snapping on except for
fused markers; linked linear/log panels pair readings by nearest time. Several "agent
failures" were errors in my truth (auto-read axes, hand clicks 2-4 px off), checked marker
by marker against the image.

Sonnet, one run per case (2026-12-07): **20 / 22 pass**. Not passing: new04 (late 0.86: a
marker hidden behind another, rings on oscillating curves), new07 (late 0.93: a 267 px
population plot of ~150 fused dots). Cost $0.31-1.07 per figure. Groups whose truth is
itself uncertain are marked `approximate` (1.5x tolerance, no extras count).
