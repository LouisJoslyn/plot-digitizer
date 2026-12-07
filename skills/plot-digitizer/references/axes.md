# Axes

`digitizer_axis_suggestions(project_dir, panel)` reports the plot area, tick mark positions
(panel pixels) and, when the tick labels were readable, a calibration. Small or low-resolution
figures often defeat the label reader; tick *positions* are usually still right.

To calibrate yourself, `digitizer_set_axes(project_dir, panel, x=[pa, va, pb, vb, "linear"],
y=[pa, va, pb, vb, "log"])`:
- use the first and last labelled ticks (far apart = precise);
- the pixel of a tick is the tick mark's centre (or the gridline), not the label's;
  zoom on the axis with `digitizer_view(region=...)`, a grid of 1-2 px;
- y pixels grow downwards: the top tick has the smaller pixel;
- log axes: values are the decade labels (0.1, 1, 10); decades are equally spaced, use this
  to check: (p(1) - p(10)) should equal (p(10) - p(100));
- several panels sharing an axis (no tick labels of their own) take the values of the panel
  that has them, at their own pixel positions.

Check: after extraction, `digitizer_replot` puts the values back on the axis scale; a
known point (a marker exactly on a gridline) should read as that value.

Anchors you give within 4 px of a detected tick mark snap to it (the result says so). Use the
tick marks at the ends of the axis; never anchor on a label's text. If the automatic
calibration's decades are unevenly spaced or a label was misread, set the axes yourself.
