# Review

Accuracy comes from looking. For each panel:

1. `digitizer_view(project_dir, panel)` whole, then zoomed regions
   (`region=[x0, y0, x1, y1]`) of about 60-150 px, later times first.
2. For each series, check every marker has exactly one ring of the right series number, at
   its centre. The key under the image maps numbers to series.
3. Fix (keep `snap=True`, the default: it centres a point on its marker to a fraction of a
   pixel, which reading by eye cannot. Use `snap=False` only for a marker fused with others
   where the snap jumps to a neighbour (the reported shift is > half a marker); add those
   points in a separate call so the clear ones still snap):
   - missing marker: `digitizer_add_points(panel, series, [[x, y]])` at its approximate
     centre (read off the grid); it snaps to the marker; a reported shift > 3 px means check;
   - wrong series: `digitizer_reassign_points`;
   - stray (line piece, legend symbol, text, error-bar cap): `digitizer_delete_points`;
   - off-centre: `digitizer_move_point`.
4. Markers partly hidden behind another (same time, similar value): place them by the
   visible part; if nothing is visible, note it.
5. `digitizer_replot`: same number of points per series, same shapes and levels as the panel.
6. `digitizer_table`: values decline after the peak for PK profiles; a late point rising
   is usually a stray.

Early, crowded time points (several series overlapping within a few pixels, or one series'
markers fused into one blob): do your best, then `digitizer_note` that they are approximate.

## Before exporting

- **No duplicates or strays.** `digitizer_table`: two points of one series at (nearly) the same
  x and y are one marker counted twice; delete one. A point at a time where the series has no
  marker in the view (an error-bar cap, a line junction, legend or label text) is a stray:
  delete it. Extra points cost as much as missed ones.
- **One point per marker per time** (unless replicates): a series with more points than
  markers you can see in the view is wrong.
- Overlay rings are drawn at the stored positions: a ring off its marker means the point is
  off; move it (`digitizer_move_point`) or delete and re-add.
