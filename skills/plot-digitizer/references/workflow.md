# Workflow

1. **Open and look.** `digitizer_open(figure_path)` returns `project_dir`. Then
   `digitizer_view(project_dir)` shows the figure with a pixel grid. Identify:
   - every panel, and which ones hold observed data (markers); panels that only show model
     lines need no series;
   - legends and which panels they apply to (a legend in panel A often names panel B's series too);
   - panels that show the **same observations** on other axes (linear vs log views):
     add them linked (`linked_to`);
   - axis types (log axes have decade labels 0.1, 1, 10 ...; also check for broken axes).

2. **Panels.** `digitizer_add_panel(project_dir, "A", [x0, y0, x1, y1])` in figure pixels,
   including the tick labels. A single plot is one panel, e.g. "main".

3. **Axes.** See axes.md. Every panel needs x and y calibrated before extraction.

4. **Series.** See series.md. Names = legend titles, verbatim.

5. **Extract.** `digitizer_auto_extract(project_dir, panel, times=[...])` when series have
   distinct colours and you can read the sampling times (markers stand in columns at the
   nominal times); `auto_times=True` infers them; without times, or for series of one colour
   (black-and-white figures), the shape pipeline runs.

6. **Review.** See review.md. This is where accuracy comes from.

7. **Linked panels.** After both panels are reviewed, `digitizer_combine_linked(a, b)`: high
   values are read more precisely on the linear view, low values on the log view.

8. **Finish.** `digitizer_validate`, `digitizer_note` for anything not recoverable,
   `digitizer_export(fmt="csv")`, and optionally `digitizer_to_editor` per panel so a person
   can review in the browser editor. Tell the user what is certain and what is not.
