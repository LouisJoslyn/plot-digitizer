---
name: plot-digitizer
description: Digitize observed data points (markers) from plot images such as pharmacokinetic concentration-time profiles in papers, for model calibration. Use when the user wants numbers out of a figure, a scatter/line plot, a PNG/JPG of a plot or a figure with subpanels, or mentions WebPlotDigitizer, digitizing, extracting data from a graph, or reading points off a plot.
license: MIT
---

# Plot digitizer

You and the tools split the work. **You read the structure** of the figure: which panels
there are, the axis tick values, the legend titles and which symbol belongs to each. **The
tools do the pixel work**: finding markers of the series you defined, reading them at the
sampling times, snapping approximate positions to marker centres, and drawing what is there
so you can check it.

## Setup

```bash
pip install "plot-digitizer[editor] @ git+https://github.com/LouisJoslyn/plot-digitizer.git"
```
Python 3.11 or 3.12. This puts `plot-digitizer-mcp` on the PATH.

Tools come from the `plot-digitizer` MCP server (`digitizer_*`). Read
`digitizer_guide("workflow")` (or references/workflow.md) before starting.

## Workflow (details in references/workflow.md)

1. `digitizer_open(figure)` then `digitizer_view(project_dir)`: look at the whole figure.
2. **Panels**: one `digitizer_add_panel` per subpanel that holds observed data, crop
   including its tick labels. Link panels that show the same data on other axes.
3. **Axes** per panel (references/axes.md): `digitizer_axis_suggestions`, check against the
   labels you can read, else `digitizer_set_axes` with two far-apart ticks per axis.
4. **Series** (references/series.md): one `digitizer_define_series` per legend entry that
   is an observation (not a model line), named **exactly** as the legend title, with the
   legend symbol's position (figure pixels). No legend: a descriptive name and a colour.
5. `digitizer_auto_extract` (with the sampling times if the series have distinct colours).
6. **Review** (references/review.md): zoomed `digitizer_view`s, latest time points first;
   fix with add / move / delete / reassign; `digitizer_replot` should look like the panel.
7. `digitizer_combine_linked` for linked panels, `digitizer_validate`, `digitizer_note`
   what could not be recovered, `digitizer_export`.

## Rules

- Later time points matter more than early ones: they carry elimination. Get them right
  first; say so when early, crowded points are approximate.
- Never invent points. A marker hidden or fused with others is noted, not guessed.
- Every number you give the user comes from `digitizer_table` / `digitizer_export`.
- Report per panel: series and point counts, what was fixed by hand, what is uncertain.
