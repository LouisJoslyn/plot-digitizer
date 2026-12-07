# Series

`digitizer_define_series(project_dir, panel, name, symbol_xy=[x, y], r=7)`:
- **name**: the legend title verbatim ("0.8 mg/kg (n=4)", "1mg, single dose"). Legends often
  list fit lines and observations separately: define only the observations.
- **symbol_xy**: the legend symbol's centre in **figure** pixels (not panel pixels); it may
  sit in another panel. It is refined to the symbol blob; check the reported colour (white
  means you missed the symbol) and diameter.
- **r**: half-size of the patch around the symbol: about the symbol's radius plus 2 px.
- No legend (one series per panel titled "5 mg/kg IV", or unlabelled shapes): name it from
  the panel title or describe it ("open triangles"); give `color="#000000"` and, if shapes
  differ, a `like=` series or a symbol_xy on a clear data marker.
- `replicates=True` for individual-subject plots (several markers of one series at one time).

Series of one colour (black-and-white figures) are told apart only by symbol shape (filled vs
open, circle vs square vs triangle); give every one its legend symbol.
