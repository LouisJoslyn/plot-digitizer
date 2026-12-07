# Pitfalls seen on real figures

- **Same figure, different size**: small images are read upscaled; results should not depend
  on resolution, but tiny markers (< 6 px) lose their shape: rely on your review.
- **Legend outside the plot or above the plot area**: give symbol positions anyway (figure pixels).
- **Coloured markers with black (or darker) outlines**: define the series by the fill colour
  (the symbol's centre); outlines are handled.
- **Fit lines of the same colour through the markers**: extraction removes lines thinner
  than markers; dashed fits of thick lines can leave dash pieces: delete them.
- **Hollow markers**: crossing lines break their rings; snapping uses the legend ring.
- **Markers on the y axis (t = 0)**: half-hidden by the axis; still extractable, check them.
- **Linear and log views of the same data**: link them and combine; don't digitize the
  squashed low doses from the linear view.
- **45-degree tick labels, shared axes, unreadable labels**: set axes yourself.
- **Individual-subject plots**: replicates=True; heavy overlap means some subjects are not
  recoverable: note it with an estimate of how many.
- **Error bars**: not extracted (markers only); caps can be mistaken for markers: delete.
