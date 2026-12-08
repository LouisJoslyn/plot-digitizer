# Blind agent evals

A fresh headless Claude Code session gets one figure and a user-style request, digitizes it with
the plugin (skill + MCP server), and is graded against known values.

```bash
pip install -e ".[dev]"
evals/run_all.sh sonnet            # the three example cases, 3 at a time
evals/run_eval.sh colour_doses sonnet
```

The runner is not a sandbox: the agent may read files, and the answer keys are in this
repository. The prompt confines it to its run folder; check the trace (`runs/*.jsonl`) if that
matters to you.

Each run is billed to your Claude account (about $0.30-1.10 per figure in our runs).

- `examples/<name>/`: synthetic PK figures with exact truth (`python evals/make_examples.py`).
  They are clean, easy figures. The black-and-white one keeps early points apart and has no hollow
  circle: overlapping markers and hollow circles are weak spots of the automatic extraction.
- Your own cases: a folder like `examples/`, then `CASES=/path/to/cases evals/run_all.sh sonnet`.
- Grading (`grade.py`): series are matched by legend title, points within a tolerance in data
  space. A case passes with >= 95% of the later-half time points, >= 85% of all points, every
  series named, and few extra late points. Truth can mark panels `approximate`,
  `unrecoverable` or `ignore_y_below` where a figure does not resolve its own markers; results
  list those.
