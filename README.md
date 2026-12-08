# plot-digitizer

Get the data points out of a plot image, for example concentration-time profiles in a paper that
you want to calibrate a model against.

You (or your LLM agent) read the **structure** of the figure: panels, axis tick values, legend
titles. The tool does the **pixel work**: finding each series' markers, snapping points to marker
centres, drawing what it found so it can be checked, and exporting CSV.

It comes as:
- an **MCP server and Agent Skill**, so an LLM agent that can see images does the digitizing;
- a **browser editor**, to review and correct points by hand;
- a Python package.

Status: early (0.1). Review the output before relying on it.

## Install

Python 3.11 or 3.12.

```bash
pip install "plot-digitizer[editor] @ git+https://github.com/LouisJoslyn/plot-digitizer.git"
```

## Use with an agent

Claude Code, as a plugin (skill + MCP server; install the package first):

```text
/plugin marketplace add LouisJoslyn/plot-digitizer
/plugin install plot-digitizer@plot-digitizer
```

Any other MCP client: run the server command `plot-digitizer-mcp` (stdio). For Claude Code
without the plugin:

```bash
claude mcp add plot-digitizer -- plot-digitizer-mcp
```

Then ask, for example: *"Digitize the observed data in figure2.png for every dose group and give
me a CSV."*

The agent works in steps it can check: it defines panels and axes, names each series exactly as
the legend does, extracts, looks at zoomed overlays, fixes points, and writes down what it could
not recover (markers hidden behind others are noted, not guessed). Tools are `digitizer_*`; the
method is in [skills/plot-digitizer](skills/plot-digitizer/SKILL.md).

## Use the editor

```bash
python -m editor      # then open http://127.0.0.1:8770
```

Load a PNG, JPG or PDF, frame a plot, correct the points, download CSV. An agent can hand its
work to the editor with `digitizer_to_editor`.

## How accurate is it?

Measured with blind runs: a fresh agent (Claude Sonnet) gets a figure and a one-line request, and
is graded in data space (see [evals](evals/README.md)). The bar per figure is at least 95% of the
later time points and 85% of all points within tolerance, every series named as in the legend,
and few extras.

On 22 pharmacokinetic figures from journals (46 panels; not distributed here):
- every figure met the bar in at least one of its last two runs;
- the final repeat run was cut short, so run-to-run consistency is only partly measured: of the
  9 figures it completed, 8 passed.

Read these as optimistic. The tool was developed against these same figures, the answer keys
were corrected where checking the image showed the key was wrong, and the keys for 8 figures
began as reviewed agent output. Some panels are graded with looser rules because their markers
overlap too much to verify.

Weak cases: markers fused at early time points, markers hidden behind others, very small images
with many individual-subject points. Error bars are not extracted by the agent workflow.

Three synthetic figures with exact values are in `evals/examples/` so you can run it yourself.

## Development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

| Folder | Contents |
|---|---|
| `digitizer/` | engine: automatic pipeline, snapping, agent workspace, MCP server |
| `editor/` | browser editor |
| `skills/`, `.claude-plugin/` | Agent Skill and Claude Code plugin |
| `evals/` | blind agent evals |
| `bench/` | synthetic benchmark for the automatic pipeline |
| `tools/` | development diagnostics |
| `docs/` | development log |

Optional: `tools/fetch_models.sh` downloads an English OCR model used as a fallback for small
tick labels.

## Using figures from papers

Figures are usually copyrighted. Check that you may use a figure and its data, and cite the
source of any values you digitize.

## License

MIT, see [LICENSE](LICENSE).
