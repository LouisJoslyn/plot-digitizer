# plot-digitizer

[![tests](https://github.com/LouisJoslyn/plot-digitizer/actions/workflows/tests.yml/badge.svg)](https://github.com/LouisJoslyn/plot-digitizer/actions/workflows/tests.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Mathematical models are often calibrated against data that exists only as figures in published
papers. plot-digitizer turns those plot images back into numbers. An LLM agent reads what the
figure *means* (panels, axis values, which legend entry is which symbol), computer-vision code
finds *where* each marker is, and you can check and correct every point in a browser editor before
exporting CSV. It is built first for drug concentration-time (pharmacokinetic) plots, and runs as
an MCP server with an Agent Skill, as a web editor, or as a Python package.

![The editor showing a digitized concentration-time plot: a point on every marker, three series named by dose, and a Download CSV button](docs/images/editor.png)

<sub>A synthetic figure after digitizing: a point on each marker, series named as in the legend.</sub>

## Quick start

Needs Python 3.11 or 3.12, and git.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "plot-digitizer[editor] @ git+https://github.com/LouisJoslyn/plot-digitizer.git"
python -m editor
```

Open http://127.0.0.1:8770 and click **Try an example PK profile**, or load your own PNG, JPG or
PDF. Fix any misread points, then **Download CSV**.

## Use it with an agent

With the environment above active, register the MCP server with Claude Code:

```bash
claude mcp add plot-digitizer -- "$(which plot-digitizer-mcp)"
```

Then ask: *"Digitize the observed data in figure2.png for every dose group and give me a CSV."*

Other MCP clients can run `plot-digitizer-mcp` (stdio). To add the Agent Skill as well, install it
as a Claude Code plugin (start Claude Code with the environment active):

```text
/plugin marketplace add LouisJoslyn/plot-digitizer
/plugin install plot-digitizer@plot-digitizer
```

## How it works

- **Split of labour.** Reading a legend is easy for a vision model and hard for pixel rules;
  locating a marker centre is the reverse. The [MCP tools](digitizer/mcp_server.py) let each side
  do its part.
- **Legend-guided detection.** Each series' colour and shape come from its own legend symbol, so
  filled, hollow and outlined markers can be told apart from fit lines and from each other.
- **A loop the agent can check.** It extracts, looks at zoomed overlays, moves or reassigns
  points, and records markers it cannot recover instead of guessing.
- **Blind evals.** A fresh agent digitizes a figure from a one-line request and is
  [graded against known values](evals/README.md), with later time points weighted most.

## Development

```bash
git clone https://github.com/LouisJoslyn/plot-digitizer.git && cd plot-digitizer
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

| Folder | Contents |
|---|---|
| [`digitizer/`](digitizer) | computer-vision engine and MCP server |
| [`editor/`](editor) | browser editor (FastAPI + plain JavaScript) |
| [`skills/`](skills/plot-digitizer/SKILL.md) | Agent Skill |
| [`evals/`](evals) | blind agent evals and example figures |
| [`bench/`](bench) | synthetic benchmark for the automatic pipeline |
| [`docs/`](docs/development-log.md) | development log, including what did not work |

Status: early (0.1). Review the output before relying on it. Figures in papers are usually
copyrighted: check that you may use one, and cite the source of any values you digitize.

MIT license.
