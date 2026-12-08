#!/usr/bin/env bash
# Blind eval: a fresh headless Claude Code session gets a figure and a user-style request and
# must digitize it with the plot-digitizer plugin (skill + MCP server). Graded against truth.
#
#   evals/run_eval.sh <case> <model> [out_dir]
#     case:  a folder in $CASES (default evals/examples) with case.json (figure, request) and truth.json
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
case_id=$1; m=$2; OUT=${3:-$REPO/evals/runs}
CASES=${CASES:-$REPO/evals/examples}
name=${case_id}_${m}; d=$OUT/$name
CLAUDE_BIN=${CLAUDE_BIN:-$(command -v claude)}
mkdir -p "$OUT"; rm -rf "$d"; mkdir -p "$d"
fig=$(python3 -c "import json;print(json.load(open('$CASES/$case_id/case.json'))['figure'])")
cp "$REPO/$fig" "$d/"
figname=$(basename "$fig")
mcpcfg=$OUT/mcp_digitizer.json
echo "{\"mcpServers\": {\"plot-digitizer\": {\"command\": \"$REPO/.venv/bin/python\", \"args\": [\"-m\", \"digitizer.mcp_server\"], \"env\": {\"PYTHONPATH\": \"$REPO\"}}}}" > "$mcpcfg"
req=$(python3 -c "import json;print(json.load(open('$CASES/$case_id/case.json'))['request'])" | sed "s|{FIG}|$d/$figname|g; s|{DIR}|$d|g")
prompt="$req

The plot-digitizer plugin (skill + MCP server, tools named digitizer_*) is installed for you.
Keep the digitization project in $d/project (pass that as project_dir to digitizer_open).

I'm not available to answer questions during this task. Make sensible, clearly stated assumptions
and continue. Work only inside $d, don't spawn sub-agents, and finish with a summary for me."
cd "$d" && "$CLAUDE_BIN" -p "$prompt" --model "$m" --plugin-dir "$REPO" --strict-mcp-config --mcp-config "$mcpcfg" \
  --setting-sources project --permission-mode acceptEdits \
  --allowedTools "Read Write Skill mcp__plot-digitizer" \
  --output-format stream-json --verbose > "$OUT/$name.jsonl" 2> "$OUT/$name.err" || true
[ -f "$CASES/$case_id/truth.json" ] && "$REPO/.venv/bin/python" "$REPO/evals/grade.py" "$d" "$CASES/$case_id/truth.json" | tee "$OUT/$name.grade.json" || echo "no truth for $case_id"
