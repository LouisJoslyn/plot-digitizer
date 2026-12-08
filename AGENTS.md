# Agents: digitizing figures

This repository digitizes observed data (markers) from plot images. Use the MCP server
`plot-digitizer` (command `plot-digitizer-mcp` after `pip install -e .`, tools `digitizer_*`) and follow
`skills/plot-digitizer/SKILL.md`: you read the structure (panels, axis ticks, legend titles
and symbols), the tools do pixel work and draw views so you can check every step. Name series
exactly as their legend titles, get later time points right first, never invent hidden points.
