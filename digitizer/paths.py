"""Where projects and optional models live, from a checkout or an installed package."""
from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
IN_CHECKOUT = (_ROOT / "pyproject.toml").exists()
HOME = Path.home() / ".plot-digitizer"


def projects_dir() -> Path:
    """Editor (dashboard) projects: $PLOTDIG_PROJECTS, else <checkout>/projects,
    else ~/.plot-digitizer/projects."""
    return Path(os.environ.get("PLOTDIG_PROJECTS") or (_ROOT if IN_CHECKOUT else HOME) / "projects")


def models_dir() -> Path:
    """Optional OCR model: $PLOTDIG_MODELS, else <checkout>/models, else ~/.plot-digitizer/models."""
    return Path(os.environ.get("PLOTDIG_MODELS") or (_ROOT if IN_CHECKOUT else HOME) / "models")
