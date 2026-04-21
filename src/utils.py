"""Shared paths and small helpers."""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"


def snake_case(name: str) -> str:
    """Convert a raw column name to snake_case."""
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def ensure_dirs() -> None:
    """Create the output folders if they do not exist."""
    for d in (OUTPUT_DIR, FIG_DIR, TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)