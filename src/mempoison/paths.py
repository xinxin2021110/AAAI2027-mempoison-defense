"""Resolve repository / working directories for CLI and experiment scripts."""

from __future__ import annotations

import os
from pathlib import Path


def get_repo_root() -> Path:
    """
    Root of the git clone (contains ``pyproject.toml``, ``dialog/``, default ``outputs/``).

    When the package is installed from a wheel without a surrounding repo, falls back to
    :func:`os.getcwd` unless ``MEMPOISON_REPO_ROOT`` is set.
    """
    env = os.environ.get("MEMPOISON_REPO_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve().parent
    cand = here.parent.parent
    if (cand / "pyproject.toml").is_file():
        return cand
    return Path.cwd()
