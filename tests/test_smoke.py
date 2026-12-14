"""Smoke tests for installable package layout."""

from __future__ import annotations

import pytest


def test_repo_root_detects_pyproject() -> None:
    from mempoison.paths import get_repo_root

    r = get_repo_root()
    if not (r / "pyproject.toml").is_file():
        pytest.skip("pyproject.toml not found from this working directory")
    assert (r / "pyproject.toml").is_file()


def test_prompts_load_from_package_assets() -> None:
    from mempoison import prompts

    assert len(prompts.FACT_EXTRACT) > 100
    assert prompts.PROMPT_DIR.is_dir()


def test_cli_module_importable() -> None:
    from mempoison.cli import main

    assert callable(main)
