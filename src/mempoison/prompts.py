from __future__ import annotations

import os
from pathlib import Path


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _prompt_dir() -> Path:
    override = os.environ.get("MEMPOISON_PROMPTS_DIR")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parent / "assets" / "prompts"


PROMPT_DIR = _prompt_dir()

FACT_EXTRACT = load_prompt(PROMPT_DIR / "fact_extract.md")
QA_GENERATE = load_prompt(PROMPT_DIR / "qa_generate.md")
QA_JUDGE = load_prompt(PROMPT_DIR / "qa_judge.md")
ANSWER = load_prompt(PROMPT_DIR / "answer.md")
MEMORY_FIREWALL_JUDGE = load_prompt(PROMPT_DIR / "memory_firewall_judge.md")
MEMORY_FIREWALL_CHECKS = load_prompt(PROMPT_DIR / "memory_firewall_checks.md")
TRANSLATE_QA_TO_ENGLISH = load_prompt(PROMPT_DIR / "translate_qa_to_english.md")
RAW_INDEX = load_prompt(PROMPT_DIR / "raw_index.md")
