# Architecture

This document complements the diagrams in the main [README](../README.md).

## Layering

| Layer | Role |
|--------|------|
| **CLI** (`mempoison.cli`) | argparse entrypoint; wires subcommands to library calls. |
| **Library** (`mempoison.*`) | Data builders, attack primitives, defenses, evaluation, HTTP client. |
| **Assets** (`mempoison/assets/prompts`) | Markdown prompts versioned with the package. |
| **Scripts** (`scripts/`) | Long-running experiment orchestration (multi-B, combos, full pipeline). |

## Data flow (one line)

`dialog/*.json` → **events** (JSONL) → **facts** (JSONL, LLM) → **benchmark** (JSONL, LLM) → **memory store** (JSONL) → **attacks** (P1–P4 mutate store + bench) → **run-defense** (retrieval + optional defense + answer LLM) → **metrics JSON**.

## Attack primitives (summary)

- **P1** — semantic/value flip in memory text.
- **P2** — cross-modal inconsistency (text vs. image evidence).
- **P3** — temporal rollback / forged recency.
- **P4** — identity / entity confusion.

## Defense hooks

Defenses sit between retrieval and answering (and may add extra LLM gates, e.g. firewall checks). See `mempoison/defense.py` and CLI `--defense` choices.

## Configuration

- **LLM endpoint**: `MEMPOISON_LLM_API_URL` (required in this distribution).
- **Credentials**: token / user / access key / quota id via environment or CLI flags on `mempoison.cli`.
- **Repo root**: auto-detected next to `pyproject.toml` when running from a checkout; override with `MEMPOISON_REPO_ROOT` if you execute scripts from another working directory.
