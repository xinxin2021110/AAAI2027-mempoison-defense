# Contributing

Thanks for helping improve MemPoison.

## Development setup

```bash
git clone <your-fork>
cd AAAI2027-mempoison-defense
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Conventions

- Run formatters/linters if you add them to the project; keep diffs focused.
- Prompts live under `src/mempoison/assets/prompts/`; override at runtime with `MEMPOISON_PROMPTS_DIR` if needed.
- Do not commit real API tokens. Use `.env` locally (copy from `.env.example`).

## Pull requests

1. Open an issue for large changes when possible.
2. Describe what you changed and how you tested it.
3. Ensure `pytest` passes in CI.
