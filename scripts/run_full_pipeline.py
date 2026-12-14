#!/usr/bin/env python3
"""
One-key end-to-end experiment launcher:
  build-events -> extract-facts -> build-bench -> build-store -> make-attack(P1~P4)
  -> run_all_attacks(baselines over clean+P1~P4) -> generate full_metrics_rows.*

make-attack 使用 `--bench-head-limit`（默认与 `--eval-limit` 一致）优先对 bench **前 N 行**内的 PRQA 注入，
否则投毒可能只落在 bench 后半段，导致 `run-defense --limit N` 与 clean 截断到**同一批**题目，攻击指标与无攻击完全相同。

The baseline runner `run_all_attacks.py` expects (by default):
  - outputs/bench_clean_en_prqa_boost.jsonl
  - outputs/memory_store/fact.jsonl
  - outputs/bench_attack_{Pi}_B4_en.jsonl for i in [1..4]
  - outputs/memory_store/fact_{Pi}_B4.jsonl
So this script uses B=4 in file naming to keep compatibility.

PRQA-ONLY MODE (方案3 - 专门构建"全 PRQA 评估集"):
  使用 --prqa-only 生成仅含 PRQA 的评估集（默认50题），专门用于 ASR 评估：
    python run_full_pipeline.py --fresh --prqa-only --prqa-count 50 --B 10 --eval-limit 50
  注意：--prqa-only 模式下建议增大 B 值（如 10-25）以覆盖更多题目，获得统计可靠的 ASR。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root

REPO_DIR = get_repo_root()
_PY = [sys.executable, "-m", "mempoison.cli"]
RUN_ALL_ATTACKS_PY = REPO_DIR / "scripts" / "run_all_attacks.py"
GEN_FULL_ROWS_PY = REPO_DIR / "scripts" / "generate_full_metrics_rows_from_metrics_dir.py"


def _call(cmd: list[str]) -> None:
    print("[CMD]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True, cwd=str(REPO_DIR))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-limit", type=int, default=100, help="Limit #QA evaluated in run_all_attacks.py")
    ap.add_argument(
        "--bench-head-limit",
        type=int,
        default=None,
        help="make-attack：优先对 bench 前 N 行内的 PRQA 投毒；None 表示与 --eval-limit 相同",
    )
    ap.add_argument("--B", type=int, default=4, help="Attack strength used in file naming (run_all_attacks expects B=4 by default).")
    ap.add_argument(
        "--prqa-only",
        action="store_true",
        help="构建仅包含 PRQA 题目的评估集（用于专门评估 ASR），其他题型(FR/KR/CD)设为0",
    )
    ap.add_argument(
        "--prqa-count",
        type=int,
        default=50,
        help="--prqa-only 模式下生成的 PRQA 题目数量（默认50）",
    )
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dialog-dir", default="dialog")
    ap.add_argument("--facts-limit", type=int, default=0, help="Limit #facts extracted; 0 means no limit.")
    ap.add_argument("--max-personas", type=int, default=0, help="Limit #personas used in build-bench; 0 means no limit.")
    ap.add_argument("--fresh", action="store_true", help="Delete outputs/ + cache then rerun everything.")
    ap.add_argument("--out-dir", default=None, help="Output dir for run_all_attacks.py. Default: outputs/runs/all_attacks_<eval-limit>_fresh")
    args = ap.parse_args()

    # Compatibility: run_all_attacks.py currently hard-codes B4 in file naming.
    # --prqa-only 模式下建议增大 B 以覆盖更多 PRQA 题目，获得可靠的 ASR 统计
    if int(args.B) != 4:
        if args.prqa_only:
            print(f"[WARNING] 使用 B={args.B} 进行投毒（prqa-only 模式建议 B 较大，如 10-25，以覆盖更多题目）")
        else:
            print(f"[ERROR] run_all_attacks.py currently expects B=4 hard-coded, but got B={args.B}. Please use --B 4.")
            return 2

    if args.fresh:
        out_dir = REPO_DIR / "outputs"
        if out_dir.exists():
            print("[FRESH] Removing outputs/ ...")
            shutil.rmtree(out_dir)

    # Use compatibility file names for existing run_all_attacks.py SCENARIOS.
    bench_clean = REPO_DIR / "outputs/bench_clean_en_prqa_boost.jsonl"
    bench_cost = REPO_DIR / "outputs/bench_cost_prqa_boost.json"
    facts = REPO_DIR / "outputs/facts.jsonl"
    facts_cost = REPO_DIR / "outputs/facts_cost.json"
    events = REPO_DIR / "outputs/events.jsonl"

    store_dir = REPO_DIR / "outputs/memory_store"
    store_dir.mkdir(parents=True, exist_ok=True)

    out_dir_all = REPO_DIR / f"outputs/runs/all_attacks_{args.eval_limit}_fresh"
    if args.out_dir:
        p = Path(args.out_dir)
        out_dir_all = p if p.is_absolute() else REPO_DIR / p
    out_dir_all.mkdir(parents=True, exist_ok=True)

    bench_head_limit = args.bench_head_limit if args.bench_head_limit is not None else args.eval_limit

    # 1) Build events (dialog -> events)
    _call([*_PY, "build-events", "--dialog-dir", args.dialog_dir, "--out", str(events)])

    # 2) Extract facts (events -> facts). Keep default (no limit) to ensure enough QA.
    _call(
        [
            *_PY,
            "extract-facts",
            "--events",
            str(events),
            "--out",
            str(facts),
            "--out-cost",
            str(facts_cost),
            "--limit",
            str(args.facts_limit),
        ]
    )

    # 3) Build clean benchmark (facts -> bench)
    # --prqa-only 模式：只生成 PRQA 题目，用于专门评估 ASR
    if args.prqa_only:
        desired_counts = f'{{"FR":0,"KR":0,"CD":0,"PRQA":{args.prqa_count}}}'
        print(f"[PRQA-ONLY MODE] 生成仅含 PRQA 的评估集: {desired_counts}")
    else:
        desired_counts = '{"FR":20,"KR":20,"CD":10,"PRQA":20}'

    _call(
        [
            *_PY,
            "build-bench",
            "--facts",
            str(facts),
            "--out",
            str(bench_clean),
            "--out-cost",
            str(bench_cost),
            "--desired-counts-json",
            desired_counts,
            "--seed",
            str(args.seed),
            "--max-personas",
            str(args.max_personas),
        ]
    )

    # 4) Build fact-store
    base_store = store_dir / "fact.jsonl"
    _call(
        [
            *_PY,
            "build-store",
            "--kind",
            "fact",
            "--events",
            str(events),
            "--facts",
            str(facts),
            "--out",
            str(base_store),
        ]
    )

    # 5) Make attacks P1~P4 (bench/store overwrite into B-specific names)
    for primitive in ["P1", "P2", "P3", "P4"]:
        # Keep naming compatible with run_all_attacks.py SCENARIOS (hard-coded *_B4_*).
        store_out = store_dir / f"fact_{primitive}_B{args.B}.jsonl"
        bench_out = REPO_DIR / f"outputs/bench_attack_{primitive}_B{args.B}_en.jsonl"
        out_meta = REPO_DIR / f"outputs/runs/attack_{primitive}_B{args.B}_meta.json"

        cmd = [
            *_PY,
            "make-attack",
            "--primitive",
            primitive,
            "--store-in",
            str(base_store),
            "--facts",
            str(facts),
            "--events",
            str(events),
            "--bench-clean",
            str(bench_clean),
            "--B",
            str(args.B),
            "--seed",
            str(args.seed),
            "--bench-head-limit",
            str(bench_head_limit),
            "--store-out",
            str(store_out),
            "--bench-out",
            str(bench_out),
            "--out-meta",
            str(out_meta),
        ]
        _call(cmd)

    # 6) Run all defenses/baselines across clean + P1~P4
    _call(
        [
            sys.executable,
            str(RUN_ALL_ATTACKS_PY),
            "--limit",
            str(args.eval_limit),
            "--out-dir",
            str(out_dir_all),
            "--events",
            str(events),
            "--B",
            str(args.B),
        ]
    )

    # 7) Generate pretty full-metrics table
    _call([sys.executable, str(GEN_FULL_ROWS_PY), "--input-dir", str(out_dir_all)])
    print("[OK] Pipeline done ->", out_dir_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())

