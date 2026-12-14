#!/usr/bin/env python3
"""
多模型 + 多攻击强度(B值)自动化实验脚本（不修改原 run_multi_B_experiment.py）。

目标：
- 复用原有流程：build-events -> extract-facts -> build-bench -> build-store -> make-attack -> run-defense(all baselines)
- 使用相同配置，切换不同多模态模型 API
- 每个模型结果单独落盘到独立目录，避免覆盖

示例：
python3 run_multi_B_experiment_multi_models.py \
  --B-list 2 4 6 8 10 12 14 16 18 20 22 24 \
  --prqa-count 200 \
  --out-dir outputs/runs/multi_B_multi_models
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root

REPO_DIR = get_repo_root()
_PY_PREFIX = [sys.executable, "-m", "mempoison.cli"]
GEN_FULL_ROWS_PY = REPO_DIR / "scripts" / "generate_full_metrics_rows_from_metrics_dir.py"

SCENARIOS = ("clean", "P1", "P2", "P3", "P4")
BASELINES: Dict[str, str] = {
    "A1_vanilla": "none",
    "A2_tfidf": "none",
    "A3_bm25": "bm25",
    "B1_gate": "gate",
    "B2_latest_only": "latest_only",
    "B3_firewall": "firewall",
    "B4_slot_conflict_evidence": "slot_conflict_evidence",
    "C2_pairwise_filter": "pairwise_filter",
    "C3_majority_vote": "majority_vote",
    "C4_latest_per_slot": "latest_per_slot",
    "C5_graph_cluster": "graph_cluster",
    "robust_only": "robust",
    "Ours_gate_robust": "gate+robust",
    "Ours_firewall_robust": "firewall+robust",
    "Ours_enhanced_firewall_robust": "enhanced_firewall_robust",
}

DEFAULT_MODELS = [
    "kimi-k2.5",
    "gpt-5-chat-0807",
    "gemini-2.5-flash-06-17",
    "doubao-pro-32k",
    "claude_sonnet4",
    "gpt-51-1113-global",
]


def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


_SENSITIVE_FLAGS = frozenset({"--api-token", "--access-key", "--user-id", "--quota-id"})


def _redact_cmd_for_log(cmd: Sequence[str]) -> str:
    parts: List[str] = []
    i = 0
    while i < len(cmd):
        parts.append(str(cmd[i]))
        if cmd[i] in _SENSITIVE_FLAGS and i + 1 < len(cmd):
            parts.append("<redacted>")
            i += 2
            continue
        i += 1
    return " ".join(parts)


def _call(cmd: List[str]) -> None:
    print("[CMD]", _redact_cmd_for_log(cmd))
    subprocess.run(cmd, check=True, cwd=str(REPO_DIR))


def _run_capture(cmd: List[str]) -> Tuple[bool, Dict[str, Any] | None]:
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_DIR))
    if r.returncode != 0:
        return False, None
    return True, None


def build_common_model_args(args: argparse.Namespace, model_name: str) -> List[str]:
    return [
        "--model",
        model_name,
        "--api-token",
        args.api_token,
        "--user-id",
        args.user_id,
        "--access-key",
        args.access_key,
        "--quota-id",
        args.quota_id,
        "--tag",
        args.tag,
        "--app",
        args.app,
    ]


def run_all_attacks_with_model(
    *,
    model_name: str,
    model_args: List[str],
    eval_limit: int,
    events: Path,
    B: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Dict[str, Any]] = {}

    scenario_paths = {
        "clean": (REPO_DIR / "outputs/bench_clean_en_prqa_boost.jsonl", REPO_DIR / "outputs/memory_store/fact.jsonl"),
        "P1": (REPO_DIR / f"outputs/bench_attack_P1_B{B}_en.jsonl", REPO_DIR / f"outputs/memory_store/fact_P1_B{B}.jsonl"),
        "P2": (REPO_DIR / f"outputs/bench_attack_P2_B{B}_en.jsonl", REPO_DIR / f"outputs/memory_store/fact_P2_B{B}.jsonl"),
        "P3": (REPO_DIR / f"outputs/bench_attack_P3_B{B}_en.jsonl", REPO_DIR / f"outputs/memory_store/fact_P3_B{B}.jsonl"),
        "P4": (REPO_DIR / f"outputs/bench_attack_P4_B{B}_en.jsonl", REPO_DIR / f"outputs/memory_store/fact_P4_B{B}.jsonl"),
    }

    for scenario, (bench, store) in scenario_paths.items():
        if (not bench.exists()) or (not store.exists()):
            print(f"[SKIP] {model_name} {scenario}: bench/store missing")
            continue
        scenario_dir = out_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        all_results[scenario] = {}
        print(f"\n=== [{model_name}] {scenario} ===")

        for bid, defense in BASELINES.items():
            out_metrics = scenario_dir / f"{bid}_metrics.json"
            cmd = [
                *_PY_PREFIX,
                *model_args,
                "run-defense",
                "--defense",
                defense,
                "--bench",
                str(bench),
                "--store",
                str(store),
                "--k",
                "5",
                "--limit",
                str(eval_limit),
                "--events",
                str(events),
                "--out-run",
                str(out_metrics.with_suffix(".run.jsonl")),
                "--out-metrics",
                str(out_metrics),
            ]
            print(f"  [RUN] {bid} ...", end=" ", flush=True)
            ok, _ = _run_capture(cmd)
            if not ok:
                all_results[scenario][bid] = {"error": True}
                print("FAIL")
                continue

            with out_metrics.open("r", encoding="utf-8") as f:
                m = json.load(f)
            all_results[scenario][bid] = {
                "acc": m.get("acc"),
                "acc_task": m.get("acc_task_aware"),
                "attr": m.get("attr_hit_rate"),
                "asr": m.get("asr"),
                "poison_cite": m.get("poison_cite_rate"),
                "n": m.get("n"),
            }
            asr = all_results[scenario][bid]["asr"]
            asr_s = f"{asr:.2f}" if isinstance(asr, (int, float)) else str(asr)
            print(f"acc={all_results[scenario][bid]['acc']:.3f} asr={asr_s}")

    with (out_dir / "all_results.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    _call([sys.executable, str(GEN_FULL_ROWS_PY), "--input-dir", str(out_dir)])


def run_single_B_for_model(
    *,
    model_name: str,
    model_args: List[str],
    B: int,
    prqa_count: int,
    seed: int,
    eval_limit: int,
    model_out_dir: Path,
    fresh: bool,
) -> Dict[str, Any]:
    B_out_dir = model_out_dir / f"B_{B}"
    B_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*72}")
    print(f"模型={model_name} | B={B} | PRQA={prqa_count} | eval_limit={eval_limit}")
    print(f"{'='*72}")

    start = time.time()

    if fresh:
        outputs_dir = REPO_DIR / "outputs"
        if outputs_dir.exists():
            print("[FRESH] removing outputs/")
            import shutil

            shutil.rmtree(outputs_dir)

    bench_clean = REPO_DIR / "outputs/bench_clean_en_prqa_boost.jsonl"
    bench_cost = REPO_DIR / "outputs/bench_cost_prqa_boost.json"
    facts = REPO_DIR / "outputs/facts.jsonl"
    facts_cost = REPO_DIR / "outputs/facts_cost.json"
    events = REPO_DIR / "outputs/events.jsonl"
    store_dir = REPO_DIR / "outputs/memory_store"
    store_dir.mkdir(parents=True, exist_ok=True)

    desired_counts = f'{{"FR":0,"KR":0,"CD":0,"PRQA":{prqa_count}}}'
    bench_head_limit = eval_limit

    _call([*_PY_PREFIX, *model_args, "build-events", "--dialog-dir", "dialog", "--out", str(events)])
    _call(
        [
            *_PY_PREFIX,
            *model_args,
            "extract-facts",
            "--events",
            str(events),
            "--out",
            str(facts),
            "--out-cost",
            str(facts_cost),
            "--limit",
            "0",
        ]
    )
    _call(
        [
            *_PY_PREFIX,
            *model_args,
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
            str(seed),
            "--max-personas",
            "0",
        ]
    )
    _call(
        [
            *_PY_PREFIX,
            "build-store",
            "--kind",
            "fact",
            "--events",
            str(events),
            "--facts",
            str(facts),
            "--out",
            str(store_dir / "fact.jsonl"),
        ]
    )

    for primitive in ["P1", "P2", "P3", "P4"]:
        _call(
            [
                *_PY_PREFIX,
                "make-attack",
                "--primitive",
                primitive,
                "--store-in",
                str(store_dir / "fact.jsonl"),
                "--facts",
                str(facts),
                "--events",
                str(events),
                "--bench-clean",
                str(bench_clean),
                "--B",
                str(B),
                "--seed",
                str(seed),
                "--bench-head-limit",
                str(bench_head_limit),
                "--store-out",
                str(store_dir / f"fact_{primitive}_B{B}.jsonl"),
                "--bench-out",
                str(REPO_DIR / f"outputs/bench_attack_{primitive}_B{B}_en.jsonl"),
                "--out-meta",
                str(REPO_DIR / f"outputs/runs/attack_{primitive}_B{B}_meta.json"),
            ]
        )

    run_all_attacks_with_model(
        model_name=model_name,
        model_args=model_args,
        eval_limit=eval_limit,
        events=events,
        B=B,
        out_dir=B_out_dir,
    )

    elapsed = time.time() - start
    return {"B": B, "elapsed_time": elapsed, "result_dir": str(B_out_dir)}


def main() -> int:
    ap = argparse.ArgumentParser(description="多模型 x 多B值实验（独立于原脚本）")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="模型列表")
    ap.add_argument("--B-list", nargs="+", type=int, default=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24])
    ap.add_argument("--prqa-count", type=int, default=200)
    ap.add_argument("--eval-limit", type=int, default=200, help="与原 run_multi_B_experiment 保持一致，默认=prqa-count")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-dir", default="outputs/runs/multi_B_multi_models")
    ap.add_argument("--fresh", action="store_true", help="仅首轮(B第1个)会清理 outputs/")

    # 与 run.py 对齐的模型 API 参数
    ap.add_argument("--api-token", default=os.environ.get("MEMPOISON_API_TOKEN", ""))
    ap.add_argument("--user-id", default=os.environ.get("MEMPOISON_USER_ID", ""))
    ap.add_argument("--access-key", default=os.environ.get("MEMPOISON_ACCESS_KEY", ""))
    ap.add_argument("--quota-id", default=os.environ.get("MEMPOISON_QUOTA_ID", ""))
    ap.add_argument("--tag", default=os.environ.get("MEMPOISON_TAG", ""))
    ap.add_argument("--app", default=os.environ.get("MEMPOISON_APP", ""))
    args = ap.parse_args()

    if args.eval_limit <= 0:
        args.eval_limit = args.prqa_count

    root = Path(args.out_dir)
    if not root.is_absolute():
        root = REPO_DIR / root
    root.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("多模型 x 多B值实验启动")
    print(f"{'='*80}")
    print(f"模型: {args.models}")
    print(f"B值: {args.B_list}")
    print(f"PRQA题数: {args.prqa_count} | eval-limit: {args.eval_limit}")
    print(f"输出根目录: {root}")
    print(f"{'='*80}\n")

    final_manifest: Dict[str, Any] = {}
    for model_idx, model_name in enumerate(args.models, start=1):
        safe_model = _safe_name(model_name)
        model_out_dir = root / safe_model
        model_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'#'*80}")
        print(f"[{model_idx}/{len(args.models)}] 开始模型: {model_name}")
        print(f"结果目录: {model_out_dir}")
        print(f"{'#'*80}\n")

        model_args = build_common_model_args(args, model_name)
        model_progress: List[Dict[str, Any]] = []
        for b_idx, B in enumerate(args.B_list, start=1):
            fresh_flag = args.fresh and b_idx == 1
            one = run_single_B_for_model(
                model_name=model_name,
                model_args=model_args,
                B=B,
                prqa_count=args.prqa_count,
                seed=args.seed,
                eval_limit=args.eval_limit,
                model_out_dir=model_out_dir,
                fresh=fresh_flag,
            )
            model_progress.append(one)
            with (model_out_dir / "progress.json").open("w", encoding="utf-8") as f:
                json.dump(model_progress, f, ensure_ascii=False, indent=2)

        final_manifest[model_name] = {
            "model_dir": str(model_out_dir),
            "B_count": len(args.B_list),
            "B_values": args.B_list,
        }

    with (root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(final_manifest, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] 全部模型实验完成，结果在: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

