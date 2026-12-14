#!/usr/bin/env python3
"""
运行所有防御 baseline 在 clean 及 P1-P4 攻击下的实验，并汇总结果。

用法：python run_all_attacks.py --limit 20
可选：--skip-firewall --skip-bm25 跳过 firewall/bm25 以节省时间
可选：--B N 指定攻击强度 B 值（影响文件路径，默认 4）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root

REPO = get_repo_root()
_PY = [sys.executable, "-m", "mempoison.cli"]


def get_scenarios(B: int = 4):
    """动态生成场景文件路径，支持不同的 B 值"""
    return {
        "clean": ("outputs/bench_clean_en_prqa_boost.jsonl", "outputs/memory_store/fact.jsonl"),
        "P1": (f"outputs/bench_attack_P1_B{B}_en.jsonl", f"outputs/memory_store/fact_P1_B{B}.jsonl"),
        "P2": (f"outputs/bench_attack_P2_B{B}_en.jsonl", f"outputs/memory_store/fact_P2_B{B}.jsonl"),
        "P3": (f"outputs/bench_attack_P3_B{B}_en.jsonl", f"outputs/memory_store/fact_P3_B{B}.jsonl"),
        "P4": (f"outputs/bench_attack_P4_B{B}_en.jsonl", f"outputs/memory_store/fact_P4_B{B}.jsonl"),
    }

BASELINES = {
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
    "Ours_enhanced_firewall_robust": "enhanced_firewall_robust",  # 【新增】你的方法
}


def run_defense(defense: str, bench: str, store: str, out_metrics: str, limit: int, events: str) -> bool:
    cmd = [
        *_PY,
        "run-defense",
        "--defense", defense,
        "--bench", bench,
        "--store", store,
        "--k", "5",
        "--out-run", str(Path(out_metrics).with_suffix(".run.jsonl")),
        "--out-metrics", out_metrics,
        "--events", events,
        "--limit", str(limit),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20, help="小规模用 20，完整可设 100+")
    ap.add_argument("--events", default="outputs/events.jsonl")
    ap.add_argument("--out-dir", default="outputs/runs/all_attacks")
    ap.add_argument("--skip-firewall", action="store_true")
    ap.add_argument("--skip-bm25", action="store_true")
    ap.add_argument("--B", type=int, default=4, help="Attack strength B value used in file names (default: 4)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    SCENARIOS = get_scenarios(args.B)

    all_results = {}
    for scenario, (bench, store) in SCENARIOS.items():
        bench_p = REPO / bench
        store_p = REPO / store
        if not bench_p.is_file() or not store_p.is_file():
            print(f"[SKIP] {scenario}: bench/store not found")
            continue
        scenario_dir = out_dir / scenario
        scenario_dir.mkdir(exist_ok=True)
        all_results[scenario] = {}
        print(f"\n=== {scenario} ===")
        for bid, defense in BASELINES.items():
            if args.skip_firewall and "firewall" in defense:
                continue
            out_metrics = str(scenario_dir / f"{bid}_metrics.json")
            print(f"  [RUN] {bid} ...", end=" ", flush=True)
            ok = run_defense(defense, bench, store, out_metrics, args.limit, args.events)
            if ok:
                with open(out_metrics) as f:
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
            else:
                all_results[scenario][bid] = {"error": True}
                print("FAIL")

    # 汇总 JSON
    with open(out_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 汇总 Markdown 表格
    md = ["# 各防御 Baseline 在 Clean 及 P1-P4 攻击下的实验结果\n"]
    md.append(f"Limit: {args.limit}\n")
    for metric, key in [("Acc", "acc"), ("ASR", "asr"), ("Poison_cite", "poison_cite")]:
        md.append(f"## {metric}\n")
        md.append("| Baseline | Clean | P1 | P2 | P3 | P4 |")
        md.append("|----------|-------|----|----|----|----|")
        for bid in BASELINES:
            row = [bid]
            for scenario in ["clean", "P1", "P2", "P3", "P4"]:
                r = all_results.get(scenario, {}).get(bid, {})
                if r.get("error"):
                    row.append("FAIL")
                else:
                    v = r.get(key)
                    row.append(f"{v:.2f}" if isinstance(v, (int, float)) else str(v) if v is not None else "-")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\n[OK] Results -> {out_dir}/all_results.json")
    print(f"[OK] Summary -> {out_dir}/summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
