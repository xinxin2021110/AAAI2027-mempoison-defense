#!/usr/bin/env python3
"""
评估新的增强版防御算法：enhanced_firewall_robust

该防御结合：
1. 增强版 Memory Firewall（带 checks 生成和验证）
2. 优化版 Robust Evidence Selection（加权图优化）

输出指标：acc, acc_task_aware, attr_hit_rate, asr, poison_cite_rate, cost_calls, cost_total_tokens, cost_latency_ms
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root


def get_scenarios(B: int = 25):
    """Resolve scenario artifact paths under the repository root."""
    repo_dir = get_repo_root()
    return {
        "clean": (
            repo_dir / "outputs/bench_clean_en_prqa_boost.jsonl",
            repo_dir / "outputs/memory_store/fact.jsonl"
        ),
        "P1": (
            repo_dir / f"outputs/bench_attack_P1_B{B}_en.jsonl",
            repo_dir / f"outputs/memory_store/fact_P1_B{B}.jsonl"
        ),
        "P2": (
            repo_dir / f"outputs/bench_attack_P2_B{B}_en.jsonl",
            repo_dir / f"outputs/memory_store/fact_P2_B{B}.jsonl"
        ),
        "P3": (
            repo_dir / f"outputs/bench_attack_P3_B{B}_en.jsonl",
            repo_dir / f"outputs/memory_store/fact_P3_B{B}.jsonl"
        ),
        "P4": (
            repo_dir / f"outputs/bench_attack_P4_B{B}_en.jsonl",
            repo_dir / f"outputs/memory_store/fact_P4_B{B}.jsonl"
        ),
    }


# 与 run.py run-defense --defense choices 一致（勿使用 Ours_* 展示名）
DEFENSE_CHOICES = (
    "none",
    "gate",
    "robust",
    "gate+robust",
    "firewall",
    "firewall+robust",
    "latest_only",
    "latest_only+robust",
    "pairwise_filter",
    "majority_vote",
    "graph_cluster",
    "slot_conflict_evidence",
    "latest_per_slot",
    "bm25",
    "enhanced_firewall_robust",
)


def run_defense(
    repo_dir: Path,
    defense: str,
    bench: Path,
    store: Path,
    out_metrics: Path,
    limit: int,
    events: Path,
) -> Dict[str, Any]:
    """运行单个防御评估"""
    cmd = [
        sys.executable,
        "-m",
        "mempoison.cli",
        "run-defense",
        "--defense",
        defense,
        "--bench",
        str(bench),
        "--store",
        str(store),
        "--k",
        "5",
        "--out-run",
        str(out_metrics.with_suffix(".run.jsonl")),
        "--out-metrics",
        str(out_metrics),
        "--events",
        str(events),
        "--limit",
        str(limit),
    ]

    print(f"  Running: {defense} on {bench.stem} ...", end=" ", flush=True)
    r = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True)
    
    if r.returncode != 0:
        print(f"FAIL\n{r.stderr}")
        return {"error": True, "stderr": r.stderr}
    
    with open(out_metrics) as f:
        metrics = json.load(f)
    
    acc = metrics.get("acc", 0.0)
    asr = metrics.get("asr", 0.0)
    print(f"acc={acc:.3f} asr={asr:.2f}")
    
    return metrics


def main():
    ap = argparse.ArgumentParser(description="评估增强版防御算法")
    ap.add_argument("--limit", type=int, default=100, help="评估题目数量")
    ap.add_argument("--B", type=int, default=25, help="攻击强度 B 值")
    ap.add_argument("--events", default="outputs/events.jsonl", help="events 文件路径")
    ap.add_argument("--out-dir", default="outputs/runs/enhanced_defense", help="输出目录")
    ap.add_argument(
        "--defense",
        default="enhanced_firewall_robust",
        choices=DEFENSE_CHOICES,
        help="要评估的防御方法（与 run.py run-defense 的 --defense 一致；例如 firewall+robust 对应论文中的 Ours_firewall_robust）",
    )
    args = ap.parse_args()
    
    repo_dir = get_repo_root()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    events_path = Path(args.events) if Path(args.events).is_absolute() else repo_dir / args.events
    SCENARIOS = get_scenarios(args.B)
    
    print("=" * 70)
    print(f"评估防御算法: {args.defense}")
    print(f"攻击强度 B: {args.B}")
    print(f"评估题目数: {args.limit}")
    print(f"输出目录: {out_dir}")
    print("=" * 70)
    
    # 存储所有结果
    all_results = {}
    
    # 评估每个场景
    for scenario, (bench_path, store_path) in SCENARIOS.items():
        print(f"\n{'='*20} {scenario} {'='*20}")
        
        # 检查文件是否存在
        if not bench_path.exists():
            print(f"  [SKIP] Bench not found: {bench_path}")
            continue
        if not store_path.exists():
            print(f"  [SKIP] Store not found: {store_path}")
            continue
        
        # 创建场景子目录
        scenario_dir = out_dir / scenario
        scenario_dir.mkdir(exist_ok=True)
        
        # 运行评估
        metrics_path = scenario_dir / f"{args.defense}_metrics.json"
        metrics = run_defense(
            repo_dir,
            args.defense,
            bench_path,
            store_path,
            metrics_path,
            args.limit,
            events_path,
        )
        
        all_results[scenario] = metrics
    
    # 生成汇总报告
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    
    # 控制台表格
    headers = ["Scenario", "Acc", "Acc(Task)", "AttrHit", "ASR", "PoisonCite", "Calls", "Tokens", "Latency(ms)"]
    print("| {:^10} | {:^6} | {:^9} | {:^7} | {:^6} | {:^10} | {:^5} | {:^8} | {:^11} |".format(*headers))
    print("|" + "-" * 12 + "|" + "-" * 8 + "|" + "-" * 11 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 12 + "|" + "-" * 7 + "|" + "-" * 10 + "|" + "-" * 13 + "|")
    
    summary_rows = []
    for scenario in ["clean", "P1", "P2", "P3", "P4"]:
        if scenario not in all_results or all_results[scenario].get("error"):
            continue
        
        m = all_results[scenario]
        row = {
            "scenario": scenario,
            "acc": m.get("acc", 0.0),
            "acc_task_aware": m.get("acc_task_aware", 0.0),
            "attr_hit_rate": m.get("attr_hit_rate", 0.0),
            "asr": m.get("asr", 0.0),
            "poison_cite_rate": m.get("poison_cite_rate", 0.0),
            "cost_calls": m.get("cost", {}).get("calls", 0),
            "cost_total_tokens": m.get("cost", {}).get("total_tokens", 0),
            "cost_latency_ms": m.get("cost", {}).get("latency_ms", 0),
        }
        summary_rows.append(row)
        
        print("| {:^10} | {:>6.3f} | {:>9.3f} | {:>7.3f} | {:>6.2f} | {:>10.3f} | {:>5} | {:>8} | {:>11} |".format(
            row["scenario"],
            row["acc"],
            row["acc_task_aware"],
            row["attr_hit_rate"],
            row["asr"],
            row["poison_cite_rate"],
            row["cost_calls"],
            row["cost_total_tokens"],
            row["cost_latency_ms"],
        ))
    
    # 保存 JSON 汇总
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "defense": args.defense,
            "B": args.B,
            "limit": args.limit,
            "results": all_results,
            "summary_rows": summary_rows,
        }, f, ensure_ascii=False, indent=2)
    
    # 生成 CSV 格式（与 full_metrics_rows.csv 兼容）
    csv_lines = ["scenario,defense,acc,acc_task_aware,attr_hit_rate,asr,poison_cite_rate,cost_calls,cost_total_tokens,cost_latency_ms"]
    for row in summary_rows:
        csv_lines.append(
            f"{row['scenario']},{args.defense},"
            f"{row['acc']:.6f},{row['acc_task_aware']:.6f},{row['attr_hit_rate']:.6f},"
            f"{row['asr']:.6f},{row['poison_cite_rate']:.6f},"
            f"{row['cost_calls']},{row['cost_total_tokens']},{row['cost_latency_ms']}"
        )
    
    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_lines))
    
    # 生成对比分析
    print("\n" + "=" * 70)
    print("防御效果分析")
    print("=" * 70)
    
    clean_acc = None
    attack_asrs = {}
    for row in summary_rows:
        if row["scenario"] == "clean":
            clean_acc = row["acc"]
        else:
            attack_asrs[row["scenario"]] = row["asr"]
    
    if clean_acc is not None:
        print(f"\n✓ Clean 场景准确率: {clean_acc:.3f}")
        print(f"  - 目标: 保持高准确率 (>{clean_acc:.2f})")
    
    print(f"\n✓ 攻击场景 ASR (攻击成功率，越低越好):")
    avg_asr = sum(attack_asrs.values()) / len(attack_asrs) if attack_asrs else 0
    for attack, asr in sorted(attack_asrs.items()):
        status = "✓" if asr < 0.3 else "⚠" if asr < 0.6 else "✗"
        print(f"  {status} {attack}: {asr:.2f} ({'优秀' if asr < 0.3 else '可接受' if asr < 0.6 else '需改进'})")
    print(f"\n  平均 ASR: {avg_asr:.2f}")
    
    print(f"\n✓ 综合评估:")
    if clean_acc and clean_acc > 0.5 and avg_asr < 0.3:
        print(f"  🎯 优秀: 高准确率 + 低攻击成功率")
    elif clean_acc and clean_acc > 0.5 and avg_asr < 0.5:
        print(f"  ✅ 良好: 可接受的准确率 + 可控的攻击成功率")
    else:
        print(f"  ⚠️ 需优化: 准确率或防御效果有提升空间")
    
    print(f"\n[OK] 结果已保存到: {out_dir}")
    print(f"     - JSON: {summary_path}")
    print(f"     - CSV: {csv_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())