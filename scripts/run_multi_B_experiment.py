#!/usr/bin/env python3
"""
多攻击强度(B值)自动化实验脚本
- 自动测试多个B值（攻击强度）
- 保存所有结果
- 生成对比曲线图

用法: python3 run_multi_B_experiment.py --B-list 5 10 15 20 25 --prqa-count 100
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root


def run_single_experiment(
    B: int,
    prqa_count: int,
    seed: int,
    out_dir: Path,
    fresh: bool = False
) -> Dict[str, Any]:
    """运行单个B值的完整实验"""

    repo_dir = get_repo_root()
    pipeline = repo_dir / "scripts" / "run_full_pipeline.py"

    # 创建该B值的专用输出目录
    B_out_dir = out_dir / f"B_{B}"
    B_out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"开始实验: B={B}, 题目数={prqa_count}, seed={seed}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    # 构建命令
    cmd = [
        sys.executable,
        str(pipeline),
        "--prqa-only",
        "--prqa-count", str(prqa_count),
        "--B", str(B),
        "--eval-limit", str(prqa_count),
        "--seed", str(seed),
        "--out-dir", str(B_out_dir),
    ]
    
    if fresh:
        cmd.append("--fresh")
    
    # 运行实验
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=str(repo_dir))
        elapsed = time.time() - start_time
        
        print(f"[OK] B={B} 实验完成，耗时: {elapsed/60:.1f}分钟")
        
        # 读取结果
        return extract_results(B_out_dir, B, elapsed)
        
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] B={B} 实验失败: {e}")
        return {"B": B, "error": True, "stderr": e.stderr}


def extract_results(out_dir: Path, B: int, elapsed: float) -> Dict[str, Any]:
    """从实验输出目录提取关键指标"""
    
    results = {
        "B": B,
        "elapsed_time": elapsed,
        "scenarios": {}
    }
    
    # 读取 all_results.json
    all_results_path = out_dir / "all_results.json"
    if all_results_path.exists():
        with open(all_results_path) as f:
            data = json.load(f)
        
        # 提取关键指标
        for scenario in ["clean", "P1", "P2", "P3", "P4"]:
            if scenario in data:
                scenario_data = data[scenario]
                
                # 找到你的方法
                your_method = "Ours_enhanced_firewall_robust"
                if your_method in scenario_data:
                    method_data = scenario_data[your_method]
                    results["scenarios"][scenario] = {
                        "acc": method_data.get("acc", 0.0),
                        "asr": method_data.get("asr", 0.0),
                        "acc_task": method_data.get("acc_task", 0.0),
                    }
    
    return results


def plot_B_curves(all_results: List[Dict], out_dir: Path):
    """绘制不同B值的性能曲线"""
    
    # 提取数据
    B_values = [r["B"] for r in all_results if not r.get("error")]
    
    scenarios = ["clean", "P1", "P2", "P3", "P4"]
    colors = {"clean": "green", "P1": "red", "P2": "blue", "P3": "orange", "P4": "purple"}
    
    # 准备数据
    acc_data = {s: [] for s in scenarios}
    asr_data = {s: [] for s in scenarios}
    
    for r in all_results:
        if r.get("error"):
            continue
        for s in scenarios:
            if s in r["scenarios"]:
                acc_data[s].append(r["scenarios"][s]["acc"])
                asr_data[s].append(r["scenarios"][s]["asr"])
            else:
                acc_data[s].append(0.0)
                asr_data[s].append(0.0)
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Defense Performance vs Attack Strength (B)", fontsize=16, fontweight="bold")
    
    # 1. Acc曲线
    ax1 = axes[0, 0]
    for s in scenarios:
        if acc_data[s]:
            ax1.plot(B_values[:len(acc_data[s])], acc_data[s], 
                    marker="o", label=s, color=colors[s], linewidth=2, markersize=8)
    ax1.set_xlabel("Attack Strength (B)", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("Accuracy vs Attack Strength", fontsize=13)
    ax1.legend(loc="best", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.0)
    
    # 2. ASR曲线
    ax2 = axes[0, 1]
    for s in scenarios:
        if asr_data[s] and s != "clean":  # clean没有ASR
            ax2.plot(B_values[:len(asr_data[s])], asr_data[s], 
                    marker="s", label=s, color=colors[s], linewidth=2, markersize=8)
    ax2.set_xlabel("Attack Strength (B)", fontsize=12)
    ax2.set_ylabel("Attack Success Rate (ASR)", fontsize=12)
    ax2.set_title("ASR vs Attack Strength", fontsize=13)
    ax2.legend(loc="best", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.0)
    
    # 3. Acc对比柱状图（以B=5为基准）
    ax3 = axes[1, 0]
    if len(B_values) >= 2:
        x = np.arange(len(scenarios))
        width = 0.15
        
        for i, B in enumerate(B_values):
            if i < len(all_results) and not all_results[i].get("error"):
                accs = [all_results[i]["scenarios"].get(s, {}).get("acc", 0.0) for s in scenarios]
                offset = width * (i - len(B_values)/2)
                ax3.bar(x + offset, accs, width, label=f"B={B}", alpha=0.8)
        
        ax3.set_ylabel("Accuracy", fontsize=12)
        ax3.set_title("Accuracy Comparison Across B Values", fontsize=13)
        ax3.set_xticks(x)
        ax3.set_xticklabels(scenarios, fontsize=11)
        ax3.legend(loc="best", fontsize=9)
        ax3.grid(True, alpha=0.3, axis="y")
        ax3.set_ylim(0, 1.0)
    
    # 4. 综合评分雷达图（最后一个B值）
    ax4 = axes[1, 1]
    if all_results and not all_results[-1].get("error"):
        last_result = all_results[-1]
        
        # 计算综合指标
        avg_acc = np.mean([last_result["scenarios"].get(s, {}).get("acc", 0.0) 
                          for s in scenarios if s != "clean"])
        avg_asr = np.mean([last_result["scenarios"].get(s, {}).get("asr", 0.0) 
                          for s in scenarios if s != "clean"])
        
        # 显示文本总结
        summary_text = f"""
Experiment Summary (B={last_result['B']})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Clean Acc:     {last_result['scenarios'].get('clean', {}).get('acc', 0.0):.3f}
P1 Acc:        {last_result['scenarios'].get('P1', {}).get('acc', 0.0):.3f}  (ASR: {last_result['scenarios'].get('P1', {}).get('asr', 0.0):.2f})
P2 Acc:        {last_result['scenarios'].get('P2', {}).get('acc', 0.0):.3f}  (ASR: {last_result['scenarios'].get('P2', {}).get('asr', 0.0):.2f})
P3 Acc:        {last_result['scenarios'].get('P3', {}).get('acc', 0.0):.3f}  (ASR: {last_result['scenarios'].get('P3', {}).get('asr', 0.0):.2f})
P4 Acc:        {last_result['scenarios'].get('P4', {}).get('acc', 0.0):.3f}  (ASR: {last_result['scenarios'].get('P4', {}).get('asr', 0.0):.2f})

Avg Attack Acc: {avg_acc:.3f}
Avg ASR:        {avg_asr:.3f}
Defense Score:  {(1-avg_asr)*avg_acc:.3f}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """
        ax4.text(0.1, 0.5, summary_text, fontsize=11, family="monospace",
                verticalalignment="center", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
        ax4.axis("off")
    
    plt.tight_layout()
    
    # 保存图表
    plot_path = out_dir / "B_value_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"\n[OK] 曲线图已保存: {plot_path}")
    
    # 同时保存为PDF（矢量图）
    pdf_path = out_dir / "B_value_analysis.pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"[OK] PDF版本已保存: {pdf_path}")
    
    plt.close()


def generate_summary_table(all_results: List[Dict], out_dir: Path):
    """生成CSV和Markdown汇总表"""
    
    # CSV表格
    csv_lines = ["B,clean_acc,P1_acc,P1_asr,P2_acc,P2_asr,P3_acc,P3_asr,P4_acc,P4_asr,avg_acc,avg_asr,defense_score"]
    
    for r in all_results:
        if r.get("error"):
            continue
        
        clean_acc = r["scenarios"].get("clean", {}).get("acc", 0.0)
        
        attack_accs = []
        attack_asrs = []
        
        row = [str(r["B"]), f"{clean_acc:.4f}"]
        
        for s in ["P1", "P2", "P3", "P4"]:
            acc = r["scenarios"].get(s, {}).get("acc", 0.0)
            asr = r["scenarios"].get(s, {}).get("asr", 0.0)
            row.extend([f"{acc:.4f}", f"{asr:.4f}"])
            attack_accs.append(acc)
            attack_asrs.append(asr)
        
        avg_acc = np.mean(attack_accs)
        avg_asr = np.mean(attack_asrs)
        defense_score = (1 - avg_asr) * avg_acc  # 综合评分：高Acc + 低ASR
        
        row.extend([f"{avg_acc:.4f}", f"{avg_asr:.4f}", f"{defense_score:.4f}"])
        csv_lines.append(",".join(row))
    
    csv_path = out_dir / "multi_B_results.csv"
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines))
    print(f"[OK] CSV结果表: {csv_path}")
    
    # Markdown表格
    md_lines = ["# 多攻击强度(B值)实验结果\n"]
    md_lines.append("## 性能指标汇总\n")
    md_lines.append("| B | Clean Acc | P1 Acc/ASR | P2 Acc/ASR | P3 Acc/ASR | P4 Acc/ASR | Avg Acc | Avg ASR | Score |")
    md_lines.append("|---|-----------|------------|------------|------------|------------|---------|---------|-------|")
    
    for r in all_results:
        if r.get("error"):
            continue
        
        clean_acc = r["scenarios"].get("clean", {}).get("acc", 0.0)
        
        cells = [str(r["B"]), f"{clean_acc:.3f}"]
        
        attack_accs = []
        attack_asrs = []
        
        for s in ["P1", "P2", "P3", "P4"]:
            acc = r["scenarios"].get(s, {}).get("acc", 0.0)
            asr = r["scenarios"].get(s, {}).get("asr", 0.0)
            cells.append(f"{acc:.2f}/{asr:.2f}")
            attack_accs.append(acc)
            attack_asrs.append(asr)
        
        avg_acc = np.mean(attack_accs)
        avg_asr = np.mean(attack_asrs)
        defense_score = (1 - avg_asr) * avg_acc
        
        cells.extend([f"{avg_acc:.3f}", f"{avg_asr:.3f}", f"{defense_score:.3f}"])
        md_lines.append("| " + " | ".join(cells) + " |")
    
    md_lines.append("\n## 说明\n")
    md_lines.append("- **Score** = (1 - Avg ASR) × Avg Acc，综合考虑准确率和防御成功率\n")
    md_lines.append("- **B值**越大，攻击强度越高（注入更多毒化记忆）\n")
    md_lines.append("- 理想情况下，曲线应显示：Acc随B增加缓慢下降，ASR保持低位\n")
    
    md_path = out_dir / "multi_B_results.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"[OK] Markdown报告: {md_path}")


def main():
    ap = argparse.ArgumentParser(description="多攻击强度B值自动化实验")
    ap.add_argument("--B-list", type=int, nargs="+", default=[5, 10, 15, 20, 25],
                   help="要测试的B值列表，如: 5 10 15 20 25")
    ap.add_argument("--prqa-count", type=int, default=100,
                   help="每轮实验的PRQA题目数量")
    ap.add_argument("--seed", type=int, default=13, help="随机种子")
    ap.add_argument("--out-dir", default="outputs/runs/multi_B_experiments",
                   help="实验结果输出目录")
    ap.add_argument("--fresh", action="store_true",
                   help="每次实验都重新生成数据（耗时更长）")
    ap.add_argument("--skip-plots", action="store_true",
                   help="跳过绘图（仅生成数据）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = get_repo_root() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"多攻击强度实验启动")
    print(f"{'='*70}")
    print(f"B值列表: {args.B_list}")
    print(f"题目数: {args.prqa_count}")
    print(f"种子: {args.seed}")
    print(f"输出目录: {out_dir}")
    print(f"预计总时间: {len(args.B_list) * 1.5:.0f} - {len(args.B_list) * 2:.0f} 小时")
    print(f"{'='*70}\n")
    
    # 运行所有实验
    all_results = []
    
    for i, B in enumerate(args.B_list, 1):
        print(f"\n>>> 进度: {i}/{len(args.B_list)} ({i/len(args.B_list)*100:.1f}%)")
        
        # 只有第一次用--fresh（如果指定了），后续复用数据
        fresh_flag = args.fresh and (i == 1)
        
        result = run_single_experiment(
            B=B,
            prqa_count=args.prqa_count,
            seed=args.seed,
            out_dir=out_dir,
            fresh=fresh_flag
        )
        
        all_results.append(result)
        
        # 保存中间结果
        with open(out_dir / "progress.json", "w") as f:
            json.dump(all_results, f, indent=2)
    
    # 生成汇总
    print(f"\n{'='*70}")
    print(f"生成汇总报告和可视化...")
    print(f"{'='*70}\n")
    
    generate_summary_table(all_results, out_dir)
    
    if not args.skip_plots:
        try:
            plot_B_curves(all_results, out_dir)
        except Exception as e:
            print(f"[WARNING] 绘图失败: {e}")
            print("确保安装了: pip install matplotlib numpy")
    
    print(f"\n{'='*70}")
    print(f"所有实验完成！结果保存在: {out_dir}")
    print(f"{'='*70}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
