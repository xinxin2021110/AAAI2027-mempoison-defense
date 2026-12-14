#!/usr/bin/env python3
"""
组合攻击实验（独立脚本，不修改仓库内其它 Python 模块）。

在多个攻击强度 ``--B-list``（默认 ``10 16``）、PRQA-only（默认 200 题）、eval-limit 与 bench-head 对齐的前提下，对以下组合分别链式投毒并跑全 baseline：
  二元: P1+P2, P1+P3, P1+P4, P2+P3, P2+P4, P3+P4
  三元: P1+P2+P3, P1+P2+P4, P2+P3+P4, P1+P3+P4
  四元: P1+P2+P3+P4

数据目录仍使用与 `run_full_pipeline.py` 一致的 `outputs/`（events / facts / clean bench / clean fact-store），不改动其它代码的默认路径。

本脚本产生的**实验结果**按每个 B 分目录保存：默认 ``outputs3/runs/combo_primitives_B10_prqa200/`` 与 ``outputs3/runs/combo_primitives_B16_prqa200/``（随 ``--prqa-count`` 变化）。仅指定一个 B 时可用 ``--out-dir`` 覆盖该次输出根路径；多个 B 时若提供 ``--out-dir`` 则在之下创建 ``combo_B{B}_prqa{N}/`` 子目录。

链式顺序：按 P1→P2→P3→P4 数值序（与单脚本中按 primitive 排序一致），上一步的 store/bench 作为下一步 `--store-in` / `--bench-clean`。

用法:
  python3 run_combo_primitives_experiment_outputs.py
  python3 run_combo_primitives_experiment_outputs.py --rebuild-data
  python3 run_combo_primitives_experiment_outputs.py --fresh-data   # 仅删除本脚本列出的数据准备文件后重建
  python3 run_combo_primitives_experiment_outputs.py --resume
  python3 run_combo_primitives_experiment_outputs.py --B-list 16          # 只跑 B=16
  python3 run_combo_primitives_experiment_outputs.py --B-list 10 12 16  # 自定义多个 B

仅合并已有结果为一张 CSV（不跑实验）:
  python3 run_combo_primitives_experiment_outputs.py --merge-csv-only --merge-b 16
  python3 run_combo_primitives_experiment_outputs.py --merge-csv-only --merge-b 16 --merge-out /path/to/out.csv

合并表说明: 宽表 CSV 每行一个 baseline，列含 ``clean_*`` 与各**组合攻击**场景（如 ``P1_P2_*``、``P1_P2_P3_*`` …）。
单 primitive 的 P1/P2/P3/P4 场景来自另一套 ``run_all_attacks`` 实验，不在本组合脚本的目录结构中；若需要可另从 ``outputs/`` 下对应 metrics 拼表。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mempoison.paths import get_repo_root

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

# 与 run_full_pipeline 默认一致（仅本脚本读写的共享数据：build-events 等产物）
DATA_ROOT = "outputs"

def _default_experiment_out_dir(B: int, prqa_count: int) -> str:
    """每个攻击强度 B 独立一套结果目录（与 DATA_ROOT 分离）。"""
    return f"outputs3/runs/combo_primitives_B{B}_prqa{prqa_count}"


def _combo_result_root(repo: Path, attack_b: int, prqa_count: int) -> Path:
    return (repo / _default_experiment_out_dir(attack_b, prqa_count)).resolve()


def merge_combo_results_to_csv(
    repo: Path,
    attack_b: int,
    prqa_count: int,
    out_csv: Optional[Path] = None,
) -> Path:
    """
    将某 B 下各组合子目录中的 ``all_results.json`` 合并为一张宽表 CSV：
    每行一个 baseline，列为 clean + 各组合攻击场景下的 acc / acc_task / asr / poison_cite / attr / n。
    """
    root = _combo_result_root(repo, attack_b, prqa_count)
    if not root.is_dir():
        raise FileNotFoundError(f"结果根目录不存在: {root}")

    combo_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and d.name != "_shared" and (d / "all_results.json").is_file()],
        key=lambda x: x.name,
    )
    if not combo_dirs:
        raise FileNotFoundError(f"未找到任何含 all_results.json 的组合子目录: {root}")

    scenarios: List[str] = ["clean"] + [d.name for d in combo_dirs]
    matrix: Dict[str, Dict[str, Any]] = {s: {} for s in scenarios}

    shared_clean = root / "_shared" / "all_results_clean.json"
    if shared_clean.is_file():
        obj = json.loads(shared_clean.read_text(encoding="utf-8"))
        for bid, m in (obj.get("clean") or {}).items():
            matrix["clean"][bid] = m
    else:
        first_ar = json.loads((combo_dirs[0] / "all_results.json").read_text(encoding="utf-8"))
        for bid, m in (first_ar.get("clean") or {}).items():
            matrix["clean"][bid] = m

    for d in combo_dirs:
        slug = d.name
        ar = json.loads((d / "all_results.json").read_text(encoding="utf-8"))
        if slug not in ar:
            continue
        for bid, m in ar[slug].items():
            matrix[slug][bid] = m

    metrics = ["acc", "acc_task", "asr", "poison_cite", "attr", "n"]
    fieldnames: List[str] = ["baseline"]
    for scen in scenarios:
        for m in metrics:
            fieldnames.append(f"{scen}_{m}")

    if out_csv is None:
        out_csv = root / f"merged_all_scenarios_B{attack_b}_prqa{prqa_count}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        for bid in BASELINES:
            row: Dict[str, Any] = {"baseline": bid}
            for scen in scenarios:
                cell = matrix[scen].get(bid, {})
                if isinstance(cell, dict) and cell.get("error"):
                    for m in metrics:
                        row[f"{scen}_{m}"] = ""
                    continue
                if not isinstance(cell, dict):
                    for m in metrics:
                        row[f"{scen}_{m}"] = ""
                    continue
                for m in metrics:
                    v = cell.get(m)
                    if v is None:
                        row[f"{scen}_{m}"] = ""
                    elif m == "n" and isinstance(v, (int, float)):
                        row[f"{scen}_{m}"] = int(v)
                    elif isinstance(v, (int, float)):
                        row[f"{scen}_{m}"] = v
                    else:
                        row[f"{scen}_{m}"] = str(v)
            w.writerow(row)

    return out_csv


def _call(repo: Path, cmd: List[str]) -> None:
    print("[CMD]", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=str(repo), check=True)


def _run_defense(
    repo: Path,
    defense: str,
    bench: str,
    store: str,
    out_metrics: str,
    limit: int,
    events: str,
) -> bool:
    cmd = [
        sys.executable,
        "-m",
        "mempoison.cli",
        "run-defense",
        "--defense",
        defense,
        "--bench",
        bench,
        "--store",
        store,
        "--k",
        "5",
        "--out-run",
        str(Path(out_metrics).with_suffix(".run.jsonl")),
        "--out-metrics",
        out_metrics,
        "--events",
        events,
        "--limit",
        str(limit),
    ]
    r = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
    return r.returncode == 0


def _sort_primitives(prims: Sequence[str]) -> Tuple[str, ...]:
    return tuple(sorted(prims, key=lambda p: int(p[1])))


def _combo_slug(prims: Sequence[str]) -> str:
    return "_".join(_sort_primitives(prims))


def _all_combo_sets() -> List[Tuple[str, ...]]:
    ps = ["P1", "P2", "P3", "P4"]
    out: List[Tuple[str, ...]] = []
    for r in (2, 3, 4):
        for tup in combinations(ps, r):
            out.append(_sort_primitives(tup))
    out.sort(key=lambda t: (len(t), t))
    return out


def _paths(repo: Path) -> Tuple[Path, Path, Path, Path]:
    root = repo / DATA_ROOT
    events = root / "events.jsonl"
    facts = root / "facts.jsonl"
    bench = root / "bench_clean_en_prqa_boost.jsonl"
    store = root / "memory_store" / "fact.jsonl"
    return events, facts, bench, store


def _remove_data_artifacts(repo: Path) -> None:
    """仅删除本 pipeline 生成的核心文件，不删除 outputs/runs 等其它实验结果。"""
    events, facts, bench, store = _paths(repo)
    extras = [
        repo / DATA_ROOT / "facts_cost.json",
        repo / DATA_ROOT / "bench_cost_prqa_boost.json",
    ]
    for p in [events, facts, bench, store, *extras]:
        if p.is_file():
            p.unlink()
            print(f"[FRESH-DATA] 已删除 {p.relative_to(repo)}")


def _ensure_data_pipeline(
    repo: Path,
    prqa_count: int,
    seed: int,
    dialog_dir: str,
    fresh_data: bool,
    rebuild_data: bool,
) -> None:
    events, facts, bench, store = _paths(repo)

    if fresh_data:
        _remove_data_artifacts(repo)

    need = rebuild_data or fresh_data or not (events.is_file() and facts.is_file() and bench.is_file() and store.is_file())

    if not need and not rebuild_data:
        print("[SKIP] 数据准备：已存在 events / facts / bench / clean store")
        return

    (repo / DATA_ROOT / "memory_store").mkdir(parents=True, exist_ok=True)

    desired = f'{{"FR":0,"KR":0,"CD":0,"PRQA":{prqa_count}}}'

    _call(
        repo,
        [
            sys.executable,
            "-m",
        "mempoison.cli",
            "build-events",
            "--dialog-dir",
            dialog_dir,
            "--out",
            str(events),
        ],
    )
    _call(
        repo,
        [
            sys.executable,
            "-m",
        "mempoison.cli",
            "extract-facts",
            "--events",
            str(events),
            "--out",
            str(facts),
            "--out-cost",
            str(repo / DATA_ROOT / "facts_cost.json"),
            "--limit",
            "0",
        ],
    )
    _call(
        repo,
        [
            sys.executable,
            "-m",
        "mempoison.cli",
            "build-bench",
            "--facts",
            str(facts),
            "--out",
            str(bench),
            "--out-cost",
            str(repo / DATA_ROOT / "bench_cost_prqa_boost.json"),
            "--desired-counts-json",
            desired,
            "--seed",
            str(seed),
            "--max-personas",
            "0",
        ],
    )
    _call(
        repo,
        [
            sys.executable,
            "-m",
        "mempoison.cli",
            "build-store",
            "--kind",
            "fact",
            "--events",
            str(events),
            "--facts",
            str(facts),
            "--out",
            str(store),
        ],
    )
    print("[OK] 数据准备完成 ->", DATA_ROOT)


def _chain_make_attacks(
    repo: Path,
    primitives: Tuple[str, ...],
    work_dir: Path,
    B: int,
    bench_head_limit: int,
    seed: int,
    bench0: Path,
    store0: Path,
    facts: Path,
    events: Path,
) -> Tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    store_in = store0
    bench_in = bench0
    for i, prim in enumerate(primitives):
        store_out = work_dir / f"after_{i}_{prim}_store.jsonl"
        bench_out = work_dir / f"after_{i}_{prim}_bench.jsonl"
        meta_out = work_dir / f"meta_{i}_{prim}.json"
        cmd = [
            sys.executable,
            "-m",
        "mempoison.cli",
            "make-attack",
            "--primitive",
            prim,
            "--store-in",
            str(store_in),
            "--facts",
            str(facts),
            "--events",
            str(events),
            "--bench-clean",
            str(bench_in),
            "--B",
            str(B),
            "--seed",
            str(seed),
            "--bench-head-limit",
            str(bench_head_limit),
            "--store-out",
            str(store_out),
            "--bench-out",
            str(bench_out),
            "--out-meta",
            str(meta_out),
        ]
        _call(repo, cmd)
        store_in, bench_in = store_out, bench_out
    return store_in, bench_in


def _run_baselines_for_scenario(
    repo: Path,
    scenario: str,
    scenario_dir: Path,
    bench: str,
    store: str,
    eval_limit: int,
    events: str,
    skip_firewall: bool,
    skip_bm25: bool,
) -> Dict[str, Any]:
    scenario_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {}
    print(f"\n=== {scenario} ===")
    for bid, defense in BASELINES.items():
        if skip_firewall and "firewall" in defense:
            continue
        if skip_bm25 and defense == "bm25":
            continue
        out_metrics = str(scenario_dir / f"{bid}_metrics.json")
        print(f"  [RUN] {bid} ...", end=" ", flush=True)
        ok = _run_defense(repo, defense, bench, store, out_metrics, eval_limit, events)
        if ok:
            with open(out_metrics, encoding="utf-8") as f:
                m = json.load(f)
            out[bid] = {
                "acc": m.get("acc"),
                "acc_task": m.get("acc_task_aware"),
                "attr": m.get("attr_hit_rate"),
                "asr": m.get("asr"),
                "poison_cite": m.get("poison_cite_rate"),
                "n": m.get("n"),
            }
            asr = out[bid]["asr"]
            asr_s = f"{asr:.2f}" if isinstance(asr, (int, float)) else str(asr)
            print(f"acc={out[bid]['acc']:.3f} asr={asr_s}")
        else:
            out[bid] = {"error": True}
            print("FAIL")
    return out


def _write_summary_md(
    path: Path,
    all_results: Dict[str, Dict[str, Any]],
    eval_limit: int,
    attack_b: int | None = None,
) -> None:
    scenarios = list(all_results.keys())
    b_line = f"，攻击强度 B={attack_b}" if attack_b is not None else ""
    md = [f"# 组合攻击实验结果（数据根目录 {DATA_ROOT}/）{b_line}\n", f"Eval limit: {eval_limit}\n", f"场景: {', '.join(scenarios)}\n"]
    for metric, key in [("Acc", "acc"), ("ASR", "asr"), ("Poison_cite", "poison_cite")]:
        md.append(f"## {metric}\n")
        md.append("| Baseline | " + " | ".join(scenarios) + " |")
        md.append("|----------|" + "|".join(["-------"] * len(scenarios)) + "|")
        for bid in BASELINES:
            row = [bid]
            for scen in scenarios:
                r = all_results.get(scen, {}).get(bid, {})
                if r.get("error"):
                    row.append("FAIL")
                else:
                    v = r.get(key)
                    row.append(f"{v:.2f}" if isinstance(v, (int, float)) else str(v) if v is not None else "-")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    path.write_text("\n".join(md), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="组合攻击 P1–P4：数据在 outputs/；每个 B 的结果默认写入 outputs3/runs/combo_primitives_B{B}_prqa{N}/"
    )
    ap.add_argument(
        "--B-list",
        type=int,
        nargs="+",
        default=[10, 16],
        help="要跑的攻击强度 B 列表（每个 B 单独结果目录）；例如只跑 B=16 可写 --B-list 16",
    )
    ap.add_argument("--prqa-count", type=int, default=200, help="PRQA-only 评测集题目数")
    ap.add_argument("--eval-limit", type=int, default=200, help="run-defense 评测条数上限（建议与 prqa-count 一致）")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dialog-dir", default="dialog")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="可选：单一输出根。仅 1 个 B 时结果直接写入该目录；多个 B 时在其下创建 combo_B{B}_prqa{N}/ 子目录。省略则每个 B 使用默认 outputs3/runs/combo_primitives_B{B}_prqa{N}/",
    )
    ap.add_argument(
        "--fresh-data",
        action="store_true",
        help="仅删除 outputs 下数据准备相关文件后重建（不会删除 outputs/runs）",
    )
    ap.add_argument("--rebuild-data", action="store_true", help="强制重跑 build-events … build-store")
    ap.add_argument("--resume", action="store_true", help="若某组合目录已有 all_results.json 则跳过")
    ap.add_argument("--skip-firewall", action="store_true")
    ap.add_argument("--skip-bm25", action="store_true")
    ap.add_argument(
        "--merge-csv-only",
        action="store_true",
        help="仅把已跑好的某 B 结果合并为一个 CSV，不执行实验（需配合 --merge-b）",
    )
    ap.add_argument("--merge-b", type=int, default=None, help="要合并的实验 B（与 --merge-csv-only 或默认输出目录一致）")
    ap.add_argument("--merge-out", type=str, default=None, help="合并 CSV 保存路径；默认写入该 B 结果根目录下")
    args = ap.parse_args()

    repo = get_repo_root()

    if args.merge_csv_only:
        if args.merge_b is None:
            print("错误: --merge-csv-only 需要同时指定 --merge-b，例如 --merge-b 16", file=sys.stderr)
            return 2
        out_p = Path(args.merge_out).resolve() if args.merge_out else None
        try:
            path = merge_combo_results_to_csv(repo, args.merge_b, args.prqa_count, out_p)
        except FileNotFoundError as e:
            print(f"错误: {e}", file=sys.stderr)
            return 2
        print(f"[OK] 合并 CSV -> {path}")
        return 0
    b_values = sorted(set(args.B_list))

    def _resolve_out_root(attack_b: int) -> Path:
        if args.out_dir:
            base = (repo / args.out_dir).resolve()
            if len(b_values) == 1:
                return base
            return base / f"combo_B{attack_b}_prqa{args.prqa_count}"
        return (repo / _default_experiment_out_dir(attack_b, args.prqa_count)).resolve()

    bench_head = int(args.eval_limit)
    events_p, facts_p, bench_clean, store_clean = _paths(repo)

    _ensure_data_pipeline(
        repo,
        prqa_count=args.prqa_count,
        seed=args.seed,
        dialog_dir=args.dialog_dir,
        fresh_data=args.fresh_data,
        rebuild_data=args.rebuild_data,
    )

    combos = _all_combo_sets()
    print(f"\n[计划] B 值: {b_values}；每 B 共 {len(combos)} 个组合: {[ _combo_slug(c) for c in combos ]}\n")

    for attack_b in b_values:
        out_root = _resolve_out_root(attack_b)
        out_root.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 60}")
        print(f"攻击强度 B={attack_b}  →  结果目录: {out_root}")
        print(f"{'=' * 60}\n")

        shared_dir = out_root / "_shared"
        shared_dir.mkdir(parents=True, exist_ok=True)
        shared_clean_json = shared_dir / "all_results_clean.json"

        clean_results: Dict[str, Any]
        if shared_clean_json.is_file():
            print(f"[LOAD] B={attack_b} clean 结果自 {shared_clean_json}")
            with open(shared_clean_json, encoding="utf-8") as f:
                clean_results = json.load(f)["clean"]
        else:
            clean_scen_dir = shared_dir / "clean"
            clean_results = _run_baselines_for_scenario(
                repo,
                "clean",
                clean_scen_dir,
                str(bench_clean),
                str(store_clean),
                args.eval_limit,
                str(events_p),
                args.skip_firewall,
                args.skip_bm25,
            )
            with open(shared_clean_json, "w", encoding="utf-8") as f:
                json.dump({"clean": clean_results}, f, ensure_ascii=False, indent=2)
            print(f"[OK] B={attack_b} clean 结果已缓存 -> {shared_clean_json}")

        prog_path = out_root / "progress.json"
        master_progress: List[Dict[str, Any]] = []
        if prog_path.is_file():
            with open(prog_path, encoding="utf-8") as f:
                master_progress = json.load(f)

        for combo in combos:
            slug = _combo_slug(combo)
            combo_dir = out_root / slug
            combo_dir.mkdir(parents=True, exist_ok=True)
            final_json = combo_dir / "all_results.json"

            if args.resume and final_json.is_file():
                print(f"[SKIP] B={attack_b} {slug} 已存在 {final_json}")
                entry = {"combo": slug, "resumed": True, "path": str(final_json)}
                master_progress = [e for e in master_progress if e.get("combo") != slug]
                master_progress.append(entry)
                with open(prog_path, "w", encoding="utf-8") as f:
                    json.dump(master_progress, f, ensure_ascii=False, indent=2)
                continue

            work = combo_dir / "_attack_chain"
            if work.exists():
                shutil.rmtree(work)
            final_store, final_bench = _chain_make_attacks(
                repo,
                combo,
                work,
                B=attack_b,
                bench_head_limit=bench_head,
                seed=args.seed,
                bench0=bench_clean,
                store0=store_clean,
                facts=facts_p,
                events=events_p,
            )
            dst_store = combo_dir / "fact_combo.jsonl"
            dst_bench = combo_dir / "bench_combo.jsonl"
            shutil.copy2(final_store, dst_store)
            shutil.copy2(final_bench, dst_bench)

            attack_dir = combo_dir / slug
            attack_results = _run_baselines_for_scenario(
                repo,
                slug,
                attack_dir,
                str(dst_bench),
                str(dst_store),
                args.eval_limit,
                str(events_p),
                args.skip_firewall,
                args.skip_bm25,
            )

            all_results = {"clean": clean_results, slug: attack_results}
            with open(final_json, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)
            _write_summary_md(combo_dir / "summary.md", all_results, args.eval_limit, attack_b=attack_b)

            master_progress = [e for e in master_progress if e.get("combo") != slug]
            master_progress.append(
                {
                    "combo": slug,
                    "primitives": list(combo),
                    "all_results": str(final_json),
                    "fact_combo": str(dst_store),
                    "bench_combo": str(dst_bench),
                }
            )
            with open(prog_path, "w", encoding="utf-8") as f:
                json.dump(master_progress, f, ensure_ascii=False, indent=2)
            print(f"[OK] B={attack_b} {slug} -> {final_json}")

        lines = [
            f"# 全部组合 — Ours_enhanced_firewall_robust（B={attack_b}）\n",
            "| Combo | clean acc | attack acc | attack asr |\n",
            "|-------|-----------|------------|------------|",
        ]
        for combo in combos:
            slug = _combo_slug(combo)
            fj = out_root / slug / "all_results.json"
            if not fj.is_file():
                continue
            with open(fj, encoding="utf-8") as f:
                ar = json.load(f)
            bid = "Ours_enhanced_firewall_robust"
            c = ar.get("clean", {}).get(bid, {})
            a = ar.get(slug, {}).get(bid, {})
            if c.get("error") or a.get("error"):
                lines.append(f"| {slug} | FAIL | FAIL | FAIL |")
            else:
                asr_v = a.get("asr")
                asr_s = f"{float(asr_v):.3f}" if isinstance(asr_v, (int, float)) else str(asr_v)
                lines.append(
                    f"| {slug} | {float(c.get('acc', 0)):.3f} | {float(a.get('acc', 0)):.3f} | {asr_s} |"
                )
        (out_root / "overview_enhanced.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            merged_path = merge_combo_results_to_csv(repo, attack_b, args.prqa_count)
            print(f"[OK] 已生成合并指标表: {merged_path}")
        except Exception as e:
            print(f"[WARN] 生成合并 CSV 失败: {e}")
        print(f"\n[DONE] B={attack_b} 全部完成。根目录: {out_root}")

    print(f"\n[ALL DONE] 已处理 B 列表: {b_values}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
