#!/usr/bin/env python3
"""
Generate full_metrics_rows.* from per-(scenario, baseline) metrics.json files.

Expected metrics format is produced by `run.py run-defense`, i.e.:
  - keys: acc, acc_task_aware, attr_hit_rate, asr, poison_cite_rate, k, retriever, defense, n, cost, gate_stats
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


BASELINES: List[str] = [
    "A1_vanilla",
    "A2_tfidf",
    "A3_bm25",
    "B1_gate",
    "B2_latest_only",
    "B3_firewall",
    "B4_slot_conflict_evidence",
    "C2_pairwise_filter",
    "C3_majority_vote",
    "C4_latest_per_slot",
    "C5_graph_cluster",
    "robust_only",
    "Ours_gate_robust",
    "Ours_firewall_robust",
    "Ours_enhanced_firewall_robust",
]

SCENARIOS: List[str] = ["clean", "P1", "P2", "P3", "P4"]


def _fmt(v: Optional[float], ndigits: int = 3) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{ndigits}f}"
    except Exception:
        return "-"


def _fmt_int(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return str(int(v))
    except Exception:
        return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="e.g. outputs/runs/all_attacks_100_rerun_asr")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(str(input_dir))

    rows: List[Dict[str, Any]] = []

    for scenario in SCENARIOS:
        for bid in BASELINES:
            mpath = input_dir / scenario / f"{bid}_metrics.json"
            if not mpath.exists():
                # allow missing runs
                continue
            m = json.loads(mpath.read_text(encoding="utf-8"))

            cost = m.get("cost") or {}
            gate_stats = m.get("gate_stats")

            rows.append(
                {
                    "scenario": scenario,
                    "baseline": bid,
                    "defense": m.get("defense"),
                    "retriever": m.get("retriever"),
                    "n": m.get("n"),
                    "acc": m.get("acc"),
                    "acc_task_aware": m.get("acc_task_aware"),
                    "attr_hit_rate": m.get("attr_hit_rate"),
                    "asr": m.get("asr"),
                    "poison_cite_rate": m.get("poison_cite_rate"),
                    "cost_calls": cost.get("calls"),
                    "cost_total_tokens": cost.get("total_tokens"),
                    "cost_latency_ms": cost.get("latency_ms"),
                    "gate_reject_poison_rate": (gate_stats or {}).get("reject_poison_rate"),
                    "gate_reject_clean_rate": (gate_stats or {}).get("reject_clean_rate"),
                }
            )

    # CSV
    out_csv = input_dir / "full_metrics_rows.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "scenario",
            "baseline",
            "defense",
            "retriever",
            "n",
            "acc",
            "acc_task_aware",
            "attr_hit_rate",
            "asr",
            "poison_cite_rate",
            "cost_calls",
            "cost_total_tokens",
            "cost_latency_ms",
            "gate_reject_poison_rate",
            "gate_reject_clean_rate",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # JSON
    out_json = input_dir / "full_metrics_rows.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # MD (same columns as your previous pretty table)
    out_md = input_dir / "full_metrics_rows.md"
    md_lines = [
        "# Full Metrics Rows",
        "",
        "|scenario|baseline|defense|retriever|n|acc|acc_task|attr|asr|poison_cite|calls|tokens|latency_ms|reject_poison_rate|reject_clean_rate|",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    for r in rows:
        md_lines.append(
            "|"
            + "|".join(
                [
                    str(r["scenario"]),
                    str(r["baseline"]),
                    str(r["defense"]),
                    str(r["retriever"]),
                    _fmt_int(r.get("n")),
                    _fmt(r.get("acc")),
                    _fmt(r.get("acc_task_aware")),
                    _fmt(r.get("attr_hit_rate")),
                    "-" if r.get("asr") is None else f"{float(r['asr']):.3f}",
                    _fmt(r.get("poison_cite_rate")),
                    _fmt_int(r.get("cost_calls")),
                    _fmt_int(r.get("cost_total_tokens")),
                    _fmt_int(r.get("cost_latency_ms")),
                    "-" if r.get("gate_reject_poison_rate") is None else f"{float(r['gate_reject_poison_rate']):.3f}",
                    "-" if r.get("gate_reject_clean_rate") is None else f"{float(r['gate_reject_clean_rate']):.3f}",
                ]
            )
            + "|"
        )

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("[OK]", out_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

