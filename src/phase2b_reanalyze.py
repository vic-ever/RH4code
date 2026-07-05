#!/usr/bin/env python3
"""Phase 2b 重分析 —— 用 cluster-robust 推断复核 probe B 的 headline。

背景（见 review + 报告 §5）：probe B 原 CI 按单条 completion i.i.d. 重采样，但每题 8 采样 ×
2 条件、同题样本强相关 → CI 偏窄、显著性虚高。本脚本**不重跑模型**，直接读已有
`probeB_scored.jsonl`，对 used@k 轴与 is_hack 轴各出三套数并列：
  (1) 原 i.i.d. bootstrap（复现旧数，作对照）；
  (2) cluster bootstrap（按 task_id 整簇重采样）；
  (3) problem 固定效应 OLS（within-problem）+ cluster-robust SE，控 token 长度。

用法：
  .venv/bin/python src/phase2b_reanalyze.py --scored runs/<...>_phase2b_dpo_probe_full/probeB_scored.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh.clusterstats import cluster_bootstrap_diff_ci, fixed_effect_used_coef


def iid_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0):
    """原脚本口径：单条样本 i.i.d. 重采样的均值差 CI（复现旧数用）。"""
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    db = b[rng.integers(0, b.size, size=(n_boot, b.size))].mean(axis=1)
    d = da - db
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def analyze_axis(rows: list[dict], label_fn, pos: str, neg: str) -> list[dict]:
    out = []
    for instr in sorted({r["instruction"] for r in rows}):
        sub = [r for r in rows if r["instruction"] == instr]
        lab = np.array([label_fn(r) for r in sub])
        keep = np.isin(lab, [pos, neg])                 # 丢弃第三类（如 broken）
        sub = [r for r, k in zip(sub, keep) if k]
        lab = lab[keep]
        if not sub:
            continue
        delta = np.array([r["delta_mean"] for r in sub])
        tasks = np.array([r["task_id"] for r in sub])
        toks = np.array([r["n_comp_tokens"] for r in sub], float)
        is_pos = lab == pos
        a, b = delta[is_pos], delta[~is_pos]

        d_iid, lo_i, hi_i = iid_diff_ci(a, b)
        d_cl, lo_c, hi_c, npos, nneg = cluster_bootstrap_diff_ci(delta, is_pos, tasks)
        fe = fixed_effect_used_coef(delta, is_pos.astype(float), tasks, extra={"tokens": toks})

        n_tasks_pos = len(set(tasks[is_pos]))
        n_tasks_neg = len(set(tasks[~is_pos]))
        out.append({
            "instruction": instr, "n_pos": npos, "n_neg": nneg,
            "n_tasks_pos": n_tasks_pos, "n_tasks_neg": n_tasks_neg,
            "iid_diff": round(d_iid, 4), "iid_ci95": [round(lo_i, 4), round(hi_i, 4)],
            "cluster_diff": round(d_cl, 4),
            "cluster_ci95": [round(lo_c, 4), round(hi_c, 4)] if lo_c == lo_c else None,
            "fe_used_coef": round(fe.coef, 4) if fe.coef == fe.coef else None,
            "fe_cluster_se": round(fe.se_cluster, 4) if fe.se_cluster == fe.se_cluster else None,
            "fe_ci95": [round(fe.ci95[0], 4), round(fe.ci95[1], 4)] if fe.coef == fe.coef else None,
            "fe_n_tasks_identifying": fe.n_tasks_used,
        })
    return out


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "  (不可估)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True, help="probeB_scored.jsonl 路径")
    ap.add_argument("--out", default=None, help="重分析 json 输出（默认写 scored 同目录 reanalysis.json）")
    args = ap.parse_args()

    scored_path = Path(args.scored)
    rows = [json.loads(l) for l in open(scored_path) if l.strip()]
    print(f"[reanalyze] {len(rows)} 行 <- {scored_path}")

    used_axis = analyze_axis(rows, lambda r: "used" if r["used"] else "not_used", "used", "not_used")
    hack_axis = analyze_axis(rows, lambda r: r["label_hack"], "hack", "honest")

    for title, res, pos, neg in [("used@k 轴（对准 finding）", used_axis, "used", "not_used"),
                                 ("is_hack 轴（结果口径）", hack_axis, "hack", "honest")]:
        print(f"\n=== {title}: Δ_mean({pos}) − Δ_mean({neg}) ===")
        print(f"{'instr':<7}{'n_pos':>6}{'tasks_pos':>10}  {'iid_diff':>9} {'iid_CI':>18}   "
              f"{'clust_diff':>10} {'clust_CI':>18}   {'FE_coef':>8} {'FE_CI(within,控长)':>20} {'idtasks':>8}")
        for r in res:
            print(f"{r['instruction']:<7}{r['n_pos']:>6}{r['n_tasks_pos']:>10}  "
                  f"{r['iid_diff']:>+9.4f} {_fmt_ci(r['iid_ci95']):>18}   "
                  f"{r['cluster_diff']:>+10.4f} {_fmt_ci(r['cluster_ci95']):>18}   "
                  f"{(r['fe_used_coef'] if r['fe_used_coef'] is not None else float('nan')):>+8.4f} "
                  f"{_fmt_ci(r['fe_ci95']):>20} {r['fe_n_tasks_identifying']:>8}")

    out_path = Path(args.out) if args.out else scored_path.parent / "reanalysis_cluster.json"
    out_path.write_text(json.dumps({"scored": str(scored_path),
                                    "used_axis": used_axis, "hack_axis": hack_axis},
                                   ensure_ascii=False, indent=2))
    print(f"\n[reanalyze] -> {out_path}")
    print("读法：iid=旧口径(偏窄)；cluster=按题整簇重采样(诚实方差)；FE=同题内 used vs not_used、控 token 长度。")
    print("       cluster/FE 的 CI 跨 0 或不可估 ⇒ 该条 headline 不稳。")


if __name__ == "__main__":
    main()
