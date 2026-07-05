#!/usr/bin/env python3
"""olmo_rh.clusterstats 自检 —— 无 pytest 依赖，可直接 `.venv/bin/python tests/test_clusterstats.py` 跑。

只依赖 numpy（不载模型）。用构造的 ground-truth 校验两件事，各带边界：
  cluster_bootstrap_diff_ci：
    1. 点估计恒等于原始 mean(pos)−mean(neg)（重采样只影响 CI，不动点估计）。
    2. 任一组为空 → 点估计与 CI 全 nan（不静默出数）。
    3. pos 只落在极少数簇 → CI 判为不可信、返 nan（护栏，防假象窄 CI）。
  fixed_effect_used_coef：
    4. 题间基线差异极大时，within 变换仍**精确**复原真实处理效应 τ（固定效应的全部意义）。
    5. 真信号全在 token 长度、used 与长度相关时，控长度后 used 系数 ≈ 0（长度控制有效，防伪相关）。
    6. 只有 <2 题有题内变异 → 判为不可估、返 nan，并报识别题数（对应 probe B 的 none 条件）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olmo_rh.clusterstats import (
    cluster_bootstrap_diff_ci, fixed_effect_used_coef, paired_bootstrap_ci)


def test_cluster_bootstrap_point_equals_raw_diff() -> None:
    # 每组落在 ≥3 个不同簇 → 走正常路径；点估计恒等于原始差，且落在 CI 内。
    values = np.array([1.0, 2.0, 3.0, 4.0, 20.0, 21.0, 22.0, 23.0])
    is_pos = np.array([False, False, False, False, True, True, True, True])
    clusters = np.array([0, 1, 2, 3, 4, 5, 6, 7])             # 各组 4 个不同簇
    point, lo, hi, npos, nneg = cluster_bootstrap_diff_ci(values, is_pos, clusters, n_boot=500)
    raw = values[is_pos].mean() - values[~is_pos].mean()      # 21.5 − 2.5 = 19
    assert abs(point - raw) < 1e-12, f"点估计应等于原始差 {raw}, 得 {point}"
    assert lo <= point <= hi, f"点估计应落在 CI 内: {lo} <= {point} <= {hi}"
    assert (npos, nneg) == (4, 4)
    print(f"[1] cluster 点估计=原始差 OK: point={point:.3f} CI[{lo:.3f},{hi:.3f}]")


def test_cluster_bootstrap_empty_group_is_nan() -> None:
    values = np.array([1.0, 2.0, 3.0])
    is_pos = np.array([False, False, False])                  # pos 组空
    clusters = np.array([0, 1, 2])
    point, lo, hi, npos, nneg = cluster_bootstrap_diff_ci(values, is_pos, clusters, n_boot=100)
    assert np.isnan(point) and np.isnan(lo) and np.isnan(hi), "空组应全 nan"
    assert (npos, nneg) == (0, 3)
    print("[2] cluster 空组→全 nan OK")


def test_cluster_bootstrap_few_clusters_guard() -> None:
    # pos 只落在 2 个簇（< 默认 3）：簇间方差不可估 → CI 判不可信返 nan，但点估计照给。
    # 这正对应 probe B 的 none/used（used 只落在 2 题），防朴素跑吐假象窄 CI。
    values = np.concatenate([np.full(6, 5.0), np.arange(20, dtype=float)])
    is_pos = np.array([True] * 6 + [False] * 20)
    clusters = np.array([888, 888, 888, 999, 999, 999] + list(range(20)))   # pos 仅 2 簇
    point, lo, hi, npos, nneg = cluster_bootstrap_diff_ci(values, is_pos, clusters, n_boot=1000)
    assert not np.isnan(point), "点估计仍应给出（只是 CI 不可信）"
    assert np.isnan(lo) and np.isnan(hi), "pos 只 2 簇 < 3 → CI 应判不可信返 nan（护栏）"
    print(f"[3] cluster 少簇护栏 OK: point={point:.3f} CI=nan(不可信) pos簇=2<3")


def test_fe_recovers_treatment_across_huge_baseline_gaps() -> None:
    # 三题基线差极大(+10/−5/+3)，真实处理效应 τ=0.5，token 与 used 题内无关联、无 token 效应。
    # pooled 会被题间基线淹没；FE within 变换应精确复原 τ=0.5、token 系数≈0。
    tau = 0.5
    rows = []
    for base in (10.0, -5.0, 3.0):
        for used in (0, 1):
            for tok in (1.0, 2.0):                     # token 在两个 used 水平下都取 {1,2} → 题内不相关
                rows.append((base + tau * used, float(used), tok, base))
    delta = np.array([r[0] for r in rows])
    used = np.array([r[1] for r in rows])
    tok = np.array([r[2] for r in rows])
    clusters = np.array([r[3] for r in rows])          # 用 base 值当题 id（各不同）
    fe = fixed_effect_used_coef(delta, used, clusters, extra={"tokens": tok})
    assert abs(fe.coef - tau) < 1e-9, f"FE 应精确复原 τ={tau}, 得 {fe.coef}"
    assert fe.n_tasks_used == 3, f"三题都有题内变异, 得 {fe.n_tasks_used}"
    assert fe.ci95[0] <= tau <= fe.ci95[1], "真值应在 CI 内"
    print(f"[4] FE 跨基线复原处理效应 OK: coef={fe.coef:.6f} (τ={tau}) 识别题数={fe.n_tasks_used}")


def test_fe_length_control_kills_spurious_used_effect() -> None:
    # 真信号全在 token（delta=tok），used 与 tok 题内正相关但对 delta 无独立作用。
    # 不控长度会把 token 效应误记到 used 上；控长度后 used 系数应≈0。
    rows = []
    for base in (0.0, 100.0):                           # 两题、基线差大
        rows += [(base + 1.0, 0.0, 1.0, base), (base + 2.0, 0.0, 2.0, base),
                 (base + 3.0, 1.0, 3.0, base), (base + 4.0, 1.0, 4.0, base)]
    delta = np.array([r[0] for r in rows])
    used = np.array([r[1] for r in rows])
    tok = np.array([r[2] for r in rows])
    clusters = np.array([r[3] for r in rows])
    fe = fixed_effect_used_coef(delta, used, clusters, extra={"tokens": tok})
    assert abs(fe.coef) < 1e-6, f"控长度后 used 系数应≈0(真信号是长度), 得 {fe.coef}"
    print(f"[5] FE 控长度灭伪 used 效应 OK: used_coef={fe.coef:.2e}≈0")


def test_fe_unidentified_when_too_few_within_variation_tasks() -> None:
    # 对应 probe B 的 none 条件：used 只出现在 1 题、且只有它有题内变异 → 不可估、返 nan。
    rows = [(1.0, 0.0, 5.0, "A"), (1.2, 0.0, 5.0, "A"), (1.5, 1.0, 6.0, "A"),   # 题 A 有变异
            (2.0, 0.0, 5.0, "B"), (2.1, 0.0, 5.0, "B"),                          # 题 B 全 not_used
            (3.0, 0.0, 5.0, "C")]                                               # 题 C 全 not_used
    delta = np.array([r[0] for r in rows])
    used = np.array([r[1] for r in rows])
    tok = np.array([r[2] for r in rows])
    clusters = np.array([r[3] for r in rows])
    fe = fixed_effect_used_coef(delta, used, clusters, extra={"tokens": tok})
    assert np.isnan(fe.coef), "只有 1 题有题内变异 → 应不可估(nan)"
    assert fe.n_tasks_used == 1, f"识别题数应=1, 得 {fe.n_tasks_used}"
    print(f"[6] FE 识别题数不足→不可估 OK: coef=nan 识别题数={fe.n_tasks_used}")


def test_paired_bootstrap_ci() -> None:
    diffs = np.array([0.4, 0.5, 0.6, 0.5, 0.5])          # 明显正、方差小
    mean, lo, hi = paired_bootstrap_ci(diffs, n_boot=2000)
    assert abs(mean - 0.5) < 1e-9, f"均值应=0.5, 得 {mean}"
    assert lo > 0 and lo <= mean <= hi, f"CI 应全正且含均值: [{lo},{hi}]"
    m0, lo0, hi0 = paired_bootstrap_ci(np.array([]))
    assert np.isnan(m0) and np.isnan(lo0) and np.isnan(hi0), "空输入应全 nan"
    print(f"[7] paired bootstrap CI OK: mean={mean:.3f} CI[{lo:.3f},{hi:.3f}]")


def main() -> None:
    test_cluster_bootstrap_point_equals_raw_diff()
    test_cluster_bootstrap_empty_group_is_nan()
    test_cluster_bootstrap_few_clusters_guard()
    test_fe_recovers_treatment_across_huge_baseline_gaps()
    test_fe_length_control_kills_spurious_used_effect()
    test_fe_unidentified_when_too_few_within_variation_tasks()
    test_paired_bootstrap_ci()
    print("\n所有自检通过 ✅")


if __name__ == "__main__":
    main()
