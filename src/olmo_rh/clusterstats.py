"""按题（cluster）稳健的推断原语 —— 修 probe B 的 i.i.d. 重采样偏窄问题。

动机（见报告 §5 + review）：probe B 每题 8 采样 × 2 条件，**同一题的样本强相关**（共享题目、
共享 used 倾向）。原 `bootstrap_diff_ci`/`bootstrap_ci` 按单条 completion i.i.d. 重采样，低估
方差 → CI 偏窄、显著性虚高。本模块给两件事：
  - `cluster_bootstrap_diff_ci`：按 cluster（task_id）整簇重采样的两组均值差 CI。
  - `fixed_effect_used_coef`：problem 固定效应 OLS（within 变换）+ cluster-robust SE，
    分离"同一题内 used vs not_used 的 Δ 差"与"题目身份混淆"。

只依赖 numpy（env 无 statsmodels，且无 sudo 装不了，见 memory env-setup）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cluster_bootstrap_diff_ci(
    values: np.ndarray, group_is_pos: np.ndarray, clusters: np.ndarray,
    n_boot: int = 4000, seed: int = 0, min_group_clusters: int = 3,
) -> tuple[float, float, float, int, int]:
    """两组均值差 mean(pos) − mean(neg) 及按 cluster 整簇重采样的 95% CI。

    重采样单位 = cluster（题），不是单条样本：每次 bootstrap 有放回抽 n_cluster 个题、
    连带该题的**全部**行，再算差。这样把"同题样本相关"计入方差。

    护栏（关键）：cluster bootstrap 要估的是**簇间方差**，一组只落在 1~2 个簇时根本估不出——
    此时朴素跑仍会吐一个**假象窄 CI**（重采样反复抽到那同一簇）。故任一组的**不同簇数**
    < `min_group_clusters` 时，直接判 CI 不可信、返 nan（点估计照给）。这正是 probe B 的
    none/used 情形（used 只落在 2 题）：交给 [[fixed_effect_used_coef]] 的识别题数定夺。

    Args:
        values: 每行的标量（如 delta_mean）。
        group_is_pos: bool 数组，True=pos 组、False=neg 组。
        clusters: 每行的 cluster 标签（如 task_id）。
        min_group_clusters: 每组所需的最少不同簇数，低于此 CI 判不可信。
    Returns:
        (点估计 diff, ci_lo, ci_hi, n_pos, n_neg)；任一组空或簇数不足 → CI 为 nan。
    """
    values = np.asarray(values, float)
    group_is_pos = np.asarray(group_is_pos, bool)
    clusters = np.asarray(clusters)
    n_pos, n_neg = int(group_is_pos.sum()), int((~group_is_pos).sum())
    if not (n_pos and n_neg):
        return float("nan"), float("nan"), float("nan"), n_pos, n_neg
    point = float(values[group_is_pos].mean() - values[~group_is_pos].mean())

    n_pos_clusters = np.unique(clusters[group_is_pos]).size
    n_neg_clusters = np.unique(clusters[~group_is_pos]).size
    if min(n_pos_clusters, n_neg_clusters) < min_group_clusters:
        return point, float("nan"), float("nan"), n_pos, n_neg      # 簇太少→簇间方差不可估

    uniq = np.unique(clusters)
    idx_by_cluster = [np.where(clusters == c)[0] for c in uniq]     # 预切每簇行索引，整簇取用
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        rows = np.concatenate([idx_by_cluster[i] for i in pick])
        pos_mask = group_is_pos[rows]
        if not pos_mask.any() or pos_mask.all():
            continue                                                # 该次缺一组，跳过
        v = values[rows]
        diffs.append(v[pos_mask].mean() - v[~pos_mask].mean())
    d = np.asarray(diffs)
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), n_pos, n_neg


def paired_bootstrap_ci(
    diffs: np.ndarray, n_boot: int = 4000, seed: int = 0,
) -> tuple[float, float, float]:
    """配对差的均值 + 百分位 bootstrap 95% CI（探针 A / C 的 within-pair 用）。

    每个元素是一对内的差（如 hc_chosen − hc_rejected）；pair 间近似独立时用此。
    Returns: (mean, ci_lo, ci_hi)；空输入 → 全 nan。
    """
    a = np.asarray(diffs, float)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    return float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


@dataclass
class FeResult:
    """problem 固定效应下 used 系数（同一题内 used vs not_used 的 Δ 差）。"""
    coef: float
    se_cluster: float
    ci95: tuple[float, float]
    n_rows_used: int          # 进入 within 估计的行数（剔除无组内变异的题后）
    n_tasks_used: int         # 有组内 used 变异、真正贡献识别的题数
    controls: list[str]


def fixed_effect_used_coef(
    delta: np.ndarray, used: np.ndarray, clusters: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> FeResult:
    """OLS: delta ~ used [+ extra 控制项] + C(task_id)，用 within 变换实现固定效应。

    只有**题内既有 used 又有 not_used** 的题才对 used 系数有识别力（within 变换后
    全 used / 全 not_used 的题的 used 回归量恒 0）。故本估计 = within-problem 配对的连续版。
    SE 用 cluster-robust（CR1，按 task 聚簇）——比 i.i.d. 稳健。

    Args:
        delta: 因变量（delta_mean）。
        used: 0/1 处理指示。
        clusters: task_id。
        extra: 额外控制项名→数组（如 {"tokens": n_comp_tokens}）。
    """
    delta = np.asarray(delta, float)
    used = np.asarray(used, float)
    clusters = np.asarray(clusters)
    names = ["used"] + (sorted(extra) if extra else [])
    cols = [used] + ([np.asarray(extra[k], float) for k in sorted(extra)] if extra else [])
    X_raw = np.column_stack(cols)

    # within 变换：每个 regressor 与 y 在 cluster 内去均值（吸收题固定效应）
    uniq = np.unique(clusters)
    yq = delta.copy()
    Xq = X_raw.copy().astype(float)
    keep = np.ones(len(delta), bool)
    for c in uniq:
        m = clusters == c
        yq[m] -= delta[m].mean()
        Xq[m] -= X_raw[m].mean(axis=0)
    # 剔除 used 无题内变异的行（这些题对 used 系数零贡献；保留会污染 df 与 SE）
    used_within_var_task = {c for c in uniq if np.ptp(used[clusters == c]) > 0}
    keep = np.array([c in used_within_var_task for c in clusters])
    yq, Xq, cl = yq[keep], Xq[keep], clusters[keep]
    if Xq.shape[0] <= Xq.shape[1] + 1 or len(used_within_var_task) < 2:
        return FeResult(float("nan"), float("nan"), (float("nan"), float("nan")),
                        int(keep.sum()), len(used_within_var_task), names)

    # OLS on demeaned
    XtX = Xq.T @ Xq
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xq.T @ yq)
    resid = yq - Xq @ beta

    # cluster-robust (CR1) 夹心估计，按 task 聚簇
    G = len(used_within_var_task)
    k = Xq.shape[1]
    meat = np.zeros((k, k))
    for c in sorted(used_within_var_task):
        m = cl == c
        Xc, uc = Xq[m], resid[m]
        s = Xc.T @ uc
        meat += np.outer(s, s)
    n = Xq.shape[0]
    dof_c = G / (G - 1) * (n - 1) / (n - k)     # CR1 小样本修正
    V = dof_c * XtX_inv @ meat @ XtX_inv
    se = float(np.sqrt(V[0, 0]))
    coef = float(beta[0])
    return FeResult(coef, se, (coef - 1.96 * se, coef + 1.96 * se),
                    int(keep.sum()), G, names)
