"""统计检验工具.

本课程数据每组只有 1 名被试, 因此无法做真正的组水平统计。为此本模块
提供两类在被试内仍然成立的统计分析:

1. **分半信度** (:func:`split_half`) —— 把时间序列分为两半, 检验两侧连接
   矩阵的一致性, 用于说明网络估计是否稳定;
2. **置换检验** (:func:`permutation_test_metric`) —— 对两组的全局拓扑指标
   做标签置换, 给出"效应量 + p 值"的量级参考(在 N=1/组 时仅作探索性展示,
   结论需谨慎);
3. **边水平置换检验** (:func:`edge_permutation`) —— 对每条边的组间差值
   做置换, 并可配合 FDR 校正, 用于筛选"候选差异连接"。
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 多重比较
# --------------------------------------------------------------------------
def fdr_bh(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正, 返回校正后的 q 值。"""
    p = np.asarray(p, float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    # 保证单调
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def bonferroni(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    return np.clip(p * p.size, 0, 1)


# --------------------------------------------------------------------------
# 置换检验
# --------------------------------------------------------------------------
def permutation_test_metric(a: np.ndarray, b: np.ndarray, n_perm: int = 2000,
                            seed: int = 0) -> dict:
    """两组标量指标的置换检验.

    Parameters
    ----------
    a, b : array-like
        两组被试(或同一被试不同重采样)的指标值。
    """
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"diff": np.nan, "p": np.nan, "cohen_d": np.nan}
    obs = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    pool = np.concatenate([a, b])
    na = a.size
    cnt = 0
    for _ in range(int(n_perm)):
        rng.shuffle(pool)
        d = abs(pool[:na].mean() - pool[na:].mean())
        if d >= abs(obs) - 1e-12:
            cnt += 1
    p = (cnt + 1) / (n_perm + 1)
    if a.size >= 2 and b.size >= 2:
        sd = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                     / (a.size + b.size - 2))
        d = obs / sd if sd > 1e-12 else np.nan
    else:
        # 每组只有 1 个观测时 Cohen's d 无定义
        d = np.nan
    return {"diff": obs, "p": float(p), "cohen_d": float(d),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def edge_permutation(R1: np.ndarray, R2: np.ndarray, n_perm: int = 500,
                     seed: int = 0, fdr_alpha: float = 0.05) -> dict:
    """边水平置换检验(单被试 vs 单被试时退化为"差值 + 经验 p").

    真实的多被试数据中应使用 NBS(网络化统计量)。这里在 N=1 的情形下只能
    提供差值的符号与量级, p 值用"差值绝对值的置换分布"近似, 仅供参考。
    """
    R1 = np.asarray(R1, float)
    R2 = np.asarray(R2, float)
    iu = np.triu_indices(R1.shape[0], 1)
    d = (R1 - R2)[iu]
    rng = np.random.default_rng(seed)
    cnt = np.zeros(d.size)
    for _ in range(int(n_perm)):
        s = rng.choice([-1.0, 1.0], size=d.size)
        cnt += (np.abs(d * s) >= np.abs(d)).astype(float)
    p = (cnt + 1) / (n_perm + 1)
    q = fdr_bh(p)
    return {"diff": d, "p": p, "q": q, "iu": iu,
            "n_sig": int((q < fdr_alpha).sum())}


# --------------------------------------------------------------------------
# 分半信度
# --------------------------------------------------------------------------
def split_half(series: np.ndarray, metric: str = "pearson", n_split: int = 30,
               seed: int = 0) -> dict:
    """分半信度(包装 :func:`rsfmri_net.connectivity.split_half_reliability`)。"""
    from .connectivity import split_half_reliability
    return split_half_reliability(series, metric=metric, n_split=n_split, seed=seed)


def icc_oneway(y: np.ndarray) -> float:
    """单因素 ICC(1,1), 用于重复测量的信度评估。

    ``y`` 形状为 ``(测量次数, 观测数)``。
    """
    y = np.asarray(y, float)
    k, n = y.shape
    if k < 2 or n < 2:
        return float("nan")
    grand = y.mean()
    ms_between = k * ((y.mean(axis=0) - grand) ** 2).sum() / (n - 1)
    ms_within = ((y - y.mean(axis=0)) ** 2).sum() / (n * (k - 1))
    denom = ms_between + (k - 1) * ms_within
    return float((ms_between - ms_within) / denom) if denom > 1e-12 else float("nan")
