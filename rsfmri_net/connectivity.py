"""功能连接度量与网络阈值化.

提供的度量
----------
* ``pearson``   —— 皮尔逊相关系数(最常用, GRETNA/DPARSF 默认);
* ``spearman``  —— 斯皮尔曼秩相关, 对离群点更稳健;
* ``partial``   —— 偏相关(控制其余 ROI), 可部分去除间接连接

阈值化方法
----------
* ``proportional`` —— 按网络密度(保留最强比例)的边, 便于跨被试比较;
* ``absolute``     —— 按相关系数阈值;
* ``none``         —— 不做阈值(保留全连接矩阵)。
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 相关矩阵
# --------------------------------------------------------------------------
def _zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (x - mu) / sd


def corr_matrix(series: np.ndarray, metric: str = "pearson") -> np.ndarray:
    """由 ``(时间点, ROI)`` 矩阵计算 ROI 之间的连接矩阵。"""
    X = np.asarray(series, float)
    if X.ndim != 2:
        raise ValueError("series 形状应为 (时间点, ROI)")
    if metric == "spearman":
        X = np.argsort(np.argsort(X, axis=0), axis=0).astype(float)
        metric = "pearson"
    if metric == "pearson":
        Z = _zscore(X)
        R = (Z.T @ Z) / max(len(Z) - 1, 1)
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(R, -1.0, 1.0, out=R)
        np.fill_diagonal(R, 1.0)
        return R
    if metric == "partial":
        R = corr_matrix(X, "pearson")
        try:
            P = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            P = np.linalg.pinv(R)
        d = np.sqrt(np.abs(np.diag(P)))
        with np.errstate(divide="ignore", invalid="ignore"):
            Rp = -P / np.outer(d, d)
        Rp = np.nan_to_num(Rp, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(Rp, 1.0)
        return np.clip(Rp, -1, 1)
    raise ValueError(f"未知的连接度量: {metric}")


def fisher_z(r: np.ndarray) -> np.ndarray:
    """Fisher r-to-z 变换, 使相关系数近似正态, 便于统计比较。"""
    r = np.asarray(r, float)
    rc = np.clip(r, -0.999999, 0.999999)
    z = np.arctanh(rc)
    np.fill_diagonal(z, 0.0)
    return z


def inverse_fisher_z(z: np.ndarray) -> np.ndarray:
    r = np.tanh(np.asarray(z, float))
    np.fill_diagonal(r, 1.0)
    return r


# --------------------------------------------------------------------------
# 阈值化
# --------------------------------------------------------------------------
def threshold_matrix(R: np.ndarray, method: str = "proportional",
                     value: float = 0.15, use_abs: bool = True,
                     two_sided: bool = False):
    """把相关矩阵阈值化为二值邻接矩阵。

    Parameters
    ----------
    method : {"proportional", "absolute", "none"}
        阈值化方式。``proportional`` 的 ``value`` 是网络密度(0~1)。
    two_sided : bool
        为 True 时正负连接都保留(按 |r| 排序), 否则只保留正连接。

    Returns
    -------
    A : ndarray (n, n) int8
        二值邻接矩阵(对称, 对角为 0)。
    info : dict
        包含实际密度、阈值等信息。
    """
    R = np.asarray(R, float)
    n = R.shape[0]
    iu = np.triu_indices(n, 1)         # 元组 (row_idx, col_idx)
    m_edges = iu[0].size
    w = np.abs(R[iu]) if use_abs else R[iu]
    if two_sided:
        w_sel = w
    else:
        w_sel = np.where(R[iu] > 0, w, -np.inf)

    if method == "none":
        A = np.zeros((n, n), np.int8)
        A[iu] = 1
        A = A + A.T
        return A, {"method": "none", "density": 1.0, "threshold": -1.0}

    if method == "proportional":
        k = int(round(value * m_edges))
        k = int(np.clip(k, 1, m_edges))
        order = np.argsort(-w_sel)
        sel = order[:k]
        thr = float(w_sel[order[k - 1]])
    elif method == "absolute":
        thr = float(value)
        sel = np.where(w_sel >= thr)[0]
    else:
        raise ValueError(f"未知阈值方法: {method}")

    A = np.zeros((n, n), np.int8)
    mask = np.zeros(m_edges, bool)
    mask[sel] = True
    A[iu] = mask.astype(np.int8)
    A = A + A.T
    density = float(A.sum() / (n * (n - 1))) if n > 1 else 0.0
    return A, {"method": method, "density": density, "threshold": thr,
               "target": value}


def degrees_from_matrix(A: np.ndarray) -> np.ndarray:
    return np.asarray(A).sum(axis=1).astype(int)


# --------------------------------------------------------------------------
# 信度
# --------------------------------------------------------------------------
def split_half_reliability(series: np.ndarray, metric: str = "pearson",
                           n_split: int = 20, seed: int = 0,
                           two_sided: bool = True) -> dict:
    """分半信度: 把时间序列随机分成两半, 比较两半的连接矩阵.

    对 N=1 的被试无法做组间统计, 分半信度是评价单被试网络估计稳定性的
    常用手段(Smith et al., 2011; Noble et al., 2019)。

    Returns
    -------
    dict
        ``mean_r`` 两半连接矩阵的边相关均值; ``null_r`` 零模型基线 ——
        对每个 ROI **独立**打乱时间顺序, 破坏 ROI 间的时间同步性, 此时
        连接矩阵本应只剩噪声, 因此 ``mean_r`` 明显高于 ``null_r`` 才说明
        所得网络反映的是真实共变结构而不是数据长度带来的偶然一致。
    """
    X = np.asarray(series, float)
    nt = X.shape[0]
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_split):
        idx = rng.permutation(nt)
        Ra = corr_matrix(X[idx[: nt // 2]], metric)
        Rb = corr_matrix(X[idx[nt // 2:]], metric)
        iu = np.triu_indices(Ra.shape[0], 1)
        rs.append(np.corrcoef(Ra[iu], Rb[iu])[0, 1])
    # 零模型: 对每个 ROI 独立打乱, 彻底破坏跨 ROI 的共变结构
    nulls = []
    for _ in range(max(5, n_split // 4)):
        Xs = np.empty_like(X)
        for j in range(X.shape[1]):
            Xs[:, j] = X[rng.permutation(nt), j]
        idx = rng.permutation(nt)
        Ra = corr_matrix(Xs[idx[: nt // 2]], metric)
        Rb = corr_matrix(Xs[idx[nt // 2:]], metric)
        iu = np.triu_indices(Ra.shape[0], 1)
        nulls.append(np.corrcoef(Ra[iu], Rb[iu])[0, 1])
    del two_sided
    return {"mean_r": float(np.mean(rs)), "std_r": float(np.std(rs)),
            "n_split": int(n_split), "null_r": float(np.mean(nulls)),
            "all_r": [float(v) for v in rs]}
