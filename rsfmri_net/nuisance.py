"""噪声回归与滤波.

rs-fMRI 的 BOLD 信号里混有头动、呼吸/心跳、白质与脑脊液信号、扫描仪漂移
等成分。本模块提供:

* :func:`design_matrix` —— 构造 Friston-24 头动模型 + aCompCor + 趋势项;
* :func:`remove_nuisance` —— 最小二乘回归残差;
* :func:`bandpass_filter` —— 零相位 Butterworth 带通滤波 (0.01-0.08 Hz);
* :func:`compcor_components` —— 白质/脑脊液掩膜内的主成分 (aCompCor)。

为效率考虑, 回归与滤波在 **ROI 时间序列**上执行(GRETNA 的做法), 而
aCompCor 的主成分从体素级数据中提取, 保留了全脑噪声估计。
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import ndimage


# --------------------------------------------------------------------------
# 设计矩阵
# --------------------------------------------------------------------------
def motion_regressors(params: np.ndarray, model: int = 24) -> np.ndarray:
    """由刚体运动参数构造回归量.

    Parameters
    ----------
    params : ndarray (nt, 6)
        刚体运动参数 ``[rz, ry, rx, tx, ty, tz]``。
    model : int
        24 -> Friston-24 模型(6 参数 + 1 阶差分 + 平方 + 差分平方);
        12 -> 6 参数 + 1 阶差分; 6 -> 只有 6 参数。
    """
    p = np.asarray(params, float)
    nt = p.shape[0]
    if model <= 6:
        return p.copy()
    dp = np.vstack([np.zeros(6), np.diff(p, axis=0)])
    feats = [p]
    if model >= 12:
        feats.append(dp)
    if model >= 24:
        feats += [p ** 2, dp ** 2]
    D = np.hstack(feats)
    # 去掉常数/近常数项, 避免与趋势项共线
    keep = D.std(axis=0) > 1e-10
    return D[:, keep][:nt]


def trend_matrix(nt: int, order: int = 2) -> np.ndarray:
    """多项式趋势项(线性/二次)。"""
    t = np.linspace(-1, 1, nt)
    cols = [np.ones(nt)]
    for k in range(1, max(1, order) + 1):
        cols.append(t ** k)
    return np.vstack(cols).T


def design_matrix(nt: int, *, motion: np.ndarray | None = None,
                  wm_pcs: np.ndarray | None = None,
                  csf_pcs: np.ndarray | None = None,
                  global_signal: np.ndarray | None = None,
                  detrend_order: int = 2) -> np.ndarray:
    """拼接所有回归量, 返回 ``(nt, p)`` 设计矩阵。"""
    cols = [trend_matrix(nt, detrend_order)]
    if motion is not None and len(motion):
        cols.append(motion_regressors(motion, model=24))
    if wm_pcs is not None and wm_pcs.size:
        cols.append(np.asarray(wm_pcs, float).reshape(nt, -1))
    if csf_pcs is not None and csf_pcs.size:
        cols.append(np.asarray(csf_pcs, float).reshape(nt, -1))
    if global_signal is not None:
        g = np.asarray(global_signal, float).ravel()
        g = (g - g.mean()) / (g.std() + 1e-12)
        cols.append(g[:, None])
    return np.hstack(cols)


# --------------------------------------------------------------------------
# 回归
# --------------------------------------------------------------------------
def remove_nuisance(y: np.ndarray, D: np.ndarray, return_beta: bool = False):
    """对 ``y`` (nt,) 或 (nt, n) 做最小二乘回归, 返回残差。"""
    y = np.asarray(y, float)
    D = np.asarray(D, float)
    if D.size == 0:
        return (y, None) if return_beta else y
    beta, *_ = np.linalg.lstsq(D, y.reshape(y.shape[0], -1), rcond=None)
    fit = D @ beta
    res = y.reshape(y.shape[0], -1) - fit
    res = res.reshape(y.shape)
    return (res, beta) if return_beta else res


# --------------------------------------------------------------------------
# 滤波
# --------------------------------------------------------------------------
def bandpass_filter(y: np.ndarray, tr: float, low: float = 0.01,
                    high: float = 0.08, order: int = 4,
                    axis: int = 0) -> np.ndarray:
    """零相位 Butterworth 带通滤波。

    rs-fMRI 的 BOLD 低频振荡主要在 0.01-0.08 Hz, 保留该频段可显著提高
    功能连接的重测信度。
    """
    y = np.asarray(y, float)
    fs = 1.0 / float(tr)
    nyq = fs / 2.0
    low_n = max(low / nyq, 1e-6)
    high_n = min(high / nyq, 0.999)
    if low <= 0:
        b, a = signal.butter(order, high_n, btype="low")
    elif high <= 0 or high >= nyq:
        b, a = signal.butter(order, low_n, btype="high")
    else:
        b, a = signal.butter(order, [low_n, high_n], btype="band")
    padlen = min(3 * max(len(a), len(b)), y.shape[axis] - 1)
    return signal.filtfilt(b, a, y, axis=axis, padlen=max(padlen, 0))


def detrend(y: np.ndarray, order: int = 2, axis: int = 0) -> np.ndarray:
    """多项式去趋势。"""
    y = np.asarray(y, float)
    moved = np.moveaxis(y, axis, 0)
    D = trend_matrix(moved.shape[0], order)
    return np.moveaxis(remove_nuisance(moved, D), 0, axis)


# --------------------------------------------------------------------------
# aCompCor
# --------------------------------------------------------------------------
def compcor_components(vol4d: np.ndarray, mask: np.ndarray, n_comp: int = 5,
                       variance_threshold: float = 0.5) -> np.ndarray:
    """掩膜内体素时间序列的主成分 (aCompCor).

    Parameters
    ----------
    vol4d : ndarray (x, y, z, t)
        4D 功能像(建议使用未平滑的数据, 避免灰白质混叠)。
    mask : ndarray (x, y, z) bool
        白质或脑脊液掩膜。
    n_comp : int
        返回的主成分个数。
    variance_threshold : float
        至少解释的方差比例, 与 ``n_comp`` 取较大者。

    Returns
    -------
    ndarray (nt, k)
    """
    m = np.asarray(mask, bool)
    if m.sum() < 20:
        return np.zeros((vol4d.shape[-1], 0))
    X = vol4d[m].astype(np.float32)            # (n_vox, nt)
    X = X - X.mean(axis=0, keepdims=True)
    # 对时间点做 SVD: X = U S Vt, 主成分 = Vt.T * S
    n_comp = int(max(1, min(n_comp, X.shape[0], X.shape[1])))
    try:
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros((vol4d.shape[-1], 0))
    var = S ** 2
    cum = np.cumsum(var) / max(var.sum(), 1e-12)
    k_var = int(np.searchsorted(cum, variance_threshold) + 1)
    k = int(min(max(n_comp, k_var), len(S)))
    comps = (Vt[:k].T * S[:k])                 # (nt, k)
    # 统一符号(便于复现)
    signs = np.sign(comps[0] + 1e-12)
    return (comps * signs).astype(np.float32)


def mean_signal(vol4d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """掩膜内平均时间序列。"""
    m = np.asarray(mask, bool)
    if m.sum() == 0:
        return np.zeros(vol4d.shape[-1])
    return vol4d[m].mean(axis=0)
