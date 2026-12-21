"""颅骨剥离与组织分割 (纯 Python 实现).

rs-fMRI 预处理需要两类掩膜:

* **脑掩膜** —— 用于限制配准/平滑/回归的体素范围;
* **白质 / 脑脊液掩膜** —— 用于 aCompCor 噪声回归。

T1 图像采用"模板引导 + 迭代精化": 先用 Otsu 阈值得到头部掩膜, 与 MNI 脑
模板做仿射配准, 再把 MNI 模板反变换回个体空间作为脑掩膜, 迭代两次即可
得到较干净的脑掩膜; 组织分割使用掩膜内的 3 类一维 k-means(按 T1 强度
排序: 脑脊液 < 灰质 < 白质)。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import imgutils, registration


# --------------------------------------------------------------------------
# 阈值与聚类
# --------------------------------------------------------------------------
def otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """一维 Otsu 阈值(类间方差最大)。"""
    v = np.asarray(values, float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return lo
    hist, edges = np.histogram(v, bins=nbins, range=(lo, hi))
    hist = hist.astype(float)
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m0 = np.cumsum(p * centers)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m0 / w0
        mu1 = (mt - m0) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1
    return float(centers[int(np.argmax(between))])


def kmeans_1d(values: np.ndarray, k: int = 3, n_iter: int = 60, seed: int = 0):
    """一维 k-means, 返回 (按升序排列的中心, 每个样本的标签)。"""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float).ravel()
    if v.size == 0:
        return np.zeros(k), np.zeros(0, int)
    # 用分位数初始化, 保证稳定
    centers = np.quantile(v, np.linspace(0.1, 0.9, k))
    labels = np.zeros(v.size, int)
    for _ in range(n_iter):
        d = np.abs(v[:, None] - centers[None, :])
        labels = np.argmin(d, axis=1)
        new = np.array([v[labels == i].mean() if np.any(labels == i) else centers[i]
                        for i in range(k)])
        if np.allclose(new, centers, atol=1e-6):
            break
        centers = new
    order = np.argsort(centers)
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    centers = centers[order]
    labels = remap[labels]
    del rng
    return centers, labels


# --------------------------------------------------------------------------
# 掩膜
# --------------------------------------------------------------------------
def head_mask(vol: np.ndarray, affine=None, erode_iter: int = 1) -> np.ndarray:
    """Otsu + 形态学清理, 得到"头"(含头皮/颅骨)掩膜。"""
    thr = otsu_threshold(vol)
    m = vol > thr
    m = ndimage.binary_opening(m, np.ones((3, 3, 3)), iterations=erode_iter)
    m = imgutils.largest_component(m)
    return imgutils.binary_fill_holes(m)


def epi_brain_mask(vol: np.ndarray, affine=None, thr_frac: float = 0.22,
                   erode: int = 0) -> np.ndarray:
    """EPI 脑掩膜: EPI 中头皮/颅骨信号很弱, 直接阈值 + 形态学即可。"""
    d = np.asarray(vol, np.float32)
    if d.ndim == 4:
        d = d.mean(axis=-1)
    thr_raw = otsu_threshold(d)
    # 取 Otsu 与"最大强度的一定比例"中较小者, 保证皮层不被削掉
    thr = min(max(thr_frac * float(np.percentile(d, 99.5)), d.min()),
              max(thr_raw, 1e-6))
    m = d > thr
    m = ndimage.binary_closing(m, np.ones((3, 3, 3)), iterations=1)
    m = imgutils.largest_component(m)
    m = imgutils.binary_fill_holes(m)
    if erode > 0:
        m = ndimage.binary_erosion(m, np.ones((3, 3, 3)), iterations=erode)
    return m


def brain_mask_from_template(t1: np.ndarray, affine, ref_mask: np.ndarray,
                             ref_affine, iters: int = 2,
                             levels=(4, 2), verbose: bool = False):
    """用 MNI 脑模板引导剥离 T1 颅骨, 返回 (脑掩膜, 仿射变换链)。"""
    head = head_mask(t1)
    # 头部掩膜的"填充"版本作为配准源 (形状比强度更稳健)
    src = imgutils.smooth(head.astype(np.float32), 6.0,
                          np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
    ref = imgutils.smooth(ref_mask.astype(np.float32), 6.0,
                          np.sqrt((ref_affine[:3, :3] ** 2).sum(axis=0)))

    brain = head.copy()
    W = np.eye(4)
    for it in range(max(1, iters)):
        # 配准: 当前脑掩膜 -> MNI 模板
        cur = imgutils.smooth(brain.astype(np.float32), 6.0,
                              np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
        init = [0, 0, 0, 0, 0, 0]
        res = registration.register_affine(
            cur, affine, ref, ref_affine, levels=levels,
            maxiter=(120, 60), smooth_mm=(8.0, 4.0), init=None)
        W = res.matrix
        # 把模板反变换回个体空间
        warped = registration.apply_transform(
            ref_mask.astype(np.float32), ref_affine, np.linalg.inv(W),
            t1.shape, affine, order=1)
        brain = warped > 0.5
        brain &= ndimage.binary_dilation(head, np.ones((3, 3, 3)), iterations=2)
        brain = imgutils.clean_mask(brain, iters=1)
        if verbose:
            print(f"   [skullstrip] iter {it + 1}: score={res.score:.4f}, "
                  f"voxels={int(brain.sum())}, W=\n{np.round(W, 3)}")
    del src, ref
    return brain, W


def segment_tissues(t1: np.ndarray, brain: np.ndarray, affine,
                    n_erode_wm: int = 2, n_erode_csf: int = 1):
    """基于 T1 强度的 3 类组织分割.

    Returns
    -------
    dict
        ``{"wm": mask, "gm": mask, "csf": mask}`` (在 T1 空间)
    """
    vals = t1[brain]
    if vals.size < 1000:
        z = np.zeros_like(brain, bool)
        return {"wm": z, "gm": z, "csf": z.copy()}
    centers, labels = kmeans_1d(vals, k=3, seed=1)
    # centers 升序: 0=CSF, 1=GM, 2=WM  (T1 中白质最亮)
    lab_vol = np.full(t1.shape, -1, dtype=np.int8)
    lab_vol[brain] = labels

    csf = lab_vol == 0
    gm = lab_vol == 1
    wm = lab_vol == 2

    # 白质: 侵蚀去掉与灰质相邻的边界
    if n_erode_wm > 0:
        wm = ndimage.binary_erosion(wm, np.ones((3, 3, 3)), iterations=n_erode_wm)
    # 脑脊液: 只保留被脑组织包围的部分(脑室), 去掉脑沟外缘
    if n_erode_csf > 0:
        csf = ndimage.binary_erosion(csf, np.ones((3, 3, 3)), iterations=n_erode_csf)
    brain_er = ndimage.binary_erosion(brain, np.ones((3, 3, 3)), iterations=3)
    csf &= brain_er
    wm &= brain_er

    # 兜底: 若某一类为空, 用强度分位数替代
    def _fallback(mask, q, name):
        if mask.sum() < 50:
            thr = np.quantile(t1[brain], q)
            m2 = (t1 > thr) & brain_er
            return m2
        return mask

    wm = _fallback(wm, 0.80, "wm")
    csf = _fallback(csf, 0.10, "csf")
    return {"wm": wm, "gm": gm, "csf": csf}
