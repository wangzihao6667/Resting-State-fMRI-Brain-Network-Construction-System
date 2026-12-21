"""图像配准: 6 自由度刚体配准与 12 自由度仿射配准.

实现要点
--------
* 相似性度量统一使用 **归一化互相关 (NCC)**, 对同模态图像/二值掩膜稳健;
* 多分辨率金字塔 (coarse -> fine) + Powell 方向集优化, 不需要梯度,
  对 NCC 这种非凸代价函数比梯度法更可靠;
* 参数在 **世界坐标 (mm)** 中定义, 旋转/缩放围绕参考图像 FOV 中心,
  因此平移量的物理含义直观, 便于设边界;
* 反向映射采用 ``scipy.ndimage.affine_transform`` (C 实现), 单次求值
  只需毫秒级, 适合在 GUI 中交互使用。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from .imgutils import resample_to_grid


# --------------------------------------------------------------------------
# 参数 <-> 矩阵
# --------------------------------------------------------------------------
def rigid_matrix(params: np.ndarray) -> np.ndarray:
    """6 参数 ``(rz, ry, rx [rad], tx, ty, tz [mm])`` -> 4x4 齐次矩阵。

    旋转顺序 Rz @ Ry @ Rx。
    """
    rz, ry, rx, tx, ty, tz = np.asarray(params, float)
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    R = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    )
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [tx, ty, tz]
    return M


def affine_matrix(params: np.ndarray) -> np.ndarray:
    """12 参数仿射.

    ``params = [rz, ry, rx, tx, ty, tz, sx, sy, sz, shxy, shxz, shyz]``,
    线性部分 = ``R(rz,ry,rx) @ U``, U 为上三角(尺度+剪切)矩阵。
    """
    p = np.asarray(params, float)
    R = rigid_matrix([p[0], p[1], p[2], 0, 0, 0])[:3, :3]
    U = np.array(
        [
            [p[6], p[9], p[10]],
            [0.0, p[7], p[11]],
            [0.0, 0.0, p[8]],
        ]
    )
    M = np.eye(4)
    M[:3, :3] = R @ U
    M[:3, 3] = p[3:6]
    return M


def about_center(M: np.ndarray, center) -> np.ndarray:
    """把线性部分的变换中心移到世界坐标 ``center``。"""
    T = np.eye(4)
    T[:3, 3] = np.asarray(center, float)
    Ti = np.eye(4)
    Ti[:3, 3] = -np.asarray(center, float)
    return T @ M @ Ti


def fov_center(shape, affine) -> np.ndarray:
    c = np.array([(s - 1) / 2 for s in shape] + [1.0])
    return (np.asarray(affine, float) @ c)[:3]


# --------------------------------------------------------------------------
# 代价函数
# --------------------------------------------------------------------------
class _Cost:
    """把源图像重采样到参考网格并计算相似度 (越小越好)。"""

    def __init__(self, src, src_affine, ref, ref_affine, mask=None,
                 level: int = 1, smooth_mm: float = 0.0, metric: str = "ncc",
                 n_bins: int = 32):
        self.src = np.asarray(src, np.float32)
        self.src_affine = np.asarray(src_affine, float)
        self.src_affine_inv = np.linalg.inv(self.src_affine)
        self.ref_affine = np.asarray(ref_affine, float)
        self.level = int(level)
        self.n_eval = 0
        self.metric = metric
        self.n_bins = n_bins

        if self.level > 1:
            A = self.ref_affine.copy()
            A[:3, 0] *= self.level
            A[:3, 1] *= self.level
            A[:3, 2] *= self.level
            shape = tuple(int(np.ceil(s / self.level)) for s in ref.shape)
            self.A_ref = A
            self.out_shape = shape
            self.ref = resample_to_grid(np.asarray(ref, np.float32), self.ref_affine,
                                        shape, A, order=1)
            if mask is None:
                self.mask = np.ones(shape, bool)
            else:
                m = resample_to_grid(np.asarray(mask, np.float32), self.ref_affine,
                                     shape, A, order=0)
                self.mask = m > 0.5
        else:
            self.A_ref = self.ref_affine
            self.out_shape = tuple(ref.shape)
            self.ref = np.asarray(ref, np.float32)
            self.mask = np.ones(self.out_shape, bool) if mask is None \
                else np.asarray(mask, bool)

        # 平滑 (mm -> 体素)
        if smooth_mm > 0:
            refvox = float(np.mean(np.sqrt((self.A_ref[:3, :3] ** 2).sum(axis=0))))
            sig = smooth_mm / 2.3548 / max(refvox, 1e-6)
            self.ref = ndimage.gaussian_filter(self.ref, sig, mode="nearest")
            srcvox = float(np.sqrt((self.src_affine[:3, :3] ** 2).sum(axis=0).prod())
                           ** (1 / 3))
            ssig = smooth_mm / 2.3548 / max(srcvox, 1e-6)
            self.src = ndimage.gaussian_filter(self.src, ssig, mode="nearest")

        self.mask = ndimage.binary_erosion(self.mask, iterations=1)
        if self.mask.sum() < 200:
            self.mask = np.ones(self.out_shape, bool)
        self._rv = self.ref[self.mask].astype(np.float64)
        self._rv -= self._rv.mean()
        self._rn = float(np.sqrt((self._rv ** 2).sum())) + 1e-12
        # MI 用的归一化参考值 (稳健 min-max)
        rv_raw = self.ref[self.mask].astype(np.float64)
        self._r_lo, self._r_hi = np.percentile(rv_raw, [1, 99])
        self.center = fov_center(ref.shape, ref_affine)

    # ------------------------------------------------------------------
    def resample(self, params, kind="rigid", order=1) -> np.ndarray:
        W = rigid_matrix(params) if kind == "rigid" else affine_matrix(params)
        W = about_center(W, self.center)
        M = self.src_affine_inv @ np.linalg.inv(W) @ self.A_ref
        return ndimage.affine_transform(
            self.src, M[:3, :3], offset=M[:3, 3], output_shape=self.out_shape,
            order=order, mode="constant", cval=0.0, prefilter=False,
        )

    def cost(self, params, kind="rigid") -> float:
        out = self.resample(params, kind)
        v = out[self.mask]
        self.n_eval += 1
        if self.metric == "mi":
            return -_mutual_information(v, self.ref[self.mask],
                                        (self._r_lo, self._r_hi), self.n_bins)
        v = v.astype(np.float64)
        v -= v.mean()
        n = float(np.sqrt((v ** 2).sum())) + 1e-12
        return -float((v * self._rv).sum() / (n * self._rn))


def _mutual_information(a, b, b_range, n_bins=32) -> float:
    """归一化互信息 (NMI), 对单调灰度变换不敏感, 适合跨模态配准。"""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    # 剔除重采样时落在源 FOV 之外(被填 0)的样本, 否则零值尖峰会把
    # 联合直方图压扁, MI 显著偏低。
    keep = a > 0
    if keep.sum() > 100:
        a, b = a[keep], b[keep]
    a_lo, a_hi = np.percentile(a, [1, 99])
    if a_hi <= a_lo:
        return 0.0
    joint, _, _ = np.histogram2d(a, b, bins=n_bins,
                                 range=[[a_lo, a_hi], list(b_range)])
    p = joint / max(joint.sum(), 1e-12)
    pa = p.sum(axis=1)
    pb = p.sum(axis=0)
    eps = 1e-12
    ha = -np.sum(pa * np.log(pa + eps))
    hb = -np.sum(pb * np.log(pb + eps))
    hab = -np.sum(p * np.log(p + eps))
    mi = ha + hb - hab
    return float(mi / max((ha + hb) / 2, 1e-12))


@dataclass
class RegResult:
    """配准结果。"""

    matrix: np.ndarray          # 4x4, 世界坐标 src -> ref
    score: float                # NCC (越大越好, 取值 [-1,1])
    n_eval: int = 0
    params: np.ndarray = field(default_factory=lambda: np.zeros(12))
    history: list = field(default_factory=list)

    @property
    def rotation_deg(self) -> np.ndarray:
        R = self.matrix[:3, :3]
        return np.degrees([np.arctan2(R[1, 0], R[0, 0]),
                           np.arcsin(np.clip(-R[2, 0], -1, 1)),
                           np.arctan2(R[2, 1], R[2, 2])])


# --------------------------------------------------------------------------
# 基于一阶/二阶矩的初值估计
# --------------------------------------------------------------------------
def _mask_moments(mask: np.ndarray, affine: np.ndarray, max_vox: int = 30000,
                  seed: int = 0):
    """返回掩膜在物理坐标下的质心与协方差矩阵。"""
    idx = np.argwhere(np.asarray(mask, bool))
    if idx.size == 0:
        raise ValueError("掩膜为空")
    if len(idx) > max_vox:
        rng = np.random.default_rng(seed)
        idx = idx[rng.choice(len(idx), max_vox, replace=False)]
    xyz = (np.asarray(affine, float)[:3, :3] @ idx.T).T \
        + np.asarray(affine, float)[:3, 3]
    c = xyz.mean(axis=0)
    cov = np.cov((xyz - c).T)
    return c, cov


def moments_init(mask_src: np.ndarray, src_affine: np.ndarray,
                 mask_ref: np.ndarray, ref_affine: np.ndarray,
                 flip_variants: bool = True) -> list:
    """由两个掩膜的惯性主轴估计仿射初值(12 参数).

    原理: 脑的三条主轴(左右、前后、上下)方向可由掩膜的协方差矩阵特征向量
    给出, 特征值之比给出各方向的尺度。这样可以直接得到接近正确的旋转, 避免
    Powell 在"头动/摆位旋转 20° 以上"时陷入局部极小。

    Returns
    -------
    list of ndarray
        若干候选 12 参数初值(主轴的符号有 4 种组合, 只保留行列式为正的)。
    """
    from scipy.linalg import rq

    c_s, C_s = _mask_moments(mask_src, src_affine)
    c_r, C_r = _mask_moments(mask_ref, ref_affine)
    w_s, V_s = np.linalg.eigh(C_s)
    w_r, V_r = np.linalg.eigh(C_r)
    scale = np.sqrt(np.maximum(w_r, 1e-9) / np.maximum(w_s, 1e-9))
    scale = np.clip(scale, 0.6, 1.6)
    S = np.diag(scale)

    out = []
    signs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)] if flip_variants \
        else [(1, 1, 1)]
    for sg in signs:
        D = np.diag(np.asarray(sg, float))
        R = V_r @ D @ V_s.T
        if np.linalg.det(R) < 0:
            continue
        A = R @ S
        t = c_r - A @ c_s
        # 拆成 R' @ U (U 上三角)
        Rq, U = rq(A)
        # 归一化, 使对角为正
        d = np.sign(np.diag(U))
        d[d == 0] = 1.0
        Rq = Rq @ np.diag(d)
        U = np.diag(d) @ U
        rz = np.arctan2(Rq[1, 0], Rq[0, 0])
        ry = np.arcsin(np.clip(-Rq[2, 0], -1, 1))
        rx = np.arctan2(Rq[2, 1], Rq[2, 2])
        p = np.zeros(12)
        p[0:3] = [rz, ry, rx]
        p[3:6] = t
        p[6] = U[0, 0]
        p[7] = U[1, 1]
        p[8] = U[2, 2]
        p[9] = U[0, 1] / max(U[0, 0], 1e-6)
        p[10] = U[0, 2] / max(U[0, 0], 1e-6)
        p[11] = U[1, 2] / max(U[1, 1], 1e-6)
        out.append(p)
    return out


def pick_best_init(src, src_affine, ref, ref_affine, candidates, *, mask=None,
                   level: int = 4, smooth_mm: float = 8.0, metric="ncc",
                   shear: bool = True):
    """在粗分辨率上用代价函数挑选最优初值。"""
    c = _Cost(src, src_affine, ref, ref_affine, mask=mask, level=level,
              smooth_mm=smooth_mm, metric=metric)
    best, best_cost = None, np.inf
    for p in candidates:
        p = np.asarray(p, float).copy()
        if not shear:
            p[9:12] = 0.0
        v = c.cost(p, "affine")
        if v < best_cost:
            best, best_cost = p, v
    return best, -best_cost


# --------------------------------------------------------------------------
# 配准主函数
# --------------------------------------------------------------------------
_RIGID_BOUNDS = [(-np.pi / 4, np.pi / 4)] * 3

#: 各参数类型的初始搜索步长 (rot: rad, trans: mm, scale: 无量纲, shear: 无量纲)
_STEP = {"rot": 0.01, "trans": 0.8, "scale": 0.01, "shear": 0.01}


def _direc_for(free, steps: dict) -> np.ndarray:
    """为 Powell 构造带量纲的初始方向集(对角矩阵)。

    Powell 默认把每个参数都当作"1 个单位"来搜索, 而本模块的旋转量是弧度
    (量级 1e-2)、平移是毫米(量级 1e1), 若不缩放, 第一步就会把旋转推到
    边界上, 导致优化失败。这里按参数类型给出各自的步长。
    """
    kinds = ["rot"] * 3 + ["trans"] * 3 + ["scale"] * 3 + ["shear"] * 3
    d = np.diag([steps.get(kinds[i], 0.01) for i in free])
    return d


def register_rigid(src, src_affine, ref, ref_affine, *, mask=None,
                   init=None, levels=(4, 2), maxiter=(80, 50),
                   smooth_mm=(6.0, 3.0), t_bound=45.0, metric="ncc") -> RegResult:
    """6 自由度刚体配准 (src -> ref)。

    Parameters
    ----------
    init : sequence, optional
        初始 6 参数 ``[rz, ry, rx, tx, ty, tz]``。
    levels, maxiter, smooth_mm : tuple
        每一级的降采样因子 / 最大迭代数 / 平滑量(mm)。
    metric : {"ncc", "mi"}
        相似性度量。跨模态(如 EPI -> T1)时用 ``"mi"``。
    """
    params = np.zeros(6) if init is None else np.asarray(init, float).ravel()[:6]
    bounds = _RIGID_BOUNDS + [(-t_bound, t_bound)] * 3
    direc = _direc_for(list(range(6)), {"rot": 0.005, "trans": 0.3})
    res = None
    best_score = -2.0
    for lv, mi, sm in zip(levels, maxiter, smooth_mm):
        c = _Cost(src, src_affine, ref, ref_affine, mask=mask, level=lv,
                  smooth_mm=sm, metric=metric)
        x0 = params.copy()
        f0 = c.cost(x0, "rigid")

        def _f(x, c=c):
            return c.cost(x, "rigid")

        out = minimize(_f, x0, method="Powell", bounds=bounds,
                       options={"maxiter": mi, "xtol": 1e-3, "ftol": 1e-7,
                                "direc": direc})
        if out.fun <= f0 + 1e-9:          # 只接受不差于初值的结果
            params = np.asarray(out.x, float)
            score = -float(out.fun)
        else:
            score = -float(f0)
        best_score = max(best_score, score)
        res = RegResult(matrix=about_center(rigid_matrix(params), c.center),
                        score=score, n_eval=c.n_eval, params=params.copy())
    return res


def _affine_penalty(p) -> float:
    """对尺度/剪切做轻度正则化, 抑制退化解。"""
    s = np.asarray(p[6:9], float)
    sh = np.asarray(p[9:12], float)
    return float(30.0 * np.sum(np.log(np.maximum(np.abs(s), 1e-3)) ** 2)
                 + 5.0 * np.sum(sh ** 2))


_AFFINE_BOUNDS = (
    [(-np.pi / 6, np.pi / 6)] * 3 + [(-70.0, 70.0)] * 3
    + [(0.55, 1.8)] * 3 + [(-0.35, 0.35)] * 3
)


def register_affine(src, src_affine, ref, ref_affine, *, mask=None,
                    init=None, levels=(4, 2), maxiter=(150, 80),
                    smooth_mm=(8.0, 4.0), t_bound=70.0,
                    scale_bounds=(0.55, 1.8), metric="ncc",
                    shear: bool = True) -> RegResult:
    """12 自由度仿射配准, 采用"逐步放开自由度"的三段式策略。

    Stage 1: 只优化平移 (3 参数)
    Stage 2: 平移 + 旋转 (6 参数)
    Stage 3: 全仿射 (12 参数)

    ``shear=False`` 时只优化 9 个参数(旋转 + 各向异性尺度 + 平移), 不做剪切。
    用"掩膜 <-> 掩膜"做相似性度量时建议关闭剪切, 否则优化器会为了贴合轮廓
    把脑"拧"成非生理的形状。
    """
    params = np.zeros(12)
    params[6:9] = 1.0
    if init is not None:
        init = np.asarray(init, float).ravel()
        params[:len(init)] = init

    bounds_all = (
        [(-np.pi / 4, np.pi / 4)] * 3 + [(-t_bound, t_bound)] * 3
        + [tuple(scale_bounds)] * 3 + [(-0.35, 0.35)] * 3
    )
    full = list(range(0, 12)) if shear else list(range(0, 9))

    hist = []
    res = None
    best = -2.0
    for li, (lv, mi, sm) in enumerate(zip(levels, maxiter, smooth_mm)):
        c = _Cost(src, src_affine, ref, ref_affine, mask=mask, level=lv,
                  smooth_mm=sm, metric=metric)
        stages = [(list(range(0, 3)), 0.0), (list(range(0, 6)), 0.0)]
        if li == len(levels) - 1:
            stages.append((full, 3.0))
        for free, w in stages:
            x0 = params[free].copy()
            idx = np.asarray(free)
            bnds = [bounds_all[i] for i in free]
            iters = max(45, int(mi / max(1, len(free) / 3)))
            direc = _direc_for(free, {"rot": 0.02, "trans": 2.0,
                                      "scale": 0.02, "shear": 0.02})

            def _f_at(p, c=c, w=w):
                val = c.cost(p, "affine")
                if w > 0:
                    val += w * 1e-3 * _affine_penalty(p)
                return val

            f0 = _f_at(params)

            def _f(x, idx=idx, c=c, w=w):
                p = params.copy()
                p[idx] = x
                val = c.cost(p, "affine")
                if w > 0:
                    val += w * 1e-3 * _affine_penalty(p)
                return val

            out = minimize(_f, x0, method="Powell", bounds=bnds,
                           options={"maxiter": iters, "xtol": 1e-3, "ftol": 1e-7,
                                    "direc": direc})
            if out.fun <= f0 + 1e-9:      # 只接受不差于初值的结果
                params[idx] = out.x
            hist.append({"level": lv, "n_free": len(free),
                         "cost_init": float(f0), "cost": float(min(out.fun, f0))})
        score = -c.cost(params, "affine")
        best = max(best, score)
        res = RegResult(matrix=about_center(affine_matrix(params), c.center),
                        score=float(score), n_eval=c.n_eval,
                        params=params.copy(), history=hist)
    return res


# --------------------------------------------------------------------------
# 变换的应用
# --------------------------------------------------------------------------
def apply_transform(src, src_affine, W, out_shape, out_affine,
                    order: int = 1, cval: float = 0.0) -> np.ndarray:
    """按世界变换 ``W`` 把 ``src`` (3D/4D) 重采样到目标网格。

    目标网格上的体素 ``o`` 对应世界坐标 ``A_out @ o``, 该世界坐标在源图像
    中的位置为 ``A_src^-1 @ W^-1 @ A_out @ o``。
    """
    M = np.linalg.inv(np.asarray(src_affine, float)) @ np.linalg.inv(W) \
        @ np.asarray(out_affine, float)
    mat, off = M[:3, :3], M[:3, 3]
    out_shape = tuple(int(v) for v in out_shape)
    if src.ndim == 3:
        return ndimage.affine_transform(src, mat, offset=off, output_shape=out_shape,
                                        order=order, mode="constant", cval=cval)
    out = np.empty(out_shape + (src.shape[-1],), np.float32)
    flat = src.reshape(src.shape[:3] + (-1,)) if src.ndim == 4 else src
    for t in range(flat.shape[-1]):
        out[..., t] = ndimage.affine_transform(flat[..., t], mat, offset=off,
                                               output_shape=out_shape, order=order,
                                               mode="constant", cval=cval)
    return out


def compose(*ms) -> np.ndarray:
    """compose(A, B, C) = A @ B @ C, 依次作用 (C 先作用)。"""
    out = np.eye(4)
    for m in ms:
        out = out @ np.asarray(m, float)
    return out


def translation_matrix(t) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = np.asarray(t, float).ravel()[:3]
    return M


def pretranslate(affine: np.ndarray, delta_world):
    """把源图像整体平移, 返回 (新仿射, 平移矩阵 W0)。

    用途: ADNI 的部分序列(DICOM 头里的病人坐标)与 T1/模板相差数百毫米,
    直接优化会把 Powell 的线搜索浪费在无效区间里。先用质心差做一次平移
    预对齐, 把初值压到 ±50 mm 内再做精细配准。最终的世界变换为
    ``W_total = W_fine @ W0``。
    """
    W0 = translation_matrix(delta_world)
    return W0 @ np.asarray(affine, float), W0
