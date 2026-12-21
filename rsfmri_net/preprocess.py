"""rs-fMRI 预处理流程.

实现的步骤(顺序与 DPARSF / SPM 一致):

1. **丢弃初始时间点**   —— 等待磁化稳态与被试适应;
2. **层时间校正 (STC)**  —— 把各层采样时刻插值到同一参考时刻;
3. **头动校正 (realign)** —— 6 自由度刚体配准到参考体积, 并计算
   帧位移 (FD, Power 2012);
4. **空间标准化**  —— T1 与 MNI152 模板做 12 自由度仿射配准, EPI 均值像
   与 T1 做 6 自由度互信息配准, 二者复合后把 EPI 重采样到 MNI 网格;
5. **空间平滑**   —— 高斯核 (默认 FWHM 6 mm);
6. **噪声回归 / 滤波** —— 见 :mod:`rsfmri_net.nuisance`。

每一步都返回可直接检查的中间量(运动参数、FD、配准矩阵), 便于在 GUI 和
报告里展示。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import imgutils, registration, skullstrip, template


# --------------------------------------------------------------------------
# 1. 丢弃初始时间点
# --------------------------------------------------------------------------
def discard_initial(data: np.ndarray, n: int) -> np.ndarray:
    """丢弃前 ``n`` 个时间点(4D 输入)。"""
    if data.ndim != 4 or n <= 0:
        return data
    n = min(int(n), max(0, data.shape[-1] - 5))
    return data[..., n:].copy()


# --------------------------------------------------------------------------
# 2. 层时间校正
# --------------------------------------------------------------------------
def slice_times(tr: float, n_slices: int, order: str = "ascending") -> np.ndarray:
    """返回每层相对采集起点的时刻(s)。"""
    dt = tr / n_slices
    if order == "descending":
        idx = np.arange(n_slices)[::-1]
    elif order in ("interleaved", "interleaved_odd"):
        # Siemens 默认隔层: 先奇数层(1,3,5...), 再偶数层
        seq = list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))
        t = np.empty(n_slices)
        for pos, k in enumerate(seq):
            t[k] = pos * dt
        return t
    elif order in ("interleaved_even",):
        seq = list(range(1, n_slices, 2)) + list(range(0, n_slices, 2))
        t = np.empty(n_slices)
        for pos, k in enumerate(seq):
            t[k] = pos * dt
        return t
    else:
        return np.arange(n_slices) * dt
    t = np.empty(n_slices)
    t[idx] = np.arange(n_slices) * dt
    return t


def slice_timing_correct(data: np.ndarray, tr: float, order: str = "ascending",
                         ref_slice: int | None = None,
                         verbose: bool = False) -> np.ndarray:
    """对 4D 数据 (x, y, z, t) 做层时间校正。

    采用三次样条沿时间轴平移(``ndimage.shift(order=3)``), 对每一层按其
    采样时刻相对参考层的差值做插值。
    """
    if data.ndim != 4 or tr <= 0:
        return data
    nx, ny, nz, nt = data.shape
    times = slice_times(tr, nz, order)
    t_ref = times[nz // 2] if ref_slice is None else times[int(ref_slice)]
    out = np.empty_like(data)
    dt = tr / nz
    for k in range(nz):
        shift = (times[k] - t_ref) / dt        # 以"层"为单位
        if abs(shift) < 1e-3:
            out[:, :, k, :] = data[:, :, k, :]
            continue
        series = np.ascontiguousarray(data[:, :, k, :].transpose(2, 0, 1))
        sh = ndimage.shift(series, (shift, 0, 0), order=3, mode="nearest")
        out[:, :, k, :] = sh.transpose(1, 2, 0)
    if verbose:
        print(f"   [STC] order={order}, ref_slice={int(ref_slice or nz // 2)}, "
              f"最大位移 {np.ptp(times) / dt:.1f} 层")
    return out


# --------------------------------------------------------------------------
# 3. 头动校正
# --------------------------------------------------------------------------
@dataclass
class RealignResult:
    data: np.ndarray
    params: np.ndarray        # (nt, 6) [rz, ry, rx, tx, ty, tz]
    fd: np.ndarray            # (nt,)
    ref_affine: np.ndarray
    scores: np.ndarray = field(default_factory=list)
    ref_index: int = 0


def estimate_motion(data: np.ndarray, affine: np.ndarray, brain_mask: np.ndarray,
                    ref_index: int = 0, passes: int = 2,
                    t_bound: float = 12.0, verbose: bool = False,
                    progress_cb=None) -> np.ndarray:
    """估计每帧到参考帧的 6 自由度刚体变换, 返回 (nt, 6) 参数。"""
    nt = data.shape[-1]
    params = np.zeros((nt, 6))
    ref = data[..., ref_index].astype(np.float32)
    for p in range(max(1, passes)):
        prev = np.zeros(6)
        for t in range(nt):
            res = registration.register_rigid(
                data[..., t], affine, ref, affine, mask=brain_mask,
                init=prev, levels=(2,), maxiter=(40,), smooth_mm=(3.0,),
                t_bound=t_bound)
            params[t] = res.params[:6]
            prev = params[t].copy()
            if progress_cb is not None:
                progress_cb(t + 1, nt, p)
        if p < passes - 1:
            # 用配准后的均值作为新的参考体积 (SPM 的两遍策略)
            aligned = apply_motion(data, affine, params)
            ref = aligned.mean(axis=-1).astype(np.float32)
            if verbose:
                print(f"   [realign] pass {p + 1} 完成, 参考体积更新为均值像")
    if verbose:
        print(f"   [realign] 最大平移 {np.abs(params[:, 3:]).max():.2f} mm, "
              f"最大旋转 {np.degrees(np.abs(params[:, :3]).max()):.2f}°")
    return params


def apply_motion(data: np.ndarray, affine: np.ndarray, params: np.ndarray,
                 order: int = 3) -> np.ndarray:
    """按刚体参数把每一帧重采样到参考帧空间。

    ``params[t]`` 表示第 t 帧 -> 参考帧的世界变换, 因此直接作为
    :func:`apply_transform` 的 ``W`` 传入(函数内部会取逆做反向映射)。
    """
    nt = data.shape[-1]
    out = np.empty_like(data)
    center = registration.fov_center(data.shape[:3], affine)
    for t in range(nt):
        W = registration.about_center(registration.rigid_matrix(params[t]), center)
        out[..., t] = registration.apply_transform(
            data[..., t], affine, W, data.shape[:3], affine, order=order)
    return out


def framewise_displacement(params: np.ndarray, radius: float = 50.0) -> np.ndarray:
    """Power (2012) 帧位移: 平移(mm) + 旋转(rad)*半径 的逐帧绝对变化和。"""
    p = np.atleast_2d(params)
    d = np.zeros_like(p)
    d[1:] = np.abs(np.diff(p, axis=0))
    d[:, :3] *= radius
    fd = d.sum(axis=1)
    if len(fd):
        fd[0] = 0.0
    return fd


def reverse_slice_axis(affine: np.ndarray) -> np.ndarray:
    """把仿射的层方向(k 轴)取反, 用于修正 MOSAIC 层序与头文件方向相反的情况.

    注意: 这里 **不改动像素数据**, 只把"第 k 层指向哪个物理方向"翻转。ADNI
    数据中同一协议的不同序列(``br_raw`` 与 ``raw``)MOSAIC 拼图的层序可能
    相反, 若按头文件的方向解释就会得到上下颠倒的脑, 从而严重影响配准。
    由于绝对原点可由配准吸收, 这里只需保证方向正确。
    """
    a = np.array(affine, float, copy=True)
    a[:3, 2] = -a[:3, 2]
    return a


def flip_z(data: np.ndarray, affine: np.ndarray):
    """(兼容旧接口) 反转数据第 3 轴并同步修正仿射, 世界坐标保持不变。"""
    affine = np.asarray(affine, float)
    nz = data.shape[2]
    out = data[:, :, ::-1, ...].copy() if data.ndim == 4 else data[:, :, ::-1].copy()
    new_aff = affine.copy()
    new_aff[:3, 3] = affine[:3, :3] @ np.array([0.0, 0.0, nz - 1.0]) + affine[:3, 3]
    new_aff[:3, 2] = -affine[:3, 2]
    return out, new_aff


def detect_orientation(epi_mean: np.ndarray, epi_affine: np.ndarray,
                       coarse_maxiter: int = 70, verbose: bool = False):
    """自动判定层序方向: 分别按"正序"与"反序"解释层轴, 取配准 NCC 更高者.

    Returns
    -------
    (need_reverse, scores)
    """
    ref_mask, ref_aff = template.load_course_mask()
    scores = {}
    for name, rev in (("normal", False), ("reversed", True)):
        aff = reverse_slice_axis(epi_affine) if rev else np.asarray(epi_affine, float)
        brain = skullstrip.epi_brain_mask(epi_mean, aff)
        try:
            _, sc = normalize_to_reference(
                brain, aff, ref_mask, ref_aff, levels=(4,), maxiter=(coarse_maxiter,),
                smooth_mm=(8.0,), shear=False, use_moments=True)
        except Exception:
            sc = -1.0
        scores[name] = float(sc)
    need_rev = scores["reversed"] > scores["normal"] + 0.02
    if verbose:
        print(f"   [orient] normal={scores['normal']:.3f} "
              f"reversed={scores['reversed']:.3f} -> "
              f"{'反转层轴' if need_rev else '保持原向'}")
    return need_rev, scores


# --------------------------------------------------------------------------
# 4. 空间标准化
# --------------------------------------------------------------------------
@dataclass
class NormResult:
    epi_to_mni: np.ndarray
    t1_to_mni: np.ndarray
    epi_to_t1: np.ndarray
    grid: template.Grid
    score_epi_t1: float
    score_t1_mni: float
    t1_brain: np.ndarray
    tissues: dict
    notes: list = field(default_factory=list)


def coregister_epi_to_t1(epi_mean: np.ndarray, epi_affine: np.ndarray,
                         t1: np.ndarray, t1_affine: np.ndarray,
                         t1_brain: np.ndarray, verbose: bool = False):
    """EPI 均值像 -> T1 的 6 自由度互信息配准。"""
    # 质心预对齐: EPI 的 DICOM 病人坐标与 T1 可能相差数百毫米
    c_epi = imgutils.centroid_mm(skullstrip.epi_brain_mask(epi_mean, epi_affine),
                                 epi_affine)
    c_t1 = imgutils.centroid_mm(t1_brain, t1_affine)
    epi_aff2, W0 = registration.pretranslate(epi_affine, c_t1 - c_epi)

    src = imgutils.smooth(epi_mean, 4.0, imgutils.zooms_from_affine(epi_aff2))
    ref = imgutils.smooth(t1, 4.0, imgutils.zooms_from_affine(t1_affine))
    res = registration.register_rigid(
        src, epi_aff2, ref, t1_affine, mask=t1_brain, metric="mi",
        levels=(4, 2), maxiter=(100, 60), smooth_mm=(6.0, 3.0), t_bound=25.0)
    W = res.matrix @ W0
    if verbose:
        print(f"   [coreg] EPI->T1 MI={res.score:.4f}  "
              f"平移={np.round(W[:3, 3] - W0[:3, 3], 2)}")
    return W, res.score


def epi_aff_safe(affine: np.ndarray) -> np.ndarray:
    """兼容旧接口: 返回 affine 的 3x3 线性部分。"""
    return np.asarray(affine, float)[:3, :3]


def normalize_t1_to_mni(t1: np.ndarray, t1_affine: np.ndarray,
                        t1_brain: np.ndarray, grid_mm: float = 2.0,
                        verbose: bool = False):
    """T1 -> MNI152 的 12 自由度仿射配准。

    若模板文件缺失, 退化为"脑掩膜 <-> 课程提供的 mask.nii"。
    """
    tmpl = template.load_template()
    if tmpl is not None:
        ref, ref_aff, ref_mask = tmpl.t1, tmpl.affine, tmpl.brain
        metric = "ncc"
        # 模板 T1 的脑外部分置零, 与个体脑掩膜外置零保持一致
        ref = np.where(ref_mask, ref, 0).astype(np.float32)
    else:
        m, ref_aff = template.load_course_mask()
        ref, ref_mask = m.astype(np.float32), m
        metric = "ncc"

    c_t1 = imgutils.centroid_mm(t1_brain, t1_affine)
    c_ref = imgutils.centroid_mm(ref_mask, ref_aff)
    vol_t1 = t1_brain.sum() * abs(np.linalg.det(t1_affine[:3, :3]))
    vol_ref = ref_mask.sum() * abs(np.linalg.det(ref_aff[:3, :3]))
    scale = float((vol_t1 / max(vol_ref, 1.0)) ** (1 / 3))

    src = np.where(t1_brain, t1, 0).astype(np.float32)
    aff2, W0 = registration.pretranslate(t1_affine, c_ref - c_t1)
    res = registration.register_affine(
        src, aff2, ref, ref_aff, mask=ref_mask, metric=metric,
        levels=(4, 2), maxiter=(160, 90), smooth_mm=(8.0, 4.0),
        init=[0, 0, 0, 0, 0, 0, scale, scale, scale, 0, 0, 0])
    W = res.matrix @ W0
    if verbose:
        print(f"   [normalize T1] 模板={tmpl.source if tmpl else 'mask.nii'} "
              f"NCC={res.score:.4f}")
    return W, res.score, (tmpl.source if tmpl else "mask.nii")


def normalize_to_reference(brain: np.ndarray, affine: np.ndarray,
                           ref_mask: np.ndarray, ref_affine: np.ndarray,
                           levels=(4, 2), maxiter=(150, 90),
                           smooth_mm=(8.0, 4.0), init=None,
                           shear: bool = False, use_moments: bool = True,
                           verbose: bool = False, label: str = ""):
    """把个体脑掩膜 -> MNI 脑模板的仿射配准.

    源与参考都用"平滑后的二值脑掩膜", 即只依赖脑的外形轮廓; 对 EPI 这种
    低分辨率、对比度差的模态, 这比直接做灰度配准稳健得多。默认关闭剪切
    (9 自由度), 避免为了贴合轮廓而把脑"拧"变形。

    初始位姿由"惯性主轴(moments)"给出, 并与"质心+体积比"的朴素初值一起在
    粗分辨率下比较, 取较优者。这一步对头部在扫描仪内明显偏转(>15°)的被试
    很关键, 否则 Powell 容易停在错误的局部极小。
    """
    zooms = imgutils.zooms_from_affine(affine)
    src = imgutils.smooth(brain.astype(np.float32), 6.0, zooms)
    ref = imgutils.smooth(np.asarray(ref_mask, np.float32), 6.0,
                          imgutils.zooms_from_affine(ref_affine))

    c_src = imgutils.centroid_mm(brain, affine)
    c_ref = imgutils.centroid_mm(ref_mask, ref_affine)
    vol_src = float(brain.sum()) * abs(np.linalg.det(np.asarray(affine)[:3, :3]))
    vol_ref = float(np.asarray(ref_mask, bool).sum()) * abs(
        np.linalg.det(np.asarray(ref_affine)[:3, :3]))
    scale = float(np.clip((vol_src / max(vol_ref, 1.0)) ** (1 / 3), 0.6, 1.7))

    aff2, W0 = registration.pretranslate(affine, c_ref - c_src)

    candidates = []
    if init is not None:
        candidates.append(np.asarray(init, float))
    naive = np.zeros(12)
    naive[6:9] = scale
    candidates.append(naive)
    if use_moments:
        try:
            shifted_mask = brain          # 掩膜不随预平移变化(只改仿射)
            candidates += registration.moments_init(shifted_mask, aff2, ref_mask,
                                                   ref_affine)
        except Exception:
            pass
    best, best_score = registration.pick_best_init(
        src, aff2, ref, ref_affine, candidates, mask=ref_mask, level=4,
        smooth_mm=smooth_mm[0], shear=shear)

    res = registration.register_affine(src, aff2, ref, ref_affine, mask=ref_mask,
                                       levels=levels, maxiter=maxiter,
                                       smooth_mm=smooth_mm, init=best,
                                       shear=shear)
    W = res.matrix @ W0
    if verbose:
        print(f"   [normalize {label}] NCC={max(res.score, best_score):.4f} "
              f"(初值 NCC={best_score:.3f}, 候选 {len(candidates)} 个) "
              f"剪切={'开' if shear else '关'}")
    return W, float(max(res.score, best_score))


def normalize_epi(epi_mean: np.ndarray, epi_affine: np.ndarray,
                  grid: template.Grid, verbose: bool = False) -> NormResult:
    """EPI 均值像 -> MNI 的仿射标准化, 并给出标准空间的组织掩膜.

    流程:

    1. 用 Otsu/分位数阈值从 EPI 均值像提取脑掩膜;
    2. 该掩膜与课程提供的 ``mask.nii`` 做 9 自由度仿射配准(平滑后比较形状);
    3. 以同一变换把 4D EPI 重采样到 MNI 网格;
    4. aCompCor 所需的白质/脑脊液掩膜取自 MNI152 模板的组织分割,
       与 EPI 处于同一空间, 无需再做跨模态配准。
    """
    ref_mask, ref_aff = template.load_course_mask()
    epi_brain = skullstrip.epi_brain_mask(epi_mean, epi_affine)
    W_epi, s_epi = normalize_to_reference(
        epi_brain, epi_affine, ref_mask, ref_aff, levels=(4, 2),
        maxiter=(150, 90), smooth_mm=(8.0, 4.0), shear=False,
        verbose=verbose, label="EPI")

    tissues = template.tissue_masks(grid, verbose=verbose)
    notes = [f"EPI→MNI 掩膜仿射配准 NCC={s_epi:.3f}"]
    return NormResult(epi_to_mni=W_epi, t1_to_mni=np.eye(4),
                      epi_to_t1=np.eye(4), grid=grid,
                      score_epi_t1=s_epi, score_t1_mni=float("nan"),
                      t1_brain=np.zeros((1, 1, 1), bool),
                      tissues=tissues, notes=notes)


# --------------------------------------------------------------------------
# 5. 应用标准化 + 平滑
# --------------------------------------------------------------------------
def apply_normalization(data: np.ndarray, epi_affine: np.ndarray, W: np.ndarray,
                        grid: template.Grid, order: int = 1,
                        progress_cb=None) -> np.ndarray:
    """把 4D EPI 重采样到标准空间。"""
    nt = data.shape[-1]
    out = np.empty(grid.shape + (nt,), np.float32)
    for t in range(nt):
        out[..., t] = registration.apply_transform(
            data[..., t], epi_affine, W, grid.shape, grid.affine, order=order)
        if progress_cb is not None and (t % 10 == 0 or t == nt - 1):
            progress_cb(t + 1, nt)
    return out


def smooth_4d(data: np.ndarray, fwhm: float, zooms) -> np.ndarray:
    return imgutils.smooth(data, fwhm, zooms)
