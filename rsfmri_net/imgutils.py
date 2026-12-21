"""底层图像工具: 重采样、平滑、相似性度量、掩膜形态学.

所有函数都是"无状态"的纯函数, 输入输出都是 numpy 数组 + 4x4 仿射矩阵,
坐标约定为 NIfTI 世界坐标 (RAS, mm)。
"""
from __future__ import annotations

import numpy as np
import nibabel as nib
from scipy import ndimage


# --------------------------------------------------------------------------
# 读写
# --------------------------------------------------------------------------
def save_nifti(data: np.ndarray, affine: np.ndarray, path, header=None,
               zooms=None, descrip: str = "") -> str:
    """把数组保存为 NIfTI (.nii.gz)。"""
    img = nib.Nifti1Image(np.asarray(data), np.asarray(affine, dtype=np.float64))
    if header is not None:
        img.header = header.copy()
    if zooms is not None:
        img.header.set_zooms(zooms)
    if descrip:
        img.header["descrip"] = descrip.encode()[:80]
    img.set_data_dtype(np.float32 if data.dtype.kind == "f" else data.dtype)
    nib.save(img, str(path))
    return str(path)


def load_nifti(path):
    """读取 NIfTI, 返回 (data, affine, header)。"""
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), img.affine, img.header


# --------------------------------------------------------------------------
# 刚体 / 仿射参数 <-> 变换矩阵
# --------------------------------------------------------------------------
def params_to_matrix(params: np.ndarray) -> np.ndarray:
    """6 自由度 (rz, ry, rx, tx, ty, tz) -> 4x4 齐次矩阵.

    旋转按 z-y-x 顺序, 旋转中心为体素空间原点(调用方需保证坐标系一致)。
    角度单位为弧度, 平移单位 mm。
    """
    rz, ry, rx, tx, ty, tz = params
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry @ Rx
    m[:3, 3] = [tx, ty, tz]
    return m


def matrix_to_params(m: np.ndarray) -> np.ndarray:
    """4x4 矩阵 -> 6 自由度参数(近似, 小角度)。"""
    R = m[:3, :3]
    # 从旋转矩阵反解 z-y-x 欧拉角
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)
    ry = np.arcsin(sy)
    if abs(sy) < 0.9999:
        rz = np.arctan2(R[1, 0], R[0, 0])
        rx = np.arctan2(R[2, 1], R[2, 2])
    else:
        rz = np.arctan2(-R[0, 1], R[1, 1])
        rx = 0.0
    return np.array([rz, ry, rx, m[0, 3], m[1, 3], m[2, 3]])


def rotation_angles_deg(m: np.ndarray) -> np.ndarray:
    """返回矩阵的 3 个旋转角(度)。"""
    return np.degrees(matrix_to_params(m)[:3])


# --------------------------------------------------------------------------
# 重采样
# --------------------------------------------------------------------------
def resample_to_grid(src: np.ndarray, src_affine: np.ndarray,
                     dst_shape, dst_affine: np.ndarray,
                     order: int = 1, cval: float = 0.0) -> np.ndarray:
    """把 ``src`` 重采样到目标网格.

    Parameters
    ----------
    src : ndarray
        源图像, 可以是 3D, 也可以最后一维是时间(4D)。
    src_affine, dst_affine : 4x4
        源/目标网格的仿射。
    dst_shape : tuple
        目标 3D 形状。
    order : int
        插值阶数。

    Returns
    -------
    ndarray
        与 ``dst_shape`` 一致(4D 输入则再拼上时间维)。
    """
    M = np.linalg.inv(np.asarray(src_affine, float)) @ np.asarray(dst_affine, float)
    matrix, offset = M[:3, :3], M[:3, 3]
    dst_shape = tuple(int(v) for v in dst_shape)

    if src.ndim == 3:
        return ndimage.affine_transform(src, matrix, offset=offset,
                                        output_shape=dst_shape, order=order,
                                        mode="constant", cval=cval)

    out = np.empty(dst_shape + (src.shape[-1],), dtype=np.float32)
    for t in range(src.shape[-1]):
        out[..., t] = ndimage.affine_transform(src[..., t], matrix, offset=offset,
                                               output_shape=dst_shape, order=order,
                                               mode="constant", cval=cval)
    return out


def resample_like(src: np.ndarray, src_affine: np.ndarray, ref_affine: np.ndarray,
                  ref_shape, order: int = 1) -> np.ndarray:
    """把 ``src`` 重采样到参考网格(只给 affine + shape)。"""
    return resample_to_grid(src, src_affine, ref_shape, ref_affine, order=order)


# --------------------------------------------------------------------------
# 平滑 / 滤波
# --------------------------------------------------------------------------
def smooth(data: np.ndarray, fwhm_mm: float, zooms) -> np.ndarray:
    """各向同性高斯平滑(3D 或 4D)。"""
    if fwhm_mm <= 0:
        return data.astype(np.float32, copy=False)
    sigma = np.asarray(fwhm_mm, float) / 2.354820045  # FWHM -> sigma
    sig = tuple(float(sigma / z) for z in zooms[:3])
    if data.ndim == 3:
        return ndimage.gaussian_filter(data.astype(np.float32), sig, mode="nearest")
    out = np.empty(data.shape, dtype=np.float32)
    for t in range(data.shape[-1]):
        out[..., t] = ndimage.gaussian_filter(data[..., t].astype(np.float32), sig,
                                              mode="nearest")
    return out


# --------------------------------------------------------------------------
# 相似性度量
# --------------------------------------------------------------------------
def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """归一化互相关 (Pearson), 值域 [-1, 1], 越大越相似。"""
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    if mask is not None:
        a, b = a[mask], b[mask]
    else:
        a, b = a.ravel(), b.ravel()
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((a * b).sum() / (na * nb))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """两个二值掩膜的 Dice 系数。"""
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    if s == 0:
        return 0.0
    return float(2.0 * np.logical_and(a, b).sum() / s)


def centroid_mm(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """掩膜在物理空间中的质心 (mm)。"""
    idx = np.argwhere(mask > 0)
    if len(idx) == 0:
        return np.zeros(3)
    return (affine[:3, :3] @ idx.mean(axis=0)) + affine[:3, 3]


# --------------------------------------------------------------------------
# 掩膜形态学
# --------------------------------------------------------------------------
def binary_fill_holes(mask: np.ndarray) -> np.ndarray:
    """填充三维二值掩膜内部的空洞。"""
    return ndimage.binary_fill_holes(mask)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """保留最大的 26-邻域连通分量。"""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def clean_mask(mask: np.ndarray, iters: int = 1, keep_largest: bool = True) -> np.ndarray:
    """清理掩膜: 闭运算 -> 填洞 -> 保留最大连通域。"""
    m = mask.astype(bool)
    if iters > 0:
        m = ndimage.binary_closing(m, structure=np.ones((3, 3, 3)), iterations=iters)
        m = ndimage.binary_opening(m, structure=np.ones((3, 3, 3)), iterations=iters)
    if keep_largest:
        m = largest_component(m)
    return binary_fill_holes(m)


# --------------------------------------------------------------------------
# 坐标网格
# --------------------------------------------------------------------------
def grid_coords(shape, affine: np.ndarray) -> np.ndarray:
    """生成物理坐标网格 (3, Ni*Nj*Nk), 单位 mm。"""
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    return (np.asarray(affine, float) @ idx)[:3]


def world_bounding_box(shape, affine: np.ndarray):
    """网格在世界坐标下的包围盒 [(xmin,xmax),(ymin,ymax),(zmin,zmax)]。"""
    c = grid_coords(shape, affine)
    return [(c[i].min(), c[i].max()) for i in range(3)]


def zooms_from_affine(affine: np.ndarray) -> tuple:
    """由仿射矩阵的列向量模长得到体素尺寸 (x, y, z)。"""
    return tuple(float(v) for v in np.sqrt((np.asarray(affine, float)[:3, :3] ** 2)
                                           .sum(axis=0)))
