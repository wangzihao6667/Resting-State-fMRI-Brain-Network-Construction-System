"""开发期自检脚本: 验证 DICOM 读取方向是否正确.

思路: EPI 与 T1 来自同一次扫描, 二者的脑组织在 DICOM 世界坐标 (RAS) 中
应当落在同一位置。因此比较两者"亮体素质心"即可判断几何信息(含 MOSAIC
层序)是否重建正确。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsfmri_net import io_dicom, imgutils  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"


def com_of_bright(data, affine, frac=0.6):
    """取强度高于 (min + frac*(max-min)) 的体素质心。"""
    d = data.astype(np.float32)
    if d.ndim == 4:
        d = d.mean(axis=-1)
    thr = d.min() + frac * (d.max() - d.min())
    mask = d > thr
    return imgutils.centroid_mm(mask, affine), mask.sum()


def main():
    for grp in ["control", "patient"]:
        fun_dir = next((DATA / grp / "FunRaw").iterdir())
        t1_dir = next((DATA / grp / "T1Raw").iterdir())
        print("=" * 70)
        print(grp, fun_dir.name)
        epi, epi_aff, epi_meta = io_dicom.read_dicom_series(fun_dir, max_volumes=3)
        print(epi_meta.as_text())
        print("EPI shape", epi.shape, "affine=\n", np.round(epi_aff, 2))
        t1, t1_aff, t1_meta = io_dicom.read_dicom_series(t1_dir)
        print(t1_meta.as_text())
        print("T1  shape", t1.shape, "affine=\n", np.round(t1_aff, 2))

        c_epi, n_epi = com_of_bright(epi, epi_aff)
        c_t1, n_t1 = com_of_bright(t1, t1_aff)
        print(f"EPI 亮体素质心 (mm): {np.round(c_epi, 1)}   n={n_epi}")
        print(f"T1  亮体素质心 (mm): {np.round(c_t1, 1)}   n={n_t1}")
        print(f"质心差 (mm): {np.round(c_epi - c_t1, 1)}")

        # 反转层序再测一次, 比较哪个质心更接近 T1
        epi2, aff2, _ = io_dicom.read_dicom_series(
            fun_dir, max_volumes=3, mosaic_reverse_z=True)
        c2, _ = com_of_bright(epi2, aff2)
        print(f"[反转层序] EPI 质心: {np.round(c2, 1)}  质心差: {np.round(c2 - c_t1, 1)}")


if __name__ == "__main__":
    main()
