"""配准核心的合成数据单元测试.

三种情形:
A. 纯平移 + 世界坐标大偏移(模拟 ADNI DICOM 病人坐标偏移);
B. 旋转 + 缩放;
C. 跨模态(NCC 不适用)的互信息配准语法检查。

判据: 配准后 NCC 应接近 1(同模态), 说明正向/反向映射、参数化、
多分辨率与优化器都正确。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsfmri_net import registration  # noqa: E402


def phantom(shape=(64, 64, 48), zooms=(2.0, 2.0, 2.0), offset=(0.0, 0.0, 0.0)):
    aff = np.diag([*zooms, 1.0])
    aff[:3, 3] = offset
    ii, jj, kk = np.meshgrid(*[np.arange(s) * z for s, z in zip(shape, zooms)],
                             indexing="ij")
    c = np.array([(s - 1) * z / 2 for s, z in zip(shape, zooms)])
    x, y, z = ii - c[0], jj - c[1], kk - c[2]
    v = np.exp(-((x / 26) ** 2 + (y / 30) ** 2 + (z / 22) ** 2))
    v += 0.9 * np.exp(-(((x - 18) ** 2 + (y + 6) ** 2 + z ** 2) / 60.0))
    v += 0.7 * np.exp(-(((x + 15) ** 2 + (y - 10) ** 2 + (z + 8) ** 2) / 40.0))
    v += 0.5 * np.exp(-(((x + 2) ** 2 + (y + 20) ** 2 + (z - 6) ** 2) / 30.0))
    return v.astype(np.float32), aff


def ncc_in(a, b, mask):
    x = a[mask].astype(float)
    y = b[mask].astype(float)
    x -= x.mean()
    y -= y.mean()
    return float((x * y).sum() / (np.sqrt((x ** 2).sum() * (y ** 2).sum()) + 1e-12))


def build(rot_deg, trans, scale, shape, aff):
    R = registration.rigid_matrix([*np.deg2rad(rot_deg), 0, 0, 0])[:3, :3]
    W = np.eye(4)
    W[:3, :3] = scale * R
    W[:3, 3] = trans
    return registration.about_center(W, registration.fov_center(shape, aff))


def main():
    ref, ref_aff = phantom()
    mask = ref > 0.05 * ref.max()

    # ---------- A: 已知旋转+缩放(源在同网格上被"扰动") ----------
    W_mis = build([4.0, -3.0, 5.0], [12.0, -8.0, 6.0], 1.06, ref.shape, ref_aff)
    src = registration.apply_transform(ref, ref_aff, W_mis, ref.shape, ref_aff,
                                       order=1)
    print("A) 扰动后 NCC = %.4f  (应明显 < 1)" % ncc_in(src, ref, mask))

    r1 = registration.register_rigid(src, ref_aff, ref, ref_aff, mask=mask,
                                     levels=(4, 2), maxiter=(150, 100),
                                     smooth_mm=(6.0, 3.0), t_bound=30.0)
    w1 = registration.apply_transform(src, ref_aff, r1.matrix, ref.shape, ref_aff)
    print("   刚体: score=%.4f 恢复后 NCC=%.4f" % (r1.score, ncc_in(w1, ref, mask)))

    r2 = registration.register_affine(src, ref_aff, ref, ref_aff, mask=mask,
                                      levels=(4, 2), maxiter=(150, 100),
                                      smooth_mm=(6.0, 3.0))
    w2 = registration.apply_transform(src, ref_aff, r2.matrix, ref.shape, ref_aff)
    print("   仿射: score=%.4f 恢复后 NCC=%.4f  尺度=%s  旋转(度)=%s"
          % (r2.score, ncc_in(w2, ref, mask), np.round(r2.params[6:9], 3),
             np.round(np.degrees(r2.params[:3]), 2)))

    # ---------- B: 世界坐标大偏移 + 质心预对齐 ----------
    srcb, srcb_aff = phantom(offset=(350.0, -280.0, 120.0))
    print("B) 偏移源与参考的 NCC 无法直接计算(网格不同)")
    cb = registration.fov_center(srcb.shape, srcb_aff)
    cr = registration.fov_center(ref.shape, ref_aff)
    aff2, W0 = registration.pretranslate(srcb_aff, cr - cb)
    r3 = registration.register_rigid(srcb, aff2, ref, ref_aff, mask=mask,
                                     levels=(4, 2), maxiter=(150, 100),
                                     smooth_mm=(6.0, 3.0), t_bound=40.0)
    w3 = registration.apply_transform(srcb, srcb_aff, r3.matrix @ W0,
                                      ref.shape, ref_aff)
    print("   预对齐+刚体: score=%.4f 恢复后 NCC=%.4f" % (r3.score, ncc_in(w3, ref, mask)))

    # ---------- C: MI 度量 ----------
    r4 = registration.register_rigid(srcb, aff2, ref, ref_aff, mask=mask,
                                     metric="mi", levels=(4, 2),
                                     maxiter=(150, 100), smooth_mm=(6.0, 3.0),
                                     t_bound=40.0)
    print("   MI 刚体: score(NMI)=%.4f  (同模态应 > 0.3)" % r4.score)


if __name__ == "__main__":
    main()
