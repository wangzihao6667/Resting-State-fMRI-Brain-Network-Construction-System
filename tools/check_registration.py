"""开发期自检: T1 颅骨剥离 / T1->MNI / EPI->T1 三步的配准质量.

生成一张 4x4 的诊断图:
第 1 行: T1 三个正交面 + 头部掩膜轮廓
第 2 行: 配准后的 T1 + 模板脑掩膜轮廓(标准化空间)
第 3 行: EPI 均值像 + T1 脑掩膜轮廓(T1 空间, 检查 coreg)
第 4 行: 权重/曲线
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsfmri_net import (config, imgutils, io_dicom, preprocess,  # noqa: E402
                        registration, skullstrip, template)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def norm(d):
    d = np.asarray(d, np.float32)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


def best_slices(mask, n=4):
    """选取掩膜面积最大的几层。"""
    axes = []
    for ax in range(3):
        prof = mask.sum(axis=tuple(i for i in range(3) if i != ax))
        idx = np.argsort(-prof)[:n]
        axes.append(sorted(int(i) for i in idx))
    return axes


def main(grp="control"):
    subj = [s for s in config.list_subjects() if s["group"] == grp][0]
    t1, t1_aff, _ = io_dicom.read_dicom_series(subj["t1_dir"])
    epi, epi_aff, meta = io_dicom.read_dicom_series(subj["fun_dir"], max_volumes=5)
    epi_mean = epi.mean(axis=-1)

    tmpl = template.load_template()
    print("template:", tmpl.source, tmpl.t1.shape, "brain voxels",
          int(tmpl.brain.sum()))

    # ---------- 1) 头部掩膜 ----------
    head = skullstrip.head_mask(t1)
    print("head voxels", int(head.sum()))

    # ---------- 2) T1(head) -> 模板 T1(whole head) ----------
    t1z = imgutils.zooms_from_affine(t1_aff)
    src = np.where(head, t1, 0).astype(np.float32)
    c_t1 = imgutils.centroid_mm(head, t1_aff)
    c_ref = imgutils.centroid_mm(tmpl.brain, tmpl.affine)
    src_aff, W0 = registration.pretranslate(t1_aff, c_ref - c_t1)
    ref = np.where(tmpl.brain, tmpl.t1, 0).astype(np.float32)
    res = registration.register_affine(src, src_aff, ref, tmpl.affine,
                                       mask=None, levels=(4, 2),
                                       maxiter=(120, 60), smooth_mm=(8.0, 4.0),
                                       init=[0, 0, 0, 0, 0, 0, 1.05, 1.05, 1.05, 0, 0, 0])
    W1 = res.matrix @ W0
    print(f"stage1 NCC={res.score:.4f}")
    print(np.round(W1, 3))

    # 反变换模板脑掩膜
    brain = registration.apply_transform(tmpl.brain.astype(np.float32), tmpl.affine,
                                        np.linalg.inv(W1), t1.shape, t1_aff,
                                        order=1) > 0.5
    brain = imgutils.clean_mask(brain, iters=1)
    print("brain voxels", int(brain.sum()),
          "volume cm3", int(brain.sum()) * abs(np.linalg.det(t1_aff[:3, :3])) / 1000)

    # ---------- 3) 精化: T1(brain) -> 模板 T1(brain) ----------
    # 注意: 仍在预对齐后的仿射帧中工作, 最后再与 W0 复合
    src2 = np.where(brain, t1, 0).astype(np.float32)
    res2 = registration.register_affine(src2, src_aff, ref, tmpl.affine,
                                        mask=tmpl.brain, levels=(4, 2),
                                        maxiter=(100, 50), smooth_mm=(6.0, 3.0),
                                        init=list(res.params))
    W2 = res2.matrix @ W0
    print(f"stage2 NCC={res2.score:.4f}")
    print(np.round(W2, 3))
    brain2 = registration.apply_transform(tmpl.brain.astype(np.float32), tmpl.affine,
                                         np.linalg.inv(W2), t1.shape, t1_aff,
                                         order=1) > 0.5
    brain2 = imgutils.clean_mask(brain2, iters=1)
    print("brain2 voxels", int(brain2.sum()))

    # ---------- 4) EPI -> T1 ----------
    c_epi = imgutils.centroid_mm(skullstrip.epi_brain_mask(epi_mean, epi_aff), epi_aff)
    c_b = imgutils.centroid_mm(brain2, t1_aff)
    epi_aff2, E0 = registration.pretranslate(epi_aff, c_b - c_epi)
    epi_s = imgutils.smooth(epi_mean, 4.0, meta.zooms[:3])
    t1_s = imgutils.smooth(t1, 4.0, t1z)
    r_ncc = registration.register_rigid(epi_s, epi_aff2, t1_s, t1_aff, mask=brain2,
                                        metric="ncc", levels=(4, 2),
                                        maxiter=(100, 60), smooth_mm=(6.0, 3.0),
                                        t_bound=25.0)
    r_mi = registration.register_rigid(epi_s, epi_aff2, t1_s, t1_aff, mask=brain2,
                                       metric="mi", levels=(4, 2),
                                       maxiter=(100, 60), smooth_mm=(6.0, 3.0),
                                       t_bound=25.0)
    print(f"EPI->T1 NCC={r_ncc.score:.4f}  MI={r_mi.score:.4f}")
    W_epi = (r_ncc.matrix if r_ncc.score >= 0.5 else r_mi.matrix) @ E0
    print("EPI->T1 旋转(度):", np.round(r_ncc.rotation_deg, 2),
          " 平移:", np.round(W_epi[:3, 3], 1))

    epi_in_t1 = registration.apply_transform(epi_mean, epi_aff, W_epi, t1.shape,
                                            t1_aff, order=1)

    # ---------- 画图 ----------
    fig, axes = plt.subplots(4, 3, figsize=(13, 16))
    ax = best_slices(brain2, 3)
    for row, (name, vol, msk) in enumerate([
            ("T1 + head mask", t1, head),
            ("T1 + template brain (warped)", t1, brain2),
            ("EPI in T1 space + brain mask", epi_in_t1, brain2)]):
        for col in range(3):
            a = axes[row, col]
            if col == 0:
                sl = (ax[0][1], slice(None), slice(None)); img = vol[sl]
                m = msk[sl]; img = img.T; m = m.T
                a.set_title(f"{name}\naxial z={ax[0][1]}")
            elif col == 1:
                sl = (slice(None), ax[1][1], slice(None)); img = vol[sl]
                m = msk[sl]; img = img.T; m = m.T
                a.set_title(f"coronal y={ax[1][1]}")
            else:
                sl = (slice(None), slice(None), ax[2][1]); img = vol[sl]
                m = msk[sl]; img = img.T; m = m.T
                a.set_title(f"sagittal x={ax[2][1]}")
            a.imshow(norm(img), cmap="gray", origin="lower")
            a.contour(m, levels=[0.5], colors="lime", linewidths=0.9)
            a.axis("off")

    # 标准化后的 T1
    grid = template.mni_grid(2.0)
    t1_mni = registration.apply_transform(t1, t1_aff, W2, grid.shape, grid.affine,
                                          order=1)
    aal, ids, _ = template.resample_aal_to(grid, "AAL3_166")
    for col, z in enumerate([45, 52, 60]):
        a = axes[3, col]
        a.imshow(norm(t1_mni[:, :, z]).T, cmap="gray", origin="lower")
        a.contour((aal[:, :, z] > 0).T, levels=[0.5], colors="r", linewidths=0.5)
        a.contour(tmpl.brain[:, :, z].T if tmpl.brain.shape == grid.shape else
                  np.zeros(grid.shape, bool), levels=[0.5], colors="lime",
                  linewidths=0.5)
        a.set_title(f"T1 -> MNI z={z}")
        a.axis("off")

    fig.suptitle(f"{subj['label']}: stage1={res.score:.3f} stage2={res2.score:.3f} "
                 f"coregNCC={r_ncc.score:.3f} coregMI={r_mi.score:.3f}")
    fig.tight_layout()
    p = OUT / f"regist_{grp}.png"
    fig.savefig(p, dpi=100)
    print("saved", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "control")
