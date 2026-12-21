"""开发期自检: 判定 MOSAIC 层序 + 评估 EPI->MNI 标准化质量.

对 4 种组合(层序 × 是否允许剪切)分别做配准, 打印 NCC 与旋转角, 并把
每种结果叠加到 MNI 网格上渲染, 便于人工判断。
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


def main(grp="control"):
    subj = [s for s in config.list_subjects() if s["group"] == grp][0]
    ref_mask, ref_aff = template.load_course_mask()
    aal, ids, names = template.load_aal()
    grid = template.mni_grid(2.0)
    aal_g, _, _ = template.resample_aal_to(grid, "AAL3_166")

    results = {}
    for rev in (False, True):
        epi, epi_aff, meta = io_dicom.read_dicom_series(subj["fun_dir"],
                                                       max_volumes=5,
                                                       mosaic_reverse_z=rev)
        epi_mean = epi.mean(axis=-1)
        brain = skullstrip.epi_brain_mask(epi_mean, epi_aff)
        for shear in (False, True):
            W, sc = preprocess.normalize_to_reference(
                brain, epi_aff, ref_mask, ref_aff, levels=(4, 2),
                maxiter=(150, 90), smooth_mm=(8.0, 4.0), shear=shear)
            R = W[:3, :3]
            # 旋转角: 把 3 列归一化后转成欧拉角
            s = np.sqrt((R ** 2).sum(axis=0))
            Rn = R / s
            rot = np.degrees([np.arctan2(Rn[1, 0], Rn[0, 0]),
                              np.arcsin(np.clip(-Rn[2, 0], -1, 1)),
                              np.arctan2(Rn[2, 1], Rn[2, 2])])
            key = f"{'rev' if rev else 'asc'}_{'shear' if shear else 'nosh'}"
            print(f"[{key}] NCC={sc:.4f} scale={np.round(s, 3)} rot={np.round(rot, 1)}")
            epi_mni = registration.apply_transform(epi_mean, epi_aff, W,
                                                   grid.shape, grid.affine)
            results[key] = (epi_mni, W, sc)

    # 渲染
    keys = list(results)
    fig, axes = plt.subplots(len(keys), 4, figsize=(15, 3.0 * len(keys)))
    for r, k in enumerate(keys):
        epi_mni, W, sc = results[k]
        views = [("sag", 30), ("sag", 45), ("ax", 30), ("ax", 45)]
        for c, (kind, idx) in enumerate(views):
            a = axes[r, c]
            if kind == "sag":
                img = epi_mni[idx, :, :].T
                lab = aal_g[idx, :, :].T
                tm = template.load_template()
                ref_on_grid = imgutils.resample_to_grid(
                    tm.brain.astype(np.float32), tm.affine, grid.shape, grid.affine,
                    order=0) > 0.5 if tm else None
                refc = ref_on_grid[idx, :, :].T if ref_on_grid is not None else None
                a.set_title(f"{k} sag x={idx}")
            else:
                img = epi_mni[:, :, idx].T
                lab = aal_g[:, :, idx].T
                tm = template.load_template()
                ref_on_grid = imgutils.resample_to_grid(
                    tm.brain.astype(np.float32), tm.affine, grid.shape, grid.affine,
                    order=0) > 0.5 if tm else None
                refc = ref_on_grid[:, :, idx].T if ref_on_grid is not None else None
                a.set_title(f"{k} ax z={idx}")
            a.imshow(norm(img), cmap="gray", origin="lower")
            a.contour(lab, levels=np.arange(2, 170, 8), colors="r",
                      linewidths=0.35, alpha=.75)
            if refc is not None:
                a.contour(refc, levels=[0.5], colors="lime", linewidths=0.7)
            a.axis("off")
    fig.tight_layout()
    p = OUT / f"norm_variants_{grp}.png"
    fig.savefig(p, dpi=95)
    print("saved", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "control")
