"""开发期自检: EPI -> MNI 仿射标准化效果 + MOSAIC 层序判定.

输出
----
* ``outputs/diagnostics/norm_<group>_<variant>.png`` : 标准化后 EPI 上叠加
  AAL3 分区轮廓与 MNI 脑模板轮廓;
* 控制台打印每个变体的配准 NCC 分数, 分数高者即为正确的层序。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsfmri_net import io_dicom, imgutils, skullstrip, registration, config  # noqa

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

MNI_SHAPE = (91, 109, 91)
MNI_AFFINE = np.array([[-2., 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]])


def norm_img(d):
    d = d.astype(np.float32)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99.7)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


def main(grp="control"):
    fun_dir = next((config.DATA_DIR / "data" / grp / "FunRaw").iterdir())
    ref_mask, _, _ = imgutils.load_nifti(config.ATLAS_MASK_FILE)
    aal, _, _ = imgutils.load_nifti(config.ATLAS_FILE)
    ref_mask = ref_mask.astype(np.float32)

    results = {}
    for variant, rev in [("ascending", False), ("reversed", True)]:
        epi, epi_aff, meta = io_dicom.read_dicom_series(fun_dir, max_volumes=5,
                                                       mosaic_reverse_z=rev)
        epi_mean = epi.mean(axis=-1)
        brain = skullstrip.epi_brain_mask(epi_mean, epi_aff)
        c_src = imgutils.centroid_mm(brain, epi_aff)
        c_ref = imgutils.centroid_mm(ref_mask > 0.5, MNI_AFFINE)
        vol_src = brain.sum() * 3.4375 * 3.4375 * 3.4
        vol_ref = (ref_mask > 0.5).sum() * 8.0
        scale = float((vol_src / vol_ref) ** (1 / 3))
        # 质心预对齐 (EPI 的 DICOM 病人坐标与模板相差约 800mm)
        epi_aff_s, W0 = registration.pretranslate(epi_aff, c_ref - c_src)
        print(f"[{variant}] src centroid {np.round(c_src, 1)} ref {np.round(c_ref, 1)} "
              f"scale0={scale:.3f} vol_src={vol_src:.0f}")

        src = imgutils.smooth(brain.astype(np.float32), 6.0, meta.zooms[:3])
        res = registration.register_affine(
            src, epi_aff_s, ref_mask, MNI_AFFINE, levels=(4, 2),
            maxiter=(120, 60), smooth_mm=(8.0, 4.0),
            init=[0, 0, 0, 0, 0, 0, scale, scale, scale, 0, 0, 0])
        W = res.matrix @ W0
        print(f"[{variant}] NCC={res.score:.4f} n_eval={res.n_eval}")
        print("   matrix=\n", np.round(W, 3))

        epi_mni = registration.apply_transform(
            epi_mean, epi_aff, W, MNI_SHAPE, MNI_AFFINE, order=1)
        results[variant] = (epi_mni, res.score, W)

        fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
        zs = [30, 45, 60, 75]
        for ax, z in zip(axes[0], zs):
            ax.imshow(norm_img(epi_mni[:, :, z]).T, cmap="gray", origin="lower")
            ax.contour(ref_mask[:, :, z].T, levels=[0.5], colors="lime",
                       linewidths=0.8, origin="lower")
            ax.contour(aal[:, :, z].T, levels=np.arange(1, 170, 4), colors="r",
                       linewidths=0.3, alpha=.6, origin="lower")
            ax.set_title(f"axial z={z}")
        xs = [30, 45, 55, 65]
        for ax, x in zip(axes[1], xs):
            ax.imshow(norm_img(epi_mni[x, :, :]).T, cmap="gray", origin="lower")
            ax.contour(ref_mask[x, :, :].T, levels=[0.5], colors="lime",
                       linewidths=0.8, origin="lower")
            ax.contour(aal[x, :, :].T, levels=np.arange(1, 170, 4), colors="r",
                       linewidths=0.3, alpha=.6, origin="lower")
            ax.set_title(f"sagittal x={x}")
        fig.suptitle(f"{grp} / variant={variant}  NCC={res.score:.4f}")
        fig.tight_layout()
        p = OUT / f"norm_{grp}_{variant}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        print("  saved", p)

    print("\n==== NCC 对比 ====")
    for k, (_, s, _) in results.items():
        print(f"  {k:10s}: {s:.4f}")
    best = max(results.items(), key=lambda kv: kv[1][1])[0]
    print(f"  -> 更可能正确的层序: {best}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "control")
