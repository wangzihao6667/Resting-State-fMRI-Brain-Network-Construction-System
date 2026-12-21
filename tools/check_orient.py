"""开发期自检: 把 EPI/T1 的解剖像渲染出来, 人工核对方向是否正确。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsfmri_net import io_dicom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"
OUT = ROOT / "outputs" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def norm(d):
    d = d.astype(np.float32)
    lo, hi = np.percentile(d, 2), np.percentile(d, 99.5)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


def montage(ax_img, vol, ncol=12):
    nx, ny, nz = vol.shape
    nrow = int(np.ceil(nz / ncol))
    canvas = np.zeros((nrow * ny, ncol * nx), dtype=np.float32)
    for k in range(nz):
        r, c = divmod(k, ncol)
        canvas[r * ny:(r + 1) * ny, c * nx:(c + 1) * nx] = norm(vol[:, :, k]).T
    ax_img.imshow(canvas, cmap="gray", aspect="equal")
    ax_img.set_title(f"axial montage: {nz} slices, grid {nrow}x{ncol} "
                     f"(row-major, slice0->top-left)")
    ax_img.axis("off")


def main(grp="control"):
    fun_dir = next((DATA / grp / "FunRaw").iterdir())
    t1_dir = next((DATA / grp / "T1Raw").iterdir())
    epi, epi_aff, _ = io_dicom.read_dicom_series(fun_dir, max_volumes=5)
    t1, t1_aff, _ = io_dicom.read_dicom_series(t1_dir)
    epi_mean = epi.mean(axis=-1)

    fig = plt.figure(figsize=(16, 11))
    ax1 = fig.add_subplot(3, 3, 1); montage(ax1, epi_mean)
    # 三种正交切面 (体素索引)
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.imshow(norm(epi_mean[32, :, :]).T, cmap="gray", origin="lower")
    ax2.set_title("EPI coronal (i=32)  x=j, y=k  origin=lower")
    ax3 = fig.add_subplot(3, 3, 3)
    ax3.imshow(norm(epi_mean[:, 32, :]).T, cmap="gray", origin="lower")
    ax3.set_title("EPI sagittal (j=32)")

    # 每层"脑组织像素比例"曲线
    thr = np.percentile(epi_mean, 60)
    prof = (epi_mean > thr).mean(axis=(0, 1))
    ax4 = fig.add_subplot(3, 3, 4)
    ax4.plot(np.arange(1, epi_mean.shape[2] + 1), prof, "o-")
    ax4.set_xlabel("slice index k (1-based)"); ax4.set_ylabel("brain fraction")
    ax4.set_title("EPI slice profile"); ax4.grid(alpha=.3)

    ax5 = fig.add_subplot(3, 3, 5); montage(ax5, np.transpose(t1[:, :, ::6], (0, 2, 1)), 12)
    ax6 = fig.add_subplot(3, 3, 6)
    ax6.imshow(norm(t1[128, :, :]).T, cmap="gray", origin="lower")
    ax6.set_title("T1 at x-slice 128 (sagittal")

    ax7 = fig.add_subplot(3, 3, 7)
    ax7.imshow(norm(t1[:, 120, :]).T, cmap="gray", origin="lower")
    ax7.set_title("T1 coronal (j=120)")
    ax8 = fig.add_subplot(3, 3, 8)
    ax8.imshow(norm(t1[:, :, 130]).T, cmap="gray", origin="lower")
    ax8.set_title("T1 axial (k=130)")

    fig.tight_layout()
    p = OUT / f"check_{grp}.png"
    fig.savefig(p, dpi=110)
    print("saved", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "control")
