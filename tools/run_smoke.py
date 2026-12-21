"""开发期冒烟测试: 跑通"读取 -> 预处理 -> 标准化 -> ROI -> 连接矩阵".

用法::

    python tools/run_smoke.py --group control --vols 40

只做数值验证, 不出图(出图见 tools/make_debug_figs.py)。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsfmri_net import (atlas_roi, config, connectivity, graphmetrics,  # noqa: E402
                        imgutils, io_dicom, nuisance, preprocess,
                        skullstrip, template)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="control")
    ap.add_argument("--vols", type=int, default=0, help="0 表示全部")
    ap.add_argument("--grid", type=float, default=3.0)
    ap.add_argument("--no-realign", action="store_true")
    ap.add_argument("--no-stc", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    subj = [s for s in config.list_subjects() if s["group"] == args.group][0]
    log(f"被试: {subj['label']}  fun={subj['n_fun']} t1={subj['n_t1']}")

    # 1) DICOM -> 4D
    epi, epi_aff, meta = io_dicom.read_dicom_series(
        subj["fun_dir"], max_volumes=args.vols or None, verbose=True)
    log(f"EPI {epi.shape}  TR={meta.tr}s  {meta.zooms}  ({time.time() - t0:.1f}s)")

    t1, t1_aff, t1meta = io_dicom.read_dicom_series(subj["t1_dir"])
    log(f"T1  {t1.shape}  {t1meta.zooms}")

    brain_epi = skullstrip.epi_brain_mask(epi.mean(axis=-1), epi_aff)
    log(f"EPI 脑掩膜体素 {int(brain_epi.sum())} "
        f"({int(brain_epi.sum()) * 40.2 / 1000:.0f} mL)")

    # 2) 丢弃初始帧
    data = preprocess.discard_initial(epi, 10)
    del epi
    log(f"丢弃初始帧后 {data.shape}")

    # 3) 层时间校正
    if not args.no_stc:
        ts = time.time()
        data = preprocess.slice_timing_correct(data, meta.tr, "ascending", verbose=True)
        log(f"层时间校正完成 ({time.time() - ts:.1f}s)")

    # 4) 头动校正
    if not args.no_realign:
        ts = time.time()
        params = preprocess.estimate_motion(
            data, epi_aff, brain_epi, passes=1, verbose=True,
            progress_cb=lambda i, n, p: (log(f"  realign {i}/{n}") if i % 25 == 0 else None))
        log(f"头动估计完成 ({time.time() - ts:.1f}s)")
        fd = preprocess.framewise_displacement(params)
        log(f"FD: 均值 {fd.mean():.3f} 最大 {fd.max():.3f} mm; "
            f">0.5mm 的帧 {int((fd > 0.5).sum())}")
        ts = time.time()
        data = preprocess.apply_motion(data, epi_aff, params, order=1)
        log(f"头动校正重采样完成 ({time.time() - ts:.1f}s)")
        np.save(config.CACHE_DIR / f"{args.group}_motion.npy", params)
    else:
        params = np.zeros((data.shape[-1], 6))
        fd = np.zeros(data.shape[-1])

    # 5) 标准化
    ts = time.time()
    grid = template.mni_grid(args.grid)
    log(f"目标网格 {grid.shape} {grid.zooms}")
    epi_mean = data.mean(axis=-1)
    norm = preprocess.normalize_epi(epi_mean, epi_aff, grid, verbose=True)
    log(f"标准化变换估计完成 ({time.time() - ts:.1f}s)  复合矩阵=\n"
        f"{np.round(norm.epi_to_mni, 3)}")

    ts = time.time()
    data_mni = preprocess.apply_normalization(data, epi_aff, norm.epi_to_mni, grid,
                                             order=1)
    log(f"标准化重采样完成 {data_mni.shape} ({time.time() - ts:.1f}s)")

    ts = time.time()
    data_mni = preprocess.smooth_4d(data_mni, 6.0, grid.zooms)
    log(f"平滑完成 ({time.time() - ts:.1f}s)")

    np.save(config.CACHE_DIR / f"{args.group}_epi_mni.npy", data_mni)
    np.save(config.CACHE_DIR / f"{args.group}_grid.npy",
            np.array([grid.shape, grid.affine], dtype=object), allow_pickle=True)

    # 6) aCompCor
    ts = time.time()
    wm = norm.tissues["wm"] & ~norm.tissues["csf"]
    csf = norm.tissues["csf"]
    log(f"WM 体素 {int(wm.sum())}, CSF 体素 {int(csf.sum())}")
    wm_pcs = nuisance.compcor_components(data_mni, wm, 5)
    csf_pcs = nuisance.compcor_components(data_mni, csf, 5)
    log(f"aCompCor 主成分 {wm_pcs.shape} / {csf_pcs.shape} ({time.time() - ts:.1f}s)")

    # 7) ROI 时间序列
    ts = time.time()
    brain_mni = np.zeros(grid.shape, bool)
    lab, ids, names = atlas_roi.resample_labels(grid, "AAL3_166")
    brain_mni = lab > 0
    roi = atlas_roi.extract_roi_series(data_mni, grid, "AAL3_166",
                                       brain_mask=brain_mni, verbose=True)
    log(f"ROI {roi.n_roi} 个 ({time.time() - ts:.1f}s)")

    # 8) 噪声回归 + 滤波
    ts = time.time()
    D = nuisance.design_matrix(roi.n_roi and roi.series.shape[0],
                               motion=params[-roi.series.shape[0]:],
                               wm_pcs=wm_pcs, csf_pcs=csf_pcs,
                               detrend_order=2)
    log(f"设计矩阵 {D.shape}, 秩 {np.linalg.matrix_rank(D)}")
    clean = nuisance.remove_nuisance(roi.series, D)
    if meta.tr > 0:
        clean = nuisance.bandpass_filter(clean, meta.tr, 0.01, 0.08, 4)
    log(f"回归+滤波完成 ({time.time() - ts:.1f}s)")

    np.save(config.CACHE_DIR / f"{args.group}_roi_series.npy", roi.series)
    np.save(config.CACHE_DIR / f"{args.group}_clean_series.npy", clean)

    # 9) 连接矩阵 + 图论
    ts = time.time()
    R = connectivity.corr_matrix(clean, "pearson")
    Z = connectivity.fisher_z(R)
    A, info = connectivity.threshold_matrix(R, "proportional", 0.15, use_abs=False)
    log(f"连接矩阵 {R.shape}, 阈值信息 {info}")
    g = graphmetrics.global_metrics(A, Z, seed=0, n_rand=0)
    log("全局指标: " + ", ".join(f"{k}={v:.3f}" for k, v in g.items()
                                if isinstance(v, float)))
    log(f"图论完成 ({time.time() - ts:.1f}s)")

    # 10) 分半信度
    rel = connectivity.split_half_reliability(clean, n_split=10, seed=0)
    log(f"分半信度 r={rel['mean_r']:.3f} (零模型 {rel['null_r']:.3f})")

    log(f"总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
