"""端到端流水线编排: 数据导入 -> 预处理 -> 脑网络 -> 统计 -> 出图 -> 存盘.

GUI 与命令行都调用这里的 :class:`Pipeline`。每一步都会把中间结果缓存到
``outputs/cache``, 便于重复实验时跳过昂贵步骤。
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import (atlas_roi, config, connectivity, graphmetrics, imgutils, io_dicom,
               nuisance, preprocess, registration, stats, template, visualize)


# --------------------------------------------------------------------------
# 结果容器
# --------------------------------------------------------------------------
@dataclass
class SubjectResult:
    """单个被试的全部分析结果。"""

    group: str
    subject: str
    meta: io_dicom.SeriesMeta | None = None
    t1_meta: io_dicom.SeriesMeta | None = None
    epi_shape: tuple = ()
    epi_affine: np.ndarray | None = None
    motion: np.ndarray | None = None
    fd: np.ndarray | None = None
    kept: np.ndarray | None = None
    norm_matrix: np.ndarray | None = None
    norm_score: float = float("nan")
    epi_mni_mean: np.ndarray | None = None
    grid: template.Grid | None = None
    roi_ids: list = field(default_factory=list)
    roi_names: list = field(default_factory=list)
    roi_sizes: np.ndarray | None = None
    series_raw: np.ndarray | None = None
    series_clean: np.ndarray | None = None
    R: np.ndarray | None = None
    Z: np.ndarray | None = None
    A: np.ndarray | None = None
    thr_info: dict = field(default_factory=dict)
    glob: dict = field(default_factory=dict)
    nodal: dict = field(default_factory=dict)
    communities: list = field(default_factory=list)
    reliability: dict = field(default_factory=dict)
    density_curve: list = field(default_factory=list)
    timing: dict = field(default_factory=dict)
    log_lines: list = field(default_factory=list)
    motion_flip: bool = False
    orient_scores: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.group}/{self.subject}"


@dataclass
class GroupAnalysis:
    """两组对比结果。"""

    results: dict = field(default_factory=dict)      # label -> SubjectResult
    diff: np.ndarray | None = None
    edge_stats: dict = field(default_factory=dict)
    metric_stats: dict = field(default_factory=dict)
    names: list = field(default_factory=list)


# --------------------------------------------------------------------------
# 流水线
# --------------------------------------------------------------------------
class Pipeline:
    """把各部分串起来的编排器。"""

    def __init__(self, cfg: config.PipelineConfig | None = None,
                 progress=None, log=None):
        self.cfg = cfg or config.PipelineConfig()
        self._progress = progress or (lambda f, m="": None)
        self._log = log or (lambda m: None)
        self.results: dict[str, SubjectResult] = {}
        self.subject_list: list[dict] = []

    # ------------------------------------------------------------------
    def progress(self, frac: float, msg: str = ""):
        try:
            self._progress(float(np.clip(frac, 0, 1)), msg)
        except Exception:
            pass

    def log(self, msg: str):
        try:
            self._log(msg)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def scan(self) -> list[dict]:
        self.subject_list = config.list_subjects()
        return self.subject_list

    # ------------------------------------------------------------------
    def run(self, subjects: list[dict] | None = None, *,
            use_cache: bool = True, save: bool = True,
            make_figures: bool = True) -> GroupAnalysis:
        """跑完整条流水线。"""
        subs = subjects or self.scan()
        if not subs:
            raise RuntimeError("未找到任何被试数据, 请检查 data/data 目录结构")
        total = len(subs)
        for i, s in enumerate(subs):
            base = i / total
            span = 1.0 / total

            def sub_progress(f, m="", base=base, span=span, s=s):
                self.progress(base + span * f, f"[{s['label']}] {m}")

            self.log("=" * 74)
            self.log(f"开始处理被试 {s['label']}  (fMRI {s['n_fun']} 帧, "
                     f"T1 {s['n_t1']} 层)")
            self.log(f"参数: {self.cfg.describe()}")
            try:
                r = self.process_subject(s, use_cache=use_cache,
                                         progress=sub_progress)
                self.results[r.label] = r
                self.log(f"完成 {r.label}: {len(r.roi_ids)} 个 ROI, "
                         f"用时 {r.timing.get('total', 0):.1f}s")
            except Exception as exc:  # noqa: BLE001
                self.log(f"[错误] {s['label']} 处理失败: {exc}")
                self.log(traceback.format_exc())
        ga = self.analyze()
        if make_figures:
            self.make_figures(ga)
        if save:
            self.save(ga)
        self.progress(1.0, "全部完成")
        return ga

    # ------------------------------------------------------------------
    def process_subject(self, s: dict, *, use_cache: bool = True,
                        progress=None) -> SubjectResult:
        cfg = self.cfg
        prog = progress or self.progress
        t_start = time.time()
        timings: dict = {}
        res = SubjectResult(group=s["group"], subject=s["subject"])

        # ---------------- 1. DICOM -> 4D ----------------
        prog(0.02, "读取 DICOM 序列 ...")
        t0 = time.time()
        cache_nii = config.CACHE_DIR / f"{s['group']}_{s['subject']}_epi4d.nii.gz"
        cache_meta = config.CACHE_DIR / f"{s['group']}_{s['subject']}_meta.json"
        if use_cache and cache_nii.exists() and cache_meta.exists():
            epi, epi_aff, hdr = imgutils.load_nifti(cache_nii)
            meta = io_dicom.SeriesMeta(**json.loads(cache_meta.read_text("utf-8")))
            self.log("   使用缓存的 4D NIfTI")
        else:
            epi, epi_aff, meta = io_dicom.read_dicom_series(s["fun_dir"])
            imgutils.save_nifti(epi, epi_aff, cache_nii,
                                zooms=meta.zooms + (meta.tr,))
            cache_meta.write_text(
                json.dumps({k: v for k, v in meta.__dict__.items()
                            if k != "slice_axis_values"}, ensure_ascii=False),
                encoding="utf-8")
        res.meta, res.epi_shape, res.epi_affine = meta, epi.shape, epi_aff
        timings["read"] = time.time() - t0
        self.log(f"   EPI {epi.shape}, TR={meta.tr:.3f}s, 体素 {meta.zooms}")
        if any(s_ is None for s_ in (meta.tr,)):
            raise RuntimeError("DICOM 缺少 TR 信息")

        # T1 (仅用于界面展示与质控, 不参与主链路)
        try:
            res.t1_meta = io_dicom.probe_series(s["t1_dir"]) if s.get("t1_dir") \
                else None
        except Exception:
            res.t1_meta = None

        # ---------------- 2. 层序自动判定 ----------------
        prog(0.08, "判定 MOSAIC 层序方向 ...")
        t0 = time.time()
        orient_scores = {}
        flipped = False
        if cfg.auto_orient:
            need_rev, orient_scores = preprocess.detect_orientation(
                epi[..., :min(5, epi.shape[-1])].mean(axis=-1), epi_aff,
                verbose=True)
            if need_rev:
                epi_aff = preprocess.reverse_slice_axis(epi_aff)
                res.epi_affine = epi_aff
                flipped = True
            self.log(f"   层序判定: 正序 {orient_scores.get('normal', float('nan')):.3f} / "
                     f"反序 {orient_scores.get('reversed', float('nan')):.3f} -> "
                     f"{'反转层轴' if flipped else '保持原向'}")
        res.motion_flip = flipped
        res.orient_scores = orient_scores
        timings["orient"] = time.time() - t0

        # ---------------- 3. 丢弃初始帧 ----------------
        prog(0.10, "丢弃初始时间点 ...")
        data = preprocess.discard_initial(epi, cfg.n_discard)
        del epi
        nt0 = data.shape[-1]
        self.log(f"   丢弃前 {cfg.n_discard} 帧, 剩余 {nt0} 帧")

        # ---------------- 3. 层时间校正 ----------------
        t0 = time.time()
        if cfg.slice_timing:
            prog(0.14, "层时间校正 ...")
            data = preprocess.slice_timing_correct(
                data, meta.tr, cfg.slice_order, cfg.ref_slice, verbose=False)
            self.log(f"   层时间校正完成 ({cfg.slice_order})")
        timings["stc"] = time.time() - t0

        # ---------------- 4. 头动校正 ----------------
        t0 = time.time()
        brain_epi = preprocess.skullstrip.epi_brain_mask(data.mean(axis=-1), epi_aff)
        self.log(f"   EPI 脑掩膜体素 {int(brain_epi.sum())}")
        if cfg.realign:
            def mp(i, n, p):
                prog(0.18 + 0.30 * i / max(n, 1), f"头动校正 {i}/{n} 帧")

            params = preprocess.estimate_motion(data, epi_aff, brain_epi,
                                               passes=2, verbose=False,
                                               progress_cb=mp)
            fd = preprocess.framewise_displacement(params)
            prog(0.50, "重采样到参考帧 ...")
            data = preprocess.apply_motion(data, epi_aff, params, order=1)
            self.log(f"   头动: 最大平移 {np.abs(params[:, 3:]).max():.2f} mm, "
                     f"最大旋转 {np.degrees(np.abs(params[:, :3]).max()):.2f}°, "
                     f"FD 均值 {fd.mean():.3f} mm")
        else:
            params = np.zeros((data.shape[-1], 6))
            fd = np.zeros(data.shape[-1])
        res.motion, res.fd = params, fd
        timings["realign"] = time.time() - t0

        # ---------------- 5. 空间标准化 ----------------
        prog(0.52, "空间标准化(EPI -> MNI) ...")
        t0 = time.time()
        grid = template.mni_grid(cfg.norm_voxel_mm)
        epi_mean = data.mean(axis=-1)
        norm = preprocess.normalize_epi(epi_mean, epi_aff, grid, verbose=True)
        res.norm_matrix = norm.epi_to_mni
        res.norm_score = norm.score_epi_t1
        res.grid = grid
        self.log(f"   标准化矩阵估计完成, NCC={norm.score_epi_t1:.3f}")
        self.log("   " + " | ".join(norm.notes))

        prog(0.60, "重采样到标准空间 ...")
        data_mni = preprocess.apply_normalization(
            data, epi_aff, norm.epi_to_mni, grid, order=1,
            progress_cb=lambda i, n: prog(0.60 + 0.12 * i / n, f"重采样 {i}/{n}"))
        del data
        timings["normalize"] = time.time() - t0

        # ---------------- 6. 平滑 ----------------
        t0 = time.time()
        if cfg.fwhm > 0:
            prog(0.73, f"空间平滑 FWHM={cfg.fwhm} mm ...")
            data_s = preprocess.smooth_4d(data_mni, cfg.fwhm, grid.zooms)
        else:
            data_s = data_mni
        res.epi_mni_mean = data_s.mean(axis=-1)
        timings["smooth"] = time.time() - t0

        # ---------------- 7. aCompCor 主成分 ----------------
        t0 = time.time()
        wm_pcs = csf_pcs = None
        if cfg.nuisance_compcor:
            prog(0.76, "提取 aCompCor 噪声成分 ...")
            wm = norm.tissues["wm"]
            csf = norm.tissues["csf"]
            wm_pcs = nuisance.compcor_components(data_mni, wm, cfg.n_compcor)
            csf_pcs = nuisance.compcor_components(data_mni, csf, cfg.n_compcor)
            self.log(f"   WM {int(wm.sum())} 体素 / CSF {int(csf.sum())} 体素, "
                     f"主成分 {wm_pcs.shape[1]}+{csf_pcs.shape[1]}")
        timings["compcor"] = time.time() - t0

        # ---------------- 8. ROI 时间序列 ----------------
        prog(0.80, "提取 AAL ROI 时间序列 ...")
        t0 = time.time()
        roi = atlas_roi.extract_roi_series(
            data_s, grid, cfg.atlas_node_set,
            brain_mask=norm.tissues.get("brain"), min_voxels=8, verbose=True)
        res.roi_ids, res.roi_names, res.roi_sizes = roi.ids, roi.names, roi.sizes
        del data_s, data_mni
        self.log(f"   " + roi.summary())
        timings["roi"] = time.time() - t0

        # ---------------- 9. 噪声回归 + 滤波 + scrubbing ----------------
        prog(0.86, "噪声回归与带通滤波 ...")
        t0 = time.time()
        nt = roi.series.shape[0]
        par = params[-nt:] if len(params) >= nt else np.zeros((nt, 6))
        D = nuisance.design_matrix(nt, motion=par,
                                   wm_pcs=wm_pcs, csf_pcs=csf_pcs,
                                   detrend_order=cfg.detrend_order)
        clean = nuisance.remove_nuisance(roi.series, D)
        if cfg.bandpass:
            clean = nuisance.bandpass_filter(clean, meta.tr, cfg.bandpass[0],
                                             cfg.bandpass[1], cfg.filter_order)
        kept = np.ones(nt, bool)
        if cfg.fd_threshold and cfg.fd_threshold > 0:
            kept = fd[-nt:] <= cfg.fd_threshold
            if kept.sum() < max(30, int(0.6 * nt)):
                self.log("   [警告] 超阈值帧过多, 已忽略 scrubbing")
                kept = np.ones(nt, bool)
            else:
                self.log(f"   scrubbing: 剔除 {int((~kept).sum())} 帧")
        res.series_raw = roi.series
        res.series_clean = clean
        res.kept = kept
        timings["nuisance"] = time.time() - t0

        # ---------------- 10. 功能连接 + 图论 ----------------
        prog(0.92, "计算功能连接与图论指标 ...")
        t0 = time.time()
        net = self.build_network(clean[kept], roi.names, res.label)
        res.R, res.Z, res.A = net.R, net.Z, net.A
        res.thr_info, res.glob = net.thr_info, net.glob
        res.nodal, res.communities = net.nodal, net.communities
        self.log("   全局指标: " + ", ".join(
            f"{k}={v:.3f}" for k, v in net.glob.items()
            if isinstance(v, float) and np.isfinite(v)))
        timings["network"] = time.time() - t0

        # ---------------- 11. 分半信度 + 密度曲线 ----------------
        prog(0.96, "稳定性与阈值敏感性分析 ...")
        t0 = time.time()
        try:
            res.reliability = connectivity.split_half_reliability(
                clean[kept], metric=cfg.conn_metric, n_split=20,
                seed=cfg.seed)
        except Exception:
            res.reliability = {}
        try:
            res.density_curve = graphmetrics.score_density_curve(
                net.R, net.Z, seed=cfg.seed, n_rand=3)
        except Exception:
            res.density_curve = []
        timings["extra"] = time.time() - t0

        timings["total"] = time.time() - t_start
        res.timing = timings
        prog(1.0, "被试完成")
        return res

    # ------------------------------------------------------------------
    def build_network(self, series: np.ndarray, names: list,
                      label: str = "") -> graphmetrics.NetworkResult:
        cfg = self.cfg
        R = connectivity.corr_matrix(series, cfg.conn_metric)
        Z = connectivity.fisher_z(R) if cfg.fisher_z else R.copy()
        A, info = connectivity.threshold_matrix(
            R, cfg.thresh_method, cfg.thresh_value,
            use_abs=cfg.use_abs, two_sided=False)
        g = graphmetrics.global_metrics(A, Z, seed=cfg.seed, n_rand=10)
        comms = g.pop("_communities", [])
        nodal = graphmetrics.nodal_metrics(A, Z, graphmetrics.build_graph(A, Z),
                                           modules=comms)
        return graphmetrics.NetworkResult(
            name=label, R=R, Z=Z, A=A, thr_info=info, ids=[], names=names,
            glob=g, nodal=nodal, communities=comms)

    # ------------------------------------------------------------------
    def analyze(self) -> GroupAnalysis:
        """组间比较(本数据每组 1 人, 主要做描述性与探索性统计)。"""
        ga = GroupAnalysis(results=dict(self.results))
        labels = list(self.results)
        if not labels:
            return ga
        first = self.results[labels[0]]
        ga.names = list(first.roi_names or [])
        groups = sorted({r.group for r in self.results.values()})
        if len(groups) == 2:
            a = [self.results[k] for k in labels if self.results[k].group == groups[0]]
            b = [self.results[k] for k in labels if self.results[k].group == groups[1]]
            if a and b and a[0].R is not None and b[0].R is not None \
                    and a[0].R.shape == b[0].R.shape:
                ga.diff = b[0].R - a[0].R
                ga.edge_stats = stats.edge_permutation(
                    a[0].R, b[0].R, n_perm=min(self.cfg.n_perm, 500),
                    seed=self.cfg.seed)
            for key in ("clustering", "path_length", "global_efficiency",
                        "local_efficiency", "modularity", "sigma",
                        "mean_degree", "density"):
                va = [r.glob.get(key) for r in a if r.glob.get(key) is not None]
                vb = [r.glob.get(key) for r in b if r.glob.get(key) is not None]
                if va and vb:
                    ga.metric_stats[key] = stats.permutation_test_metric(
                        va, vb, n_perm=min(self.cfg.n_perm, 500),
                        seed=self.cfg.seed)
        return ga

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def make_figures(self, ga: GroupAnalysis) -> list[str]:
        """生成全部报告插图, 返回文件列表。"""
        visualize.setup_style()
        out = []
        cfg = self.cfg
        for label, r in self.results.items():
            tag = r.group
            if r.epi_mni_mean is not None and r.grid is not None:
                labs, _, _ = template.resample_aal_to(r.grid, cfg.atlas_node_set)
                out.append(visualize.plot_norm_qc(
                    r.epi_mni_mean, r.grid, labs,
                    slices=(int(r.grid.shape[2] * 0.45), int(r.grid.shape[2] * 0.55),
                            int(r.grid.shape[2] * 0.65)),
                    path=config.FIG_DIR / f"02_标准化质控_{tag}.png",
                    title=f"空间标准化质控 — {label} (NCC={r.norm_score:.3f})"))
            if r.motion is not None:
                out.append(visualize.plot_motion(
                    r.motion, r.fd, r.meta.tr if r.meta else 3.0,
                    threshold=cfg.fd_threshold or 0.5,
                    path=config.FIG_DIR / f"03_头动_{tag}.png"))
            if r.R is not None:
                out.append(visualize.plot_corr_matrix(
                    r.R, r.roi_names, path=config.FIG_DIR / f"04_连接矩阵_{tag}.png",
                    title=f"功能连接矩阵 — {label}"))
                out.append(visualize.plot_circular(
                    r.A, r.Z, r.roi_names,
                    path=config.FIG_DIR / f"06_环形连接图_{tag}.png",
                    title=f"脑功能网络环形连接图 — {label}"))
                out.append(visualize.plot_hubs(
                    r.roi_names, (np.abs(r.Z) * r.A).sum(axis=1),
                    path=config.FIG_DIR / f"07_枢纽脑区_{tag}.png",
                    title=f"枢纽脑区排名 — {label}"))
                out.append(visualize.plot_node_metrics(
                    r.roi_names, r.nodal,
                    path=config.FIG_DIR / f"08_节点指标_{tag}.png"))
                if r.communities:
                    out.append(visualize.plot_module_matrix(
                        r.R, r.communities, r.roi_names,
                        path=config.FIG_DIR / f"09_模块结构_{tag}.png",
                        title=f"按社团排序的连接矩阵 — {label}"))
            if r.series_raw is not None:
                out.append(visualize.plot_series_qc(
                    r.series_raw, r.series_clean, r.meta.tr if r.meta else 3.0,
                    names=r.roi_names,
                    path=config.FIG_DIR / f"05_时间序列质控_{tag}.png"))
            if r.reliability:
                out.append(visualize.plot_relplot(
                    r.reliability,
                    path=config.FIG_DIR / f"10_分半信度_{tag}.png"))

        # 组间图
        if ga.diff is not None and len(self.results) >= 2:
            labs = [k for k in self.results]
            a = self.results[labs[0]]
            b = self.results[labs[1]]
            out.append(visualize.plot_difference(
                a.R, b.R, a.roi_names, config.GROUP_CN.get(a.group, a.group),
                config.GROUP_CN.get(b.group, b.group),
                path=config.FIG_DIR / "11_组间差值矩阵.png"))
            out.append(visualize.plot_metrics(
                {config.GROUP_CN.get(r.group, r.group): r.glob
                 for r in self.results.values()},
                path=config.FIG_DIR / "12_全局指标对比.png"))
            curves = {config.GROUP_CN.get(r.group, r.group): r.density_curve
                      for r in self.results.values() if r.density_curve}
            if curves:
                out.append(visualize.plot_density_curve(
                    curves, path=config.FIG_DIR / "13_密度敏感性.png"))

        # 玻璃脑(取患者组或第一个被试)
        target = next((r for r in self.results.values() if r.group == "patient"),
                      next(iter(self.results.values()), None))
        if target is not None and target.A is not None and target.grid is not None:
            centroids = self._centroids(target)
            if centroids is not None:
                tmpl = template.load_template()
                bg = imgutils.resample_to_grid(
                    tmpl.t1, tmpl.affine, target.grid.shape, target.grid.affine,
                    order=1) if tmpl is not None else None
                out.append(visualize.plot_glass_brain(
                    centroids, target.A, target.Z, target.roi_names, bg=bg,
                    grid=target.grid,
                    path=config.FIG_DIR / "14_玻璃脑网络.png",
                    title=f"脑功能网络玻璃脑视图 — {target.label}"))
                out.append(visualize.plot_graph(
                    target.A, target.Z, target.roi_names,
                    path=config.FIG_DIR / "15_网络拓扑图.png",
                    title=f"网络拓扑 — {target.label}"))
        return [p for p in out if p]

    def _centroids(self, r: SubjectResult):
        if r.grid is None or not r.roi_ids:
            return None
        lab, ids, _ = template.resample_aal_to(r.grid, self.cfg.atlas_node_set)
        cents = []
        for i in r.roi_ids:
            m = lab == i
            cents.append(imgutils.centroid_mm(m, r.grid.affine) if m.any()
                         else [np.nan, np.nan, np.nan])
        c = np.asarray(cents, float)
        if not np.isfinite(c).all():
            idx = np.where(~np.isfinite(c))
            c[idx] = 0.0
        return c

    # ------------------------------------------------------------------
    def save(self, ga: GroupAnalysis) -> None:
        """保存表格与汇总。"""
        import pandas as pd

        rows = []
        for r in self.results.values():
            row = {"被试": r.label, "组别": r.group,
                   "ROI 数": len(r.roi_ids),
                   "TR(s)": r.meta.tr if r.meta else np.nan,
                   "帧数": (r.series_clean.shape[0] if r.series_clean is not None
                          else 0),
                   "FD均值(mm)": float(np.mean(r.fd)) if r.fd is not None else np.nan,
                   "FD最大(mm)": float(np.max(r.fd)) if r.fd is not None else np.nan,
                   "标准化NCC": r.norm_score,
                   "网络密度": r.thr_info.get("density", np.nan),
                   "相关阈值": r.thr_info.get("threshold", np.nan),
                   "分半信度": r.reliability.get("mean_r", np.nan)}
            row.update({k: v for k, v in r.glob.items() if not k.startswith("_")})
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(config.TAB_DIR / "被试汇总.csv", index=False, encoding="utf-8-sig")

        # 全局指标
        keys = ["n_nodes", "n_edges", "density", "mean_degree", "mean_strength",
                "clustering", "transitivity", "path_length", "global_efficiency",
                "local_efficiency", "modularity", "n_modules", "sigma", "gamma",
                "lambda", "assortativity"]
        gdf = pd.DataFrame([{ "被试": r.label,
                             **{k: r.glob.get(k, np.nan) for k in keys}}
                            for r in self.results.values()])
        gdf.to_csv(config.TAB_DIR / "全局图论指标.csv", index=False,
                   encoding="utf-8-sig")

        # 节点指标
        ndf_rows = []
        for r in self.results.values():
            if not r.nodal:
                continue
            for i, name in enumerate(r.roi_names):
                ndf_rows.append({
                    "被试": r.label, "AAL编号": r.roi_ids[i], "脑区": name,
                    "度": float(r.nodal["degree"][i]),
                    "强度": float(r.nodal["strength"][i]),
                    "聚类系数": float(r.nodal["clustering"][i]),
                    "介数中心性": float(r.nodal["betweenness"][i]),
                    "参与系数": float(r.nodal["participation"][i])
                    if "participation" in r.nodal else np.nan,
                })
        pd.DataFrame(ndf_rows).to_csv(config.TAB_DIR / "节点指标.csv", index=False,
                                      encoding="utf-8-sig")

        # 连接矩阵
        for r in self.results.values():
            if r.R is None:
                continue
            safe = r.label.replace("/", "_")
            pd.DataFrame(r.R, index=r.roi_names,
                         columns=r.roi_names).to_csv(
                config.TAB_DIR / f"连接矩阵_{safe}.csv", encoding="utf-8-sig")
            pd.DataFrame(r.series_clean,
                         columns=r.roi_names).to_csv(
                config.TAB_DIR / f"ROI时间序列_{safe}.csv", index=False,
                encoding="utf-8-sig")

        # 汇总 JSON
        summary = {
            "config": self.cfg.to_dict(),
            "subjects": {r.label: {"group": r.group,
                                   "roi": len(r.roi_ids),
                                   "timing": r.timing,
                                   "glob": {k: (float(v) if isinstance(v, (int, float,
                                                                          np.floating))
                                                else v)
                                            for k, v in r.glob.items()
                                            if not k.startswith("_")},
                                   "reliability": r.reliability,
                                   "thr": r.thr_info}
                         for r in self.results.values()},
            "group_metric_stats": {k: {kk: (float(vv) if isinstance(
                vv, (int, float, np.floating)) else vv)
                for kk, vv in v.items()}
                for k, v in ga.metric_stats.items()},
        }
        (config.TAB_DIR / "分析摘要.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=float),
            encoding="utf-8")
        self.log(f"结果已保存到 {config.TAB_DIR}")
