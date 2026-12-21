"""图形用户界面 (tkinter).

四个标签页对应项目要求的三项软件功能:

1. **数据导入** —— 扫描 data 目录、预览 DICOM 序列信息、转换为 NIfTI;
2. **数据预处理** —— 设置预处理参数、后台线程执行、实时进度条与日志;
3. **脑网络构建** —— 设置图谱/连接度量/阈值, 构建 AAL 脑网络;
4. **结果呈现** —— 内嵌绘图区展示连接矩阵、玻璃脑、图论指标等, 并导出表格。

设计要点
--------
* 所有耗时任务都在后台线程执行, 通过 ``queue.Queue`` 把进度/日志回传主线程,
  避免界面卡死;
* 界面与流水线共享同一份 :class:`rsfmri_net.config.PipelineConfig`, 改动即时
  同步, 命令行与 GUI 结果一致;
* 绘图使用 matplotlib 的 TkAgg 后端嵌入, 并复用 :mod:`rsfmri_net.visualize`
  中的函数, 保证与报告插图风格统一。
"""
from __future__ import annotations

import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from . import (config, imgutils, io_dicom, pipeline, template, visualize)

PAD = {"padx": 6, "pady": 4}
ACCENT = "#2E86AB"


# --------------------------------------------------------------------------
class App(tk.Tk):
    """主窗口。"""

    def __init__(self):
        super().__init__()
        self.title("静息态 fMRI 脑网络构建系统  v1.0")
        self.geometry("1320x860")
        self.minsize(1120, 720)
        visualize.setup_style(110)

        self.cfg = config.PipelineConfig()
        self.subjects: list[dict] = []
        self.pipe: pipeline.Pipeline | None = None
        self.results: dict[str, pipeline.SubjectResult] = {}
        self.group: pipeline.GroupAnalysis | None = None
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self._busy = False

        self._build_menu()
        self._build_header()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.tab_import = ttk.Frame(self.nb)
        self.tab_pre = ttk.Frame(self.nb)
        self.tab_net = ttk.Frame(self.nb)
        self.tab_view = ttk.Frame(self.nb)
        self.nb.add(self.tab_import, text="  ①  数据导入  ")
        self.nb.add(self.tab_pre, text="  ②  数据预处理  ")
        self.nb.add(self.tab_net, text="  ③  脑网络构建  ")
        self.nb.add(self.tab_view, text="  ④  结果呈现  ")

        self._build_tab_import()
        self._build_tab_preprocess()
        self._build_tab_network()
        self._build_tab_view()

        self.after(150, self._poll_queue)
        self.status("就绪 — 请先在「数据导入」页扫描数据目录")
        self.scan_data(silent=True)

    # ------------------------------------------------------------------ 菜单
    def _build_menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=0)
        fm.add_command(label="扫描数据目录", command=self.scan_data)
        fm.add_command(label="打开输出目录", command=self.open_output_dir)
        fm.add_separator()
        fm.add_command(label="退出", command=self.destroy)
        m.add_cascade(label="文件", menu=fm)

        hm = tk.Menu(m, tearoff=0)
        hm.add_command(label="使用说明", command=self.show_help)
        hm.add_command(label="关于", command=self.show_about)
        m.add_cascade(label="帮助", menu=hm)
        self.config(menu=m)

    def _build_header(self):
        bar = tk.Frame(self, bg=ACCENT, height=54)
        bar.pack(fill="x", side="top")
        tk.Label(bar, text="静息态 fMRI 脑网络构建系统", bg=ACCENT, fg="white",
                 font=("Microsoft YaHei", 15, "bold")).pack(side="left", padx=16,
                                                            pady=10)
        tk.Label(bar, text=" ",
                 bg=ACCENT, fg="#e8f2f8", font=("Microsoft YaHei", 9)).pack(
            side="left", padx=4)
        self.status_var = tk.StringVar(value="就绪")
        self.status_lbl = tk.Label(bar, textvariable=self.status_var, bg=ACCENT,
                                   fg="#dff0f7", font=("Microsoft YaHei", 9))
        self.status_lbl.pack(side="right", padx=16)

    def status(self, text: str):
        self.status_var.set(text)
        self.update_idletasks()

    def open_output_dir(self):
        import os
        os.startfile(str(config.OUTPUT_DIR))  # noqa: S606

    def show_help(self):
        messagebox.showinfo(
            "使用说明",
            "1) 数据导入: 确认 data/data/<组名>/{FunRaw,T1Raw}/<被试>/*.dcm "
            "目录结构正确后点击「扫描数据」。\n\n"
            "2) 数据预处理: 设置丢弃帧数、层序、平滑核等参数, 点击「开始处理」;"
            "处理在后台线程进行, 可实时查看进度与日志。\n\n"
            "3) 脑网络构建: 选择 AAL 节点集、连接度量与阈值, 点击「构建脑网络」。\n\n"
            "4) 结果呈现: 选择被试与图类型查看结果, 并可导出图片与表格。\n\n"
            "所有中间文件与图表保存于 outputs/ 目录。")

    def show_about(self):
        messagebox.showinfo(
            "关于",
            "静息态 fMRI 脑网络构建系统 v1.0\n\n"
            "生物医学影像技术课程项目\n"
            "纯 Python 实现: pydicom + nibabel + scipy + matplotlib + networkx\n"
            "图谱: AAL3 (166 区) / MNI152 模板")

    # ------------------------------------------------------------- ① 数据导入
    def _build_tab_import(self):
        f = self.tab_import
        left = ttk.LabelFrame(f, text="被试列表")
        left.pack(side="left", fill="both", expand=False, padx=8, pady=8)
        cols = ("组别", "被试", "功能像帧数", "T1 层数")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=14)
        for c, w in zip(cols, (90, 240, 100, 80)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=6, pady=6)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_select_subject())

        btns = ttk.Frame(left)
        btns.pack(fill="x", padx=6, pady=(0, 8))
        ttk.Button(btns, text="扫描数据目录", command=self.scan_data).pack(
            side="left", padx=3)
        ttk.Button(btns, text="预览序列", command=self.on_select_subject).pack(
            side="left", padx=3)
        ttk.Button(btns, text="转换为 NIfTI", command=self.on_convert).pack(
            side="left", padx=3)

        right = ttk.LabelFrame(f, text="序列信息与预览")
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.fig_import = Figure(figsize=(6.4, 4.4))
        self.canvas_import = FigureCanvasTkAgg(self.fig_import, master=right)
        self.canvas_import.get_tk_widget().pack(fill="both", expand=True,
                                                padx=4, pady=4)
        self.txt_meta = tk.Text(right, height=11, font=("Consolas", 9))
        self.txt_meta.pack(fill="x", padx=4, pady=(0, 6))

    def scan_data(self, silent: bool = False):
        self.subjects = config.list_subjects()
        self.tree.delete(*self.tree.get_children())
        for s in self.subjects:
            self.tree.insert("", "end", iid=s["label"],
                             values=(s["group"], s["subject"], s["n_fun"],
                                     s["n_t1"]))
        if not self.subjects:
            self.status("未找到数据 — 请把 DICOM 放到 data/data/<组名>/{FunRaw,T1Raw}/<被试>/")
            if not silent:
                messagebox.showwarning("未找到数据",
                                       f"在 {config.DATA_DIR} 下没有找到符合结构的数据。")
            return
        first = self.subjects[0]["label"]
        self.tree.selection_set(first)
        self.tree.focus(first)
        self.status(f"扫描完成: 共 {len(self.subjects)} 名被试")
        self.on_select_subject()

    def _current_subject(self):
        sel = self.tree.selection()
        if not sel:
            return None
        label = sel[0]
        for s in self.subjects:
            if s["label"] == label:
                return s
        return None

    def on_select_subject(self):
        s = self._current_subject()
        if s is None:
            return
        try:
            meta = io_dicom.probe_series(s["fun_dir"])
            t1meta = io_dicom.probe_series(s["t1_dir"]) if s.get("t1_dir") else None
        except Exception as exc:  # noqa: BLE001
            self.txt_meta.delete("1.0", "end")
            self.txt_meta.insert("1.0", f"读取失败: {exc}")
            return
        txt = ["=" * 60, "【功能像 FunRaw】", meta.as_text()]
        if t1meta:
            txt += ["", "=" * 60, "【结构像 T1Raw】", t1meta.as_text()]
        self.txt_meta.delete("1.0", "end")
        self.txt_meta.insert("1.0", "\n".join(txt))

        # 画一张原始 MOSAIC
        try:
            ds = io_dicom.pydicom.dcmread(str(next(Path(s["fun_dir"]).glob("*"))),
                                          force=True)
            px = ds.pixel_array.astype(np.float32)
            self.fig_import.clear()
            ax = self.fig_import.add_subplot(111)
            ax.imshow(px, cmap="gray")
            ax.set_title(f"{s['subject']} — 原始 DICOM(MOSAIC {meta.shape})")
            ax.axis("off")
            self.canvas_import.draw()
        except Exception:
            pass

    def on_convert(self):
        s = self._current_subject()
        if s is None:
            return
        out = config.NII_DIR / f"{s['group']}_{s['subject']}_epi4d.nii.gz"
        self._start_worker(self._job_convert, s, out)

    def _job_convert(self, s, out):
        self._log("[转换] 读取 DICOM ...")
        data, aff, meta = io_dicom.read_dicom_series(
            s["fun_dir"], verbose=False)
        imgutils.save_nifti(data, aff, out, zooms=meta.zooms + (meta.tr,))
        self._log(f"[转换] 已保存 {out}  形状 {data.shape}")
        self._queue(("log", f"[转换] 完成: {Path(out).name}"))
        self._queue(("status", "NIfTI 转换完成"))

    # ----------------------------------------------------------- ② 预处理
    def _build_tab_preprocess(self):
        f = self.tab_pre
        left = ttk.LabelFrame(f, text="预处理参数")
        left.pack(side="left", fill="y", padx=8, pady=8)

        self.v_discard = tk.IntVar(value=self.cfg.n_discard)
        self.v_stc = tk.BooleanVar(value=self.cfg.slice_timing)
        self.v_order = tk.StringVar(value=self.cfg.slice_order)
        self.v_realign = tk.BooleanVar(value=self.cfg.realign)
        self.v_voxel = tk.DoubleVar(value=self.cfg.norm_voxel_mm)
        self.v_fwhm = tk.DoubleVar(value=self.cfg.fwhm)
        self.v_bp_low = tk.DoubleVar(value=self.cfg.bandpass[0] if self.cfg.bandpass else 0.01)
        self.v_bp_high = tk.DoubleVar(value=self.cfg.bandpass[1] if self.cfg.bandpass else 0.08)
        self.v_bp_on = tk.BooleanVar(value=bool(self.cfg.bandpass))
        self.v_compcor = tk.BooleanVar(value=self.cfg.nuisance_compcor)
        self.v_ncomp = tk.IntVar(value=self.cfg.n_compcor)
        self.v_fd = tk.DoubleVar(value=self.cfg.fd_threshold)

        def row(parent, label, widget, hint=""):
            r = ttk.Frame(parent)
            r.pack(fill="x", padx=6, pady=3)
            ttk.Label(r, text=label, width=17, anchor="w").pack(side="left")
            widget.pack(side="left", fill="x", expand=True)
            if hint:
                ttk.Label(r, text=hint, foreground="#777",
                          font=("Microsoft YaHei", 8)).pack(side="left", padx=4)
            return r

        row(left, "丢弃初始帧数", ttk.Spinbox(left, from_=0, to=50, width=8,
                                        textvariable=self.v_discard))
        row(left, "层时间校正", ttk.Checkbutton(left, text="启用",
                                          variable=self.v_stc))
        row(left, "层采集顺序", ttk.Combobox(left, textvariable=self.v_order,
                                      values=["ascending", "descending",
                                              "interleaved"], width=14,
                                      state="readonly"))
        row(left, "头动校正", ttk.Checkbutton(left, text="启用",
                                        variable=self.v_realign))
        row(left, "标准化体素(mm)", ttk.Spinbox(left, from_=1.5, to=6.0,
                                          increment=0.5, width=8,
                                          textvariable=self.v_voxel))
        row(left, "平滑 FWHM(mm)", ttk.Spinbox(left, from_=0, to=16,
                                          increment=1, width=8,
                                          textvariable=self.v_fwhm))
        row(left, "带通滤波", ttk.Checkbutton(left, text="启用",
                                        variable=self.v_bp_on))
        bp = ttk.Frame(left)
        bp.pack(fill="x", padx=6, pady=3)
        ttk.Label(bp, text="通带(Hz)", width=17, anchor="w").pack(side="left")
        ttk.Entry(bp, textvariable=self.v_bp_low, width=7).pack(side="left")
        ttk.Label(bp, text=" – ").pack(side="left")
        ttk.Entry(bp, textvariable=self.v_bp_high, width=7).pack(side="left")
        row(left, "aCompCor", ttk.Checkbutton(left, text="启用",
                                         variable=self.v_compcor))
        row(left, "主成分个数", ttk.Spinbox(left, from_=1, to=10, width=8,
                                      textvariable=self.v_ncomp))
        row(left, "FD 剔除阈值(mm)", ttk.Spinbox(left, from_=0, to=1,
                                          increment=0.1, width=8,
                                          textvariable=self.v_fd),
            "0=不剔除")

        run = ttk.Frame(left)
        run.pack(fill="x", padx=6, pady=(14, 6))
        self.btn_run = ttk.Button(run, text="▶  开始处理", command=self.on_run_pipeline)
        self.btn_run.pack(side="left", padx=3)
        ttk.Button(run, text="恢复默认",
                   command=self.reset_params).pack(side="left", padx=3)

        right = ttk.LabelFrame(f, text="运行状态")
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        pf = ttk.Frame(right)
        pf.pack(fill="x", padx=8, pady=8)
        self.pb = ttk.Progressbar(pf, mode="determinate", maximum=100)
        self.pb.pack(fill="x")
        self.pb_txt = ttk.Label(pf, text="等待开始", foreground="#555")
        self.pb_txt.pack(anchor="w", pady=3)
        self.txt_log = tk.Text(right, font=("Consolas", 9), bg="#1e1e1e",
                               fg="#d4d4d4", insertbackground="white")
        self.txt_log.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.txt_log.tag_config("err", foreground="#f48771")
        self.txt_log.tag_config("ok", foreground="#89d185")

    def reset_params(self):
        self.cfg = config.PipelineConfig()
        self.v_discard.set(self.cfg.n_discard)
        self.v_stc.set(self.cfg.slice_timing)
        self.v_order.set(self.cfg.slice_order)
        self.v_realign.set(self.cfg.realign)
        self.v_voxel.set(self.cfg.norm_voxel_mm)
        self.v_fwhm.set(self.cfg.fwhm)
        self.v_bp_on.set(bool(self.cfg.bandpass))
        self.v_compcor.set(self.cfg.nuisance_compcor)
        self.v_ncomp.set(self.cfg.n_compcor)
        self.v_fd.set(self.cfg.fd_threshold)
        self.status("参数已恢复默认")

    def _collect_cfg(self) -> config.PipelineConfig:
        """把界面参数写回配置对象。"""
        c = self.cfg
        c.n_discard = int(self.v_discard.get())
        c.slice_timing = bool(self.v_stc.get())
        c.slice_order = self.v_order.get()
        c.realign = bool(self.v_realign.get())
        c.norm_voxel_mm = float(self.v_voxel.get())
        c.fwhm = float(self.v_fwhm.get())
        c.bandpass = (float(self.v_bp_low.get()), float(self.v_bp_high.get())) \
            if self.v_bp_on.get() else None
        c.nuisance_compcor = bool(self.v_compcor.get())
        c.n_compcor = int(self.v_ncomp.get())
        c.fd_threshold = float(self.v_fd.get())
        # 网络参数(③ 页)
        if hasattr(self, "v_nodeset"):
            c.atlas_node_set = self.v_nodeset.get()
            c.conn_metric = self.v_metric.get()
            c.thresh_method = "proportional" if self.v_thrmode.get().startswith("密度") \
                else "absolute"
            c.thresh_value = float(self.v_thrval.get())
            c.use_abs = bool(self.v_abs.get())
            c.fisher_z = bool(self.v_fisher.get())
        return c

    def on_run_pipeline(self):
        if self._busy:
            messagebox.showinfo("提示", "已有任务在运行, 请稍候")
            return
        subs = self.subjects
        sel = self.tree.selection()
        if sel:
            target = [s for s in self.subjects if s["label"] == sel[0]]
            if target and messagebox.askyesno(
                    "范围", f"只处理选中的被试 {target[0]['label']}?\n"
                            "选「否」则处理全部被试。"):
                subs = target
        if not subs:
            messagebox.showwarning("无数据", "请先扫描数据目录")
            return
        cfg = self._collect_cfg()
        self.txt_log.delete("1.0", "end")
        self.nb.select(self.tab_pre)
        self._start_worker(self._job_pipeline, subs, cfg)

    def _job_pipeline(self, subs, cfg):
        self._log(f"开始处理 {len(subs)} 名被试")
        self._log("参数: " + cfg.describe())
        pipe = pipeline.Pipeline(
            cfg,
            progress=lambda f, m="": self._queue(("progress", (f, m))),
            log=lambda m: self._queue(("log", m)))
        self.pipe = pipe
        ga = pipe.run(subs, use_cache=True, save=True, make_figures=True)
        self.results = pipe.results
        self.group = ga
        self._queue(("done", "处理完成"))
        self._queue(("refresh_view", None))

    # --------------------------------------------------------- ③ 脑网络
    def _build_tab_network(self):
        f = self.tab_net
        left = ttk.LabelFrame(f, text="网络参数")
        left.pack(side="left", fill="y", padx=8, pady=8)
        self.v_nodeset = tk.StringVar(value=self.cfg.atlas_node_set)
        self.v_metric = tk.StringVar(value=self.cfg.conn_metric)
        self.v_thrmode = tk.StringVar(value="按密度(推荐)")
        self.v_thrval = tk.DoubleVar(value=self.cfg.thresh_value)
        self.v_abs = tk.BooleanVar(value=self.cfg.use_abs)
        self.v_fisher = tk.BooleanVar(value=self.cfg.fisher_z)
        self.v_perm = tk.IntVar(value=self.cfg.n_perm)

        def row(label, widget):
            r = ttk.Frame(left)
            r.pack(fill="x", padx=6, pady=4)
            ttk.Label(r, text=label, width=17, anchor="w").pack(side="left")
            widget.pack(side="left", fill="x", expand=True)

        row("图谱节点集", ttk.Combobox(left, textvariable=self.v_nodeset,
                                  values=["AAL3_166", "cerebral"], width=14,
                                  state="readonly"))
        row("连接度量", ttk.Combobox(left, textvariable=self.v_metric,
                                 values=["pearson", "spearman", "partial"],
                                 width=14, state="readonly"))
        row("阈值方式", ttk.Combobox(left, textvariable=self.v_thrmode,
                                 values=["按密度(推荐)", "按相关系数"],
                                 width=14, state="readonly"))
        row("阈值", ttk.Spinbox(left, from_=0.01, to=0.9, increment=0.05,
                              width=8, textvariable=self.v_thrval))
        row("阈值用 |r|", ttk.Checkbutton(left, text="启用",
                                     variable=self.v_abs))
        row("Fisher-z", ttk.Checkbutton(left, text="启用",
                                   variable=self.v_fisher))
        row("置换次数", ttk.Spinbox(left, from_=0, to=5000, increment=100,
                                width=8, textvariable=self.v_perm))

        run = ttk.Frame(left)
        run.pack(fill="x", padx=6, pady=(16, 6))
        ttk.Button(run, text="▶  构建脑网络",
                   command=self.on_build_network).pack(side="left", padx=3)
        ttk.Button(run, text="导出图片",
                   command=self.on_export_figures).pack(side="left", padx=3)

        right = ttk.LabelFrame(f, text="网络构建结果")
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.fig_net = Figure(figsize=(6.6, 5.0))
        self.canvas_net = FigureCanvasTkAgg(self.fig_net, master=right)
        self.canvas_net.get_tk_widget().pack(fill="both", expand=True, padx=4,
                                             pady=4)
        self.txt_net = tk.Text(right, height=8, font=("Consolas", 9))
        self.txt_net.pack(fill="x", padx=4, pady=(0, 6))

    def on_build_network(self):
        if not self.results:
            messagebox.showinfo("提示", "请先在「数据预处理」页完成处理")
            return
        cfg = self._collect_cfg()
        self.pipe = self.pipe or pipeline.Pipeline(cfg)
        self._start_worker(self._job_build, cfg)

    def _job_build(self, cfg):
        self._log("[网络] 重新计算功能连接与图论指标 ...")
        self.pipe.cfg = cfg
        for label, r in self.results.items():
            if r.series_clean is None:
                continue
            kept = r.kept if r.kept is not None else np.ones(
                r.series_clean.shape[0], bool)
            net = self.pipe.build_network(r.series_clean[kept], r.roi_names, label)
            r.R, r.Z, r.A = net.R, net.Z, net.A
            r.thr_info, r.glob = net.thr_info, net.glob
            r.nodal, r.communities = net.nodal, net.communities
            self._log(f"[网络] {label}: 密度 {net.thr_info.get('density', 0):.3f}, "
                      f"阈值 {net.thr_info.get('threshold', 0):.3f}")
        self.group = self.pipe.analyze()
        self.pipe.make_figures(self.group)
        self._queue(("log", "[网络] 完成"))
        self._queue(("refresh_view", None))
        self._queue(("status", "脑网络构建完成"))

    def on_export_figures(self):
        if self.group is None:
            messagebox.showinfo("提示", "还没有可导出的结果")
            return
        self._start_worker(self._job_export)

    def _job_export(self):
        self._log("[导出] 重新生成全部图表 ...")
        figs = self.pipe.make_figures(self.group) if self.pipe else []
        self._log(f"[导出] 生成 {len(figs)} 张图 -> {config.FIG_DIR}")
        self._queue(("status", "图表已导出"))

    # ----------------------------------------------------------- ④ 结果呈现
    def _build_tab_view(self):
        f = self.tab_view
        top = ttk.Frame(f)
        top.pack(fill="x", padx=8, pady=(8, 0))
        ttk.Label(top, text="被试:").pack(side="left")
        self.v_viewsub = tk.StringVar()
        self.cb_sub = ttk.Combobox(top, textvariable=self.v_viewsub, width=30,
                                   state="readonly")
        self.cb_sub.pack(side="left", padx=4)
        self.cb_sub.bind("<<ComboboxSelected>>", lambda e: self.refresh_view())
        ttk.Label(top, text="   图类型:").pack(side="left")
        self.v_figkind = tk.StringVar(value="功能连接矩阵")
        self.cb_fig = ttk.Combobox(top, textvariable=self.v_figkind, width=18,
                                   state="readonly",
                                   values=["功能连接矩阵", "环形连接图", "玻璃脑网络",
                                           "网络拓扑图", "枢纽脑区", "节点指标",
                                           "社团结构", "分半信度",
                                           "标准化质控", "头动曲线",
                                           "时间序列质控", "组间差值矩阵",
                                           "全局指标对比", "密度敏感性"])
        self.cb_fig.pack(side="left", padx=4)
        self.cb_fig.bind("<<ComboboxSelected>>", lambda e: self.refresh_view())
        ttk.Button(top, text="刷新", command=self.refresh_view).pack(side="left",
                                                                    padx=4)
        ttk.Button(top, text="另存为 PNG", command=self.save_current_fig).pack(
            side="left", padx=4)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, padx=8, pady=6)
        self.fig_view = Figure(figsize=(9.2, 6.2))
        self.canvas_view = FigureCanvasTkAgg(self.fig_view, master=body)
        self.canvas_view.get_tk_widget().pack(side="left", fill="both",
                                              expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas_view, body,
                                       pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")

        side = ttk.LabelFrame(body, text="全局图论指标")
        side.pack(side="right", fill="y", padx=(8, 0))
        cols = ("指标", "数值")
        self.tbl = ttk.Treeview(side, columns=cols, show="headings", height=18)
        self.tbl.heading("指标", text="指标")
        self.tbl.heading("数值", text="数值")
        self.tbl.column("指标", width=130, anchor="w")
        self.tbl.column("数值", width=90, anchor="e")
        self.tbl.pack(fill="y", expand=True, padx=4, pady=4)
        self.lbl_info = ttk.Label(side, text="", foreground="#555",
                                  wraplength=230, justify="left")
        self.lbl_info.pack(fill="x", padx=4, pady=4)

    def _refresh_subject_box(self):
        labels = list(self.results)
        self.cb_sub["values"] = labels
        if labels and self.v_viewsub.get() not in labels:
            self.v_viewsub.set(labels[0])

    def refresh_view(self):
        self._refresh_subject_box()
        label = self.v_viewsub.get()
        r = self.results.get(label)
        kind = self.v_figkind.get()
        self.fig_view.clear()
        if r is None:
            ax = self.fig_view.add_subplot(111)
            ax.text(0.5, 0.5, "还没有结果\n请先运行「数据预处理」",
                    ha="center", va="center", fontsize=13, color="#888")
            ax.axis("off")
            self.canvas_view.draw()
            return
        ax = self.fig_view.add_subplot(111)
        try:
            self._draw_kind(ax, r, kind)
        except Exception as exc:  # noqa: BLE001
            ax.clear()
            ax.text(0.5, 0.5, f"绘图失败: {exc}", ha="center", va="center",
                    fontsize=11, color="#c00")
            ax.axis("off")
        self.canvas_view.draw()
        self._fill_table(r)
        self.status(f"显示 {label} — {kind}")

    def _draw_kind(self, ax, r, kind):
        ax.axis("off")
        if kind == "功能连接矩阵":
            idx = visualize._lobe_order(r.roi_names)
            vmax = float(np.percentile(np.abs(r.R), 99))
            im = ax.imshow(r.R[np.ix_(idx, idx)], cmap=visualize.CMAP_DIV,
                           vmin=-vmax, vmax=vmax, interpolation="nearest")
            self.fig_view.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                                   label="Pearson r")
            ax.set_title(f"功能连接矩阵 — {r.label}({len(r.roi_ids)} 区)")
            ax.set_xticks([]); ax.set_yticks([])
        elif kind == "环形连接图":
            tmp = visualize.plot_circular(r.A, r.Z, r.roi_names, path=None)
            del tmp
            self.fig_view.clear()
            ax2 = self.fig_view.add_subplot(111)
            self._circular_in(ax2, r)
        elif kind == "玻璃脑网络":
            cents = self.pipe._centroids(r) if self.pipe else None
            if cents is None:
                raise RuntimeError("缺少质心信息")
            tmpl = template.load_template()
            bg = imgutils.resample_to_grid(tmpl.t1, tmpl.affine, r.grid.shape,
                                           r.grid.affine, order=1) \
                if tmpl is not None else None
            self.fig_view.clear()
            self._glass_in(self.fig_view.add_subplot(111), r, cents, bg)
        elif kind == "网络拓扑图":
            self.fig_view.clear()
            visualize.plot_graph(r.A, r.Z, r.roi_names, path=None)
            tmp = visualize.plot_graph  # 重新绘制到内嵌画布
            self._graph_in(self.fig_view.add_subplot(111), r)
        elif kind == "枢纽脑区":
            v = (np.abs(r.Z) * r.A).sum(axis=1)
            order = np.argsort(-v)[:20]
            y = np.arange(len(order))[::-1]
            ax.barh(y, v[order], color=ACCENT, alpha=0.9)
            ax.set_yticks(y)
            ax.set_yticklabels([r.roi_names[i] for i in order], fontsize=7)
            ax.set_xlabel("节点强度 Σz")
            ax.set_title("枢纽脑区排名(前 20)")
            ax.axis("on")
        elif kind == "节点指标":
            v = np.asarray(r.nodal["degree"], float)
            order = np.argsort(-v)[:18]
            y = np.arange(len(order))[::-1]
            ax.barh(y, v[order], color="#7FB069", alpha=0.9)
            ax.set_yticks(y)
            ax.set_yticklabels([r.roi_names[i] for i in order], fontsize=7)
            ax.set_title("节点度排名(前 18)")
            ax.axis("on")
        elif kind == "社团结构":
            if not r.communities:
                raise RuntimeError("没有社团结构")
            order = [i for g in r.communities for i in g]
            order += [i for i in range(r.R.shape[0]) if i not in order]
            vmax = float(np.percentile(np.abs(r.R), 99))
            im = ax.imshow(r.R[np.ix_(order, order)], cmap=visualize.CMAP_DIV,
                           vmin=-vmax, vmax=vmax)
            self.fig_view.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            b = 0
            for g in r.communities:
                e = b + len(g)
                ax.add_patch(plt_rect(b, b, e - b, e - b))
                b = e
            ax.set_title(f"社团结构(模块度 Q={r.glob.get('modularity', 0):.3f})")
            ax.set_xticks([]); ax.set_yticks([])
        elif kind == "分半信度":
            rel = r.reliability or {}
            arr = np.asarray(rel.get("all_r", []), float)
            if arr.size == 0:
                raise RuntimeError("没有信度数据")
            ax.hist(arr, bins=10, color=ACCENT, alpha=0.85)
            ax.axvline(rel.get("mean_r", np.nan), color="#d1495b",
                       label=f"均值 {rel.get('mean_r', 0):.3f}")
            ax.axvline(rel.get("null_r", np.nan), color="#888", ls="--",
                       label=f"基线 {rel.get('null_r', 0):.3f}")
            ax.legend()
            ax.set_title("分半信度")
            ax.axis("on")
        elif kind == "标准化质控":
            labs, _, _ = template.resample_aal_to(r.grid, self.cfg.atlas_node_set)
            z = int(r.grid.shape[2] * 0.55)
            ax.imshow(visualize._norm_img(r.epi_mni_mean[:, :, z]).T,
                      cmap="gray", origin="lower")
            ax.contour(labs[:, :, z].T, levels=np.arange(2, 171, 10),
                       colors="#ff4d4d", linewidths=0.4, alpha=0.85)
            ax.set_title(f"标准化后的 EPI + AAL 轮廓 (z 切片 {z})")
            ax.axis("off")
        elif kind == "头动曲线":
            ax.clear()
            t = np.arange(len(r.fd)) * (r.meta.tr if r.meta else 3)
            ax.plot(t, r.fd, color="#333", lw=1.2)
            ax.axhline(0.5, color="#d1495b", ls="--", lw=1)
            ax.set_xlabel("时间 (s)"); ax.set_ylabel("FD (mm)")
            ax.set_title(f"帧位移(FD) 均值 {np.mean(r.fd):.3f} mm")
            ax.axis("on")
        elif kind == "时间序列质控":
            ax.clear()
            idx = np.linspace(0, r.series_clean.shape[1] - 1, 5).astype(int)
            t = np.arange(r.series_clean.shape[0]) * (r.meta.tr if r.meta else 3)
            for j, i in enumerate(idx):
                raw = visualize._z(r.series_raw[:, i])
                cln = visualize._z(r.series_clean[:, i])
                ax.plot(t, raw + j * 4, color="#999", lw=0.8)
                ax.plot(t, cln + j * 4, color=ACCENT, lw=0.8)
                ax.text(t[-1], j * 4, r.roi_names[i][:12], fontsize=6,
                        va="center")
            ax.set_yticks([])
            ax.set_xlabel("时间 (s)")
            ax.set_title("ROI 时间序列(灰=原始, 蓝=去噪+带通)")
            ax.axis("on")
        elif kind == "组间差值矩阵":
            ga = self.group or (self.pipe.analyze() if self.pipe else None)
            if ga is None or ga.diff is None:
                raise RuntimeError("需要处理两名以上不同组被试")
            v = float(np.percentile(np.abs(ga.diff), 99))
            im = ax.imshow(ga.diff, cmap=visualize.CMAP_DIV, vmin=-v, vmax=v)
            self.fig_view.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                                   label="Δr")
            ax.set_title("组间功能连接差值矩阵")
            ax.set_xticks([]); ax.set_yticks([])
        elif kind == "全局指标对比":
            ax.clear(); ax.axis("on")
            ga = self.group
            if ga is None:
                raise RuntimeError("还没有组间分析结果")
            keys = ["clustering", "path_length", "global_efficiency",
                    "local_efficiency", "modularity", "sigma"]
            labels = ["C", "L", "E_glob", "E_loc", "Q", "σ"]
            groups = list(self.results.keys())
            x = np.arange(len(keys))
            w = 0.8 / max(len(groups), 1)
            for gi, lab in enumerate(groups):
                vals = [self.results[lab].glob.get(k, np.nan) for k in keys]
                ax.bar(x + gi * w - 0.4 + w / 2, vals, width=w,
                       label=lab, color=visualize.PALETTE.get(gi + 1))
            ax.set_xticks(x); ax.set_xticklabels(labels)
            ax.legend(fontsize=7)
            ax.set_title("全局图论指标对比")
        elif kind == "密度敏感性":
            ax.clear(); ax.axis("on")
            for gi, (lab, rr) in enumerate(self.results.items()):
                if not rr.density_curve:
                    continue
                d = [row["density"] for row in rr.density_curve]
                v = [row.get("clustering", np.nan) for row in rr.density_curve]
                ax.plot(d, v, "o-", ms=3, label=f"{lab} C",
                        color=visualize.PALETTE.get(gi + 1))
                v2 = [row.get("path_length", np.nan) for row in rr.density_curve]
                ax.plot(d, v2, "s--", ms=3, label=f"{lab} L",
                        color=visualize.PALETTE.get(gi + 1), alpha=0.6)
            ax.set_xlabel("网络密度"); ax.set_ylabel("指标值")
            ax.legend(fontsize=6)
            ax.set_title("阈值敏感性:C 与 L 随密度的变化")
        else:
            raise RuntimeError(f"未知图类型: {kind}")

    # -- 内嵌绘图辅助 ---------------------------------------------------
    def _circular_in(self, ax, r):
        from matplotlib.patches import Wedge, Circle
        n = r.A.shape[0]
        order = visualize._lobe_order(r.roi_names)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pos = {orig: (np.cos(ang[k]), np.sin(ang[k])) for k, orig in enumerate(order)}
        iu = np.triu_indices(n, 1)
        w = np.abs(r.Z[iu]) * r.A[iu]
        sel = np.argsort(-w)[:260]
        wmax = max(w[sel[0]], 1e-9) if len(sel) else 1.0
        for k in sel:
            if w[k] <= 0:
                continue
            p1 = np.array(pos[iu[0][k]]); p2 = np.array(pos[iu[1][k]])
            ctrl = (p1 + p2) * 0.28
            t = np.linspace(0, 1, 30)
            cur = ((1 - t) ** 2)[:, None] * p1 + 2 * (1 - t)[:, None] * t[:, None] * ctrl \
                + (t ** 2)[:, None] * p2
            ax.plot(cur[:, 0], cur[:, 1], lw=0.3 + 1.4 * w[k] / wmax,
                    color="#e0603f", alpha=0.12 + 0.5 * w[k] / wmax)
        lobes = visualize._lobe_of([r.roi_names[i] for i in order])
        cols = {0: "#2E86AB", 1: "#7FB069", 2: "#EFA00B", 3: "#9B5DE5",
                4: "#8d6e63", 5: "#999"}
        for k, orig in enumerate(order):
            th = ang[k]
            ax.add_patch(Wedge((0, 0), 1.10, np.degrees(th) - 360 / n * 0.42,
                               np.degrees(th) + 360 / n * 0.42, width=0.055,
                               facecolor=cols.get(int(lobes[k]), "#999"),
                               edgecolor="none"))
            if k % max(1, n // 26) == 0:
                rot = np.degrees(th)
                ax.text(1.18 * np.cos(th), 1.18 * np.sin(th),
                        r.roi_names[orig][:12], fontsize=5.4, rotation=rot,
                        rotation_mode="anchor",
                        ha="left" if -90 < rot < 90 else "right", va="center")
        ax.add_patch(Circle((0, 0), 1.16, fill=False, lw=0.5, color="#ddd"))
        ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"环形连接图 — {r.label}")

    def _glass_in(self, ax, r, cents, bg):
        n = r.A.shape[0]
        iu = np.triu_indices(n, 1)
        w = np.abs(r.Z[iu]) * r.A[iu]
        sel = np.argsort(-w)[:300]
        strength = (np.abs(r.Z) * r.A).sum(axis=1)
        smax = max(float(strength.max()), 1e-9)
        a, b = 0, 1
        aff = r.grid.affine
        ext = [(aff[i, 3] - abs(aff[i, i]) / 2,
                aff[i, 3] + abs(aff[i, i]) * (bg.shape[i] - 0.5)) for i in range(3)]
        if bg is not None:
            ax.imshow(visualize._norm_img(bg.max(axis=2)).T, cmap="gray",
                      alpha=0.42, origin="lower",
                      extent=[ext[0][0], ext[0][1], ext[1][0], ext[1][1]])
        wmax = max(w[sel[0]], 1e-9) if len(sel) else 1.0
        for k in sel:
            if w[k] <= 0:
                continue
            ax.plot([cents[iu[0][k], a], cents[iu[1][k], a]],
                    [cents[iu[0][k], b], cents[iu[1][k], b]],
                    color="#e0603f", lw=0.1 + 1.2 * w[k] / wmax,
                    alpha=0.08 + 0.45 * w[k] / wmax)
        sc = ax.scatter(cents[:, a], cents[:, b], s=6 + 46 * strength / smax,
                        c=strength, cmap="viridis", vmin=0, vmax=smax,
                        edgecolors="white", linewidths=0.3)
        self.fig_view.colorbar(sc, ax=ax, fraction=0.03, pad=0.01,
                               label="节点强度")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        ax.set_title(f"玻璃脑视图(轴位投影)— {r.label}")
        ax.set_aspect("equal"); ax.grid(alpha=0.15)

    def _graph_in(self, ax, r):
        import networkx as nx
        n = r.A.shape[0]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        iu = np.triu_indices(n, 1)
        w = np.abs(r.Z[iu]) * r.A[iu]
        sel = np.argsort(-w)[:200]
        for k in sel:
            if w[k] > 0:
                G.add_edge(int(iu[0][k]), int(iu[1][k]), weight=float(w[k]))
        pos = nx.spring_layout(G, seed=3, weight="weight", iterations=80)
        try:
            comms = list(nx.community.greedy_modularity_communities(
                G, weight="weight"))
        except Exception:
            comms = [set(range(n))]
        color = np.zeros(n, int)
        for ci, c in enumerate(comms):
            for v in c:
                color[v] = ci
        strength = (np.abs(r.Z) * r.A).sum(axis=1)
        wmax = max(w[sel[0]], 1e-9) if len(sel) else 1.0
        for u, v, d in G.edges(data=True):
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color="#ccc", lw=0.15 + 1.1 * d["weight"] / wmax, alpha=0.6)
        ax.scatter([pos[i][0] for i in range(n)], [pos[i][1] for i in range(n)],
                   s=8 + 40 * strength / max(strength.max(), 1e-9),
                   c=[visualize.PALETTE.get(int(c) + 1, "#888") for c in color],
                   edgecolors="white", linewidths=0.4)
        ax.axis("off")
        ax.set_title(f"网络拓扑(弹簧布局)— {r.label}")

    def _fill_table(self, r):
        for i in self.tbl.get_children():
            self.tbl.delete(i)
        names = [("节点数", "n_nodes"), ("连边数", "n_edges"), ("网络密度", "density"),
                 ("平均度", "mean_degree"), ("平均强度", "mean_strength"),
                 ("聚类系数 C", "clustering"), ("传递性", "transitivity"),
                 ("特征路径长度 L", "path_length"), ("全局效率", "global_efficiency"),
                 ("局部效率", "local_efficiency"), ("模块度 Q", "modularity"),
                 ("社团数", "n_modules"), ("小世界性 σ", "sigma"),
                 ("γ (C/C_rand)", "gamma"), ("λ (L/L_rand)", "lambda"),
                 ("同配性", "assortativity")]
        for lab, key in names:
            v = r.glob.get(key, None)
            if v is None:
                continue
            s = f"{v:.4g}" if isinstance(v, (int, float, np.floating)) else str(v)
            self.tbl.insert("", "end", values=(lab, s))
        self.lbl_info.config(
            text=f"{r.label}\nROI {len(r.roi_ids)}\n阈值 {r.thr_info.get('threshold', 0):.3f}"
                 f"\n密度 {r.thr_info.get('density', 0):.3f}\n"
                 f"分半信度 {r.reliability.get('mean_r', float('nan')):.3f}\n"
                 f"标准化 NCC {r.norm_score:.3f}")

    def save_current_fig(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG 图片", "*.png"),
                                                ("PDF", "*.pdf")],
            initialdir=str(config.FIG_DIR))
        if path:
            self.fig_view.savefig(path, dpi=200, bbox_inches="tight")
            self.status(f"已保存 {path}")

    # ------------------------------------------------------------ 线程与队列
    def _start_worker(self, fn, *args):
        if self._busy:
            messagebox.showinfo("提示", "已有任务在运行")
            return
        self._busy = True
        self.pb["value"] = 0
        self.pb_txt.config(text="正在运行 ...")
        self.btn_run.state(["disabled"])
        self.worker = threading.Thread(target=self._wrap, args=(fn, *args),
                                       daemon=True)
        self.worker.start()

    def _wrap(self, fn, *args):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001
            self._queue(("log", f"[异常] {exc}"))
            self._queue(("log", traceback.format_exc()))
        finally:
            self._queue(("idle", None))

    def _queue(self, item):
        self.q.put(item)

    def _log(self, msg: str):
        self._queue(("log", msg))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    ts = time.strftime("%H:%M:%S")
                    self.txt_log.insert("end", f"[{ts}] {payload}\n")
                    self.txt_log.see("end")
                    if "[错误]" in payload or "[异常]" in payload:
                        self.txt_log.tag_add("err", "end-2l", "end-1l")
                elif kind == "progress":
                    frac, msg = payload
                    self.pb["value"] = frac * 100
                    self.pb_txt.config(text=f"{frac * 100:.1f}%  {msg}")
                elif kind == "status":
                    self.status(payload)
                elif kind == "done":
                    self.status(payload)
                    self.pb["value"] = 100
                    self.pb_txt.config(text="完成")
                    self.nb.select(self.tab_view)
                elif kind == "refresh_view":
                    self.refresh_view()
                elif kind == "idle":
                    self._busy = False
                    self.btn_run.state(["!disabled"])
                    if self.pb["value"] < 100:
                        self.pb_txt.config(text="已结束")
        except queue.Empty:
            pass
        self.after(120, self._poll_queue)


def plt_rect(x, y, w, h, **kw):
    from matplotlib.patches import Rectangle
    return Rectangle((x - .5, y - .5), w, h, fill=False, edgecolor="#222",
                     lw=0.9, **kw)


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
