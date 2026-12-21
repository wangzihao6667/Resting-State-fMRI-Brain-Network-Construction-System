"""全部统计图表.

风格统一由 :func:`setup_style` 设置(中文字体 + 抗锯齿 + 无多余网格), 供
GUI 内嵌显示、报告插图和答辩 PPT 复用。

图类型
------
* ``plot_dicom_qc``        —— DICOM 拼图样例与序列参数
* ``plot_motion``          —— 头动参数 / 帧位移 / 剔除标记
* ``plot_norm_qc``         —— 标准化后的 EPI 叠加 AAL 分区轮廓
* ``plot_corr_matrix``     —— 功能连接矩阵热图(可选按模块排序)
* ``plot_difference``      —— 两组差值矩阵
* ``plot_glass_brain``     —— 玻璃脑(3 向最大密度投影 + 节点 + 连边)
* ``plot_graph``           —— 弹簧布局的网络拓扑图
* ``plot_circular``        —— 环形连接图(connectogram)
* ``plot_metrics``         —— 全局图论指标柱状图
* ``plot_density_curve``   —— 指标随网络密度的变化
* ``plot_hubs``            —— 枢纽节点排序
* ``plot_series_qc``       —— ROI 时间序列回归前后对比 + 功率谱
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge, Circle

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
             "Source Han Sans SC", "DejaVu Sans"]

#: 项目配色(用于多组对比)
PALETTE = {"control": "#2E86AB", "patient": "#D1495B",
           1: "#2E86AB", 2: "#D1495B", 3: "#7FB069", 4: "#EFA00B"}


def setup_style(dpi: int = 130):
    """统一设置 matplotlib 样式。"""
    plt.rcParams.update({
        "font.sans-serif": CJK_FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
    })


#: 功能连接矩阵用的发散色图(蓝-白-红)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "conn", ["#1b3b6f", "#4a86c5", "#d6e4f0", "#ffffff",
             "#f7d2cd", "#de6a5e", "#a01d2b"])
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "warm", ["#f7f7f7", "#fdca8a", "#f08c4a", "#c94f3d", "#7a1f2b"])


def _norm_img(d, lo=1.0, hi=99.5):
    d = np.asarray(d, np.float32)
    a, b = np.percentile(d, lo), np.percentile(d, hi)
    return np.clip((d - a) / max(b - a, 1e-6), 0, 1)


def _save(fig, path):
    if path is None:
        return None
    fig.savefig(str(path))
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------
# 数据导入 / 预处理质控
# --------------------------------------------------------------------------
def plot_dicom_qc(mosaic: np.ndarray, meta, path=None):
    """展示一张 MOSAIC 原始图像与序列参数。"""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6),
                             gridspec_kw={"width_ratios": [1.05, 1]})
    axes[0].imshow(mosaic, cmap="gray")
    axes[0].set_title("原始 DICOM(MOSAIC 拼图)")
    axes[0].axis("off")
    axes[1].axis("off")
    txt = meta.as_text() if hasattr(meta, "as_text") else str(meta)
    axes[1].text(0.0, 0.92, "序列参数", fontsize=11, weight="bold",
                 transform=axes[1].transAxes)
    axes[1].text(0.0, 0.02, txt, fontsize=8.6, va="bottom", family="monospace",
                 transform=axes[1].transAxes, linespacing=1.55)
    fig.suptitle("数据导入与序列信息检查", fontsize=12)
    return _save(fig, path)


def plot_motion(params: np.ndarray, fd: np.ndarray, tr: float,
                threshold: float = 0.5, path=None):
    """六个头动参数 + 帧位移。"""
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1]})
    t = np.arange(len(params)) * tr
    labels = ["绕 z 旋转 (Yaw)", "绕 y 旋转 (Roll)", "绕 x 旋转 (Pitch)",
              "tx", "ty", "tz"]
    for i in range(3):
        axes[0].plot(t, np.degrees(params[:, i]), lw=1.1,
                     label=f"{labels[i]}")
    axes[0].set_ylabel("旋转 (°)")
    ax2 = axes[0].twinx()
    for i, c in zip(range(3, 6), ["#2E86AB", "#7FB069", "#EFA00B"]):
        ax2.plot(t, params[:, i], lw=0.9, ls="--", color=c, label=labels[i])
    ax2.set_ylabel("平移 (mm)")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, ncol=3, loc="upper left")
    axes[0].set_title("头动参数时间曲线(刚体配准估计)")

    axes[1].plot(t, fd, color="#333333", lw=1.2, label="帧位移 FD")
    if threshold and threshold > 0:
        axes[1].axhline(threshold, color="#d1495b", ls="--", lw=1,
                        label=f"剔除阈值 {threshold} mm")
        bad = np.where(fd > threshold)[0]
        if bad.size:
            axes[1].scatter(t[bad], fd[bad], s=22, color="#d1495b", zorder=5,
                            label=f"超阈值 {bad.size} 帧")
    axes[1].set_xlabel("时间 (s)")
    axes[1].set_ylabel("FD (mm)")
    axes[1].legend(loc="upper right")
    axes[1].set_title(f"帧位移: 均值 {np.mean(fd):.3f} mm, "
                      f"最大 {np.max(fd):.3f} mm")
    fig.tight_layout()
    return _save(fig, path)


def montage(vol, ncol=10, axis=2):
    """把 3D 体数据排成二维蒙太奇(用于快速浏览)。"""
    v = np.asarray(vol, np.float32)
    v = np.moveaxis(v, axis, 2)
    nx, ny, nz = v.shape
    nrow = int(np.ceil(nz / ncol))
    canvas = np.zeros((nrow * ny, ncol * nx), np.float32)
    for k in range(nz):
        r, c = divmod(k, ncol)
        canvas[r * ny:(r + 1) * ny, c * nx:(c + 1) * nx] = _norm_img(v[:, :, k]).T
    return canvas


def plot_norm_qc(epi_mni: np.ndarray, grid, labels: np.ndarray | None = None,
                 slices=(30, 42, 52), path=None, title="标准化质控"):
    """标准空间 EPI 三个正交面 + AAL 分区轮廓。"""
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    zs = list(slices)
    xs = [int(grid.shape[0] * f) for f in (0.3, 0.45, 0.6)]
    for c, z in enumerate(zs):
        ax = axes[0, c]
        ax.imshow(_norm_img(epi_mni[:, :, z]).T, cmap="gray", origin="lower")
        if labels is not None:
            ax.contour(labels[:, :, z].T, levels=np.arange(2, 171, 10),
                       colors="#ff4d4d", linewidths=0.35, alpha=0.85)
        ax.set_title(f"轴位 z={z} (MNI {int(grid.affine[2, 2] * z + grid.affine[2, 3])} mm)")
        ax.axis("off")
    for c, x in enumerate(xs):
        ax = axes[1, c]
        ax.imshow(_norm_img(epi_mni[x, :, :]).T, cmap="gray", origin="lower")
        if labels is not None:
            ax.contour(labels[x, :, :].T, levels=np.arange(2, 171, 10),
                       colors="#ff4d4d", linewidths=0.35, alpha=0.85)
        ax.set_title(f"矢状位 x={x}")
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_series_qc(raw: np.ndarray, clean: np.ndarray, tr: float,
                   names=None, n_show: int = 6, path=None):
    """ROI 时间序列: 回归+滤波前后, 以及平均功率谱。"""
    setup_style()
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    idx = np.linspace(0, raw.shape[1] - 1, min(n_show, raw.shape[1])).astype(int)
    t = np.arange(raw.shape[0]) * tr
    ax1 = fig.add_subplot(gs[0, :])
    for j, i in enumerate(idx):
        nm = names[i] if names else f"ROI {i}"
        ax1.plot(t, _z(raw[:, i]) + j * 4, lw=0.9, color="#888888")
        ax1.plot(t, _z(clean[:, i]) + j * 4, lw=0.9, color="#2E86AB")
        ax1.text(t[-1] + 1, j * 4, nm, fontsize=7, va="center")
    ax1.set_title("ROI 平均时间序列(灰=预处理前, 蓝=去噪+带通后, 已分层错开)")
    ax1.set_xlabel("时间 (s)")
    ax1.set_yticks([])

    from scipy import signal as sg
    ax2 = fig.add_subplot(gs[1, 0])
    f, p_raw = sg.welch(raw, fs=1 / tr, nperseg=min(raw.shape[0], 64), axis=0)
    _, p_cln = sg.welch(clean, fs=1 / tr, nperseg=min(clean.shape[0], 64), axis=0)
    ax2.semilogy(f, p_raw.mean(axis=1), color="#888888", label="预处理前")
    ax2.semilogy(f, p_cln.mean(axis=1), color="#2E86AB", label="去噪+带通后")
    ax2.axvspan(0.01, 0.08, color="#EFA00B", alpha=0.12, label="0.01–0.08 Hz")
    ax2.set_xlabel("频率 (Hz)")
    ax2.set_ylabel("功率谱密度")
    ax2.set_title("平均功率谱")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 1])
    nt = min(raw.shape[0], clean.shape[0])
    ax3.imshow(_z(raw[:nt].T), aspect="auto", cmap="gray",
               extent=[0, nt * tr, raw.shape[1], 0])
    ax3.set_title("灰质图 (grayplot): 全部 ROI × 时间(预处理前)")
    ax3.set_xlabel("时间 (s)")
    ax3.set_ylabel("ROI")
    fig.tight_layout()
    return _save(fig, path)


def _z(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


# --------------------------------------------------------------------------
# 连接矩阵
# --------------------------------------------------------------------------
def _lobe_order(names):
    """按脑叶把 ROI 排序(AAL 名称前缀), 让矩阵呈块状结构。"""
    lobes = [("Frontal", 0), ("Precentral", 0), ("Supp_Motor", 0),
             ("Rolandic", 0), ("Olfactory", 0), ("Rectus", 0), ("OFC", 0),
             ("Cingulate_Ant", 0), ("Frontal_Med", 0), ("ACC", 0),
             ("Insula", 1), ("Cingulate", 1), ("Hippocampus", 1),
             ("ParaHippocampal", 1), ("Amygdala", 1), ("Thalamus", 1),
             ("Caudate", 1), ("Putamen", 1), ("Pallidum", 1), ("N_Acc", 1),
             ("VTA", 1), ("SN_", 1), ("Red_N", 1), ("LC_", 1), ("Raphe", 1),
             ("Calcarine", 2), ("Cuneus", 2), ("Lingual", 2),
             ("Occipital", 2), ("Fusiform", 2), ("Parietal", 2),
             ("Postcentral", 2), ("SupraMarginal", 2), ("Angular", 2),
             ("Precuneus", 2), ("Paracentral", 2),
             ("Heschl", 3), ("Temporal", 3), ("Cerebellum", 4), ("Vermis", 4)]
    keys = []
    for i, n in enumerate(names):
        grp = 5
        for pref, g in lobes:
            if n.startswith(pref):
                grp = g
                break
        keys.append((grp, n))
    # 组内按名称字母序, 保证跨进程/跨平台结果可复现
    return np.array(sorted(range(len(names)), key=lambda i: keys[i]))


def plot_corr_matrix(R: np.ndarray, names=None, path=None,
                     order=True, title="功能连接矩阵", vmax=None):
    """相关系数矩阵热图。"""
    setup_style()
    n = R.shape[0]
    idx = _lobe_order(names) if (order and names) else np.arange(n)
    M = R[np.ix_(idx, idx)]
    if vmax is None:
        vmax = float(np.percentile(np.abs(M), 99))
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    im = ax.imshow(M, cmap=CMAP_DIV, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_title(f"{title}  ({n} 个 AAL 分区)")
    ax.set_xlabel("脑区(按脑叶排序)")
    ax.set_ylabel("脑区")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Pearson r")
    # 脑叶分隔线
    if order and names:
        groups = _lobe_of([names[i] for i in idx])
        bounds = [0] + [i for i in range(1, n) if groups[i] != groups[i - 1]] + [n]
        for b in bounds[1:-1]:
            ax.axhline(b - 0.5, color="w", lw=0.6, alpha=0.7)
            ax.axvline(b - 0.5, color="w", lw=0.6, alpha=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return _save(fig, path)


def _lobe_of(names):
    lobes = [("Frontal", 0), ("Precentral", 0), ("Supp_Motor", 0),
             ("Rolandic", 0), ("Olfactory", 0), ("Rectus", 0), ("OFC", 0),
             ("Cingulate_Ant", 0), ("ACC", 0),
             ("Insula", 1), ("Cingulate", 1), ("Hippocampus", 1),
             ("ParaHippocampal", 1), ("Amygdala", 1), ("Thalamus", 1),
             ("Caudate", 1), ("Putamen", 1), ("Pallidum", 1), ("N_Acc", 1),
             ("VTA", 1), ("SN_", 1), ("Red_N", 1), ("LC_", 1), ("Raphe", 1),
             ("Calcarine", 2), ("Cuneus", 2), ("Lingual", 2),
             ("Occipital", 2), ("Fusiform", 2), ("Parietal", 2),
             ("Postcentral", 2), ("SupraMarginal", 2), ("Angular", 2),
             ("Precuneus", 2), ("Paracentral", 2),
             ("Heschl", 3), ("Temporal", 3), ("Cerebellum", 4), ("Vermis", 4)]
    out = []
    for n in names:
        g = 5
        for p, v in lobes:
            if n.startswith(p):
                g = v
                break
        out.append(g)
    return np.array(out)


def plot_difference(R1: np.ndarray, R2: np.ndarray, names=None,
                    label1="对照组", label2="患者组", path=None):
    """两组连接矩阵的差值。"""
    setup_style()
    n = R1.shape[0]
    idx = _lobe_order(names) if names else np.arange(n)
    D = (R2 - R1)[np.ix_(idx, idx)]
    v = float(np.percentile(np.abs(D), 99))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, M, ttl in zip(axes, [R1[np.ix_(idx, idx)], R2[np.ix_(idx, idx)], D],
                          [label1, label2, f"{label2} − {label1}"]):
        cm = CMAP_DIV
        vmax = float(np.percentile(np.abs(M), 99)) if ttl != f"{label2} − {label1}" else v
        im = ax.imshow(M, cmap=cm, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(ttl)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("两组功能连接矩阵对比")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------
# 网络可视化
# --------------------------------------------------------------------------
def plot_glass_brain(centroids: np.ndarray, A: np.ndarray, W: np.ndarray,
                     names=None, bg=None, path=None, grid=None,
                     top_edges: int = 320,
                     title="脑功能网络(玻璃脑视图)"):
    """把节点与连边投影到 MNI 的三个正交平面(玻璃脑)。

    ``centroids`` 为 (n, 3) 的 MNI 毫米坐标, ``A`` 二值邻接, ``W`` 权重;
    ``bg`` 为 MNI 空间的三维背景像(通常是模板 T1), ``grid`` 提供毫米坐标范围。
    """
    setup_style()
    n = A.shape[0]
    iu = np.triu_indices(n, 1)
    w = np.abs(W[iu]) * A[iu]
    order = np.argsort(-w)[:top_edges]
    edges = [(int(iu[0][i]), int(iu[1][i]), float(w[i])) for i in order
             if w[i] > 0]
    strength = (np.abs(W) * A).sum(axis=1)
    smax = float(strength.max()) if strength.size else 1.0
    smax = smax if smax > 1e-9 else 1.0

    # 背景: 三向最大密度投影 + 毫米坐标范围
    mips = {}
    if bg is not None and grid is not None:
        bgm = np.asarray(bg, np.float32)
        aff = np.asarray(grid.affine, float)
        ext = [(aff[i, 3] - abs(aff[i, i]) / 2,
                aff[i, 3] + abs(aff[i, i]) * (bgm.shape[i] - 0.5)) for i in range(3)]
        mips[(0, 1)] = (bgm.max(axis=2), [ext[0][0], ext[0][1], ext[1][0], ext[1][1]])
        mips[(0, 2)] = (bgm.max(axis=1), [ext[0][0], ext[0][1], ext[2][0], ext[2][1]])
        mips[(1, 2)] = (bgm.max(axis=0), [ext[1][0], ext[1][1], ext[2][0], ext[2][1]])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    views = [("轴位 (x-y 平面)", 0, 1), ("冠状位 (x-z 平面)", 0, 2),
             ("矢状位 (y-z 平面)", 1, 2)]
    for ax, (ttl, a, b) in zip(axes, views):
        if (a, b) in mips:
            mip, extent = mips[(a, b)]
            m = np.asarray(mip, np.float32).copy()
            m[m < 0.10 * float(m.max())] = 0.0     # 去掉头外的背景, 避免灰底
            ax.imshow(_norm_img(m).T, cmap="gray", alpha=0.45, origin="lower",
                      extent=extent, aspect="equal", zorder=1)
            ax.contour(np.asarray(mip, np.float32).T > 0.10 * float(mip.max()),
                       levels=[0.5], colors="#bbbbbb", linewidths=0.6,
                       extent=extent, origin="lower", zorder=1)
        wmax = max((e[2] for e in edges), default=1.0)
        for i, j, ww in edges:
            ax.plot([centroids[i, a], centroids[j, a]],
                    [centroids[i, b], centroids[j, b]],
                    color="#e0603f", lw=0.12 + 1.3 * ww / wmax,
                    alpha=0.08 + 0.45 * ww / wmax, zorder=2)
        sc = ax.scatter(centroids[:, a], centroids[:, b],
                        s=6 + 48 * (strength / smax),
                        c=strength, cmap="viridis", vmin=0, vmax=smax,
                        edgecolors="white", linewidths=0.3, zorder=3, alpha=0.95)
        ax.set_xlabel("x (mm)" if a == 0 else "y (mm)")
        ax.set_ylabel("y (mm)" if b == 1 else "z (mm)")
        ax.set_title(ttl)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
    cb = fig.colorbar(sc, ax=axes, fraction=0.018, pad=0.01)
    cb.set_label("节点强度 Σz (仅阈值内连边)")
    fig.suptitle(title)
    return _save(fig, path)


def plot_graph(A: np.ndarray, W: np.ndarray, names=None, path=None,
               top_edges: int = 200, title="网络拓扑(弹簧布局)"):
    """用 networkx 画弹簧布局的网络图, 节点大小=强度, 颜色=模块。"""
    setup_style()
    import networkx as nx

    n = A.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu = np.triu_indices(n, 1)
    w = np.abs(W[iu]) * A[iu]
    order = np.argsort(-w)[:top_edges]
    for k in order:
        if w[k] > 0:
            G.add_edge(int(iu[0][k]), int(iu[1][k]), weight=float(w[k]))
    pos = nx.spring_layout(G, seed=3, weight="weight", iterations=90)
    strength = np.asarray(W).sum(axis=1)
    try:
        comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    except Exception:
        comms = [set(range(n))]
    color = np.zeros(n, int)
    for ci, c in enumerate(comms):
        for v in c:
            color[v] = ci
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    wmax = max(w[order[0]], 1e-9) if len(order) and w[order[0]] > 0 else 1.0
    for u, v, d in G.edges(data=True):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="#c9c9c9", lw=0.15 + 1.2 * d["weight"] / wmax,
                alpha=0.5, zorder=1)
    sc = ax.scatter([pos[i][0] for i in range(n)], [pos[i][1] for i in range(n)],
                    s=8 + 40 * strength / max(strength.max(), 1e-9),
                    c=[PALETTE.get(int(c), "#888888") for c in color],
                    edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_title(f"{title}(显示最强 {G.number_of_edges()} 条边, "
                 f"颜色=社团结构)")
    ax.axis("off")
    del sc
    fig.tight_layout()
    return _save(fig, path)


def plot_circular(A: np.ndarray, W: np.ndarray, names=None, path=None,
                  top_edges: int = 260, title="环形连接图"):
    """环形连接图: 节点沿圆周按脑叶排布, 连边用贝塞尔曲线。"""
    setup_style()
    n = A.shape[0]
    order = _lobe_order(names) if names else np.arange(n)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {orig: (np.cos(ang[k]), np.sin(ang[k])) for k, orig in enumerate(order)}
    iu = np.triu_indices(n, 1)
    w = np.abs(W[iu]) * A[iu]
    sel = np.argsort(-w)[:top_edges]
    iu0, iu1 = iu
    fig, ax = plt.subplots(figsize=(8.4, 8.4))
    strength = np.asarray(W).sum(axis=1)
    wmax = max(w[sel[0]], 1e-9) if len(sel) else 1.0
    for k in sel:
        if w[k] <= 0:
            continue
        i, j = iu0[k], iu1[k]
        p1 = np.array(pos[i])
        p2 = np.array(pos[j])
        ctrl = (p1 + p2) * 0.28
        t = np.linspace(0, 1, 40)
        curve = ((1 - t) ** 2)[:, None] * p1 + 2 * (1 - t)[:, None] * t[:, None] * ctrl \
            + (t ** 2)[:, None] * p2
        ax.plot(curve[:, 0], curve[:, 1], lw=0.2 + 1.5 * w[k] / wmax,
                color="#e0603f" if W[i, j] > 0 else "#4a86c5",
                alpha=0.12 + 0.5 * w[k] / wmax, zorder=1)
    lobes = _lobe_of([names[i] for i in order]) if names else np.zeros(n, int)
    lcolors = {0: "#2E86AB", 1: "#7FB069", 2: "#EFA00B", 3: "#9B5DE5",
               4: "#8d6e63", 5: "#999999"}
    for k, orig in enumerate(order):
        th = ang[k]
        col = lcolors.get(int(lobes[k]), "#999999")
        ax.add_patch(Wedge((0, 0), 1.10, np.degrees(th) - 360 / n * 0.42,
                           np.degrees(th) + 360 / n * 0.42, width=0.055,
                           facecolor=col, edgecolor="none", zorder=4))
        if k % max(1, n // 28) == 0 and names:
            rot = np.degrees(th)
            ax.text(1.20 * np.cos(th), 1.20 * np.sin(th),
                    names[orig][:14], fontsize=5.6, rotation=rot,
                    rotation_mode="anchor", ha="left" if -90 < rot < 90 else "right",
                    va="center")
    ax.add_patch(Circle((0, 0), 1.16, fill=False, lw=0.6, color="#dddddd"))
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal"); ax.axis("off")
    handles = [plt.Line2D([], [], color=c, lw=3, label=l)
               for l, c in [("额叶/运动区", lcolors[0]), ("皮层下/边缘系统", lcolors[1]),
                            ("顶枕叶", lcolors[2]), ("颞叶/听觉", lcolors[3]),
                            ("小脑", lcolors[4])]]
    ax.legend(handles=handles, loc="lower left", frameon=False)
    ax.set_title(f"{title}(最强 {len(sel)} 条边, 红=正连接)")
    return _save(fig, path)


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def plot_metrics(results: dict, path=None, title="全局网络指标对比"):
    """两组全局指标柱状图(带数值标注)。

    ``results`` 形如 ``{"对照组": {...}, "患者组": {...}}``。
    """
    setup_style()
    keys = [("mean_degree", "平均度"), ("clustering", "聚类系数 C"),
            ("path_length", "特征路径长度 L"), ("global_efficiency", "全局效率"),
            ("local_efficiency", "局部效率"), ("modularity", "模块度 Q"),
            ("sigma", "小世界性 σ"), ("density", "网络密度")]
    groups = list(results)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4))
    for ax, (k, lab) in zip(axes.ravel(), keys):
        vals = [results[g].get(k, np.nan) for g in groups]
        cols = [PALETTE.get(g, PALETTE.get(i + 1, "#888")) for i, g in
                enumerate(groups)]
        bars = ax.bar(groups, vals, color=cols, width=0.55)
        ax.set_title(lab)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max([v for v in vals if np.isfinite(v)] + [1]) * 1.28)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_density_curve(curves: dict, path=None):
    """指标随网络密度变化的曲线(阈值敏感性分析)。"""
    setup_style()
    keys = [("clustering", "聚类系数 C"), ("path_length", "特征路径长度 L"),
            ("global_efficiency", "全局效率"), ("modularity", "模块度 Q"),
            ("sigma", "小世界性 σ"), ("local_efficiency", "局部效率")]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7))
    for ax, (k, lab) in zip(axes.ravel(), keys):
        for g, rows in curves.items():
            d = [r["density"] for r in rows]
            v = [r.get(k, np.nan) for r in rows]
            ax.plot(d, v, "o-", ms=3.5, lw=1.3,
                    color=PALETTE.get(g, PALETTE.get(list(curves).index(g) + 1, "#888")),
                    label=g)
        ax.set_title(lab)
        ax.set_xlabel("网络密度")
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("图论指标的网络密度敏感性(阈值敏感性分析)")
    fig.tight_layout()
    return _save(fig, path)


def plot_hubs(names, strength, path=None, top: int = 20,
              title="节点强度排名(枢纽脑区)"):
    """节点强度前 N 名。"""
    setup_style()
    order = np.argsort(-np.asarray(strength))[:top]
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, np.asarray(strength)[order], color="#2E86AB", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.set_xlabel("节点强度(连接权重之和)")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_node_metrics(names, nodal: dict, path=None, top: int = 15):
    """节点度 / 聚类系数 / 介数中心性 三合一排名图。"""
    setup_style()
    metrics = [("degree", "节点度"), ("clustering", "聚类系数"),
               ("betweenness", "介数中心性")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (k, lab) in zip(axes, metrics):
        v = np.asarray(nodal.get(k, np.zeros(len(names))), float)
        order = np.argsort(-v)[:top]
        y = np.arange(len(order))[::-1]
        ax.barh(y, v[order], color={"degree": "#2E86AB", "clustering": "#7FB069",
                                    "betweenness": "#EFA00B"}[k], alpha=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([names[i] for i in order], fontsize=7)
        ax.set_title(lab)
    fig.suptitle(f"节点水平指标前 {top} 名")
    fig.tight_layout()
    return _save(fig, path)


def plot_module_matrix(R: np.ndarray, modules: list, names=None, path=None,
                       title="按社团排序的连接矩阵"):
    """按社团重排的连接矩阵, 直观展示模块化结构。"""
    setup_style()
    order = [i for grp in modules for i in grp]
    order += [i for i in range(R.shape[0]) if i not in order]
    M = R[np.ix_(order, order)]
    vmax = float(np.percentile(np.abs(M), 99))
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    im = ax.imshow(M, cmap=CMAP_DIV, vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    b = 0
    for grp in modules:
        e = b + len(grp)
        ax.add_patch(plt.Rectangle((b - .5, b - .5), e - b, e - b, fill=False,
                                   edgecolor="#222222", lw=0.9))
        b = e
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    return _save(fig, path)


def plot_relplot(rel: dict, path=None):
    """分半信度分布。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    r = np.asarray(rel.get("all_r", []), float)
    ax.hist(r, bins=min(12, max(4, r.size)), color="#2E86AB", alpha=0.85)
    ax.axvline(rel.get("mean_r", np.nan), color="#d1495b", lw=1.4,
               label=f"均值 {rel.get('mean_r', np.nan):.3f}")
    ax.axvline(rel.get("null_r", np.nan), color="#888888", ls="--", lw=1.2,
               label=f"时间打乱基线 {rel.get('null_r', np.nan):.3f}")
    ax.set_xlabel("两半数据连接矩阵的相关 r")
    ax.set_ylabel("次数")
    ax.set_title("分半信度(单被试网络稳定性)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)
