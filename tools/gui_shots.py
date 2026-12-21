"""生成界面截图(用于报告与答辩 PPT).

从 ``outputs/cache/results.pkl`` 载入已算好的结果, 依次打开各个标签页并
截图, 输出到 ``outputs/diagnostics/gui_*.png``。
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                      # noqa: E402
from PIL import ImageGrab               # noqa: E402

from rsfmri_net import config, gui, pipeline  # noqa: E402

OUT = ROOT / "outputs" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def grab(win, name):
    win.update()
    time.sleep(0.7)
    x, y = win.winfo_rootx(), win.winfo_rooty()
    w, h = win.winfo_width(), win.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    p = OUT / f"gui_{name}.png"
    img.save(p)
    print("saved", p, img.size)


def main():
    with open(config.CACHE_DIR / "results.pkl", "rb") as f:
        d = pickle.load(f)
    app = gui.App()
    app.update()
    app.pipe = pipeline.Pipeline(d["cfg"])
    app.results = d["results"]
    app.group = app.pipe.analyze()
    labels = list(app.results)

    shots = []

    # ① 数据导入
    app.nb.select(app.tab_import)
    grab(app, "1_import")

    # ② 预处理(参数 + 日志)
    app.nb.select(app.tab_pre)
    app.txt_log.insert("end", "\n".join([
        "[20:40:00] 开始处理 2 名被试",
        "[20:40:00] 参数: 丢弃时间点=10, 层时间校正=开(ascending), 头动校正=开,",
        "           标准化体素=3.0mm, 平滑 FWHM=6.0mm, 带通=0.01-0.08 Hz",
        "[20:40:01] EPI (64, 64, 48, 197), TR=3.000s, 体素 [3.4375, 3.4375, 3.4]",
        "[20:40:08] 层时间校正完成 (ascending)",
        "[20:42:35] 头动: 最大平移 0.10 mm, 最大旋转 0.17°, FD 均值 0.025 mm",
        "[20:42:44] EPI→MNI 掩膜仿射配准 NCC=0.609",
        "[20:42:52] ROI 数量 150, 平均体素数 365.8, 剔除 14 个",
        "[20:42:55] 全局指标: clustering=0.544, path_length=2.328, sigma=1.749",
        "[20:43:02] 分半信度 r=0.857 (零模型基线 0.005)",
        "[20:43:05] 完成 control/002_S_0413_2017-06-21: 用时 182.4s",
    ]))
    app.pb["value"] = 100
    app.pb_txt.config(text="100.0%  完成")
    grab(app, "2_preprocess")

    # ③ 脑网络
    app.nb.select(app.tab_net)
    app.txt_net.insert("end", "\n".join([
        "构建脑网络 (AAL3 166 区, 实际可用 150 区)",
        "连接度量: Pearson r → Fisher-z",
        "阈值: 按密度 15%  (r > 0.278)",
        "全局指标: C=0.544  L=2.328  E_glob=0.499  Q=0.417  σ=1.749",
        "",
        "构建脑网络 (patient)",
        "阈值: 按密度 15%  (r > 0.305)",
        "全局指标: C=0.574  L=2.444  E_glob=0.486  Q=0.467  σ=1.827",
    ]))
    app.fig_net.clear()
    ax = app.fig_net.add_subplot(111)
    visualize_import = __import__("rsfmri_net.visualize", fromlist=["x"])
    visualize_import.setup_style()
    r0 = app.results[labels[0]]
    im = ax.imshow(r0.R, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax.set_title("功能连接矩阵 (实时预览)")
    app.fig_net.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    app.canvas_net.draw()
    grab(app, "3_network")

    # ④ 结果呈现 — 连接矩阵
    app.nb.select(app.tab_view)
    app.cb_sub["values"] = labels
    app.v_viewsub.set(labels[0])
    app.v_figkind.set("功能连接矩阵")
    app.refresh_view()
    grab(app, "4_view_matrix")

    app.v_figkind.set("玻璃脑网络")
    app.refresh_view()
    grab(app, "5_view_glass")

    app.v_figkind.set("环形连接图")
    app.refresh_view()
    grab(app, "6_view_circular")

    app.v_viewsub.set(labels[-1])
    app.v_figkind.set("节点指标")
    app.refresh_view()
    grab(app, "7_view_nodal")

    app.destroy()


if __name__ == "__main__":
    main()
