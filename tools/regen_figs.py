"""从已保存的结果(pickle)重新生成图表与表格, 不必重跑预处理.

用法::

    python tools/regen_figs.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsfmri_net import config, pipeline  # noqa: E402


def main():
    p = config.CACHE_DIR / "results.pkl"
    if not p.exists():
        print("没有找到 results.pkl, 请先运行 tools/run_all.py")
        return 1
    with open(p, "rb") as f:
        d = pickle.load(f)
    cfg = d["cfg"]
    pipe = pipeline.Pipeline(cfg, log=lambda m: print(m))
    pipe.results = d["results"]

    # 用缓存的 ROI 时间序列重建网络(几秒钟), 保证指标与当前代码一致
    import numpy as np
    for label, r in pipe.results.items():
        if r.series_clean is None:
            continue
        kept = r.kept if r.kept is not None else np.ones(
            r.series_clean.shape[0], bool)
        net = pipe.build_network(r.series_clean[kept], r.roi_names, label)
        r.R, r.Z, r.A = net.R, net.Z, net.A
        r.thr_info, r.glob = net.thr_info, net.glob
        r.nodal, r.communities = net.nodal, net.communities
        print(f"重建 {label}: C={net.glob.get('clustering'):.4f} "
              f"L={net.glob.get('path_length'):.4f} "
              f"sigma={net.glob.get('sigma'):.4f}")

    ga = pipe.analyze()
    figs = pipe.make_figures(ga)
    pipe.save(ga)
    with open(p, "wb") as f:
        pickle.dump({"results": pipe.results, "group": ga, "cfg": cfg,
                     "n_subjects": len(pipe.results)}, f)
    print(f"重新生成 {len(figs)} 张图 -> {config.FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
