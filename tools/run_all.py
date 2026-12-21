"""开发/交付辅助脚本: 跑完整流水线, 并把结果对象序列化以便复用.

用于:
* 生成报告与 PPT 所需的全部图表与数值;
* 给界面截图脚本提供已计算好的结果(避免每次重新计算)。

用法::

    python tools/run_all.py [--no-cache]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsfmri_net import config, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--group", default=None)
    args = ap.parse_args()

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    def prog(f, m=""):
        print(f"\r{f * 100:5.1f}%  {m[:70]:<70}", end="", flush=True)
        if f >= 1:
            print()

    cfg = config.PipelineConfig()
    pipe = pipeline.Pipeline(cfg, progress=prog, log=log)
    subs = pipe.scan()
    if args.group:
        subs = [s for s in subs if s["group"] == args.group]
    log(f"被试: {[s['label'] for s in subs]}")
    ga = pipe.run(subs, use_cache=not args.no_cache, save=True, make_figures=True)

    out = config.CACHE_DIR / "results.pkl"
    with open(out, "wb") as f:
        pickle.dump({"results": pipe.results, "group": ga, "cfg": cfg,
                     "n_subjects": len(subs)}, f)
    log(f"结果已序列化 -> {out}")

    log("=" * 70)
    for label, r in pipe.results.items():
        log(f"{label}")
        log(f"  ROI={len(r.roi_ids)}  阈值={r.thr_info.get('threshold'):.3f}  "
            f"密度={r.thr_info.get('density'):.3f}")
        for k in ("clustering", "path_length", "global_efficiency",
                  "local_efficiency", "modularity", "sigma", "gamma", "lambda",
                  "mean_degree", "assortativity", "n_edges"):
            v = r.glob.get(k)
            if isinstance(v, float):
                log(f"    {k:18s} = {v:.4f}")
        log(f"    分半信度            = {r.reliability.get('mean_r', float('nan')):.4f} "
            f"(基线 {r.reliability.get('null_r', float('nan')):.4f})")
        log(f"    标准化 NCC          = {r.norm_score:.4f}")
        log(f"    运动 FD 均值/最大   = {r.fd.mean():.3f} / {r.fd.max():.3f} mm")
    if ga.metric_stats:
        log("-" * 70)
        log("组间指标差异(置换检验, 探索性):")
        for k, v in ga.metric_stats.items():
            log(f"  {k:18s} 差={v['diff']:+.4f}  p={v['p']:.4f}  d={v['cohen_d']:+.2f}")
    log("完成")


if __name__ == "__main__":
    main()
