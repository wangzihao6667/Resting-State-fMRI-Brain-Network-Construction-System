#!/usr/bin/env python
"""命令行入口: 一键完成数据处理并输出图表与表格.

用法::

    python run_pipeline.py                       # 处理全部被试
    python run_pipeline.py --group control       # 只处理对照组
    python run_pipeline.py --no-cache            # 忽略缓存, 从头算
    python run_pipeline.py --fwhm 8 --density 0.2
    python run_pipeline.py --save-config my.json # 保存参数模板
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rsfmri_net import config, pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="静息态 fMRI 脑网络构建流水线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--group", default=None,
                   help="只处理指定组(control / patient), 默认全部")
    p.add_argument("--subject", default=None, help="只处理名称匹配的被试")
    p.add_argument("--no-cache", action="store_true", help="不使用缓存")
    p.add_argument("--no-figures", action="store_true", help="不生成图片")
    p.add_argument("--config", default=None, help="从 JSON 读取参数")
    p.add_argument("--save-config", default=None, help="把当前参数存成 JSON")

    g = p.add_argument_group("预处理参数")
    g.add_argument("--discard", type=int, default=None, help="丢弃初始帧数")
    g.add_argument("--no-stc", action="store_true", help="关闭层时间校正")
    g.add_argument("--slice-order", default=None,
                   choices=["ascending", "descending", "interleaved"])
    g.add_argument("--no-realign", action="store_true", help="关闭头动校正")
    g.add_argument("--voxel", type=float, default=None, help="标准化体素大小(mm)")
    g.add_argument("--fwhm", type=float, default=None, help="平滑核 FWHM(mm)")

    g2 = p.add_argument_group("网络与统计参数")
    g2.add_argument("--bandpass", default=None,
                    help="带通范围, 如 0.01-0.08, off 表示关闭")
    g2.add_argument("--node-set", default=None, choices=["AAL3_166", "cerebral"])
    g2.add_argument("--metric", default=None,
                    choices=["pearson", "spearman", "partial"])
    g2.add_argument("--density", type=float, default=None, help="网络密度")
    g2.add_argument("--threshold", type=float, default=None,
                    help="绝对阈值(与 --density 二选一)")
    g2.add_argument("--fd", type=float, default=None, help="FD 剔除阈值(mm)")
    g2.add_argument("--perm", type=int, default=None, help="置换次数")
    return p


def cfg_from_args(args) -> config.PipelineConfig:
    cfg = config.PipelineConfig.load(args.config) if args.config \
        else config.PipelineConfig()
    if args.discard is not None:
        cfg.n_discard = args.discard
    if args.no_stc:
        cfg.slice_timing = False
    if args.slice_order:
        cfg.slice_order = args.slice_order
    if args.no_realign:
        cfg.realign = False
    if args.voxel is not None:
        cfg.norm_voxel_mm = args.voxel
    if args.fwhm is not None:
        cfg.fwhm = args.fwhm
    if args.bandpass is not None:
        cfg.bandpass = None if args.bandpass.lower() in ("off", "none", "0") \
            else tuple(float(v) for v in args.bandpass.split("-"))
    if args.node_set:
        cfg.atlas_node_set = args.node_set
    if args.metric:
        cfg.conn_metric = args.metric
    if args.density is not None:
        cfg.thresh_method = "proportional"
        cfg.thresh_value = args.density
    if args.threshold is not None:
        cfg.thresh_method = "absolute"
        cfg.thresh_value = args.threshold
    if args.fd is not None:
        cfg.fd_threshold = args.fd
    if args.perm is not None:
        cfg.n_perm = args.perm
    return cfg


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = cfg_from_args(args)
    if args.save_config:
        cfg.save(args.save_config)
        print(f"参数已保存到 {args.save_config}")

    t0 = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def progress(frac, msg=""):
        bar = "#" * int(frac * 32)
        print(f"\r[{bar:<32}] {frac * 100:5.1f}%  {msg[:56]:<56}", end="",
              flush=True)
        if frac >= 1.0:
            print()

    pipe = pipeline.Pipeline(cfg, progress=progress, log=log)
    subs = pipe.scan()
    if not subs:
        print("未找到被试数据, 请确认 data/data/<group>/{FunRaw,T1Raw}/<subject>")
        return 1
    if args.group:
        subs = [s for s in subs if s["group"] == args.group]
    if args.subject:
        subs = [s for s in subs if args.subject in s["subject"]]
    if not subs:
        print("筛选后没有被试")
        return 1

    log(f"共 {len(subs)} 名被试: " + ", ".join(s["label"] for s in subs))
    log("参数: " + cfg.describe())
    ga = pipe.run(subs, use_cache=not args.no_cache,
                  make_figures=not args.no_figures, save=True)
    log(f"全部完成, 总用时 {time.time() - t0:.1f}s")
    log(f"图片目录: {config.FIG_DIR}")
    log(f"表格目录: {config.TAB_DIR}")
    if ga.metric_stats:
        log("组间指标差异(探索性):")
        for k, v in ga.metric_stats.items():
            log(f"   {k:18s} 差={v['diff']:+.4f}  p={v['p']:.3f}  "
                f"Cohen's d={v['cohen_d']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
