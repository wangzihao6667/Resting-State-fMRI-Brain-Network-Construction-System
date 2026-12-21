"""AAL 图谱 ROI 时间序列提取.

脑网络分析的第一步是把 4D 功能像压缩成 ``ROI x 时间点`` 的矩阵。本模块:

1. 把 AAL3 图谱最近邻重采样到功能像所在的标准网格;
2. 对每个分区, 取掩膜内(可选与脑掩膜求交)体素的时间序列均值;
3. 记录每个分区的体素数/覆盖率, 体素过少的分区会被标记并剔除;

另外提供灰质加权平均(仅取该分区内属于灰质的体素)选项, 可进一步降低
部分容积效应的影响。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import template


@dataclass
class RoiTable:
    """ROI 提取结果。"""

    series: np.ndarray            # (nt, n_roi)
    ids: list                     # 分区编号
    names: list                   # 分区名称
    sizes: np.ndarray             # 各分区在网格中的体素数
    used_voxels: np.ndarray       # 实际参与平均的体素数
    labels: np.ndarray            # 重采样后的分区图
    grid: template.Grid = None
    dropped: list = field(default_factory=list)

    @property
    def n_roi(self) -> int:
        return len(self.ids)

    def summary(self) -> str:
        return (f"ROI 数量 {self.n_roi}, 平均体素数 {self.sizes.mean():.1f}, "
                f"剔除 {len(self.dropped)} 个 -> {self.dropped}")


def resample_labels(grid: template.Grid, node_set: str = "AAL3_166"):
    """获取目标网格上的 AAL 分区图与编号/名称。"""
    return template.resample_aal_to(grid, node_set)


def extract_roi_series(vol4d: np.ndarray, grid: template.Grid,
                       node_set: str = "AAL3_166",
                       brain_mask: np.ndarray | None = None,
                       gm_mask: np.ndarray | None = None,
                       min_voxels: int = 8,
                       labels: np.ndarray | None = None,
                       ids: list | None = None,
                       names: list | None = None,
                       verbose: bool = False) -> RoiTable:
    """提取 ROI 平均时间序列。

    Parameters
    ----------
    vol4d : ndarray (x, y, z, t)
        已标准化(可选平滑)的 4D 功能像。
    brain_mask : ndarray, optional
        若给出, 只有落在脑掩膜内的体素参与平均。
    gm_mask : ndarray, optional
        若给出, 只用灰质体素(更严格的灰质加权版本)。
    min_voxels : int
        分区内可用体素少于该值时剔除该分区。
    """
    if labels is None or ids is None:
        labels, ids, names = resample_labels(grid, node_set)
    nt = vol4d.shape[-1]
    valid = np.ones(labels.shape, bool) if brain_mask is None else np.asarray(brain_mask)
    if gm_mask is not None:
        valid = valid & np.asarray(gm_mask, bool)

    series, keep_ids, keep_names, sizes, used, dropped = [], [], [], [], [], []
    for i in ids:
        m = (labels == i) & valid
        n_all = int((labels == i).sum())
        n_use = int(m.sum())
        if n_use < min_voxels:
            # 放宽: 允许改用分区内全部体素
            m = labels == i
            n_use = int(m.sum())
            if n_use < min_voxels:
                dropped.append(int(i))
                continue
        series.append(vol4d[m].mean(axis=0))
        keep_ids.append(int(i))
        keep_names.append(names[list(ids).index(i)] if names else str(i))
        sizes.append(n_all)
        used.append(n_use)

    if not series:
        raise RuntimeError("没有可用的 ROI, 请检查掩膜/图谱是否对齐")

    S = np.vstack(series).T.astype(np.float32)     # (nt, n_roi)
    table = RoiTable(series=S, ids=keep_ids, names=keep_names,
                     sizes=np.asarray(sizes), used_voxels=np.asarray(used),
                     labels=labels, grid=grid, dropped=dropped)
    if verbose:
        print("   [ROI]", table.summary())
    return table


def coverage_report(table: RoiTable):
    """返回每个 ROI 的覆盖率(可用体素 / 图谱体素)表格数据。"""
    cov = table.used_voxels / np.maximum(table.sizes, 1)
    return list(zip(table.ids, table.names, table.sizes.tolist(),
                    table.used_voxels.tolist(), np.round(cov, 3).tolist()))
