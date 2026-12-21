"""静息态 fMRI 脑网络构建工具包 (rsfmri-net).

纯 Python 实现的一套轻量级 rsfMRI 预处理 + AAL 脑网络构建流水线，
供"生物医学影像技术"课程项目使用。

模块划分
--------
config        : 全局参数与路径配置
io_dicom      : DICOM(含 Siemens MOSAIC) -> 4D NIfTI
imgutils      : 重采样 / 仿射变换 / 平滑 / 掩膜形态学 等底层图像工具
skullstrip    : 基于 Otsu + 形态学的颅骨剥离与组织分割
preprocess    : 丢弃初始帧 / 层时间校正 / 头动校正 / 配准 / 标准化 / 平滑
nuisance      : 去趋势 / 回归(头动 24 参数 + aCompCor) / 带通滤波
atlas_roi     : AAL3 图谱重采样与 ROI 时间序列提取
connectivity  : 皮尔逊相关 / Fisher-z / 阈值化
graphmetrics  : 图论指标(度、聚类系数、特征路径长度、小世界性、模块度等)
stats         : 置换检验 / 分半信度 / NBS 风格边检验
visualize     : 全部统计图(矩阵、玻璃脑、全局指标、灰质图等)
pipeline      : 端到端流水线编排(带缓存)
gui           : tkinter 图形界面
"""

__version__ = "1.0.0"

__all__ = [
    "config",
    "io_dicom",
    "imgutils",
    "skullstrip",
    "preprocess",
    "nuisance",
    "atlas_roi",
    "connectivity",
    "graphmetrics",
    "stats",
    "visualize",
    "pipeline",
]
