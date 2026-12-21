"""全局参数与路径配置.

设计原则
--------
1. 所有路径都可以由 ``ROOT`` 推导出来, 不写死绝对路径, 便于拷贝到别的机器;
2. 所有可调参数集中在 :class:`PipelineConfig`, 支持保存/加载 JSON,
   GUI 与命令行共用同一份配置。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
#: 包所在目录 (rsfmri_net/)
PKG_DIR = Path(__file__).resolve().parent
#: 项目根目录 (包含 data/ atlas/ outputs/ docs/ 的那一层)
ROOT = PKG_DIR.parent

DATA_DIR = ROOT / "data"
ATLAS_DIR = ROOT / "atlas" / "atlas"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
NII_DIR = OUTPUT_DIR / "nifti"
TAB_DIR = OUTPUT_DIR / "tables"
CACHE_DIR = OUTPUT_DIR / "cache"
LOG_DIR = OUTPUT_DIR / "logs"

for _d in (OUTPUT_DIR, FIG_DIR, NII_DIR, TAB_DIR, CACHE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 数据集描述 (由课程提供的数据目录结构决定)
# --------------------------------------------------------------------------
#: 组名 -> 目录名 (相对 data/data)
GROUPS = {"control": "control", "patient": "patient"}

#: 组名中文显示
GROUP_CN = {"control": "对照组 (Control)", "patient": "患者组 (Patient)"}

ATLAS_FILE = ATLAS_DIR / "AAL3.nii"
ATLAS_LABEL_FILE = ATLAS_DIR / "AAL3.nii.txt"
ATLAS_MASK_FILE = ATLAS_DIR / "mask.nii"


# --------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """整条流水线的参数.

    Attributes
    ----------
    n_discard : int
        丢弃的初始时间点(磁化达到稳态+被试适应), DPARSF 默认 10。
    tr : float or None
        重复时间(s)。None 表示从 DICOM 头读取。
    slice_timing : bool
        是否做层时间校正。
    slice_order : str
        ``"ascending"``(升序, Siemens 默认) / ``"descending"`` / ``"interleaved"``。
    ref_slice : int or None
        层时间校正的参考层, None 表示取中间层。
    realign : bool
        是否做头动校正(6 自由度刚体配准)。
    interp_order : int
        重采样插值阶数, 1=三线性, 3=三次样条。
    norm_voxel_mm : float
        标准化后重采样的体素尺寸(mm)。
    fwhm : float
        空间平滑核 FWHM(mm), 0 表示不平滑。
    detrend_order : int
        去趋势多项式阶数, 1=线性, 2=二次。
    bandpass : tuple
        带通滤波器通带 (low, high) Hz, None 表示不滤波。
    filter_order : int
        Butterworth 滤波器阶数。
    nuisance_motion : bool
        是否回归 Friston-24 头动参数。
    nuisance_compcor : bool
        是否回归 aCompCor (白质/脑脊液前 5 个主成分)。
    n_compcor : int
        aCompCor 主成分个数。
    fd_threshold : float
        帧位移(FD)剔除阈值(mm), 0 表示不做 scrubbing。
    atlas_node_set : str
        ``"AAL3_166"`` 全部 166 区; ``"cerebral"`` 仅大脑区(排除小脑/蚓部)。
    conn_metric : str
        连边度量, 目前支持 ``"pearson"`` / ``"spearman"`` / ``"partial"``。
    fisher_z : bool
        r 是否转 Fisher-z。
    thresh_method : str
        ``"proportional"``(按密度) / ``"absolute"``(按阈值) / ``"none"``。
    thresh_value : float
        密度(如 0.15) 或相关系数阈值(如 0.3)。
    use_abs : bool
        阈值化时是否使用 |r|。
    seed : int
        随机数种子(置换检验)。
    n_perm : int
        置换次数。
    """

    # --- 预处理 ---
    n_discard: int = 10
    tr: float | None = None
    auto_orient: bool = True
    slice_timing: bool = True
    slice_order: str = "ascending"
    ref_slice: int | None = None
    realign: bool = True
    interp_order: int = 3
    norm_voxel_mm: float = 3.0
    fwhm: float = 6.0

    # --- 噪声回归 / 滤波 ---
    detrend_order: int = 2
    bandpass: tuple | None = (0.01, 0.08)
    filter_order: int = 4
    nuisance_motion: bool = True
    nuisance_compcor: bool = True
    n_compcor: int = 5
    fd_threshold: float = 0.0

    # --- 网络构建 ---
    atlas_node_set: str = "AAL3_166"
    conn_metric: str = "pearson"
    fisher_z: bool = True
    thresh_method: str = "proportional"
    thresh_value: float = 0.15
    use_abs: bool = True

    # --- 统计 ---
    seed: int = 2024
    n_perm: int = 200

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("bandpass") is not None:
            d["bandpass"] = list(d["bandpass"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in known}
        if kw.get("bandpass") is not None:
            kw["bandpass"] = tuple(kw["bandpass"])
        return cls(**kw)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "PipelineConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------
    def describe(self) -> str:
        """返回人类可读的参数摘要(用于日志/报告)。"""
        bp = "关闭" if not self.bandpass else f"{self.bandpass[0]}-{self.bandpass[1]} Hz"
        return (
            f"丢弃时间点={self.n_discard}, 层时间校正={'开' if self.slice_timing else '关'}"
            f"({self.slice_order}), 头动校正={'开' if self.realign else '关'}, "
            f"标准化体素={self.norm_voxel_mm}mm, 平滑 FWHM={self.fwhm}mm, "
            f"去趋势阶数={self.detrend_order}, 带通={bp}, "
            f"aCompCor={'开' if self.nuisance_compcor else '关'}({self.n_compcor} 成分), "
            f"FD 剔除阈值={self.fd_threshold}mm, 节点集={self.atlas_node_set}, "
            f"阈值={self.thresh_method}:{self.thresh_value}"
        )


#: 默认配置实例
DEFAULT_CONFIG = PipelineConfig()


def _resolve_data_root(base: Path) -> Path:
    """在 ``data`` 与其下的 ``data`` 子目录之间找到真正存放组目录的那一层。"""
    for cand in (base / "data", base):
        if cand.is_dir():
            subs = [p for p in cand.iterdir() if p.is_dir()
                    and (p / "FunRaw").is_dir()]
            if subs:
                return cand
    return base


def list_subjects(data_dir: Path | None = None) -> list[dict]:
    """扫描数据目录, 返回被试列表.

    Returns
    -------
    list of dict
        每个元素形如::

            {"group": "control", "subject": "002_S_0413_2017-06-21",
             "fun_dir": Path, "t1_dir": Path, "n_fun": 197, "n_t1": 176,
             "label": "control/002_S_0413_2017-06-21"}

    目录约定: ``data/data/<group>/{FunRaw,T1Raw}/<subject>/*.dcm``
    """
    base = _resolve_data_root(Path(data_dir) if data_dir else DATA_DIR)
    out: list[dict] = []
    if not base.is_dir():
        return out
    for group in sorted(p.name for p in base.iterdir() if p.is_dir()):
        fun_root = base / group / "FunRaw"
        t1_root = base / group / "T1Raw"
        if not fun_root.is_dir():
            continue
        for sub in sorted(p.name for p in fun_root.iterdir() if p.is_dir()):
            t1_dir = t1_root / sub
            n_fun = len([f for f in fun_root.joinpath(sub).iterdir() if f.is_file()])
            n_t1 = len([f for f in t1_dir.iterdir() if f.is_file()]) if t1_dir.is_dir() else 0
            out.append(
                {
                    "group": group,
                    "subject": sub,
                    "fun_dir": fun_root / sub,
                    "t1_dir": t1_dir if t1_dir.is_dir() else None,
                    "n_fun": n_fun,
                    "n_t1": n_t1,
                    "label": f"{group}/{sub}",
                }
            )
    return out
