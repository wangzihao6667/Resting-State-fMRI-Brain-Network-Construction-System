"""标准空间资源: MNI152 模板、AAL3 分区、目标网格.

项目自带的 ``atlas/atlas`` 目录下有 4 个文件:

* ``AAL3.nii``            —— AAL3 分区图谱 (166 区, MNI 2mm, 91x109x91)
* ``AAL3.nii.txt``        —— 分区编号与英文名
* ``mask.nii``            —— 课程提供的全脑二值掩膜 (MNI 2mm)
* ``AAL_90_region_info.xls`` —— AAL90 分区说明

另外, 为提升空间标准化的精度, 项目还打包了
``tpl-MNI152NLin2009cAsym_res-02_T1w.nii.gz`` (及配套脑掩膜), 即
TemplateFlow 发布的 MNI152NLin2009cAsym 2mm T1 模板。有了同模态的
T1 模板, 12 自由度仿射配准就可以用 NCC 完成(SPM 的做法), 比"脑壳对脑壳"
的掩膜配准准得多。若该文件缺失, 程序会自动退化为使用 ``mask.nii``。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, imgutils

TEMPLATE_T1 = config.ATLAS_DIR / "tpl-MNI152NLin2009cAsym_res-02_T1w.nii.gz"
TEMPLATE_BRAIN = config.ATLAS_DIR / \
    "tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz"
TEMPLATE_TPM = {
    "csf": config.ATLAS_DIR / "tpl-MNI152NLin2009cAsym_res-02_label-CSF_probseg.nii.gz",
    "gm": config.ATLAS_DIR / "tpl-MNI152NLin2009cAsym_res-02_label-GM_probseg.nii.gz",
    "wm": config.ATLAS_DIR / "tpl-MNI152NLin2009cAsym_res-02_label-WM_probseg.nii.gz",
}


# --------------------------------------------------------------------------
# AAL 分区名称
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def aal_labels() -> dict:
    """读取 AAL3.nii.txt, 返回 ``{编号: 英文名}``。"""
    out = {}
    p = Path(config.ATLAS_LABEL_FILE)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            out[int(parts[0])] = parts[1]
    return out


def short_name(name: str) -> str:
    """把 AAL 区域名压缩成适合画图轴上显示的短名。"""
    name = name.replace("Cerebellum_", "Cb_").replace("Temporal_", "Temp_")
    name = name.replace("Frontal_", "Front_").replace("Occipital_", "Occ_")
    name = name.replace("Parietal_", "Par_").replace("Cingulate_", "Cing_")
    name = name.replace("Hippocampus", "Hipp").replace("ParaHippocampal", "PHipp")
    name = name.replace("Supp_Motor_Area", "SMA").replace("Rolandic_Oper", "RolOp")
    name = name.replace("Paracentral_Lobule", "ParaCL").replace("SupraMarginal", "SupMarg")
    name = name.replace("Precentral", "PreC").replace("Postcentral", "PostC")
    return name


# --------------------------------------------------------------------------
# 网格
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """一个标准空间网格。"""

    shape: tuple
    affine: np.ndarray

    @property
    def zooms(self):
        return tuple(np.sqrt((self.affine[:3, :3] ** 2).sum(axis=0)))

    @property
    def voxel_volume(self) -> float:
        return float(abs(np.linalg.det(self.affine[:3, :3])))


def mni_grid(mm: float = 3.0) -> Grid:
    """覆盖整个脑的 MNI 网格 (以 z 轴为主, RAS 方向)。"""
    shape = (int(round(180 / mm)) + 1, int(round(216 / mm)) + 1,
             int(round(180 / mm)) + 1)
    affine = np.diag([mm, mm, mm, 1.0])
    affine[:3, 3] = [-90.0, -126.0, -72.0]
    return Grid(shape=shape, affine=affine)


# --------------------------------------------------------------------------
# 载入
# --------------------------------------------------------------------------
@dataclass
class Template:
    t1: np.ndarray
    affine: np.ndarray
    brain: np.ndarray | None
    source: str


@lru_cache(maxsize=1)
def load_template() -> Template | None:
    """载入 MNI152 T1 模板(带脑掩膜), 缺失时返回 None。"""
    if not TEMPLATE_T1.exists():
        return None
    t1, aff, _ = imgutils.load_nifti(TEMPLATE_T1)
    t1 = np.asarray(t1, np.float32)
    brain = None
    if TEMPLATE_BRAIN.exists():
        b, baff, _ = imgutils.load_nifti(TEMPLATE_BRAIN)
        if b.shape == t1.shape and np.allclose(baff, aff):
            brain = np.asarray(b, np.float32) > 0.5
    if brain is None:
        m = t1 > np.percentile(t1[t1 > 0], 30)
        brain = imgutils.clean_mask(m, iters=2)
    return Template(t1=t1, affine=aff, brain=brain,
                    source=str(TEMPLATE_T1.name))


@lru_cache(maxsize=1)
def load_aal():
    """载入 AAL3 分区图谱, 返回 (labels_vol, affine, names)。"""
    vol, aff, _ = imgutils.load_nifti(config.ATLAS_FILE)
    vol = np.rint(np.asarray(vol)).astype(np.int16)
    return vol, aff, aal_labels()


@lru_cache(maxsize=1)
def load_course_mask():
    """载入课程提供的 MNI 脑掩膜。"""
    m, aff, _ = imgutils.load_nifti(config.ATLAS_MASK_FILE)
    return np.asarray(m, np.float32) > 0.5, aff


def resample_aal_to(grid: Grid, node_set: str = "AAL3_166"):
    """把 AAL3 分区重采样到目标网格.

    Returns
    -------
    labels : ndarray (int16)
        目标网格上最近邻插值后的分区编号。
    ids : list[int]
        实际存在的分区编号(升序)。
    names : list[str]
        与 ``ids`` 对应的名称。
    """
    vol, aff, names_all = load_aal()
    lab = imgutils.resample_to_grid(vol.astype(np.float32), aff, grid.shape,
                                    grid.affine, order=0)
    lab = np.rint(lab).astype(np.int16)
    ids = [int(i) for i in np.unique(lab) if i > 0]
    if node_set == "cerebral":
        ids = [i for i in ids if not _is_cerebellar(names_all.get(i, ""))]
    names = [names_all.get(i, f"Region_{i}") for i in ids]
    return lab, ids, names


def _is_cerebellar(name: str) -> bool:
    return name.startswith("Cerebellum") or name.startswith("Vermis")


def region_centroids(labels: np.ndarray, grid: Grid, ids) -> np.ndarray:
    """每个分区的质心 (mm, Nx3)。"""
    out = []
    for i in ids:
        m = labels == i
        if not m.any():
            out.append([np.nan, np.nan, np.nan])
            continue
        out.append(imgutils.centroid_mm(m, grid.affine))
    return np.asarray(out, float)


def region_sizes(labels: np.ndarray, ids) -> np.ndarray:
    return np.array([int((labels == i).sum()) for i in ids], int)


# --------------------------------------------------------------------------
# 组织掩膜 (MNI 空间)
# --------------------------------------------------------------------------
_TISSUE_CACHE: dict = {}


def tissue_masks(grid: Grid, verbose: bool = False) -> dict:
    """在目标网格上给出白质 / 灰质 / 脑脊液掩膜.

    优先使用 MNI152NLin2009cAsym 自带的组织概率图 (TPM, 2 mm), 概率 > 0.5
    的体素作为该组织掩膜, 并做小幅侵蚀; 若概率图缺失, 退化为对 MNI152 T1
    模板做分位数分割。

    Returns
    -------
    dict
        ``{"wm": mask, "gm": mask, "csf": mask, "brain": mask}``
    """
    from scipy import ndimage as ndi

    key = (tuple(grid.shape), tuple(np.round(grid.affine.ravel(), 3)))
    if key in _TISSUE_CACHE:
        return _TISSUE_CACHE[key]

    tmpl = load_template()
    struct = np.ones((3, 3, 3), bool)
    if tmpl is None:
        z = np.zeros(grid.shape, bool)
        out = {"wm": z, "gm": z.copy(), "csf": z.copy(), "brain": z.copy()}
        _TISSUE_CACHE[key] = out
        return out

    brain = imgutils.resample_to_grid(tmpl.brain.astype(np.float32), tmpl.affine,
                                      grid.shape, grid.affine, order=0) > 0.5
    probs = {}
    have_tpm = all(p.exists() for p in TEMPLATE_TPM.values())
    if have_tpm:
        for k, p in TEMPLATE_TPM.items():
            d, aff, _ = imgutils.load_nifti(p)
            probs[k] = imgutils.resample_to_grid(np.asarray(d, np.float32), aff,
                                                 grid.shape, grid.affine, order=1)
        # 白质/灰质取概率 > 0.5; 脑脊液取 > 0.3 并限制在脑内深处, 使掩膜主要
        # 覆盖脑室而不是脑沟表面的一薄层液体。
        deep = ndi.binary_erosion(brain, struct, iterations=2)
        out = {"wm": (probs["wm"] > 0.5) & brain,
               "gm": (probs["gm"] > 0.5) & brain,
               "csf": (probs["csf"] > 0.30) & deep}
    else:
        t1 = imgutils.resample_to_grid(tmpl.t1, tmpl.affine, grid.shape,
                                       grid.affine, order=1)
        inner = ndi.binary_erosion(brain, struct, iterations=1)
        vals_in = t1[inner]
        q_csf = float(np.percentile(vals_in, 15))
        q_wm = float(np.percentile(vals_in, 55))
        out = {"csf": (t1 <= q_csf) & inner, "wm": (t1 >= q_wm) & inner,
               "gm": inner & ~((t1 <= q_csf) | (t1 >= q_wm)), "brain": brain}
    out["brain"] = brain
    if verbose:
        vox = grid.voxel_volume / 1000.0
        print(f"   [tissue] 网格 {grid.shape} (TPM={'是' if have_tpm else '否'}): "
              f"WM {out['wm'].sum() * vox:.0f} mL, GM {out['gm'].sum() * vox:.0f} mL, "
              f"CSF {out['csf'].sum() * vox:.0f} mL")
    _TISSUE_CACHE[key] = out
    return out
