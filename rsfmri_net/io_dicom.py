"""DICOM 读取: 支持 Siemens MOSAIC 4D 序列与普通 3D 层序列.

ADNI 提供的 rsfMRI 数据是 Siemens Prisma 的 ``*epfid2d1_64`` 序列,
每个 DICOM 文件存放一个时间点、48 层图像, 以 7x7 的 MOSAIC 方式拼成
448x448 的大图(每块 64x64)。本模块负责:

1. 按 ``InstanceNumber`` 恢复时间顺序(ADNI 文件名中的时间戳并不等于
   采集顺序, 必须依赖 InstanceNumber / AcquisitionTime);
2. 解码 MOSAIC 拼图 -> (64, 64, 48) 体数据;
3. 根据 ``ImageOrientationPatient`` / ``ImagePositionPatient`` /
   ``PixelSpacing`` / ``SpacingBetweenSlices`` 构造 NIfTI 仿射矩阵
   (DICOM 的 LPS -> NIfTI 的 RAS 需要翻转前两个轴);
4. 组装成 4D 数组 (x, y, z, t)。
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

from . import imgutils

# Siemens 私有标签
_TAG_MOSAIC_SLICES = (0x0019, 0x100A)   # NumberOfImagesInMosaic
_TAG_SLICE_MEAS_DUR = (0x0019, 0x100B)

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class SeriesMeta:
    """一个 DICOM 序列的元信息。"""

    folder: str = ""
    modality: str = "MR"
    series_description: str = ""
    protocol: str = ""
    manufacturer: str = ""
    model: str = ""
    field_strength: float = 0.0
    patient_id: str = ""
    patient_name: str = ""
    patient_sex: str = ""
    patient_age: str = ""
    study_date: str = ""
    tr: float = 0.0            # s
    te: float = 0.0            # ms
    ti: float = 0.0            # ms
    flip_angle: float = 0.0
    n_files: int = 0
    n_volumes: int = 1
    n_slices: int = 0
    shape: tuple = ()
    zooms: tuple = ()
    is_mosaic: bool = False
    slice_axis_values: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def as_text(self) -> str:
        lines = [
            f"目录            : {self.folder}",
            f"序列描述        : {self.series_description}",
            f"设备            : {self.manufacturer} {self.model} "
            f"{self.field_strength:g}T",
            f"被试            : {self.patient_id} {self.patient_sex} "
            f"{self.patient_age}",
            f"TR/TE/TI/FA     : {self.tr * 1000:.0f} ms / {self.te:g} ms / "
            f"{self.ti:g} ms / {self.flip_angle:g}°",
            f"文件数/时间点   : {self.n_files} / {self.n_volumes}",
            f"图像矩阵        : {self.shape}  (体素 {self.zooms and tuple(round(z, 3) for z in self.zooms)} mm)",
            f"MOSAIC 拼图     : {'是' if self.is_mosaic else '否'}",
        ]
        lines += [f"备注            : {n}" for n in self.notes]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------
def _get(ds, name, default=None):
    v = getattr(ds, name, default)
    return default if v is None or v == "" else v


def _num(v, default=0.0):
    try:
        if isinstance(v, (list, tuple)):
            return float(v[0])
        return float(v)
    except Exception:
        return default


def _affine_from_dicom(iop, ipp, pixel_spacing, slice_spacing, n_slices):
    """由 DICOM 方向余弦构造 NIfTI (RAS) 仿射矩阵.

    DICOM 的 IOP 前 3 个分量是"行方向"(列索引增加的方向), 后 3 个是
    "列方向"(行索引增加的方向); 法向量 = 行 x 列。
    """
    iop = np.asarray(iop, float).ravel()
    row_dir = iop[:3]          # 沿列(index j)增加方向
    col_dir = iop[3:6]         # 沿行(index i)增加方向
    normal = np.cross(row_dir, col_dir)

    ps = np.asarray(pixel_spacing, float).ravel()
    sp_row, sp_col = ps[0], ps[1] if ps.size > 1 else ps[0]

    affine = np.eye(4)
    affine[:3, 0] = col_dir * sp_row     # i 方向
    affine[:3, 1] = row_dir * sp_col     # j 方向
    affine[:3, 2] = normal * slice_spacing
    affine[:3, 3] = np.asarray(ipp, float).ravel()[:3]
    return LPS_TO_RAS @ affine


def _decode_mosaic(px: np.ndarray, n_slices: int) -> np.ndarray:
    """把 Siemens MOSAIC 大图切成 3D 体数据.

    MOSAIC 按行优先放置切片: 第 k 片位于 (k // g, k % g), g=ceil(sqrt(n))。
    """
    g = int(np.ceil(np.sqrt(n_slices)))
    nrow, ncol = px.shape
    tr_, tc = nrow // g, ncol // g
    vol = np.empty((tr_, tc, n_slices), dtype=np.float32)
    for k in range(n_slices):
        r, c = divmod(k, g)
        vol[:, :, k] = px[r * tr_:(r + 1) * tr_, c * tc:(c + 1) * tc]
    return vol


def _read_header(f: Path) -> pydicom.Dataset:
    return pydicom.dcmread(str(f), stop_before_pixels=True, force=True)


def _read_pixels(f: Path) -> np.ndarray:
    """单独读取像素数据(头信息已在前面用 stop_before_pixels 扫描过)。"""
    ds = pydicom.dcmread(str(f), force=True)
    return ds.pixel_array.astype(np.float32)


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def read_dicom_series(folder: str | os.PathLike, *, mosaic_reverse_z: bool = False,
                      max_volumes: int | None = None, verbose: bool = False):
    """读取一个 DICOM 序列目录.

    Parameters
    ----------
    folder : path
        包含 .dcm 文件的目录。
    mosaic_reverse_z : bool
        是否把 MOSAIC 解出的层序反转(用于个别序列层序相反的情况)。
    max_volumes : int, optional
        仅读取前 N 个时间点(调试用)。

    Returns
    -------
    data : ndarray
        4D (x, y, z, t) float32; 单个体数据时返回 3D。
    affine : ndarray (4, 4)
        RAS 仿射。
    meta : SeriesMeta
    """
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"目录中没有文件: {folder}")

    headers = []
    for f in files:
        try:
            ds = _read_header(f)
            if not hasattr(ds, "Rows"):
                continue
            headers.append((f, ds))
        except Exception:
            continue
    if not headers:
        raise RuntimeError(f"无法解析任何 DICOM 文件: {folder}")

    # ---- 时间 / 层 排序 ------------------------------------------------
    def _key(item):
        f, ds = item
        inst = int(_num(getattr(ds, "InstanceNumber", 0), 0))
        acq = _num(getattr(ds, "AcquisitionTime", 0), 0)
        ipp = np.asarray(getattr(ds, "ImagePositionPatient", [0, 0, 0]), float)
        return (inst, acq, ipp[2])

    headers.sort(key=_key)
    ds0 = headers[0][1]

    image_type = [str(t) for t in getattr(ds0, "ImageType", [])]
    is_mosaic = ("MOSAIC" in image_type) or (_TAG_MOSAIC_SLICES in ds0)

    meta = SeriesMeta(
        folder=str(folder),
        modality=str(_get(ds0, "Modality", "MR")),
        series_description=str(_get(ds0, "SeriesDescription", "")),
        protocol=str(_get(ds0, "ProtocolName", "")),
        manufacturer=str(_get(ds0, "Manufacturer", "")),
        model=str(_get(ds0, "ManufacturerModelName", "")),
        field_strength=_num(_get(ds0, "MagneticFieldStrength", 0)),
        patient_id=str(_get(ds0, "PatientID", "")),
        patient_name=str(_get(ds0, "PatientName", "")),
        patient_sex=str(_get(ds0, "PatientSex", "")),
        patient_age=str(_get(ds0, "PatientAge", "")),
        study_date=str(_get(ds0, "StudyDate", "")),
        tr=_num(_get(ds0, "RepetitionTime", 0)) / 1000.0,
        te=_num(_get(ds0, "EchoTime", 0)),
        ti=_num(_get(ds0, "InversionTime", 0)),
        flip_angle=_num(_get(ds0, "FlipAngle", 0)),
        n_files=len(headers),
        is_mosaic=is_mosaic,
    )

    iop = _get(ds0, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])
    ps = _get(ds0, "PixelSpacing", [1.0, 1.0])
    sp_btw = _num(_get(ds0, "SpacingBetweenSlices", 0), 0.0)
    thick = _num(_get(ds0, "SliceThickness", 1.0), 1.0)

    # ---------------- MOSAIC (4D) ----------------
    if is_mosaic:
        n_slices = int(ds0[_TAG_MOSAIC_SLICES].value)
        if max_volumes:
            headers = headers[:max_volumes]
        n_vol = len(headers)
        vol0 = _decode_mosaic(_read_pixels(headers[0][0]), n_slices)
        nx, ny, nz = vol0.shape
        data = np.empty((nx, ny, nz, n_vol), dtype=np.float32)
        data[..., 0] = vol0
        for t, (f, ds) in enumerate(headers[1:], start=1):
            if ds.Rows != headers[0][1].Rows:
                break
            data[..., t] = _decode_mosaic(_read_pixels(f), n_slices)
            if verbose and t % 50 == 0:
                print(f"    read {t}/{n_vol} volumes")

        if mosaic_reverse_z:
            data = data[:, :, ::-1, :]
            meta.notes.append("MOSAIC 层序已反转 (mosaic_reverse_z=True)")

        slice_spacing = sp_btw if sp_btw > 0 else thick
        ipp = _get(ds0, "ImagePositionPatient", [0, 0, 0])
        if mosaic_reverse_z:
            # 反转后第一层的物理位置 = 原末层位置
            normal = np.cross(np.asarray(iop, float)[:3], np.asarray(iop, float)[3:6])
            ipp = np.asarray(ipp, float) + normal * slice_spacing * (nz - 1)
        affine = _affine_from_dicom(iop, ipp, ps, slice_spacing, nz)
        meta.n_volumes = data.shape[-1]
        meta.n_slices = nz
        meta.shape = data.shape[:3]
        meta.zooms = (float(ps[1]), float(ps[0]), float(slice_spacing))
        return data, affine, meta

    # ---------------- 普通 3D 层序列 ----------------
    iop = np.asarray(iop, float).ravel()
    normal = np.cross(iop[:3], iop[3:6])
    recs = []
    for f, ds in headers:
        ipp = np.asarray(_get(ds, "ImagePositionPatient", [0, 0, 0]), float)
        recs.append((float(ipp @ normal), f, ds))
    recs.sort(key=lambda r: r[0])

    nz = len(recs)
    px0 = _read_pixels(recs[0][1])
    ny, nx = px0.shape
    data = np.empty((ny, nx, nz), dtype=np.float32)
    for k, (pos, f, ds) in enumerate(recs):
        data[..., k] = _read_pixels(f)

    positions = np.array([r[0] for r in recs])
    slice_spacing = float(np.median(np.diff(positions))) if nz > 1 else thick
    ipp = _get(recs[0][2], "ImagePositionPatient", [0, 0, 0])
    affine = _affine_from_dicom(iop, ipp, ps, slice_spacing, nz)

    meta.n_volumes = 1
    meta.n_slices = nz
    meta.shape = data.shape
    meta.zooms = (float(ps[1]), float(ps[0]), abs(slice_spacing))
    meta.slice_axis_values = positions.tolist()
    if abs(abs(slice_spacing) - thick) > 1e-3:
        meta.notes.append(f"层间距({slice_spacing:.3f}mm)与层厚({thick:.3f}mm)不一致")
    return data, affine, meta


def probe_series(folder: str | os.PathLike) -> SeriesMeta:
    """只读头信息, 快速返回 :class:`SeriesMeta`(不加载像素数据)。"""
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"目录中没有文件: {folder}")
    ds = _read_header(files[0])
    image_type = [str(t) for t in getattr(ds, "ImageType", [])]
    is_mosaic = ("MOSAIC" in image_type) or (_TAG_MOSAIC_SLICES in ds)
    n_slices = int(ds[_TAG_MOSAIC_SLICES].value) if is_mosaic else len(files)
    rows = int(_num(getattr(ds, "Rows", 0)))
    cols = int(_num(getattr(ds, "Columns", 0)))
    if is_mosaic:
        g = int(np.ceil(np.sqrt(n_slices)))
        rows, cols = rows // g, cols // g
    ps = _get(ds, "PixelSpacing", [1.0, 1.0])
    sp = _num(_get(ds, "SpacingBetweenSlices", 0), 0.0) or \
        _num(_get(ds, "SliceThickness", 1.0), 1.0)
    return SeriesMeta(
        folder=str(folder),
        modality=str(_get(ds, "Modality", "MR")),
        series_description=str(_get(ds, "SeriesDescription", "")),
        protocol=str(_get(ds, "ProtocolName", "")),
        manufacturer=str(_get(ds, "Manufacturer", "")),
        model=str(_get(ds, "ManufacturerModelName", "")),
        field_strength=_num(_get(ds, "MagneticFieldStrength", 0)),
        patient_id=str(_get(ds, "PatientID", "")),
        patient_name=str(_get(ds, "PatientName", "")),
        patient_sex=str(_get(ds, "PatientSex", "")),
        patient_age=str(_get(ds, "PatientAge", "")),
        study_date=str(_get(ds, "StudyDate", "")),
        tr=_num(_get(ds, "RepetitionTime", 0)) / 1000.0,
        te=_num(_get(ds, "EchoTime", 0)),
        ti=_num(_get(ds, "InversionTime", 0)),
        flip_angle=_num(_get(ds, "FlipAngle", 0)),
        n_files=len(files),
        n_volumes=len(files) if is_mosaic else 1,
        n_slices=n_slices,
        shape=(rows, cols, n_slices),
        zooms=(float(ps[1]), float(ps[0]), float(sp)),
        is_mosaic=is_mosaic,
    )


def convert_series_to_nifti(folder, out_path, *, mosaic_reverse_z: bool = False,
                            verbose: bool = False):
    """读取 DICOM 序列并保存为 NIfTI, 返回 (path, affine, meta)。"""
    data, affine, meta = read_dicom_series(
        folder, mosaic_reverse_z=mosaic_reverse_z, verbose=verbose
    )
    if data.ndim == 4:
        zooms = meta.zooms + (meta.tr if meta.tr > 0 else 1.0,)
    else:
        zooms = meta.zooms
    imgutils.save_nifti(data, affine, out_path, zooms=zooms,
                        descrip=meta.series_description)
    return str(out_path), affine, meta
