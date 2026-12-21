# 静息态 fMRI 脑网络构建系统

> 《生物医学影像技术》(12295002) 课程项目 · 汪子豪 24120741
> 纯 Python 实现：DICOM 读取 → 预处理 → AAL3 脑网络构建 → 图论分析 → 可视化界面

---

## 1. 这是什么

一套**不依赖 SPM / FSL / AFNI** 的 rs-fMRI 脑功能网络分析工具，用 Python 从零实现了
从 Siemens MOSAIC 原始 DICOM 到脑网络图论指标的完整链路，并配有一个四标签页的
图形界面（数据导入 / 数据预处理 / 脑网络构建 / 结果呈现）。

主要特点：

* **完整** —— 11 个功能模块，覆盖读取、层时间校正、头动校正与 FD、仿射标准化、
  平滑、aCompCor、带通滤波、ROI 提取、功能连接、阈值化、图论与统计；
* **可检查** —— 每一步的中间量（运动参数、配准矩阵、设计矩阵、阈值、连接矩阵）
  都可以导出与可视化，配准 NCC、FD、分半信度等质控指标齐全；
* **可复现** —— 固定随机种子、结果缓存、参数可序列化为 JSON，命令行与界面共用同一套函数；
* **针对真实数据** —— 解决了两个 ADNI 数据上的实际坑（见第 5 节）。

## 2. 快速开始

```bash
# 1) 安装依赖（建议 Python 3.10+）
pip install -r requirements.txt

# 2) 准备数据：按下面的目录结构放好 DICOM
#    data/data/<组名>/FunRaw/<被试>/*.dcm
#    data/data/<组名>/T1Raw/<被试>/*.dcm

# 3) 命令行一键跑完整流程（约 3 分钟/被试）
python run_pipeline.py

# 4) 或者启动图形界面
python run_gui.py
```

跑完后结果在：

| 目录 | 内容 |
| --- | --- |
| `outputs/figures/` | 20 余张质控与结果图（连接矩阵、玻璃脑、环形图、指标对比等） |
| `outputs/tables/` | 被试汇总、全局/节点指标、连接矩阵、ROI 时间序列（CSV/JSON） |
| `outputs/logs/` | 运行日志 |
| `outputs/cache/` | 可复用的 4D NIfTI 与中间结果 |

常用参数：

```bash
python run_pipeline.py --group control          # 只跑对照组
python run_pipeline.py --no-cache               # 不用缓存，从头算
python run_pipeline.py --fwhm 8 --density 0.2   # 改平滑核与网络密度
python run_pipeline.py --bandpass off --no-stc  # 关掉带通 / 层时间校正
python run_pipeline.py --save-config my.json    # 把参数存成模板
python run_pipeline.py --config my.json         # 用模板参数运行
```

## 3. 目录结构

```
rsfmri_brainnet/
├── rsfmri_net/              # 核心包
│   ├── config.py            # 参数与路径（PipelineConfig，可存/读 JSON）
│   ├── io_dicom.py          # DICOM 读取、MOSAIC 解码、仿射构造
│   ├── imgutils.py          # 重采样、平滑、NCC、形态学
│   ├── registration.py      # 刚体/仿射配准、互信息、惯性主轴初值
│   ├── skullstrip.py        # Otsu 阈值、脑掩膜、组织分割
│   ├── template.py          # MNI152 模板、AAL3、标准网格、组织概率图
│   ├── preprocess.py        # 预处理链（STC/头动/标准化/平滑/层序判定）
│   ├── nuisance.py          # Friston-24、aCompCor、带通滤波
│   ├── atlas_roi.py         # AAL ROI 时间序列提取
│   ├── connectivity.py      # Pearson/Spearman/偏相关、Fisher-z、阈值化、信度
│   ├── graphmetrics.py      # 聚类系数、路径长度、效率、模块度、小世界性
│   ├── stats.py             # 置换检验、FDR、分半信度、ICC
│   ├── visualize.py         # 全部作图函数
│   ├── pipeline.py          # 流程编排、缓存、结果保存
│   └── gui.py               # tkinter 图形界面
├── atlas/atlas/             # AAL3 图谱、课程 MNI 掩膜、MNI152 模板与 TPM
├── data/                    # 输入数据（不随包分发）
├── docs/                    # 文档与生成脚本
│   ├── 开题报告_静息态fMRI脑网络构建.docx      # 开题报告（7 页）
│   ├── 开题报告PPT_静息态fMRI脑网络构建.pptx   # 开题答辩 PPT（18 页，项目未开展：背景/路线/预期结果）
│   ├── 项目总结报告_静息态fMRI脑网络构建.docx  # 结题报告（11 页，按课程格式）
│   ├── 答辩PPT_静息态fMRI脑网络构建.pptx       # 结题答辩 PPT（17 页）
│   ├── 项目数据与结果详解_静息态fMRI脑网络构建.docx  # 配套详解（15 页：数据组织/两组差异/处理步骤/术语/结果）
│   ├── build_proposal.py / build_proposal_ppt.py / build_report.py / build_ppt.py
│   ├── build_explain_doc.py            # 生成上面那份「数据与结果详解」
│   └── docx_utils.py                     # 报告排版工具（字体/行距/页边距/页码）
├── outputs/                 # 全部输出
├── tools/                   # 开发期自检脚本（合成数据单元测试、配准/方向诊断等）
├── run_pipeline.py          # 命令行入口
├── run_gui.py               # 图形界面入口
└── requirements.txt
```

## 4. 流水线参数（默认值）

| 步骤 | 默认 | 说明 |
| --- | --- | --- |
| 丢弃初始帧 | 10 | 等待磁化稳态 |
| 层时间校正 | 开（升序） | 参考中层；可选降序/隔层 |
| 头动校正 | 6 自由度刚体，两遍 | 参考体积先用首帧、再用均值像 |
| 空间标准化 | 9 自由度仿射，3 mm 网格 | 脑掩膜配准 + 惯性主轴初值 + 层序自动判定 |
| 平滑 | FWHM 6 mm | 高斯核 |
| 去趋势 | 常数 + 二次趋势 | |
| 头动回归 | Friston-24 | 6 参数 + 差分 + 平方 |
| aCompCor | WM 5 + CSF 5 | 取自 MNI152 组织概率图 |
| 带通 | 0.01–0.08 Hz | 4 阶零相位 Butterworth |
| 网络阈值 | 15% 密度 | 150 节点 → 1676 条边 |
| 小世界零模型 | 10 个随机图 | 保持度分布（Maslov-Sneppen） |

## 5. 两个针对真实数据的“坑”

**(1) MOSAIC 层序方向可能相反。**
ADNI 的 `br_raw`（brushed）与 `raw` 两类文件的 MOSAIC 拼图层序相反。若一律按
DICOM 头文件给出的层轴方向解释，患者组的脑会被重建为**上下颠倒**——此时配准仍能
“收敛”，标准化 NCC 也有 0.357，肉眼看图还会觉得“像一张脑”。本项目的
`preprocess.detect_orientation()` 会分别按正序/反序做一次粗配准并取优，患者组因此
把 NCC 提升到 0.539，并在日志中记录判定结果。

**(2) 低分辨率 EPI 在头部偏转较大时配准易失败。**
EPI 灰度对比弱，若头部在扫描仪内偏转 20° 以上，Powell 容易停在错误的局部极小
（表现为脑被“拧”成细长条）。`registration.moments_init()` 用脑掩膜体素物理坐标
协方差矩阵的特征向量（**惯性主轴**）给出旋转初值、用特征值之比给出尺度初值，
再在粗分辨率下从 4 种主轴符号组合中择优，使优化从正确的盆地出发。

## 6. 结果自检

`tools/` 下的脚本可用于验证实现是否正确：

```bash
python tools/test_registration_unit.py   # 合成数据：已知变换能否被恢复（NCC→1.0）
python tools/check_dicom.py              # DICOM 几何：EPI 与 T1 质心是否一致
python tools/check_variants.py control   # 层序 × 剪切 四种组合的标准化对比图
python tools/regen_figs.py               # 从缓存结果重出图（不重跑预处理）
```

例如 `test_registration_unit.py` 的输出应类似：

```
A) 扰动后 NCC = 0.6216  (应明显 < 1)
   刚体: score=0.9975 恢复后 NCC=0.9978
   仿射: score=0.9995 恢复后 NCC=0.9997  尺度=[0.959 0.966 0.965]
B) 预对齐+刚体: score=0.9999 恢复后 NCC=1.0000
   MI 刚体: score(NMI)=0.9476
```

## 7. 引用与致谢

图谱与模板：AAL3 (Rolls et al., 2020)、MNI152NLin2009cAsym (TemplateFlow)、
课程提供的 MNI 脑掩膜与 AAL 分区清单。
方法学参考见 `docs/` 中报告的参考文献（24 篇）。

## 8. 常见问题

**Q：找不到数据？** 确认目录为 `data/data/<组名>/{FunRaw,T1Raw}/<被试>/*.dcm`，
或修改 `rsfmri_net/config.py` 中的 `DATA_DIR`。

**Q：界面里中文字体显示为方块？** 需要系统安装「微软雅黑」或「黑体」；
`visualize.setup_style()` 会自动回退到 DejaVu Sans。

**Q：跑得很慢？** 逐帧刚体配准是主要耗时项（约 0.25 s/帧）。可以先跑单个被试
（`--group control`），或复用 `outputs/cache` 中的 4D NIfTI。

**Q：想换图谱/节点集？** 修改 `--node-set cerebral` 只保留大脑区；
如需其他图谱，替换 `atlas/atlas/AAL3.nii` 与 `AAL3.nii.txt` 即可（编号需从 1 连续）。
