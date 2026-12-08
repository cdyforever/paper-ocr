<div align="center">

# Paper OCR

**全链路纯 ONNX 文档与数学公式识别引擎**

![Python](https://img.shields.io/badge/Python-3.10%20--%203.11-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.24-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![Text OCR](https://img.shields.io/badge/Text-PP--OCRv4-2EA44F)
![Formula Detect](https://img.shields.io/badge/MFD-YOLOv8l%20FP16-FF6F00)
![Formula Rec](https://img.shields.io/badge/MFR-UniMERNet--tiny%20KV-6E40C9)
![Runtime](https://img.shields.io/badge/Runtime-Zero%20Framework%20Deps-0A7EA4)

</div>

## 目录

- [项目简介](#项目简介)
- [推理流程图](#推理流程图)
- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [输入与输出](#输入与输出)
- [API 一览](#api-一览)
- [算法流程](#算法流程)
- [实测精度与性能](#实测精度与性能)
- [模型清单](#模型清单)
- [项目结构](#项目结构)
- [算法评审与优化空间](docs/ALGORITHM_REVIEW.md)
- [专题报告索引](#专题报告索引)
- [已知问题与限制](#已知问题与限制)

## 项目简介

`paper-ocr`（原名 `canpoint-ocr`）是一个面向试卷、教材和学术文档的**全链路纯 ONNX OCR 引擎**：输入整页文档照片或扫描图，输出按阅读顺序排列的**文本行与 LaTeX 公式**，并可直接拼接为带 `$...$` / `$$...$$` 的 Markdown 文档。

推理阶段完全脱离 PaddlePaddle、PyTorch 和 Transformers 运行时，仅依赖 `onnxruntime`、`opencv-python`、`numpy` 与 `tokenizers`。

项目核心解决了传统 OCR 管线在公式密集页面上的**结构性失效**问题（3000×4000 真实教材习题页 `test.jpg` 实测）：

| 对比维度 | 旧流程（DBNet 切行 → 行内 MFD） | 新流程（页面级解耦 `OnnxPagePipeline`） |
| :--- | :---: | :---: |
| 公式区域宽度覆盖率（30 题实测） | 60.3% | **100.0%** |
| 公式区域高度覆盖率（30 题实测） | 58.2% | **100.0%** |
| 公式完整覆盖数 | 10 / 30 | **30 / 30** |
| 公式识别平均语义相似度（10 题） | 51.2% | **93.7%** |
| 达标率（语义相似度 ≥ 80%） | 2 / 10 | **9 / 10** |

## 推理流程图

![页面 OCR 推理流程（纯 ONNX）](assets/page_inference_pipeline.svg)

> 可交互版本（深浅主题、导览视图、PNG/SVG 导出按钮）：[page_inference_pipeline.html](page_inference_pipeline.html)

## 核心特性

- **全链路纯 ONNX 推理**：文本检测/识别（PP-OCRv4）、公式检测（YOLOv8l MFD）、公式识别（UniMERNet-tiny）全部由 ONNX Runtime 执行，已通过 `verify_no_framework_deps.py` 拦截验证。
- **页面级公式/文本解耦**：先在整页执行公式检测并将公式区域涂白，再让 DBNet 仅在纯文本图上切行，消除 DBNet 按横向文本行先验切碎分式、根式和上下标的问题。
- **跨行合并框智能切分**：`FormulaDetectorONNX` 内置跨类去重、过高框连通域行聚类与分子/分母重合并，可将 757px 跨 4 题合并框拆回独立公式子框，平均语义相似度从 36.8% 提升至 62.4%。
- **KV Cache 自回归解码**：UniMERNet-tiny 导出为 `encoder` + `decoder_prefill` + `decoder_step`（FP16 合计 210.9 MB），与无缓存路径逐 token 100% 对齐，为 GPU 与批处理加速就绪。
- **语义级评估与全链路可视化**：提供 18 个验证与诊断脚本，支持导出 DBNet 概率图热力图、MFD 切分对比图以及语义归一化 LaTeX 评估。

## 快速开始

> [!IMPORTANT]
> 仓库不包含 `weights/` 目录下的模型权重（约 1.1 GB）和 `requirements.txt`。运行推理前需先安装运行时依赖，并通过 `onnx_pipeline/export/` 脚本生成或准备 ONNX 权重。

### 1. 安装运行时依赖

```bash
git clone https://github.com/cdyforever/paper-ocr.git
cd paper-ocr

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install onnxruntime opencv-python numpy pyclipper shapely tokenizers pillow
```

> 说明：`pyclipper` 与 `shapely` 用于 DBNet 多边形外扩（`DBPostProcess._unclip`）。若缺失这两个库，程序会回退为不外扩原始框，导致文字边缘被裁切。

### 2. 导出或准备 ONNX 权重

按顺序运行 `onnx_pipeline/export/` 下的导出脚本（导出阶段需要 PaddleOCR / PyTorch / Ultralytics，推理阶段不再需要）：

```bash
# 1. 文本检测与识别 (PaddleOCR PP-OCRv4 -> ONNX)
python onnx_pipeline/export/1_text_ocr_paddleocr_to_onnx.py

# 2. 公式检测 (MinerU YOLOv8 MFD -> ONNX FP16)
python onnx_pipeline/export/2_formula_detect_download.py
python onnx_pipeline/export/2_formula_detect_export_onnx.py
python onnx_pipeline/export/2_formula_detect_export_fp16.py

# 3. 公式识别 (UniMERNet-tiny -> ONNX + KV Cache + FP16)
# 注意：导出 UniMERNet 需按 onnx_pipeline/README.md 隔离安装 transformers==4.36.0
python onnx_pipeline/export/3_formula_recognize_download.py
python onnx_pipeline/export/3_formula_recognize_download_weights.py
python onnx_pipeline/export/3_formula_recognize_make_minimal.py
python onnx_pipeline/export/3_formula_recognize_export_onnx.py
python onnx_pipeline/export/3_formula_recognize_export_kv_onnx.py
python onnx_pipeline/export/3_formula_recognize_quantize_fp16.py
```

### 3. 运行整页推理

命令行快速测试（默认读取根目录 `test.jpg`）：

```bash
python func/algorithm/onnx_page_pipeline.py test.jpg
```

Python 代码调用：

```python
from func.algorithm.onnx_page_pipeline import OnnxPagePipeline

pipe = OnnxPagePipeline(use_gpu=False, mask_mode='mask')
items, debug = pipe('test.jpg', return_debug=True)

# 1. 逐项读取识别结果
for it in items:
    if it['type'] == 'text':
        print(f"[文本] {it['text']} (score={it['score']:.2f})")
    else:
        print(f"[公式:{it['formula_type']}] {it['latex']}")

# 2. 拼接为带 $...$ / $$...$$ 的 Markdown
md_text = pipe.to_markdown(items)
print(md_text)
```

## 输入与输出

### 输入

- `OnnxPagePipeline.__call__(img, ...)` 支持图片路径（`str` / `pathlib.Path`）或 OpenCV BGR 格式图像（`np.ndarray`）。
- 底层单模块（`OnnxOCREngine`、`FormulaDetectorONNX`、`FormulaRecognizerONNX`）均支持相同输入约定（公式识别器额外兼容灰度图）。

### 输出

`items` 为按阅读顺序（先按视觉行聚类、行内从左到右）排列的字典列表：

| 元素类型 | 字段 | 类型 | 含义 |
| :--- | :--- | :--- | :--- |
| **文本行** (`type='text'`) | `box` | `list[float]` | 外接矩形 `[x1, y1, x2, y2]` |
| | `text` | `str` | 识别文本 |
| | `score` | `float` | 字符平均置信度（低于 0.5 已过滤） |
| | `formula_ratio` | `float` | 该行框被公式区域覆盖的面积比例 |
| **公式** (`type='formula'`) | `box` | `list[float]` | 外接矩形 `[x1, y1, x2, y2]` |
| | `formula_type` | `str` | `'embedding'`（行内）或 `'isolated'`（独立） |
| | `latex` | `str` | 识别出的 LaTeX 字符串 |
| | `score` | `float` | 检测框置信度 |
| | `error` | `str` | 仅单条识别异常时存在 |

传入 `return_debug=True` 时额外返回 `debug` 字典，包含 `mfd_time`、`ocr_time`、`mfr_time`、中间检测框（`mfd_raw_boxes`、`mfd_after_dedup`、`mfd_split_records`）、DBNet 调试信息及被丢弃文本行。

`OnnxPagePipeline.to_markdown(items, line_gap=1.6)` 会自动将行内公式包裹为 `$...$`，单行独立公式包裹为块级 `$$\n...\n$$`，并在行间距超过 `1.6 × 中位行高` 时插入空行分段。

## API 一览

所有核心类位于 `func/algorithm/`：

| 类名 | 模块路径 | 核心职责 | 关键初始化参数（默认值） |
| :--- | :--- | :--- | :--- |
| `OnnxPagePipeline` | `func/algorithm/onnx_page_pipeline.py` | 页面级解耦主流程 | `use_gpu=False`, `mask_mode='mask'`, `mask_margin=6`, `det_limit_side_len=960`, `mfd_conf_thres=0.25`, `mfd_split_tall_boxes=True`, `max_new_tokens=512` |
| `OnnxOCREngine` | `func/algorithm/onnx_ocr_engine.py` | DBNet 文本检测 + PP-OCRv4 识别 | `det_limit_side_len=960`, `det_db_thresh=0.3`, `det_db_box_thresh=0.6`, `det_db_unclip_ratio=1.5`, `rec_image_height=48`, `rec_batch_num=6` |
| `FormulaDetectorONNX` | `func/algorithm/formula_detect_onnx.py` | YOLOv8 MFD 公式检测与切分 | `imgsz=1024`, `conf_thres=0.25`, `iou_thres=0.45`, `split_tall_boxes=True`, `tall_box_ratio=2.5`, `dedup_iou=0.9`, `split_child_iou=0.6` |
| `FormulaRecognizerONNX` | `func/algorithm/formula_recognize_onnx.py` | UniMERNet-tiny 公式转 LaTeX | `use_kv=True`, `max_new_tokens=512`, `use_gpu=False` |

## 算法流程

```mermaid
flowchart LR
    A["整页图像<br/>BGR / Path"] --> B["FormulaDetectorONNX<br/>Letterbox 1024 · YOLOv8l"]
    B --> C["MFD 后处理<br/>跨类去重 · 过高框连通域切分<br/>分子分母重合并 · 子框去重"]
    C --> D["公式区域涂白<br/>外扩 mask_margin=6px"]
    D --> E["OnnxOCREngine<br/>DBNet 切行 · PP-OCRv4 CTC"]
    C --> F["原图裁剪公式区域"]
    F --> G["FormulaRecognizerONNX<br/>Swin Encoder · mBART KV Cache"]
    E --> H["视觉行聚类与阅读顺序合并<br/>_cluster_lines"]
    G --> H
    H --> I["items / Markdown 输出"]
```

### 1. 页面级公式检测与跨行切分（`FormulaDetectorONNX`）

1. **Letterbox 与 YOLOv8 推理**：将原图等比缩放填充灰边至 `1024×1024`，输出 `embedding`（行内）与 `isolated`（独立）两类公式框并按类执行 NMS。
2. **跨类去重（`_dedup_cross_class`）**：同一区域同时检出 `embedding` 与 `isolated` 且 IoU ≥ 0.9 时，保留置信度更高的框。
3. **过高框切分与分子/分母重合并（`_split_tall_boxes`）**：当框高超过 `中位框高 × 2.5` 时，对 ROI 做 Otsu 二值化与 8 连通域行聚类；随后通过 `_merge_fraction_groups` 判定紧邻且一方窄于 0.8 倍、x 轴重叠的行对，恢复被分数线拆开的分式，并剔除已被独立小框覆盖（IoU ≥ 0.6）的冗余子框。

### 2. 涂白解耦与纯文本 OCR（`OnnxOCREngine`）

1. **区域涂白（`_mask_regions`）**：将所有公式框外扩 6 像素后置白，生成纯文本图供 DBNet 推理。
2. **文本检测与识别**：DBNet 缩放长边至 960（32 的倍数），经 `DBPostProcess` 膨胀还原四边形框，透视矫正裁剪后送入 PP-OCRv4 Rec（高度归一化至 48）执行贪婪 CTC 解码，过滤空文本与置信度低于 0.5 的伪框。

### 3. 公式识别与 KV Cache 解码（`FormulaRecognizerONNX`）

1. **视觉编码**：公式裁剪图转灰度并缩放至 `672×192`，堆叠 3 通道后送入 `VariableUnimerNet`（两级 stride-2 `StemLayer` + 4 阶段 Swin）提取编码特征。
2. **KV Cache 自回归生成**：使用 `MBartSqueezeAttention`（Q/K 投影压缩为 `embed_dim / 2 = 256`，V 保持 512）的 `prefill` 与 `step` 双图路径生成 token，最后由 `tokenizers` BPE 解码为 LaTeX 字符串。

## 实测精度与性能

以下数据均基于仓库内置真实教材习题页 `test.jpg`（3000×4000，含 30 个公式区域）实测得到（见 [ACCURACY_VALIDATION_REPORT.md](ACCURACY_VALIDATION_REPORT.md)）：

### 精度实测

| 测试项目 | 样本量 | 核心指标 | 说明 |
| :--- | :---: | :--- | :--- |
| 纯文本识别（PP-OCRv4） | 6 行 | 平均准确率 **93.6%**（5/6 完全正确） | 唯一差异为全半角标点，语义无损 |
| 纯公式识别（绕过检测） | 9 题 | 平均相似度 **89.8%**（8/9 ≥ 80%） | 4/9 完全正确；1 题因 `sec` 字距过大误识 |
| 合并框切分修复 | 1 个 757px 框（含 4 题） | 平均相似度 **36.8% → 62.4%** | 正确识别题数 0/4 → 3/4 |
| 页面级解耦端到端 | 30 个公式区域 | 覆盖率 **100%**，识别 **93.7%**（9/10 ≥ 80%） | 涂白后残留在公式上的文本行：0 |

### CPU 端到端耗时分布

| 阶段 | CPU 耗时（3000×4000 页面） | 主要开销来源 |
| :--- | :---: | :--- |
| MFD 公式检测（YOLOv8l FP16） | ~5.2 s | 1024×1024 卷积前向 |
| DBNet + PP-OCRv4（涂白图） | ~6.4 s | DBNet 推理 + 文本行裁剪识别 |
| UniMERNet 公式识别（30 公式，~950 tokens） | **100–160 s** | CPU 上每 token 约 100–170 ms，受 156.5 MB FP16 权重内存带宽主导 |

## 模型清单

模型权重存放于 `weights/`（已加入 `.gitignore`，不随仓库分发）：

| 模型文件 | 路径 | 体积 | 来源 | 用途 |
| :--- | :--- | ---: | :--- | :--- |
| `dbnet_det.onnx` | `weights/text_line_detect/` | 4.73 MB | PaddleOCR PP-OCRv4 | 文本行检测 |
| `crnn_rec.onnx` | `weights/text_recognition/` | 10.81 MB | PaddleOCR PP-OCRv4 | 文本行识别（SVTR/CTC） |
| `cls.onnx` | `weights/text_recognition/` | 0.57 MB | PaddleOCR PP-OCRv4 | 方向分类（已导出，引擎暂未接入） |
| `ppocr_keys_v1.txt` | `weights/text_recognition/` | 26 KB | PaddleOCR | 6623 字符字典 |
| `mfd_yolov8_fp16.onnx` | `weights/formula_detect/` | 83.5 MB | MinerU / PDF-Extract-Kit | 公式检测（FP32 版 166.9 MB） |
| `unimernet_encoder.onnx` | `weights/formula_recognize/onnx_fp16/` | 54.4 MB | UniMERNet-tiny | 公式图像编码（FP16） |
| `unimernet_decoder_prefill.onnx` + `step.onnx` | `weights/formula_recognize/onnx_fp16/` | 156.5 MB | UniMERNet-tiny | 公式 KV Cache 自回归解码（FP16） |
| `tokenizer.json` | `weights/formula_recognize/unimernet_tiny/` | — | UniMERNet-tiny | 50000 词表 BPE 解码器 |

## 项目结构

```text
paper-ocr/
├── func/
│   └── algorithm/
│       ├── onnx_page_pipeline.py       # 页面级解耦主流程 (OnnxPagePipeline)
│       ├── onnx_ocr_engine.py          # 纯 ONNX 文本检测与识别 (OnnxOCREngine)
│       ├── formula_detect_onnx.py      # 纯 ONNX 公式检测与切分 (FormulaDetectorONNX)
│       └── formula_recognize_onnx.py   # 纯 ONNX 公式识别与 KV cache (FormulaRecognizerONNX)
├── onnx_pipeline/
│   ├── export/                         # 10 个导出与量化脚本 (Paddle/YOLO/UniMERNet -> ONNX)
│   └── verify/                         # 18 个验证、诊断与中间结果可视化脚本
├── docs/
│   └── ALGORITHM_REVIEW.md             # 源码级算法评审与优化路线图
├── assets/
│   └── page_inference_pipeline.svg     # 静态推理流程图
├── page_inference_pipeline.html        # 可交互推理流程图
├── ACCURACY_VALIDATION_REPORT.md       # 真实文档精度与页面解耦实测报告
├── FORMULA_DETECT_MODERN_REPORT.md     # 公式检测方案调研与实施报告
├── PADDLEOCR_TO_ONNX_REPORT.md         # PaddleOCR 转 ONNX 报告
├── UNIMERNET_ONNX_REPORT.md            # UniMERNet-tiny 架构与部署报告
└── test.jpg                            # 真实教材测试样本 (3000×4000)
```

## 专题报告索引

- [docs/ALGORITHM_REVIEW.md](docs/ALGORITHM_REVIEW.md)：源码级架构评审、P0–P2 优化空间与实施路线图
- [onnx_pipeline/README.md](onnx_pipeline/README.md)：模型导出链路、验证脚本与中间结果可视化说明
- [ACCURACY_VALIDATION_REPORT.md](ACCURACY_VALIDATION_REPORT.md)：真实文档精度实测与页面级解耦对比
- [PADDLEOCR_TO_ONNX_REPORT.md](PADDLEOCR_TO_ONNX_REPORT.md)：PP-OCRv4 文本检测/识别 ONNX 转换报告
- [FORMULA_DETECT_MODERN_REPORT.md](FORMULA_DETECT_MODERN_REPORT.md)：YOLOv8 MFD 公式检测调研与部署报告
- [UNIMERNET_ONNX_REPORT.md](UNIMERNET_ONNX_REPORT.md)：UniMERNet-tiny 架构拆解与 ONNX 导出报告

## 已知问题与限制

详细缺陷定位与优化设计见 [docs/ALGORITHM_REVIEW.md](docs/ALGORITHM_REVIEW.md)，当前需留意的限制包括：

- **缺少依赖声明文件**：仓库根目录尚未提供 `requirements.txt` 或 `pyproject.toml`，需手动安装运行时依赖。
- **CPU 端公式解码耗时高**：当前 `FormulaRecognizerONNX.recognize_batch` 为逐张串行推理，整页 30 个公式在 CPU 上需 100–160 秒；且 `OnnxPagePipeline` 在 `mask_mode='mask'` 下即使 `return_debug=False` 仍会对原图额外执行一次 DBNet 检测。
- **单栏阅读顺序假设**：`_cluster_lines` 按垂直重叠聚类，面对双栏试卷或并排多题版面时可能将左右两栏误拼为同一行。
- **部分代码注释与报错路径过期**：`formula_detect_onnx.py` 与 `formula_recognize_onnx.py` 的报错或注释中仍引用旧导出脚本名（`test_and_export_mfd.py`、`export_unimernet_onnx.py`），实际脚本已迁移至 `onnx_pipeline/export/`。
- **Web 服务层待重建**：原 Tornado 服务依赖已移除的 Paddle 旧链路，后续需基于 `OnnxPagePipeline` 进程级单例重建。
