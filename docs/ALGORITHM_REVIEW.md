# Paper OCR 算法评审与优化空间

本文基于 `cdyforever/paper-ocr` 提交 `808acac` 的全量源码精读（`func/algorithm/` 共 4 个核心模块、2,024 行代码，以及 `onnx_pipeline/` 导出与验证脚本）编写，所有代码位置均已核对到具体文件与行号，全量 Python 文件已通过 `python3 -m compileall -q func onnx_pipeline` 语法检查（L2 静态验证；端到端推理依赖未入库的 1.1 GB `weights/`，标注为 L4）。

## 一、P0：零成本可立即修复的性能浪费与工程缺陷

以下 4 项改动范围极小、无模型重训成本，且直接消除已确认的算力浪费与静默退化风险。

### 1.1 非调试模式下重复执行 DBNet 检测

- **位置**：`func/algorithm/onnx_page_pipeline.py:254-260`
- **现状**：在默认的 `mask_mode='mask'` 下，管线先在涂白图 `text_img` 上运行完整 OCR，随后无条件判断 `if self.mask_mode == 'mask':` 并对原图 `img` 再跑一次 `self.ocr.detect(img)`，结果仅写入 `debug['det_boxes_original']`。即使调用方传入 `return_debug=False`，这次额外的 DBNet 前向推理依然执行。
- **影响**：生产推理路径下文本检测耗时直接翻倍。
- **优化方案**：将判断收紧为 `if return_debug and self.mask_mode == 'mask':`，非调试模式跳过原图检测。
- **验收方式**：构造合成图单测，mock `self.ocr.detect` 计数，验证 `return_debug=False` 时仅调用 1 次，`return_debug=True` 时调用 2 次。

### 1.2 文本识别按全局最大宽高比填充 Batch

- **位置**：`func/algorithm/onnx_ocr_engine.py:500-515`
- **现状**：`recognize()` 先遍历整页所有文本行算出全局 `max_wh_ratio`，再把每个 batch（默认 `rec_batch_num=6`）的所有行都填充到该全局最大宽度。
- **影响**：只要整页出现一条超长题干，其余短行（如题号 `(1)`、页码）都会被填充大量无效零像素，显著增加 SVTR/CRNN 计算量。
- **优化方案**：识别前按 `w / h` 对 `img_crops` 排序并记录原始下标，每个 batch 仅使用当前 batch 内的局部 `max_wh_ratio` 做 padding，解码完成后按原下标还原顺序。
- **验收方式**：构造 1 条长行 + 11 条短行的合成输入，验证输出顺序与字符结果完全一致，且短行 batch 输入张量宽度显著缩小。

### 1.3 公式 KV Cache 解码循环内重复转换张量精度

- **位置**：`func/algorithm/formula_recognize_onnx.py:240-242`
- **现状**：在 `for pos in range(1, self.max_new_tokens + 1):` 的每一步解码中，只要 `step` 图接收 `encoder_hidden_states`，就会重复调用 `enc.astype(_DT[...])`。
- **影响**：每个公式几十到上百步解码中反复分配内存与执行 dtype 转换。
- **优化方案**：在进入 `for` 循环前预先计算一次 `enc_step = enc.astype(...)`，循环内直接复用引用。

### 1.4 缺失依赖清单、静默退化与过期脚本提示

- **位置**：
  - 仓库根目录缺失 `requirements.txt`
  - `func/algorithm/onnx_ocr_engine.py:102-105`（缺失 `pyclipper`/`shapely` 时 `_unclip` 静默返回未外扩原框）
  - `func/algorithm/formula_detect_onnx.py:76`（报错提示 `test_and_export_mfd.py`）
  - `func/algorithm/formula_recognize_onnx.py:8`（注释引用 `export_unimernet_onnx.py`）
- **影响**：新环境部署容易漏装 `pyclipper`/`shapely`，导致 DBNet 文本框整体偏小、裁切文字笔画且无任何报错；报错路径与当前 `onnx_pipeline/export/` 目录不符。
- **优化方案**：补齐根目录 `requirements.txt`；`_unclip` 回退分支输出显式 `warnings.warn`；将两处旧文件名更新为 `onnx_pipeline/export/` 下的现行脚本路径。

## 二、P1：CPU 端核心延迟瓶颈（公式识别 100–160s 压降）

根据 `ACCURACY_VALIDATION_REPORT.md` 实测，3000×4000 教材页在 CPU 上总耗时约 115–170s，其中 MFD 占 5.2s、DBNet+PP-OCRv4 占 6.4s，**UniMERNet 公式识别（30 个公式，约 950 tokens）占 100–160s（>90%）**。

根因已在实测中确认：CPU 上每个 token 约 100–170ms，由读取 156.5 MB FP16 decoder 权重的内存带宽主导。单纯改图优化或单条 KV cache 无法减少权重读取次数，必须从批处理和减少无效步数入手。

### 2.1 跨公式 Batch Decode（CPU 吞吐核心杠杆）

- **位置**：`func/algorithm/formula_recognize_onnx.py:284-285`、`func/algorithm/onnx_page_pipeline.py:281-295`
- **现状**：`FormulaRecognizerONNX.recognize_batch` 目前实现为 `[self(img) for img in images]`，仍是逐张串行推理；`OnnxPagePipeline` 也在 `for f in formulas:` 中逐个调用 `self.mfr(crop)`。
- **优化方案**：
  1. `encoder` 与 `decoder_prefill` / `decoder_step` 均支持动态 batch 轴（需核验 `3_formula_recognize_export_kv_onnx.py` 的 `dynamic_axes` 是否放开 `batch` 维度）。
  2. 将整页公式裁剪图按 `batch_size=8` 或 `16` 组批一次送入 `encode`，再用批处理模式跑 `prefill` 与 `step`。
  3. 维护每条样本的 `finished` 布尔掩码，已输出 `eos_id` 的位置写入 `pad_id`；全部样本完成后提前结束循环。
- **预期收益**：将单次 156.5 MB 权重读取摊薄到 `B` 个公式上，CPU 端整页 MFR 耗时可望获得数倍下降（具体倍率需按 `benchmark-checklist` 做实测校准）。

### 2.2 自回归重复退化早停守卫

- **位置**：`func/algorithm/formula_recognize_onnx.py:233-250`
- **现状**：解码循环采用无惩罚贪婪采样，仅在 `tok == self.eos_id` 或跑满 `max_new_tokens=512` 时停止。
- **风险**：面对坏裁剪框或低清积分号，UniMERNet-tiny 容易陷入重复生成（例如不断重复 `\begin{array}` 或同一符号串），单条公式就会跑满 512 步，耗时 50–80s。
- **优化方案**：在 Python 侧解码循环中加入零开销的 n-gram 重复检测（例如检测到相同 4-gram 或 6-gram 连续重复 ≥ 4 次即中止生成并标记 `truncated=True`），必要时增加轻量 `repetition_penalty`。

### 2.3 GPU 显存驻留（`io_binding`）与 ORT 线程配置

- **位置**：`func/algorithm/formula_recognize_onnx.py:92-119`、`func/algorithm/onnx_ocr_engine.py:374-384`、`func/algorithm/formula_detect_onnx.py:86`
- **优化方案**：
  - GPU 模式下（`CUDAExecutionProvider`），`_generate_kv` 每步传入 32 个 `past_*` KV 张量并读回 16 个 `present_*` 张量，使用 `ort.OrtValue.ortvalue_from_numpy` 配合 `session.io_binding()` 让 KV Cache 常驻显存，消除逐步 Host-Device 拷贝。
  - CPU 模式下暴露 `intra_op_num_threads` 与 `inter_op_num_threads` 透传参数，避免服务化多 worker 并发时线程超订。

## 三、P1：版面适配与识别精度边界强化

### 3.1 支持双栏与并排多题版面的阅读顺序

- **位置**：`func/algorithm/onnx_page_pipeline.py:170-198`
- **现状**：`_cluster_lines` 仅用 `ov > 0.5 * min(h, ref_h)` 将垂直重叠的元素归为同一视觉行，行内按 `x1` 从左到右排序。
- **问题**：遇到双栏试卷、左右分栏教材或两列并排计算题时，左右两栏同一水平高度的题目会被拼接到同一行，导致 Markdown 阅读顺序错乱。
- **优化方案**：在 `_reading_order` 前增加轻量级 **XY-Cut 分栏检测**：统计所有元素在 X 轴上的占用投影，若存在贯穿页面主体高度、宽度超过中位字高若干倍的纵向空白谷，则先按栏切分，再对每一栏分别执行 `_cluster_lines`。

### 3.2 过高公式框切分的 3 处鲁棒性改进

- **位置**：`func/algorithm/formula_detect_onnx.py:318-322, 354-357, 396-402`
- **问题与方案**：
  1. **局部阴影下的二值化失效**（第 356–357 行）：`_split_box_by_components` 使用全局 `cv2.THRESH_OTSU`。手机拍照存在局部阴影或灯光渐变时，全局阈值易把大片阴影判成前景或吃掉细笔画。建议改用 `cv2.adaptiveThreshold`（`ADAPTIVE_THRESH_GAUSSIAN_C`）或光照背景差分后再二值化。
  2. **子框横向边界过宽**（第 401–402 行）：输出子框时直接沿用了父框的 `[x1, x2]`，导致切分出来的短公式继承了整块最宽公式的左右范围，可能带入相邻题号或右侧空白/杂字。改为使用当前行自身的 `[max(x1, x1 + _l - pad), min(x2, x1 + _r + pad)]`。
  3. **分式重合并忽略轻微纵向重叠**（第 319 行）：`_merge_fraction_groups` 要求 `0 <= gap < med_h * 1.8`。若倾斜拍照导致分子底部与分数线或分母顶部出现 1–2px 重叠（`gap < 0`），该条件会漏判。建议将下界放宽为 `-0.3 * med_h <= gap < med_h * 1.8`。

### 3.3 公式裁剪预处理保比例与宽字距修复

- **位置**：`func/algorithm/formula_recognize_onnx.py:183-186`
- **现状**：`_preprocess` 直接调用 `cv2.resize(gray, (672, 192))` 非等比拉伸。
- **风险**：多行方程组、矩阵或高分式等宽高比接近 1:1 的公式会被横向拉宽 3 倍以上，形变严重。建议对照 UniMERNet 官方推理预处理（等比缩放 + 白边填充到 `(192, 672)`）在 `verify_formula_recognize.py` 上做 A/B 精度实测后再决定切换。
- **宽字距个例**：`ACCURACY_VALIDATION_REPORT.md` 指出 `2(3)` 题中 `sec` 因字距过大被误识为 `\ln 1 1`。可对高置信度检测框但输出异常短/含非法 LaTeX 语法的公式做二次重试（先施加极轻量水平闭运算连接稀疏字距）。

### 3.4 接入已导出的文本方向分类模型

- **位置**：`func/algorithm/onnx_ocr_engine.py:525`、`PADDLEOCR_TO_ONNX_REPORT.md:19`
- **现状**：`cls.onnx`（0.57 MB）已在导出脚本中生成，但 `OnnxOCREngine.__call__` 的 `cls` 参数目前仅为 API 兼容占位，未加载也未调用。
- **优化方案**：当 `cls=True` 且 `cls.onnx` 存在时按需懒加载，对倒置文本行（置信度超过阈值如 0.9）自动旋转 180° 后再送入识别模型。

## 四、P2：服务化重建与工程质量护栏

1. **基于 `OnnxPagePipeline` 重建 Web 服务**：
   - 将 `OnnxPagePipeline` 保持为进程级单例，避免每个 HTTP 请求重复加载约 300 MB ONNX 权重。
   - 在接口边界校验图像尺寸与文件大小（`Boundary Discipline`），超大图做受控缩放，并对推理队列施加并发上限与超时保护。
   - 增加结构化日志，记录单页 `mfd_time`、`ocr_time`、`mfr_time`、公式数与总 token 数，便于线上监控长尾延迟。
2. **补齐无权重纯 CPU CI 门禁**：
   - 新增 `.github/workflows/ci.yml`，在无需 1.1 GB 模型权重的前提下自动执行：
     - `python -m compileall -q func onnx_pipeline`
     - `DBPostProcess`、`CTCLabelDecode`、`_dedup_cross_class`、`_merge_fraction_groups`、`_split_box_by_components`、`_cluster_lines`、`to_markdown` 的合成数据单元测试。
     - 确保后续修改几何后处理与阅读顺序逻辑时不会引入回归。

## 五、建议实施路线图

| 阶段 | 包含内容 | 核心目标 | 验证方式 |
| :--- | :--- | :--- | :--- |
| **Phase 1（快速止血）** | P0 全部 4 项（跳过非调试双跑 DBNet、文本 batch 按长宽比排序、循环外移 `astype`、补 `requirements.txt` 与警告） | 零风险消除已知性能浪费与静默坑 | 合成图单元测试 + `verify_page_decoupling.py` |
| **Phase 2（吞吐与精度）** | 跨公式 Batch Decode + 重复早停守卫 + 切分子框横向收紧/局部阈值 + 双栏 XY-Cut | 压降 CPU 端 MFR 耗时并扩展双栏试卷适配面 | `verify_formula_kv_cache.py` 逐 token 对齐 + 端到端耗时对比 |
| **Phase 3（生产化）** | `cls.onnx` 按需接入 + Web 服务单例重建 + GitHub Actions CI | 补齐线上服务能力与长期回归护栏 | 接口压测 + CI 全绿 |
