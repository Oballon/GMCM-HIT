# GMCM-HIT · 华为杯数学建模竞赛参赛代码

[![GMCM 2026](https://img.shields.io/badge/GMCM%202026-Problem%20E-7a4f32)](#%E4%B8%89%E9%97%AE%E7%9A%84%E4%BA%A4%E4%BB%98%E5%BD%A2%E6%80%81)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%20%2B%20LoRA-EE4C2C?logo=pytorch&logoColor=white)](#%E7%8E%AF%E5%A2%83)
[![Q_select](https://img.shields.io/badge/Q__select-0.7434-2e7d32)](#%E5%A4%8D%E7%8E%B0-q2-%E8%AE%BA%E6%96%87%E6%8C%87%E6%A0%87)
[![Tests](https://img.shields.io/badge/pytest-296%20passed-3c4c5e)](#%E8%BF%90%E8%A1%8C%E5%8D%95%E5%85%83%E6%B5%8B%E8%AF%95%E6%97%A0%E9%9C%80%E4%BB%BB%E4%BD%95%E6%95%B0%E6%8D%AE)
[![Certificate](https://img.shields.io/badge/%E5%8F%82%E8%B5%9B%E8%AF%81%E6%98%8E-PDF-1f4e79)](certificates/GMCM2026_%E5%8F%82%E8%B5%9B%E8%AF%81%E6%98%8E_%E5%90%95%E7%AB%AF.pdf)

“华为杯”第二十三届中国研究生数学建模竞赛（GMCM 2026）**E 题**参赛作品的可复现代码。

本题研究**多模态情感预测**：给定对齐到 50 个序列位置的文本 / 语音 / 视觉三种模态特征，同时输出**情感极性**（Negative / Neutral / Positive 三分类）与**情感强度**（$3\tanh(\cdot)\in[-3,3]$ 连续值），并在此基础上研究模态信息缺失条件下的鲁棒性、以及预测结果的可解释性。

> **本仓库不含数据与权重。** 题目数据由组委会提供，模型权重需按文末说明自行训练或索取。仓库内容为**纯源码 + 文档**，共 1.14 MB。
>
> **参赛证明**：[“华为杯”第二十三届中国研究生数学建模竞赛参赛证明（PDF）](certificates/GMCM2026_%E5%8F%82%E8%B5%9B%E8%AF%81%E6%98%8E_%E5%90%95%E7%AB%AF.pdf)（参赛学生：吕端 · 参赛单位：哈尔滨工业大学 · 2026 年 12 月）。

---

## 核心结果可视化

### 1. 三问端到端框架总览（Q1 词级对齐 → Q2 缺失鲁棒预测 → Q3 分层遮蔽解释）

![三问端到端技术路线图：Q1 三模态词级对齐、Q2 MTP-P-RMF V3.1 缺失鲁棒预测、Q3 分层遮蔽解释与原素材追溯](GMCMthesis/figures/overall_pipeline.png)

### 2. Q1 实测结果 · 三模态词级时间对齐审计（样本 092 · 24/24 词区间合法）

基于 CTC 强制对齐将文本词边界锚定到原始视频时间轴，并对 COVAREP（74 维，10 ms 帧移）与 OpenFace 2.0 AU（35 维，成功帧 204/204）进行词区间有效帧聚合与缺失追溯。

![Q1 代表样本 092 三模态词级时间对齐审计图：CTC 词区间、F0/VUV 声学轨迹、OpenFace AU 热图与帧覆盖质量](docs/images/q1_multimodal_alignment.png)

### 3. Q2 实测结果 · 基线对比与 0%–70% 缺失率鲁棒性（MTP-P-RMF V3.1）

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/q2_model_comparison.png" alt="主模型 MTP-P-RMF V3.1 与基线模型 B0-T/A/V、B1-B6 的 Q_select 综合分对比" width="100%">
      <br><sub><b>主模型与 9 组对照基线 Q_select 对比</b>（V3.1 最高：<b>0.7434</b>）</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/q2_missing_rate_robustness.png" alt="0% 至 70% TAV 同步单区间缺失率下的综合分 Q 退化曲线" width="100%">
      <br><sub><b>0%–70% 缺失率鲁棒性曲线</b>（TAV 同步单区间，V3.1 高缺失区间保持领先）</sub>
    </td>
  </tr>
</table>

### 4. Q2 实测结果 · 验证集分类混淆矩阵与强度回归散点（N = 728 · clean 口径）

<table>
  <tr>
    <td width="51%" align="center">
      <img src="docs/images/q2_v31_confusion.png" alt="MTP-P-RMF V3.1 验证集三分类混淆矩阵（负面 64.6%、中性 41.3%、正面 77.2%）" width="100%">
      <br><sub><b>三分类混淆矩阵</b>（Accuracy <b>0.6456</b> · Macro-F1 <b>0.6153</b>）</sub>
    </td>
    <td width="49%" align="center">
      <img src="docs/images/q2_v31_regression.png" alt="MTP-P-RMF V3.1 验证集情感强度回归散点图（R² 0.4633、MAE 0.5693、Pearson r 0.7026）" width="100%">
      <br><sub><b>强度回归散点与边缘分布</b>（R² <b>0.4633</b> · MAE <b>0.5693</b> · r <b>0.7026</b>）</sub>
    </td>
  </tr>
</table>

### 5. Q3 实测结果 · 反事实遮蔽解释与原视频/音频时间轴追溯（样本 01 · V3.1）

复用冻结的 Q2 V3.1 权重，对附件 4 样本逐一执行整模态遮蔽与滑窗遮蔽，将最高敏感度窗口精确回溯到原始词序列、音频波形区间与代表视频帧。

![Q3 样本 01 反事实遮蔽解释卡片：三模态作用对比、滑窗重要性曲线、原视频关键帧与真实音频波形定位](docs/images/q3_sample01_explanation_v31.jpg)

---

## 目录结构

```
GMCM-HIT/
├── code/                       三问的全部源码（1.14 MB，96 个 .py）
│   ├── q1/                     第一问：768/74/35 维特征提取与对齐链
│   ├── q2/                     第二问：鲁棒性多模态情感预测
│   │   ├── q2/                 可导入的 Python 包（★ 核心实现）
│   │   │   ├── core/           数据、掩码、损失、指标、预测、checkpoint
│   │   │   ├── models/         MTP-P-RMF 主模型、基线、CMAD-Local 蒸馏基线
│   │   │   ├── training/       训练器与训练入口
│   │   │   ├── reporting/      表格/图/论文生成、敏感性分析工具
│   │   │   ├── automation/     训练队列与自动收尾
│   │   │   └── tests/          单元测试与接口契约测试（29 个文件）
│   │   ├── eval/               推理入口（附件3 / 附件4 / 预测转储）
│   │   ├── v31_model.py        V3.1 模型定义的独立单文件快照
│   │   ├── SHA256SUMS.csv      随包资产哈希清单
│   │   └── README.md           第二问详细说明（★ 建议先读）
│   ├── q3/                     第三问：分层遮蔽解释与素材追溯
│   └── README-提交包原版.md      当初提交给组委会的包说明（改动前原文）
├── GMCMthesis/                 论文 LaTeX 源码（含图表）
├── Q1-Materials/ Q2-Materials/ Q3-Materials/   各问论文与说明
├── articles/                   参考文献
├── certificates/               参赛证明（PDF）
├── docs/images/                README 核心结果可视化图片（Q1 对齐 / Q2 V3.1 指标 / Q3 解释卡）
├── 数据结构/                    数据字段说明
└── 华为杯官方文件/               组委会规则与模板
```

**注意**：`code/q2/q2/` 这个双层同名目录不是笔误——外层 `q2/` 是第二问的交付根目录（与 `eval/`、`README.md`、资产清单并列），内层 `q2/` 是真正可 `import q2` 的 Python 包。第三问的脚本正是按这个相对位置定位模型代码的。

---

## 三问的交付形态

| 问 | 任务 | 交付形态 | 入口 |
|---|---|---|---|
| **Q1** | 从原始视频/音频/转写提取 768/74/35 维特征并对齐到词级时间区间 | **冻结的源码记录**（依赖 OpenFace / COVAREP / ffmpeg 等外部工具链，不能开箱独立运行） | `code/q1/run_q1_full_extraction.py` |
| **Q2** | 局部连续模态缺失下的情感预测（主模型 MTP-P-RMF V3.1） | **可复现的模型代码 + 训练/评估/报告全链路** | `code/q2/q2/` 与 `code/q2/eval/` |
| **Q3** | 反事实遮蔽解释：主要参考模态、关键片段、时间戳回溯 | **复用 Q2 同一权重的解释流水线** | `code/q3/step1..step3` |

> **三问共用同一个模型。** Q2 的 MTP-P-RMF V3.1 既是全文最终模型，也是 Q3 全部解释实验的被解释对象；因此本仓库只有一份模型代码（`code/q2/q2/`）与一份权重。

---

## 快速开始

### 环境

| 项 | 版本 |
|---|---|
| Python | 3.8（实测 3.8.20） |
| PyTorch | 2.4.1+cu121（无 GPU 自动回落 CPU） |
| transformers | 4.46.3 |
| 其他 | numpy · scikit-learn · pandas · scipy · matplotlib · python-docx · einops |
| GPU | 非必需 |

```bash
pip install torch==2.4.1 transformers==4.46.3 numpy scikit-learn pandas scipy matplotlib python-docx
```

### 运行单元测试（无需任何数据）

```bash
cd code/q2
python -m pytest q2/tests -q
```

测试覆盖掩码模拟器、掩码 bank、指标口径、checkpoint 契约、报告表格生成等，**不依赖题目数据**，可直接跑通作为环境自检。

当前实测结果：**296 passed, 4 skipped, 1 failed**。

**已知问题（1 例，测试自身缺陷，非功能错误）**

`test_attachment3_ensemble.py::test_relative_to_cwd_falls_back_when_no_relative_form_exists`

- **根因**：该测试用 `monkeypatch.setattr(os.path, "relpath", ...)` 模拟跨盘符场景。在 CPython 中 `os.path is ntpath`，所以这会**把 `ntpath.relpath` 全局替换**，连随后断言里用到的 `os.path.isabs` 也一并被替换成假实现，导致 `<function isabs>(...)` 恒为 `False`；同时它**依赖当前工作目录**（当 CWD 恰为 `q2_artifacts/runs/mtp_prmf_seed1111` 时，`relative_to_cwd` 会返回 `os.curdir`，断言偶然成立）。
- **影响**：仅该断言失败，被测函数 `relative_to_cwd` 本身行为正确（跨盘符时返回绝对路径，正是文档字符串所述语义）。它不参与模型训练、推理或报告生成。
- **建议修法**：`monkeypatch.setattr("ntpath.relpath", _raise)` 改为用 `importlib` 拿到真实 `isabs` 再断言，或把断言换成 `ntpath.isabs`。
- **如实说明**：该测试在原始工作空间中同样存在此缺陷，不是本次整理引入的；为不擅自改动原始测试代码，此处仅作记录。

### 复现 Q2 论文指标

需要三样外部输入：题目附件2 的 `aligned_50.pkl`、`bert-base-uncased` 本地目录、V3.1 权重。获取方式见 **[DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md)**。

```bash
cd code/q2

# 1) 下载 bert-base-uncased（冻结基座 421 MB，不随仓库）
python prepare_bert.py --output bert-base-uncased

# 2) 一键复现 V3.1 的 11 项论文指标（不训练、不调参、不选阈值）
python reproduce_v31_metrics.py \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased \
    --checkpoint assets/v31_best_seed1111_epoch16.pt \
    --bank assets/valid_mask_bank_seed3131.npz \
    --normalizer assets/normalizer.npz
```

复现目标（判定容差 `1e-4`，脚本逐项打印「论文报告 / 本次复现 / 差值」）：

| 口径 | Accuracy | Macro-F1 | MAE | Pearson | 综合分 |
|---|---:|---:|---:|---:|---:|
| clean 完整输入 | 0.6456 | 0.6153 | 0.5693 | 0.7026 | $Q_{clean}$ 0.7543 |
| masked 固定 bank 均值 | 0.6173 | 0.5795 | 0.5938 | 0.6639 | $Q_{masked}$ 0.7325 |
| — | | | | | **$Q_{select}$ 0.7434** |

### 运行 Q3 解释流水线

```bash
cd code/q3

# 1) 附件4 的 20 条 pkl 转 npz（含内容区长度 / [UNK] 数 / 音视频全零行审计）
python step1_convert_attachment4_pkl_to_npz.py \
    --src "<附件4 对齐版本目录>" --out attachment4_raw.npz

# 2) 基准预测 + 模态门控解释 + 整模态遮蔽 + 滑窗遮蔽
python step2_v31_predictions_explanations_masking_sliding.py \
    --raw attachment4_raw.npz \
    --normalizer <normalizer.npz> \
    --bert <bert-base-uncased> \
    --checkpoint <v31_best_seed1111_epoch16.pt> \
    --output-dir out

# 2b) 可选：带 window_id 的滑窗底表（素材追溯用）
python step3_v31_sliding_window_with_window_ids.py \
    --raw attachment4_raw.npz --normalizer <normalizer.npz> \
    --bert <bert-base-uncased> --checkpoint <v31_best_seed1111_epoch16.pt> \
    --output-dir out --window 5

# 3) 滑窗长度敏感性：L ∈ {3,5,7,9}，并与冻结结果核对
python window_length_sensitivity.py --lengths 3 5 7 9 \
    --raw attachment4_raw.npz --normalizer <normalizer.npz> \
    --bert <bert-base-uncased> --checkpoint <v31_best_seed1111_epoch16.pt> \
    --frozen-dir out --output-dir out/sweep

# 4) 汇总为论文用表（集中度 C / 覆盖率 / 三分段 / 配对 Wilcoxon 检验）
python analyse_window_sweep.py --sweep-dir out/sweep --frozen-dir out
```

> 所有脚本都通过命令行接收数据、BERT 与权重路径，**不需要改代码**；完整参数见各自的 `--help`。
> `window_length_sensitivity.py` 会在 `L=5` 档位自动与 `--frozen-dir` 里的冻结结果逐窗口核对，若不一致会拒绝继续——这是防止"扫了一堆数却与论文不同源"的保护。

---

## 核心设计要点

### 三掩码分离（缺失建模的基础）

把“正文 / padding / 原始结构零值 / 人工缺失”四种状态严格区分，定义三个二值掩码：

| 掩码 | 含义 |
|---|---|
| $Q_t$ | 正文内容位置（排除 `[CLS]`/`[SEP]`/padding） |
| $O_{m,t}$ | 原始可观测（文本按 `[UNK]=100` 判、音视频按整行全零判） |
| $R_{m,t}$ | 人工缺失增强中的保留位 |

最终观测状态 $\bar O_{m,t}=Q_t\cdot O_{m,t}\cdot R_{m,t}$。**人工缺失只作用于 $Q=O=1$ 的位置**——这是“鲁棒性”结论可信的前提：不把原生缺失误当成人工缺失来评估。

### MTP-P-RMF V3.1 主模型

```text
三模态输入 → 投影(d=64) + 位置/模态/可观测状态编码
          → 三路独立双向 Transformer 时序编码（各 1 层、4 头、Pre-LN）
          → 掩码时间平均池化 → 样本级模态门控融合 softmax(MLP(h_m))
          → 共享 head → 分类头 + 回归头(3·tanh)
```

- 文本编码器为冻结 `bert-base-uncased`，附加 **LoRA**（$r=8$、$\alpha/r=2$，作用于全部 12 层的 Q/V 投影，$B$ 零初始化）
- 可训练参数量 **1 031 366**（冻结 BERT 基座 109 482 240 不计入）
- 目标函数三项：$\mathcal L=\mathcal L_{cls}+\lambda_r\mathcal L_{reg}+\lambda_c\mathcal L_{cons}$，其中 $\lambda_r=1.0$、$\lambda_c=0.15$
  - $\mathcal L_{cls}$：平方根逆频率类权重 $(1.0379,1.1723,0.7898)$ 归一化至均值 1
  - $\mathcal L_{cons}$：把回归头作为**停止梯度的软教师**，构造三类软分布并以 KL 散度约束分类头（$b_1=-1/6$、$b_2=1/12$、$\tau=0.10$）

> **与 V2/V3 的关系**：V3.1 是最终模型。V3 是目标函数迭代路径上的前一版（两项均关闭的基准行）。模型选择由**约束条件判定**（题目要求“稳定输出情感极性与情感强度”→ 分类—回归冲突率与 Pearson $r$），并经结构淘汰与目标函数迭代优化后敲定，不是靠单项分数挑出来的。详见 `code/q2/README.md`。

### 训练掩码模拟器

在线生成缺失，**不使用附件3/4 的任何统计**（避免把专项测试集分布拟合进训练）：以 0.25 概率保持完整输入，否则从 $\{0.1,\dots,0.5\}$ 抽缺失率、组织为 $K\in\{1,2,3\}$ 个连续区间、以 0.5 概率在三模态间共享同一区间（同步缺失）。抽样种子与模型种子分离。

### 模型选择口径

$$Q(D)=\frac14\left[\mathrm{Acc}+\mathrm{F1}+\left(1-\frac{\mathrm{MAE}}{6}\right)+\frac{r+1}{2}\right]$$

$$Q_{select}=\frac12 Q(D_{clean})+\frac12\,\bar Q_{bank}$$

固定 5 成员掩码 bank（seed 3131）。**跨模型比较只允许使用 bank 口径**——B0/B1/B2/B3 训练时用的是“单次掩码抽样 + clean 联合”的早停准则，其训练日志存档值与 bank 值存在小幅差异（如 B1 存档 0.7146 / bank 0.7096），混用会把两种噪声水平放在一起比。

### Q3 的解释量化

两条**互不换算**的证据链：

| 证据 | 含义 | 合法用法 | 禁止用法 |
|---|---|---|---|
| $\alpha_m$（门控权重） | 内部融合配比 | 判定主要参考模态 | 当作贡献度；与 $\Delta$ 相除 |
| $\Delta L_1^{(m)}$（整模态遮蔽） | 模态级敏感性 | 排列模态作用程度 | 当作现实世界因果作用 |
| $\Delta L_1^{(m,W)}$（滑窗遮蔽） | 局部敏感性 | 定位关键片段 | 把窗口 $\Delta$ 相加当作整模态 $\Delta$ |

**窗口长度敏感性**（$L\in\{3,5,7,9\}$）：模态排序完全稳健（文本响应占比 91.5%–93.6%，配对 Wilcoxon $p<10^{-67}$）；但集中度 $C$ 的绝对数值与阈值分类依赖 $L$（中位 $C$ 由 0.422 单调升至 0.742）。因此论文把“模态作用排序”列为主结论、把“具体样本的集中度分类”列为 $L$ 依赖的导出结论。

---

## 未随仓库提交的内容

| 未包含 | 原因 |
|---|---|
| 题目原始数据（附件1/2/3，`aligned_50.pkl` 约 948 MB） | 组委会提供，体积远超仓库需要 |
| `bert-base-uncased` 冻结基座（421 MB） | 由 `prepare_bert.py` 从官方镜像下载并逐文件 SHA256 校验 |
| V3.1 主模型 checkpoint（4.0 MB） | 需按训练脚本自行训练；哈希与获取方式见 [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md) |
| 13 个对照模型 checkpoint（22.5 MB） | 同上；其论文报告值与容差见 Q2 说明 |
| 附件4 原始 pkl、预计算 `bert_cache` | 前者是题目数据；后者是冻结 BERT 的产物，会**绕过 LoRA 适配器**，本模型不使用 |

**权重与数据的完整清单、生成命令、以及校验哈希，见 [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md)。**

---

## 已随仓库提交的内容

| 内容 | 说明 |
|---|---|
| 全部源码（96 个 `.py`） | 掩码模拟器、模型、训练、评估、报告、测试、自动化队列 |
| `code/q3/` 解释流水线 | 整模态遮蔽、滑窗遮蔽、窗口长度敏感性、统计汇总、验证集配图 |
| 论文 LaTeX 源码 | `GMCMthesis/`（含 `main.tex`、`sections/`、`figures/`） |
| 各问论文与说明 | `Q1/Q2/Q3-Materials/` |
| 参考文献与官方规则 | `articles/`、`华为杯官方文件/` |
| 参赛证明 | `certificates/GMCM2026_参赛证明_吕端.pdf` |
| 哈希清单 | `code/q1/SHA256SUMS.csv`、`code/q2/SHA256SUMS.csv`、`code/q3/SHA256SUMS.csv` |

---

## 引用与致谢

本题涉及的公开工作（P-RMF、CMAD 等）仅作为**基线对照**，其结论与实现见论文正文。第二问主模型为**自训模型**，未使用任何公开仓库的预训练 checkpoint。

详见论文正文的参考文献与 AI 工具使用说明。

## 许可

本仓库为竞赛参赛作品的代码留档，供学习与复现参考。题目数据版权归“华为杯”中国研究生数学建模竞赛组委会所有，本仓库不包含任何题目原始数据。
