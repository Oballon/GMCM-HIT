# 模型复现代码（附件提交）

本包按题号组织第一、二、三问的模型代码与复现材料，供评审核对论文中的模型结构与关键指标。

```
模型复现代码/
├── README.md            本文件：全包导航与总体说明
└── methods/
    ├── Q1/              第一问：768/74/35 特征提取链（源码清单）
    │   ├── probes/       提取与对齐脚本
    │   └── expected_output/  统计口径材料（汇总表 / 特征规范 / 质量表）
    ├── Q2/              第二问：MTP-P-RMF V3.1（★ 一键复现关键指标）
    │   ├── README.md
    │   ├── reproduce_v31_metrics.py   复现主模型 11 项指标
    │   ├── reproduce_comparison.py    复现对照模型与单模态基线（13 个 checkpoint）
    │   ├── prepare_bert.py
    │   ├── verify_assets.py
    │   ├── assets/       checkpoint（主模型 + 13 个对照）/ 掩码 bank / 标准化参数
    │   ├── code/         模型与训练推理源码
    │   └── expected_output/
    └── Q3/              第三问：分层遮蔽解释与素材追溯（复用第二问模型）
        ├── README.md
        ├── code/         三步流水线 + 窗口长度敏感性 + 统计整理 + 验证集配图
        └── expected_output/  冻结参考输出（预测得分表 / 模态门控解释表 / 异常样本说明 / 20 张解释卡）
```

三问的交付形态不同，请按下面各自的说明使用。**三问共用同一个模型**：第二问的
MTP-P-RMF V3.1 既是全文最终模型，也是第三问全部解释实验的被解释对象；本包因此
只有一份模型代码（`methods/Q2/code/`）与一份 V3.1 权重。

---

## 1 第二问：一键复现关键指标（建议先看这里）

第二问最终模型 **MTP-P-RMF V3.1** 在附件2 验证集上的论文指标可以**不训练、不调参、
不选阈值**地直接复现：用随包 checkpoint 在完整 728 条验证样本上推理，再按论文口径算指标。
论文该行共 8 个分量（clean / masked 各 4 个）加 3 个综合分，脚本共逐项对照 11 项。

> **全文的模型自始至终是 V3.1，不是 V3。** V3.1 是最终模型，也是问题二、问题三全部结论所
> 依据的唯一模型；V3 只是目标函数迭代优化路径上的前一版，在论文表 6.9 中作为"两项均关闭"
> 的基准行列出。最终模型由
> **约束条件判定**（题目要求的"稳定输出情感极性与情感强度" → 分类—回归冲突率与 Pearson $r$）
> 并经结构淘汰与目标函数迭代优化后敲定，不是靠单项分数挑出来的。判定过程见
> [methods/Q2/README.md](methods/Q2/README.md) §1.1。V3.1 及全部对照模型均为**单种子
> （seed 1111）**结果，没有多种子实验。

```bash
cd methods/Q2

# 1) 准备 bert-base-uncased（冻结基座 421 MB，按提交体积要求未随包，需下载一次）
python prepare_bert.py --output bert-base-uncased

# 2) 一键复现（--data 指题目提供的附件2 对齐特征文件）
python reproduce_v31_metrics.py \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased
```

复现目标与判定口径：

| 口径 | Accuracy | Macro-F1 | MAE | Pearson | 综合分 |
|---|---:|---:|---:|---:|---:|
| clean 完整输入 | 0.6456 | 0.6153 | 0.5693 | 0.7026 | $Q_{clean}$ 0.7543 |
| masked 固定 bank 均值 | 0.6173 | 0.5795 | 0.5938 | 0.6639 | $Q_{masked}$ 0.7325 |
| — | | | | | **$Q_{select}$ 0.7434** |

脚本逐项打印「论文报告 / 本次复现 / 差值」，判定容差 1e-4，并写出 `reproduced_metrics.csv`。

**对照模型与单模态基线：代码随包，checkpoint 未随包。** 论文**表 6.9** 的基准行 **V3**、
论文**表 6.5** 与 §6.7 正文/图 6.3 报告过的 **B0-T / B0-A / B0-V / B1 / B2 / B3 / B4 / B5**
（表 6.5 中除第三方基线 B6 外的全部行），以及 4 个**内部结构迭代记录**（v1、temporal_only、
no_gate、global_nounc，论文正文与表格未引用其数字），合计 13 个模型：

- 复现它们的**脚本随包**（`reproduce_comparison.py`，与主模型共用 `code/q2/`），
  训练这 13 个模型的入口与配置同样随包（`code/q2/training/train_core.py`）；
- 这 13 个 **checkpoint 未随包**（23 MB）。为把第一问的 100 条对齐产物
  （`methods/Q1/expected_output/Q1_processed_results/`，13.45 MiB）放进 50 MiB 的提交上限，
  它们被移出提交范围。**因此 `reproduce_comparison.py` 开箱不能直接运行**，
  它会明确提示缺少 `assets/compare/`；
- 各模型的**论文报告值与逐模型容差**随包保留在
  `methods/Q2/expected_output/comparison_recorded.csv`，另有一份当年实跑的落盘结果
  `methods/Q2/reproduced_comparison.csv`（每一个模型的 7 项指标全部在容差内）。

```bash
# 需要先自备 13 个对照 checkpoint（放到 methods/Q2/assets/compare/），否则本脚本只做提示
cd methods/Q2
python reproduce_comparison.py \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased
```

13 个模型的清单与论文对应关系（含哪几个论文未单列）见
[methods/Q2/README.md](methods/Q2/README.md) §1 的对照表，体积与被移出的原因见其 §8。

> **主模型 V3.1 不受影响**：`v31_best_seed1111_epoch16.pt`、掩码 bank、normalizer 与全部
> 源码都在包里，上面那条一键复现命令照常可跑。

**附件3 专项测试结果随包。** 题目要求提交的附件3（30 条模态缺失专项测试集）全量预测结果在
`methods/Q2/expected_output/attachment3_predictions_v31.csv`——是 `code/eval/infer_attachment3.py`
产出那份文件的字节级副本（30 行 × 5 列：情感极性、连续强度、三类概率）。生成它所用的
checkpoint 与随包的 `assets/v31_best_seed1111_epoch16.pt` **同哈希**，因此这份结果可以直接
当作复现的对照锚点；详见 [methods/Q2/README.md](methods/Q2/README.md) §5。

完整步骤、目录清单、模型配置、容差说明、常见问题见
**[methods/Q2/README.md](methods/Q2/README.md)**。

完整性自检（校验随包 checkpoint / 掩码 bank / 标准化参数与全部源码的 SHA256）：

```bash
cd methods/Q2 && python verify_assets.py
```

---

## 2 第三问：分层遮蔽解释与素材追溯

第三问**不训练任何模型**，而是对第二问的**同一个 V3.1 权重**做遮蔽实验，回答"模型主要参考
哪一种模态、对哪一段内容最敏感、该内容在原素材何处"。流水线三步：整模态遮蔽定主要参考模态
→ 长度 5、步长 1 的滑窗遮蔽定位高影响片段 → 词级对齐映射回原文/音频时段/视频帧。

> **主模型不重复。** `methods/Q3/code/` 不含第二份模型定义，脚本直接 `sys.path` 指向
> `methods/Q2/code` 并 import `q2.core.*` / `q2.models.*`，用的就是
> `methods/Q2/assets/v31_best_seed1111_epoch16.pt`。这与论文 §7"复用问题二的固定模型"
> 的表述一致。

| 脚本（`methods/Q3/code/`） | 论文位置 |
|---|---|
| `step1_convert_attachment4_pkl_to_npz.py` | §7.4–§7.5 的缺失审计（内容区长度 / `[UNK]` 数 / 音视频全零行） |
| `step2_v31_predictions_explanations_masking_sliding.py` | 表 7.1–7.3 与 §7.2–§7.5（预测、门控解释、整模态遮蔽、滑窗遮蔽） |
| `step3_v31_sliding_window_with_window_ids.py` | §7.3 素材追溯底表（滑窗 + `window_id`） |
| `window_length_sensitivity.py` | §8.3 与表 8.3（$L\in\{3,5,7\}$ 的窗口长度敏感性） |
| `analyse_window_sweep.py` | 表 8.3 的逐项统计量（集中度 $C$、覆盖率、三分段、配对检验） |
| `plot_q3_validation.py` | §6.7.6 / §7.6 错误归因的验证集配图（728 条） |

`methods/Q3/expected_output/` 另随附已跑好的**冻结参考输出**：20 条附件4 的预测与
得分表（论文表 7.4）、**模态门控解释表**（主要参考模态与三模态作用程度，即题目要求的
"预测与解释结果"里的解释半边）、异常样本处理说明、以及 20 张解释卡 PNG（图 7.2–7.5 底稿，
字节原样、未重压缩）。这些是给评审核对用的**对照物**，不是运行输入。

遮蔽口径（三个脚本一致）：文本内容词元 → `[UNK]`、`attention_mask` 不变；音频/视觉归一化后的
内容行置零；两者的观测掩码同步置为不可观测。**附件4 没有真实标签**，因此第三问报的是
"模型响应"（半 $L_1$ 距离、极性翻转），**不涉及准确率**。

完整说明、论文报告值对照、运行命令见 **[methods/Q3/README.md](methods/Q3/README.md)**。

---

## 3 第一问：特征提取链源码

`methods/Q1/probes/` 是论文第一问所述 **768 / 74 / 35 维特征提取与对齐链**的源码清单，
包括：

| 脚本 | 内容 |
|---|---|
| `run_q1_full_extraction.py` | 全量提取主流程（100 条样本） |
| `run_probe.py` | 单样本提取链主体：音频 74 维（MFCC+Δ+韵律）、文本 768 维（BERT 词级对齐）、视觉 35 维（OpenFace） |
| `recheck_alignment.py` | 九样本时长与 CTC 时间戳对齐复核 |
| `build_full_selection.py` | 由标签表生成 100 条样本的选取契约 `full_selection.json` |

`methods/Q1/expected_output/` 随附第一问的产出材料（对照物，不是运行输入）：

| 材料 | 内容 |
|---|---|
| `Q1_100样本合并总表.xlsx` | 100 条样本的时长、三模态特征形状、对齐粒度与统计口径 |
| `Q1_特征文件规范与读取说明.md` | 逐样本 NPZ 各字段的形状与语义、mask 读法 |
| `Q1_processed_results/` | **100 条样本的逐样本对齐产物**，503 个文件、随包 13.41 MiB（源目录 13.45 MiB，脱敏后略小） |

最后一项是本包**唯一随附的数据类产物**，共 503 个文件：

- `NNN_<样本ID>.npz`（100 个，6.0 MiB）：`intervals_seconds (N,2)`、`text (N,768)`、
  `audio (N,74)`、`vision (N,35)`、`audio_mask`、`vision_mask`、两个 `*_frame_counts`——
  即第一问 768/74/35 维特征的逐词对齐结果；
- `NNN_<样本ID>_b1.npz`（100 个，6.0 MiB）：B1 锚点匹配变体；
- `NNN_<样本ID>.json`、`NNN_vision_frame_refs*.json` 等（301 个，1.5 MiB）：
  逐样本词表、自由解码、锚点匹配与帧引用诊断；
- `q1_full_summary.csv`、`q1_sample_quality.csv`：全量运行摘要与逐样本质量表。

> **须知悉**：其中 301 个 `json` 含**由附件1 转写派生的逐词文本与整句**
> （100 条合计 1925 个词条）。它们是为"逐词对齐可核查"而随包的——窗口能映射回哪几个词、
> 锚点匹配率多少、哪条样本错配，都要靠这些字段。200 个 `npz` 则不含原文（文本列是
> BERT 嵌入）。**`json` 内记录路径的字段已按提交要求脱敏**（原值指向本队工作目录）：
> 301 份里有 101 份含这类字段（100 份逐样本主记录 + 1 份汇总 `q1_full_run_summary.json`），
> 其余 200 份不含路径字段、与源目录**逐字节相同**。详见 §4 末段与 §7。

字段含义与读取方式见 `Q1_特征文件规范与读取说明.md`（**必须连同 mask 一起读**）。
为腾出这批产物（随包 13.41 MiB），第二问的 13 个对照 checkpoint 已移出提交范围，见 §6。

`build_full_selection.py` 产出的 `full_selection.json` **未随包**（它含样本编号、逐样本
附件1 转写，属题目原始数据，按"复现附件只放代码不放数据"的约定不提交）。其格式为：

```json
{"schema_version": 1, "source": "label-100.xlsx",
 "rows": [{"id": "<视频ID>$_$<片段号>", "video": "<视频ID>/<片段号>.mp4",
           "text": "<附件1 转写>", "label": <原始标签>, "annotation": "<标注>", …}, …]}
```

共 100 行。`video` 只记录**相对原始视频根目录**的位置，不含任何工作目录名；把它放到
`methods/Q1/probes/` 下即可让该目录的脚本读用。

**如实说明**：这部分是**冻结的源码记录**，不是可一键运行的独立包。原因如下，请评委知悉：

- 三个脚本各有未随包的从属输入：`run_q1_full_extraction.py` 依赖同目录的
  `run_current_chain_one_sample.py`；`run_probe.py` 依赖 `probe_contract.json` 与
  `probe_inputs.json`；`recheck_alignment.py` 依赖 `probe_inputs.json`
  （`build_full_selection.py` 无额外依赖，但需要附件1 的标签表）。这些是从属模块与
  中间输入，均未随本包提交。
- 该链依赖外部工具链：OpenFace（视觉）、COVAREP（MATLAB，音频）、`wav2vec2-base-960h`
  与 `bert-base-uncased` 权重，以及 `ffmpeg`。
- 脚本内的**数据目录不用改代码**：`run_probe.py` 里有一个 `WORK` 常量，其余脚本从它导入。
  把环境变量 `Q1_WORK` 指向你自己的数据根目录（下面按 `pretrained/`、`toolchain/`、`q1_full/`
  等相对布局展开），或直接改 `WORK` 的默认值；`build_full_selection.py` 另用 `Q1_VIDEO_ROOT`
  指向附件1 解压后的原始视频目录。脚本内不再保留本队工作目录的任何路径名。

第一问的结论性内容与中间产物核对表见论文正文，本包不再重复。

---

## 4 交付材料索引：其他交付物如何归入本包

除本包原有的模型代码外，另有一批**分头产出**的结果材料（第一问的处理后数据、
第三问的解释卡与预测表、分附件的结果目录）。下面逐项说明它们现在的位置，以及
**哪些没有随包、为什么**——便于评审核对"论文里的每一组数字是否都有对应的物证"。

| 源目录中的材料 | 本包位置 | 处理 |
|---|---|---|
| `01_Q1算法核心代码/methods/Q1/probes/`（4 个 `.py`） | `methods/Q1/probes/` | 随包。**脚本内的本队工作目录路径已改为 `WORK` 常量**（见 §3），算法逻辑一字未动 |
| `01_…/probes/full_selection.json` | **未随包** | 含样本编号、视频相对路径与附件1 转写，属题目原始数据；格式已在 §3 说明 |
| `03_Q1处理后数据/Q1_100样本合并总表.xlsx` | `methods/Q1/expected_output/` | 随包；**已清空文档属性里的作者名**（`docProps/core.xml` 的 `lastModifiedBy`），表格数据一字未动 |
| `03_…/Q1_特征文件规范与读取说明.md` | `methods/Q1/expected_output/` | 随包（NPZ 各字段形状与 mask 读法） |
| `03_…/Q1_processed_results/` **全部 503 个文件**（200 `npz` + 301 `json` + 2 `csv`，13.45 MiB） | `methods/Q1/expected_output/Q1_processed_results/` | **随包**。逐文件比对源目录：**402 份逐字节相同**（200 `npz` + 2 `csv` + 200 份不含路径字段的 `json`）；**101 份 `json` 已脱敏**——只删掉本队工作目录路径，其余字段逐字段一致、无一处越界改动（见本节末段）。其中 2 个 csv 原先另在 `expected_output/` 根目录放了一份，已删除以免出现两个副本 |
| `04_Q3解释卡_20张PNG/` 的 20 张 PNG | `methods/Q3/expected_output/explanation_cards/` | 随包，字节原样（21.6 MiB） |
| `04_…/Q3_异常样本解释与处理说明.md` | `methods/Q3/expected_output/` | 随包；**第五节"核查依据"已按去隐私化改写**（原以工作目录下的记录文件为题），结论与数值一字未动，另在开头加了一段标注为"随包说明"的注 |
| `05_预测结果_按附件区分/附件4_20条/attachment4_predictions_v31.csv` | `methods/Q3/expected_output/` | 随包（论文表 7.4 的 20 行逐条对照）。同目录另随包 `attachment4_explanations_v31.csv`（模态门控解释表，与预测表逐行同源，来自当年问题三对接产物），合起来即题目§四(二)2 的"附件4 预测与解释结果" |

源目录中**没有** `02_` 开头的材料，因此本包也没有对应的第二问结果目录——第二问的
交付形态是"可复现的模型代码 + 主模型 checkpoint"，见 §1。

**一项为体积做的取舍（如实说明）**：本包在放入第一问那 13.45 MiB **之前**已是
48.64 MiB（对 50 MiB 只剩 1.36 MiB），直接相加会到约 62 MiB、超出上限；因此第二问
`assets/compare/` 下的 **13 个对照模型 checkpoint（22.52 MiB）被移出了提交范围**，
本包现为 39.60 MiB。它们不是删除，而是移到了本包之外；
包内保留其**论文报告值与逐模型容差**（`methods/Q2/expected_output/comparison_recorded.csv`）
与**当年实跑的落盘结果**（`methods/Q2/reproduced_comparison.csv`），复现脚本
`reproduce_comparison.py` 也在包内，缺权重时只提示、不给数字。详见 §1 与
[methods/Q2/README.md](methods/Q2/README.md) §8。

**提交前的去隐私化处理（如实说明）**：随包材料里凡是记录了**本队工作目录形态**的字符串，
都已换成中性写法。共三类，改动只涉及路径，数据与数字一字未动：

| 位置 | 原样 | 现样 |
|---|---|---|
| 第一问 `json` 里记录路径的 5 个字段（301 份中命中 **101 份**：100 份逐样本主记录 + 1 份汇总 `q1_full_run_summary.json`） | `source_video` 与 `outputs.{npz,baseline_npz,vision_frame_refs,baseline_vision_frame_refs}` 记录的是本队工作目录下的相对位置（原始数据目录、抽取输出目录） | `source_video` 改为说明文字（视频本体不随包）；4 个输出字段只保留**文件名**（与 JSON 同目录）。另 200 份不含路径字段，与源目录逐字节相同 |
| 第一问 4 个探针脚本 | 以工作目录为根的默认路径 | 统一收进 `WORK` 常量（`Q1_WORK` 可覆盖）与 `Q1_VIDEO_ROOT` |
| 第二、三问脚本与正文里的落盘目录名 | 本队的运行产物目录名 | 改为 `runs/`、`predictions/`、`submission/` 等中性默认值，均可用命令行参数覆盖 |

样本 ID（形如 `-3g5yACwYnA$_$13`，附件1 自带）与附件1 的标签表文件名 `label-100.xlsx`
**保留不动**：它们是题目方给定的标识，不是本队目录信息。第一问与第三问的两份
`README.md` 分别说明了各自材料的统计口径与未随包清单。

---

## 5 运行环境

| 项 | 版本 |
|---|---|
| Python | 3.8（实测 3.8.20） |
| PyTorch | 2.4.1+cu121（CPU 亦可） |
| transformers | 4.46.3 |
| 其他 | numpy、scikit-learn、pandas、einops、opencv、imageio-ffmpeg、scipy |
| GPU | 非必需，无 GPU 时自动回落 CPU |
| 磁盘 | 本包 39.6 MiB（Windows 属性显示值；41.5 MB 十进制。其中第一问 100 条对齐产物 13.5 MiB、第三问 20 张解释卡 21.6 MiB）；跑复现另需约 450 MB（主要是 bert-base-uncased） |

```bash
pip install torch==2.4.1 transformers==4.46.3 numpy scikit-learn
```

## 6 未随包提交的内容及原因

| 未包含 | 原因 |
|---|---|
| 题目原始数据（附件1/2/3，含 `aligned_50.pkl` 948 MB） | 由组委会提供，且体积远超提交上限；复现时请自备 |
| `bert-base-uncased` 冻结基座（421 MB） | 提交体积上限 50 MB；由 `methods/Q2/prepare_bert.py` 下载并逐文件 SHA256 校验 |
| `bert_cache`（356 MB） | V3.1 的文本编码器带 LoRA 适配器，预计算缓存是冻结 BERT 的产物，会绕过已训练的适配器，本模型不使用（该缓存对不带 LoRA 的变体有效，见 `methods/Q2/README.md` §8 关于"移除 LoRA"的说明） |
| **表 6.5 / 表 6.9 的 13 个对照模型 checkpoint（22.52 MiB）** | **为体积取舍而移出提交范围**（不是含不下就删），详见 §4 末段；论文报告值与逐模型容差仍在包内 |
| 表 6.9 的 V3-WCE / V3-CON、表 6.10 的三条结构单因素消融、表 8.2 的 τ 与 λ 扫描、表 6.5 的 B6 的 checkpoint | 体积（本包 39.6 MiB，补这几个又会逼近上限）；逐项清单、体积与原因见 `methods/Q2/README.md` §8 |
| 表 6.6 / 表 6.7 的受控缺失情景掩码 | 需要与论文同一套情景掩码（训练选点用的 seed 3131 五成员 bank 不能替代），非 checkpoint 体积问题；见 `methods/Q2/README.md` §8 |
| 附件4 的原始 pkl、附件4 的冻结结果 CSV、第三问的词级对齐链 | 前者是题目原始数据；其余见 `methods/Q3/README.md` §4–§5 |
| 第一问的外部工具链与中间输入、`full_selection.json` | 见 §3 说明 |

## 7 合规与隐私声明

- 本包**不含任何身份信息**：无参赛单位、队伍编号、队员姓名、学号，无本机用户名、家目录、
  邮箱、密钥或访问凭据，无任何指向具体机器的绝对路径。**也不含本队工作目录的任何路径名**：
  凡记录过工作目录形态的字符串均已按 §4 末段替换为中性写法，第一问四个探针脚本内的
  数据位置改为 `WORK` 常量。源码中剩下的硬编码路径只有两处外部工具位置（第一问的
  MATLAB 可执行文件与 `/tmp` 下的标签表中间文件），与身份无关，且第一问本就需按本机环境调整。
- 本包**随包提交了第一问 100 条样本的逐样本对齐产物**
  （`methods/Q1/expected_output/Q1_processed_results/`，503 个文件）。其中：
  - 200 个 `npz` 是本工作的**产物**——768/74/35 维特征（文本为 BERT 嵌入，非原文）、
    两个观测 mask 与逐词时间区间，**不含题目原文**；
  - 301 个 `json` 是**复现第一问所需的中间记录**，含由附件1 转写派生的逐词文本与整句
    （100 条合计 1925 个词条）、以及逐样本的锚点匹配、自由解码与帧引用诊断。
    **这部分内容来自题目数据，为逐词对齐的可核查性而随包，除此以外本包不含题目方
    提供的任何原始文件**（附件1/2/3 的 pkl、视频、转写源表均未随包）；
  - 对 503 个文件逐个与第一问交付时的源目录比对：**402 个逐字节相同**
    （200 `npz` + 2 `csv` + 200 个不含路径字段的 `json`）；**101 个 `json` 仅路径字段被
    脱敏**——把 301 份按字段递归比对，差异全部落在那 5 个字段上，无一条其余字段或
    数组长度发生变化。
- 本包**未随包分发任何第三方预训练权重**（BERT 由官方镜像按哈希校验后下载）。
- 第二问模型为自训模型，未使用 P-RMF、CMAD 等公开仓库的预训练 checkpoint；相关公开代码
  仅作为基线对照，其结论与实现见论文正文。
