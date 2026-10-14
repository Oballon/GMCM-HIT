# 第三问：分层遮蔽解释与原素材证据追溯（代码）

论文 §7 与 §8.3 的**解释性实验**代码。第三问不训练任何模型，全部结论都建立在
**第二问的同一个最终模型 MTP-P-RMF V3.1** 上。

> **关于主模型是否重复：不重复。** 本目录**没有**第二份模型代码。
> `methods/Q3/code/` 下的脚本一律 `sys.path` 指到 `methods/Q3/../Q2/code`，
> 直接 import 随包的 `q2.core.*` / `q2.models.*`；使用的 checkpoint 就是
> `methods/Q2/assets/v31_best_seed1111_epoch16.pt`（seed 1111，best epoch 16，
> $Q_{select}$ 0.7434）。第三问与第二问共享同一份权重、同一份 normalizer、
> 同一套模型定义与掩码口径——这正是论文 §7 所声明的"复用问题二的固定模型"。

---

## 1 第三问做了什么

"整体筛选 → 局部定位 → 素材回溯"三步（论文 §7.1）：先用固定模型给出极性、连续得分与
类别概率；再分别遮蔽文本/音频/视觉，用输出分布的变化（半 $L_1$ 距离）确定**主要参考模态**；
然后对每个模态做长度 5、步长 1 的**滑窗遮蔽**，找出影响最大的连续片段；
最后把这些输入位置按词级对齐映射回原文片段、音频时段与视频帧。

遮蔽算子（三个脚本完全一致，也是论文 §7.6 与 §8.3 的口径）：

| 模态 | 操作 | 观测掩码 |
|---|---|---|
| 文本 | 内容位置词元 → `[UNK]` = 100，`attention_mask` **不变** | 同步置为不可观测 |
| 音频 / 视觉 | 归一化后的内容行**置零**（底层数值不变） | 同步置为不可观测 |

**有效窗口**：窗口内 $L$ 个位置全部落在内容区，且在被遮模态上原本可观测。
`content_*` 从 0 计数、`position_*` 从 1 计数，两端均含。

---

## 2 脚本与论文的对应关系

| 脚本 | 产出 | 论文位置 |
|---|---|---|
| `code/step1_convert_attachment4_pkl_to_npz.py` | 20 条附件4 的 pkl → 单个 npz，并审计内容区长度 / 文本 `[UNK]` 数 / 音视频全零行 | 为 §7.2 表注与 §7.5 注中"13 号视觉无有效观测"等缺失说明提供依据 |
| `code/step2_v31_predictions_explanations_masking_sliding.py` | 基准预测、模态门控解释、整模态遮蔽（60 行）、滑窗遮蔽（1426 行） | **表 7.1–7.3**（简表）与**表 7.4–7.5**（同一批 CSV 的全量表），以及 §7.2–§7.5 |
| `code/step3_v31_sliding_window_with_window_ids.py` | 同一套滑窗结果，额外给每个 (样本, 模态) 的窗口按位置编号 `window_id` | §7.3 的素材追溯底表（供图 7.2–7.5 使用） |
| `code/window_length_sensitivity.py` | 把窗口长度改成 $L\in\{3,5,7\}$ 重跑同一协议，并给出集中度 $C_i(L)$ | **§8.3 与表 8.3**（`tab:sens-window`） |
| `code/analyse_window_sweep.py` | 把上一步的扫描结果整理成论文级统计：三模态排序、逐样本集中度 $C$、覆盖率 cov、内容位置三分段、文本主导性的配对 Wilcoxon 检验 | **§8.3 表 8.3 的逐项统计量** |
| `code/plot_q3_validation.py` | 验证集 728 条的混淆矩阵、回归散点与按真实极性的残差箱线图 | §6.7.6 / §7.6 的配图（**只画图，不产出遮蔽统计**） |

论文报告过的、可由上面脚本直接算出的量（用来核对你的运行结果）：

- 整模态平均 $\Delta L_1$：文本 **0.4619**、音频 0.0126、视觉 0.0540；
  整模态翻转：文本 9/20、音频 0/20、视觉 1/20（论文表 7.2，视觉只对有观测的 19 条另有均值 0.0568）。
- 20 条样本的主要参考模态**全部是文本**。
- 有效窗口数：**1426** = 文本 484 / 音频 484 / 视觉 458（论文 §7 表 7.2 逐模态列出
  484/484/458，总数 1426 见 §8.3 的 $L=5$ 行）；13 号样本视觉观测率为 0，故无视觉窗口。
- 窗口长度敏感性（表 8.3）：$L=3/5/7$ 的有效窗口总数 1544 / 1426 / 1308，
  文本窗口 524 / 484 / 444，文本翻转 22 / 37 / 45，文本平均 $\Delta L_1$ 0.0561 / 0.0809 / 0.1018，
  音频与视觉翻转均为 0；$C_i(L)$ 中位数 0.422 / 0.595 / 0.706，$C_i\ge 1$ 的样本数 4 / 4 / 8。

> **附件4 没有真实标签**，因此上面全部是"模型响应"，**不涉及准确率**；
> 论文也只在**验证集**（有标签）上做 §7.6 的错误归因。请勿把附件4 的
> $\Delta L_1$ 或翻转数读成性能指标。

---

## 3 运行

### 3.1 准备

第三问的输入是附件4 的对齐特征（20 个 `01.pkl` … `20.pkl`），属于**题目原始数据，未随包**。
另外需要：

- 第二问的 checkpoint 与 normalizer（**随包**）：`methods/Q2/assets/v31_best_seed1111_epoch16.pt`、
  `methods/Q2/assets/normalizer.npz`；
- BERT 冻结基座（**不随包**，见顶层 README §5）：

  ```bash
  python methods/Q2/prepare_bert.py --output bert-base-uncased
  ```

### 3.2 三步流水线

以下命令都以**包根**为当前目录，输出统一落在临时目录 `q3_work/`（可自建）。

```bash
# 步骤 1：pkl -> npz。附件4 的 pkl 由 numpy 2.x 写出，Python 3.8 的 numpy 读不了，
#         这一步要在 numpy 2.x 的环境里跑（例如另一个 Python 3.12 环境）。
python methods/Q3/code/step1_convert_attachment4_pkl_to_npz.py \
    --src "<附件4 对齐版本目录>" \
    --out q3_work/attachment4_raw.npz

# 步骤 2 与步骤 3 在第二问的 Python 3.8 环境里跑
python methods/Q3/code/step2_v31_predictions_explanations_masking_sliding.py \
    --raw q3_work/attachment4_raw.npz \
    --normalizer methods/Q2/assets/normalizer.npz \
    --checkpoint methods/Q2/assets/v31_best_seed1111_epoch16.pt \
    --bert <bert-base-uncased 目录> \
    --output-dir q3_work/step2

python methods/Q3/code/step3_v31_sliding_window_with_window_ids.py \
    --raw q3_work/attachment4_raw.npz \
    --normalizer methods/Q2/assets/normalizer.npz \
    --checkpoint methods/Q2/assets/v31_best_seed1111_epoch16.pt \
    --bert <bert-base-uncased 目录> \
    --output-dir q3_work/step3
```

（脚本内部按自身位置定位 `methods/Q2/code`，因此不必 `cd`，也不必设 `PYTHONPATH`。）

### 3.3 窗口长度敏感性（论文 §8.3）

```bash
python methods/Q3/code/window_length_sensitivity.py --lengths 3 5 7 \
    --raw q3_work/attachment4_raw.npz \
    --normalizer methods/Q2/assets/normalizer.npz \
    --checkpoint methods/Q2/assets/v31_best_seed1111_epoch16.pt \
    --bert <bert-base-uncased 目录> \
    --frozen-dir q3_work/step2 \
    --output-dir q3_work/window_sweep
```

加 `--verify-only` 只做一致性校验：$L=5$ 必须与 `--frozen-dir` 里的滑窗表**逐位相同**
（同一基准、同一有效窗口判据）。这一步是自检，不写任何文件。

### 3.4 表 8.3 的统计量整理

```bash
python methods/Q3/code/analyse_window_sweep.py \
    --sweep-dir q3_work/window_sweep \
    --frozen-dir q3_work/step2 \
    --out q3_work/window_sweep/window_length_sensitivity.md
```

读上一步的 `sliding_window_v31_L*.csv` 与 step2 冻结的
`attachment4_baseline_<tag>.csv`、`attachment4_modality_masking_scores_<tag>.csv`
（`--tag` 默认 `v31`），**不重算任何模型输出**，因此各 $L$ 下的 $\Delta L_1$ 与
论文表格同源。对那 20 条附件4 样本跑出来的对应值是：$L=3/5/7$ 的 $C$ 中位数
0.422 / 0.595 / 0.706，$C\ge1$ 的样本数 4 / 4 / 8。

### 3.5 验证集配图（§7.6）

```bash
python methods/Q3/code/plot_q3_validation.py \
    --input q3_work/v31_valid728_per_sample_predictions.csv \
    --out q3_work/figures
```

输入是第二问 `methods/Q2/code/eval/dump_predictions.py` 导出的 728 行逐样本预测 CSV。

---

## 4 随包的参考输出（`expected_output/`）

这一目录放的是**已经跑好的冻结结果**，用途是让评委不必先跑完流水线就能对照论文中的
图表，也便于判断自己的复现是否跑对。它**不是**运行所需的输入。

| 文件 | 内容 | 对应论文 |
|---|---|---|
| `attachment4_predictions_v31.csv` | 20 条附件4 的极性、连续得分（`predicted_label`）与三类概率 | 表 7.4（20 行极性全部一致；得分与置信度逐行偏差 $\le 5\times10^{-4}$，即论文表格三位小数舍入所致） |
| `attachment4_explanations_v31.csv` | 20 条附件4 的**主要参考模态**与**三模态作用程度**（模态门控权重），附三模态观测率 | §7.2–§7.3 论证"主要参考模态全为文本"的逐样本底表；13 号样本视觉权重 0.3873、视觉观测率 0 与 §7.5 的说明一致。与上一行**逐行同源**（`sample_id` 与极性一一对应），即题目要求的"附件4 预测与解释结果"两半 |
| `Q3_异常样本解释与处理说明.md` | 逐样本的可疑点与人工判读：07（定位失败+截断）、15（转写与视频疑似错配）、13（视觉无有效观测，内部视觉权重 0.387276）、18（截断）、03/09/11/17（短词无帧）、14（锚点分歧） | §7.4 素材回溯与 §7.5 的例外说明 |
| `explanation_cards/sample01–20_explanation_v31.png` | 20 张解释卡：原文、三模态响应曲线、滑窗高亮片段与词级对齐 | 图 7.2–7.5 的底稿 |

如实说明：

- **`Q3_异常样本解释与处理说明.md` 的正文有一处提交前改动。** 原文第五节"核查依据"以
  当时工作目录下的记录文件为题，为不随包携带本队工作目录名，该节已改写为"结论的出处
  说明"（结论本身、数值与判断一字未动），并在开头加了一段标注为"随包说明"的注。
  其余各节的正文原样未动。
- **这 20 张解释卡是"图片"，不是"脚本产出"。** 生成它们的绘图脚本是当时一次性使用的，
  未保存、未随包；卡片里用到的全部数值都能由本目录的脚本重算（滑窗响应表 →
  `step2`/`step3`，词级位置 → `window_id`），但重绘成同样版式需要自行编写绘图代码。
  卡片的 PNG 字节**原样提交、未做任何重压缩**，因此与当时产出的文件完全一致。

---

## 5 与第二问包里那两个脚本的关系（避免重复劳动）

"整模态遮蔽"与"滑窗遮蔽"这两件事，在本包中**各有两个入口**，遮蔽算子、checkpoint
与有效窗口判据完全一致，区别只在输入怎么读：

| 入口 | 输入 | 特点 |
|---|---|---|
| `methods/Q3/code/step2_*.py` / `step3_*.py`（本目录） | 附件4 的 `attachment4_raw.npz` | 问题三的原始流水线，额外产出**模态门控解释**与 **window_id 编号** |
| `methods/Q2/code/eval/infer_attachment4_modality_mask.py` / `infer_attachment4_sliding.py` | 通过 `q2.core.data` 的数据集类直接读附件4 | 第二问包内参数化后的复现入口，输出同类 CSV |

两者**都不是**模型代码，都 import 同一份 `q2.core.*` / `q2.models.*`。
若只想核对论文 §7 的数值，用第二问包里那两个脚本即可；若要重跑问题三的完整
"预测—解释—编号—素材追溯"链，用本目录的三步流水线。

**素材回溯段（§7.4）的代码未随包。** 把窗口位置映射回原文/音频时段/视频帧需要
问题一的词级强制对齐（`methods/Q1/probes/run_probe.py`，依赖 OpenFace / COVAREP /
`wav2vec2-base-960h` 等外部工具链，见顶层 README §3），且需要原视频与转写。
本目录只负责产出**输入位置**这一侧（`position_start` / `position_end` / `window_id`），
位置到时间与画面的映射在论文中给出。

---

## 6 未随包的内容

| 未包含 | 原因 |
|---|---|
| 附件4 原始 pkl（20 条对齐特征） | 题目原始数据，只读、不随包 |
| 附件4 的其余冻结结果 CSV（`attachment4_baseline_*`、`attachment4_*_sliding_window_*`、`attachment4_modality_masking_scores_*`） | 按"复现附件只放代码不放数据"的约定；用上面命令可重新生成。仅**保留**两份作对照锚点：极性/得分表 `expected_output/attachment4_predictions_v31.csv` 与解释表 `expected_output/attachment4_explanations_v31.csv`（附件4 无标签，两表都不含任何性能指标） |
| 20 张解释卡的**绘图脚本** | 当时一次性使用，未保存；卡片本身的图片随包，见 §4 |
| BERT 冻结基座 | 见顶层 README §5，由 `prepare_bert.py` 下载 |
| 问题一词级对齐链 | 见上节 |
| §7.6 验证集错误归因（258 条错误样本的模态/窗口遮蔽统计，表 7.6） | 该实验的遮蔽变体与运行结果由另一套一次性脚本产出，脚本本身**未保存、未随包**；其遮蔽口径与附件4 一致（窗长 5、步长 1，文本 → `[UNK]`，音视频置零并同步观测掩码），且对象是**验证集预测错误的 258 条样本**（完整输入保留原生缺失），而非附件4。本目录只随附该节所用的验证集作图脚本 |

第三问没有重复的模型资产（无独立 checkpoint、无掩码 bank、无 normalizer），
随包的是两份清单：`code/SHA256SUMS.csv`（6 个源码）与
`expected_output/SHA256SUMS.csv`（23 个参考输出文件，含 20 张解释卡）；
顶层自检命令 `python methods/Q2/verify_assets.py` 会把它们一并校验。

与本包其余部分一样：本目录**不含任何身份信息**，脚本内的路径都来自命令行参数。
