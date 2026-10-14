# 数据与权重说明

本仓库**不包含任何数据文件与模型权重**，只包含源码与文档（1.14 MB）。

这份文件说明：要完整复现论文结果，需要哪些外部文件、从哪里获得、如何生成、以及**如何校验拿到的文件是否正确**。

---

## 1 一页速查

| 类别 | 文件 | 体积 | 获取方式 | 校验锚点 |
|---|---|---|---|---|
| 题目数据 | 附件2 `aligned_50.pkl` | 约 948 MB | 组委会下发 | — |
| 题目数据 | 附件3（30 条缺失专项） | — | 组委会下发 | — |
| 题目数据 | 附件4（20 条可解释专项） | — | 组委会下发 | — |
| 预训练基座 | `bert-base-uncased` | 421 MB | `prepare_bert.py` 自动下载 | 逐文件 SHA256 |
| **模型权重** | `v31_best_seed1111_epoch16.pt` | 4 090 KB | **自行训练**（见 §3）或向作者索取 | SHA256 见 §2 |
| 训练资产 | `normalizer.npz` | 1.9 KB | **自行生成**（见 §4） | SHA256 见 §2 |
| 训练资产 | `valid_mask_bank_seed3131.npz` | 30 KB | **自行生成**（见 §4） | SHA256 见 §2 |
| 对照权重 | 13 个对照模型 checkpoint | 约 22.5 MB | 自行训练（入口 `q2/training/train_core.py`） | 论文报告值见 Q2 说明 |

> **只有 V3.1 那一个权重是复现论文主线指标所必需的**；13 个对照 checkpoint 只影响对照表的复现，缺失时复现脚本会明确提示而不会给出错误数字。

---

## 2 校验锚点（拿到文件后先核对哈希）

**V3.1 主模型 checkpoint**

| 项 | 值 |
|---|---|
| 文件名 | `v31_best_seed1111_epoch16.pt` |
| 字节数 | 4 189 996 |
| SHA256 | `931a286b332f97152e779a5e74e3300e4d31ea56bdc40b86cbb1cb4785b09056` |

**训练资产**

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| `normalizer.npz` | 1 902 | `74cd2807f7661742721b96d889255a9e1bf82403a0979c7bacd4d1578dfaaa63` |
| `valid_mask_bank_seed3131.npz` | 30 677 | `56aa7916958bed221206b9f9aad3b7b9603762e3d12f9bea0fd3f9ae557b1317` |

上表与 `code/q2/SHA256SUMS.csv` 同源——该清单是当初随提交包给出的资产哈希记录（清单本身不随本仓库提交，因为其列出的二进制文件并未随仓库分发）。

**核对自己的文件**：

```bash
# Linux / macOS
sha256sum v31_best_seed1111_epoch16.pt

# Windows PowerShell
Get-FileHash -Algorithm SHA256 .\v31_best_seed1111_epoch16.pt
```

**一个可交叉验证的锚点**：附件3 全量预测结果 `attachment3_predictions_v31.csv` 与上述权重同源。如果你的权重能复现出论文表 6.10 的 11 项指标（脚本 `reproduce_v31_metrics.py`，容差 `1e-4`），就说明权重与掩码 bank、标准化参数三者配套正确。

---

## 3 模型权重：如何得到 V3.1

V3.1 是**自训模型**，没有公开下载地址。两条路径：

### 3.1 自行训练（约 25–30 分钟，RTX 3050 Laptop 4GB 实测）

训练入口为 `code/q2/q2/training/train_core.py`，变体名 **`mtp_prmf_v31`**：

```bash
cd code/q2
python -m q2.training.train_core \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased \
    --variant mtp_prmf_v31 \
    --seed 1111 \
    --output runs/mtp_prmf_v31_seed1111
```

关键配置（与论文一致，决定结果能否对齐）：

| 项 | 取值 |
|---|---|
| 模型变体 | `mtp_prmf_v31`（= V3 结构 + 类权重 + 一致性项） |
| 随机种子 | `1111` |
| 训练轮数 / 早停 | 40 / patience 8 |
| 最优轮次 | **第 16 轮**（论文报告值取自该轮） |
| 优化器 | AdamW，lr $1\times10^{-4}$，wd $1\times10^{-4}$ |
| 梯度裁剪 / 累积 | 范数 1.0 / 4 步（等效批大小 32） |
| 混合精度 | AMP fp16 |
| checkpoint 选择 | `selection_mode="bank"`，按 $Q_{select}$ 选 |

产出的 `best.pt` 即为上表那个 checkpoint。**注意**：训练集/验证集划分固定为 3395 / 728，不需要额外指定。

`mtp_prmf_v31` 的完整参数定义在 `q2/training/train_core.py` 的 `variants` 字典中：

```python
"mtp_prmf_v31": dict(
    class_weights=(1.03790848, 1.17229711, 0.78979442),
    consistency=0.15,
    consistency_temperature=0.10,
),
```

可一并参考的**同族变体**（用于复现消融表）：`mtp_prmf_v3`（两项均关，基准）、`mtp_prmf_v3_wce`（仅类权重）、`mtp_prmf_v3_consistency`（仅一致性项）、以及结构单因素 `mtp_prmf_v31_nogate` / `_notemporal` / `_nolora`。

### 3.2 对照模型（13 个 checkpoint，可选）

复现论文对照表需要 13 个模型的权重，训练入口同上、变体名不同：

| 类别 | 变体 / run |
|---|---|
| 单模态与融合基线 | `b0_text` · `b0_audio` · `b0_vision` · `b1_concat` · `b2_concat_mask` · `b3_late_fusion` |
| 强基线 | `prmf_iid`（B4）· `prmf_block`（B5）· `cmad_student`（B6） |
| 内部结构迭代记录 | `mtp_prmf`（v1）· `temporal_only` · `no_gate` · `global_nounc` |

放入 `code/q2/assets/compare/` 后即可运行 `reproduce_comparison.py`。**缺失时脚本只提示，不会给出数字**——这是刻意设计，避免在权重不全时产生看似有效的对照结论。

---

## 4 训练资产：normalizer 与掩码 bank

这两个文件是**训练产物**，本身不含数据原文，但必须与训练集统计一致，因此不随仓库分发，需自行生成。

| 资产 | 作用 | 生成方式 |
|---|---|---|
| `normalizer.npz` | 音频/视觉特征的**训练集**均值方差，用于标准化 | 由数据加载流程在训练集上拟合；训练时自动产出 |
| `valid_mask_bank_seed3131.npz` | 固定 5 成员验证掩码 bank（seed 3131），用于 $Q_{select}$ 与跨模型比较 | `q2/evaluation/build_valid_mask_bank.py` |

```bash
cd code/q2
python -m q2.evaluation.build_valid_mask_bank \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --output assets/valid_mask_bank_seed3131.npz \
    --split valid --seed 3131 --repeats 5
```

`--seed` 与 `--repeats` 的默认值就是 `3131` / `5`（定义在 `q2/core/mask_bank.py` 的 `DEFAULT_BANK_SEED` / `DEFAULT_REPEATS`），因此上面两个参数可省略；写出来是为了让"bank 由哪两个常量决定"一目了然。

该脚本在**写盘之前**跑两道守卫，这一点值得注意：

1. **可复现性**：bank 必须能从自身 provenance 重新生成（`regenerate_mask_bank`）；
2. **健全性**：bank 中不得含"本可避免的干净样本副本"（`avoidable_clean_copies`）。

任一不通过就抛错而**不落盘**——因为一个不健全的 bank 一旦写盘，训练会拿它选 checkpoint，而缺陷往往事后才被发现。

**为什么 bank 必须固定**：论文的跨模型比较全部使用 `bank` 口径。若换成别的 bank，各模型的 $Q_{select}$ 会整体平移——这不影响**排序**，但会与论文报告值对不上。此外 B0/B1/B2/B3 的训练存档值本身就是 `joint` 口径（单次抽样），与 bank 值天然有差，不可混用。

---

## 5 题目数据：由组委会提供

| 附件 | 内容 | 用途 |
|---|---|---|
| 附件1 | 原始多模态样本（视频 + 转写 + 标签） | Q1 特征提取的输入 |
| 附件2 | 数据集特征文件（含 `aligned_50.pkl`，约 948 MB） | **Q2 训练与评估的唯一数据源** |
| 附件3 | 模态缺失特征样本（30 条，无标签） | Q2 专项测试集推理 |
| 附件4 | 可解释专项视频样本与特征文件（20 条，对齐/未对齐两版） | **Q3 解释实验的全部样本** |

**数据使用纪律**（写在论文里，也写在这里）：

- 训练**只使用附件2 的训练集划分**，验证集用于模型选择；
- **附件3 与附件4 不参与任何模型、阈值、超参数或集成方案的选择**。附件3 无标签，附件4 同样无真实标签，因此 Q3 报告的是"模型响应"（半 $L_1$ 距离、极性翻转），**不涉及准确率**；
- 训练时的缺失由掩码模拟器**在线生成**，不读取附件3/4 的任何统计量，避免把专项测试集分布拟合进训练。

---

## 6 一个易踩的坑：bert_cache 不可用于 V3.1

工作空间中可能存在预计算的 `bert_cache`（约 356 MB）。**V3.1 不能使用它**：

V3.1 的文本编码器带 **LoRA 适配器**，而 `bert_cache` 是**冻结 BERT** 的前向产物。直接使用缓存会**绕过已训练的适配器**，导致文本分支退化为冻结基座、指标显著变化（且不会报错，只会给出偏低的数字）。

代码里对此有显式判断：仅当 `lora_rank == 0` 时才走缓存快路径，否则对受影响的样本文本**在线重新编码**。复现时若发现指标偏低，优先检查是否误用了 `bert_cache`。

---

## 7 体积与磁盘预算

| 项 | 体积 |
|---|---:|
| 本仓库 | 1.14 MB |
| 附件2 `aligned_50.pkl` | 约 948 MB |
| `bert-base-uncased` | 421 MB |
| V3.1 checkpoint | 4.0 MB |
| 13 个对照 checkpoint | 约 22.5 MB |
| **跑通 Q2 复现所需总计** | **约 1.4 GB** |

无 GPU 时自动回落 CPU，脚本无需改动；CPU 推理 728 条验证样本约需数分钟至十余分钟（取决于机器）。
