# 问题二 可复现核心材料：MTP-P-RMF V3.1

本目录用于复现问题二最终模型 **MTP-P-RMF V3.1** 在附件2验证集上的论文关键指标。
复现**不重新训练、不调参、不选阈值**：直接用随包 checkpoint 在完整 728 条验证样本上
推理一遍，再按论文口径计算指标。

> **全文的模型自始至终是 V3.1，不是 V3。** V3.1 是本文的最终模型，也是问题二、问题三全部
> 结论（含附件3/附件4 推理、模态作用权重）所依据的唯一模型。V3 只是目标函数迭代路径上的
> 前一版，在**论文表 6.9** 中作为"两项均关闭"的基准行列出。**最终模型不是靠单项分数挑出来的**：
> 它由题目要求（稳定输出情感极性与情感强度）对应的约束条件判定、经结构淘汰与目标函数
> 迭代优化后敲定（判定过程见 §1.1，论文依据为 §6.7.5「消融实验」与表 6.9、表 6.10）。

## 1 复现目标

论文 **表 6.9**「V3.1：两项均启用」一行给出下表 clean 侧的 4 个指标与 3 个综合分
（masked 侧 4 个指标见图 6.3 的 5 成员均值；表 6.10「V3.1 完整模型」一行复述同一组值）：

| 口径 | Accuracy | Macro-F1 | MAE | Pearson | 综合分 |
|---|---:|---:|---:|---:|---:|
| clean 完整输入 | 0.6456 | 0.6153 | 0.5693 | 0.7026 | $Q_{clean}$ 0.7543 |
| masked 固定 bank 均值 | 0.6173 | 0.5795 | 0.5938 | 0.6639 | $Q_{masked}$ 0.7325 |
| — | | | | | **$Q_{select}$ 0.7434** |

评价口径：

```
Q(D)       = ¼ · [ Accuracy + Macro-F1 + (1 − MAE/6) + (Pearson + 1)/2 ]
Q_select   = ½ · Q_clean + ½ · Q̄(bank)          # Q̄ 为固定掩码 bank 各成员的均值
```

本包额外打印 $Q_{select}$、bank 各成员 $Q$ 的标准差/最小/最大，便于判断缺失半边的
抽样噪声幅度（实测标准差 0.0068）。

**除主模型外，论文还报告过 13 个对照模型；它们的复现代码随包，但 checkpoint 未随包。**

> **务必注意（体积取舍）**：这 13 个 checkpoint（22.52 MiB）已**移出提交范围**，
> 目的是把第一问的 100 条对齐产物（13.45 MiB）放进 50 MiB 的提交上限。
> 因此 **§2 步骤 4 的 `reproduce_comparison.py` 开箱不能直接运行**——它会提示缺少
> `assets/compare/` 并退出，不会给出任何数字。包内保留的是**论文报告值与逐模型容差**
> （`expected_output/comparison_recorded.csv`）与**当年实跑的落盘结果**
> （`reproduced_comparison.csv`，13 个模型 × 7 项指标全部在容差内）。
> 自备这 13 个权重放回 `assets/compare/` 即可原样重跑。

下表给出这 13 个模型与论文的对应关系（也是自备权重时的文件名清单）：

| 显示名 | checkpoint | 在论文中的位置 |
|---|---|---|
| V3 | `mtp_prmf_v3_seed1111.pt` | **表 6.9**：目标函数消融"两项均关闭"的基准行 |
| B5 | `prmf_block_seed1111.pt` | **表 6.5**：B5（P-RMF，连续块） |
| B4 | `prmf_iid_seed1111.pt` | **表 6.5**：B4（P-RMF，逐位置擦除） |
| B3 | `b3_late_fusion_seed1111.pt` | **表 6.5**：B3（晚期等权平均 + 块缺失） |
| B2 | `b2_concat_mask_seed1111.pt` | **表 6.5**：B2（拼接双向 GRU + 块缺失） |
| B1 | `b1_concat_seed1111.pt` | **表 6.5**：B1（拼接双向 GRU + 块缺失） |
| B0-T / B0-A / B0-V | `b0_*.pt` | **表 6.5**：B0-T/A/V 单模态基线 |
| v1 | `mtp_prmf_seed1111.pt` | 论文未单列（内部结构筛选阶段） |
| temporal_only | `temporal_only_seed1111.pt` | 论文未单列（内部结构筛选阶段） |
| no_gate | `no_gate_seed1111.pt` | 论文未单列（内部结构筛选阶段） |
| global_nounc | `global_nounc_seed1111.pt` | 论文未单列（内部结构筛选阶段） |

表中前 7 行（V3 与 B0–B5，共 9 个 checkpoint）是论文确实报告过的模型；B0–B5 的数值出现在论文 §6.7「实验结果与图表解释」
（图 6.3 与 §6.7.2–§6.7.4 的正文；表 6.5 给出的是模型清单），V3 的数值在表 6.9。表 6.5 中
**只有第三方基线 B6（CMAD-Local）从未随包**——它不是本工作自训，且依赖其公开预训练
checkpoint。后 4 行是**内部迭代记录**，论文正文与表格都没有引用它们的数字，
当初只为让结构淘汰过程可被核对，不作为论文结论的依据。

这 13 个模型的**代码与报告值**都随包（**权重未随包**，见本节开头的体积说明），也不需要
额外的数据或缓存：`normalizer`、掩码 bank 与代码与主模型共用，
文本一律在线编码。它们当初全部跑通并通过了 SHA256 与论文数值的双重校验
（见 §8 的容差说明，其中只有 B4 因 fp16→fp32 边界翻转需要放宽到 2e-3）。

### 1.1 最终模型是怎么敲定的（V3.1，不是 V3）

**全文的最终模型是 V3.1。** V3 只是目标函数迭代路径上的前一版，在论文表 6.9 中作为对照出现。
最终模型由**约束条件判定**、经**模型迭代优化**敲定，过程如下。

**（一）结构层：论文表 6.10 的单因素消融**

最终结构（三路独立时序编码 + 样本级门控融合 + 文本 LoRA）由论文 §6.7.5 与 **表 6.10** 支撑。
在 V3.1 目标函数不变的前提下逐个移除组件、按相同协议重新训练：

| 结构配置 | $Q_{select}$ | 相对完整模型 |
|---|---:|---:|
| V3.1 完整模型 | **0.7434** | — |
| 移除模态门控 | 0.7350 | −0.0084 |
| 移除时序编码 | 0.7363 | −0.0071 |
| 移除 LoRA | 0.7378 | −0.0056 |

论文同时声明：这些组件的收益"应限定于综合指标及具体评价条件，不能解释为所有单项指标均有
提升"，三个单因素差值也不能相加当作"总贡献"。

> **本包的内部迭代记录（论文未单列）。** 结构定型的中间过程还留有若干 checkpoint
> （`v1` / `temporal_only` / `no_gate` / `global_nounc`）。**论文正文与表格都没有引用它们的
> 数字**，随包只为让淘汰过程可被核对，不作为论文结论的依据。它们与表 6.10 的三行**不是
> 同一批 checkpoint**，见 §8 的说明。

**（二）目标函数层：在 V3 上迭代，得到 V3.1**

相对 V3，V3.1 引入温和类别加权（平方根逆频率归一化）与分类—回归一致性约束，
其余结构与训练协议完全不变。论文 **表 6.9** 给出 2×2 的完整四行（V3 / V3-WCE / V3-CON / V3.1）。

**（三）约束条件判定（题目要求 → 模型选择的判据）**

题目要求"**稳定输出情感极性与情感强度**"，对应到指标就是**分类—回归方向冲突率**与
**回归 Pearson $r$**。V3.1 相对 V3 在这两项上更优，代价是综合分与强度拟合略降。
下表全部取自论文表 6.9：

| 判据 | V3 | **V3.1（最终）** | 取向 |
|---|---:|---:|---|
| 分类—回归冲突率 | 0.1690 | **0.1552** | 越低越稳 → V3.1 优 1.38 pp |
| Pearson $r$ | 0.6964 | **0.7026** | 越高越好 → V3.1 优 0.0060 |
| $Q_{select}$ | **0.7441** | 0.7434 | 差 −0.0007 |
| 中性类 F1 | **0.4500** | 0.4330 | V3.1 低 1.70 pp |
| MAE | **0.5674** | 0.5693 | V3.1 高 0.0019 |

论文 §6.7.5 的原话是：**"最终配置体现的是情感强度相关性与双头输出一致性之间的权衡，
不能表述为综合分或全部分类指标的全面提升。"** 本包把 V3 的 checkpoint 一并提供，正是为了
让这一处取舍可被独立核对——V3 与 V3.1 **只有目标函数不同，结构完全相同**（见 §4）。

**（四）单种子声明**

**V3.1 是单种子模型，没有多种子重复实验。** 论文 §8.1 明确"主模型采用种子 1111 训练"，
§9.2.2 进一步写明："表 6.4 中的正式结果来自随机种子 1111 的一次训练。初始化与优化路径带来的
波动尚未用重复实验分开，现有指标差只是点估计。"

本包涉及的全部模型（V3.1、V3、B5、B3、B0-T/A/V，以及 4 个内部迭代记录）的每一个数字都来自
**seed 1111** 的同一个模型。结论限定在这一单种子、固定验证集与既定缺失模拟协议之内，
不作统计显著性断言。论文 §9.3.2 把"更换随机种子重复训练"列为**尚未完成的改进方向**。

## 2 复现步骤

### 步骤 0：环境

| 项 | 版本 |
|---|---|
| Python | 3.8（实测 3.8.20） |
| PyTorch | 2.4.1+cu121（CPU 亦可） |
| transformers | 4.46.3 |
| 其他 | numpy、scikit-learn |
| GPU | 非必需。无 GPU 时自动回落到 CPU |
| 磁盘 | 约 450 MB（主要是 BERT 权重） |

```bash
pip install torch==2.4.1 transformers==4.46.3 numpy scikit-learn
```

### 步骤 1：准备 bert-base-uncased

V3.1 的文本编码器是**冻结的 bert-base-uncased + LoRA 适配器**。冻结基座约 421 MB，
按题目提交体积要求（附件 ≤50 MB）不随包提交，需下载一次：

```bash
python prepare_bert.py --output bert-base-uncased
```

脚本按内置 SHA256 逐文件校验（`config.json`、`model.safetensors`、`tokenizer.json`、
`tokenizer_config.json`、`vocab.txt`），校验不通过即报错退出，不会静默使用被改动的权重。
默认走 `hf-mirror.com` 镜像；如需官方源加
`--base-url https://huggingface.co/google-bert/bert-base-uncased/resolve/main`。
若本地已有权重，可只校验不下载：`--verify-only`。

### 步骤 2：复现关键指标

```bash
python reproduce_v31_metrics.py \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased
```

`--data` 指题目提供的附件2 对齐版特征文件（`aligned_50.pkl`，train 3395 / valid 728 /
test 727）。**只用其 valid 划分**，不触碰 test。

脚本依次执行 4 步：① 随包资产 SHA256 校验；② 载入数据与固定掩码 bank；
③ 由 checkpoint 重建模型；④ clean 推理 1 遍 + bank 缺失推理 5 遍。

耗时取决于设备：GPU 上约 1 分钟；纯 CPU 需数分钟到十几分钟（共 6 遍 728 条前向）。

### 步骤 3：核对输出

控制台会打印与论文的逐项对照，并在脚本同目录生成 `reproduced_metrics.csv`。
本包提交前已实跑一次，输出如下（GPU，全部 11 项差值恰为 0）：

```
[1/4] 随包资产 SHA256 校验通过

[2/4] 数据载入：valid 728 条，mask bank 5 成员（seed 3131）
[3/4] 模型重建：prmf，best epoch 16，总参数 110513606，可训练 1031366
[4/4] 推理中：clean 1 遍 + bank 缺失 5 遍（设备 cuda）

==============================================================================
V3.1 验证集指标复现结果（728 条）
==============================================================================
口径                        Accuracy  Macro-F1       MAE   Pearson
clean 完整输入                  0.6456    0.6153    0.5693    0.7026
masked 固定 bank 均值           0.6173    0.5795    0.5938    0.6639
------------------------------------------------------------------------------
综合选择分 Q                     0.7434   Q_clean 0.7543  Q_masked 0.7325  Q_select 0.7434
  bank 各成员 Q：std 0.006783，min 0.728256，max 0.745849

------------------------------------------------------------------------------
指标                         论文报告         本次复现           差值
------------------------------------------------------------------------------
clean_accuracy         0.645604     0.645604    +0.00e+00  OK
clean_macro_f1         0.615301     0.615301    +0.00e+00  OK
clean_mae              0.569314     0.569314    +0.00e+00  OK
clean_pearson          0.702644     0.702644    +0.00e+00  OK
masked_accuracy        0.617308     0.617308    +0.00e+00  OK
masked_macro_f1        0.579489     0.579489    +0.00e+00  OK
masked_mae             0.593751     0.593751    +0.00e+00  OK
masked_pearson         0.663929     0.663929    +0.00e+00  OK
Q_clean                0.754335     0.754335    +0.00e+00  OK
Q_masked               0.732451     0.732451    +0.00e+00  OK
Q_select               0.743393     0.743393    +0.00e+00  OK
------------------------------------------------------------------------------
逐项对照已写入 .../methods/Q2/reproduced_metrics.csv

[通过] 全部 11 项指标在 1e-04 容差内复现
```

判定容差 1e-4（论文表印 4 位小数）。fp32 推理在同一输入上应远超该精度；
若出现「不符」，优先检查步骤 1 的 BERT 校验与 `--data` 是否为对齐版附件2。
脚本同目录的 `reproduced_metrics.csv` 为上述运行的落盘结果，可作对照。

### 步骤 4：复现对照模型与单模态基线（可选）

论文表 6.9 的 V3 行、表 6.5 的 B0-T/A/V 与 B1–B5（除第三方基线 B6），以及 4 个内部迭代记录，
走同一条复现路径：

```bash
python reproduce_comparison.py \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased
```

每个模型对照 7 项（clean 的 Acc / Macro-F1 / MAE / Pearson，以及 Q_clean / Q_masked / Q_select），
共 13 个模型。全部跑完约等于主模型的 13 倍耗时，CPU 上可能较久；只看其中几个可加
`--only V3 B5 B3`。

**为什么容差是 5e-4 而不是 1e-4。** 这 13 个对照模型中有 12 个不带 LoRA，当年训练与评估
走的是**预计算文本缓存**，而缓存以 float16 存放（`code/q2/core/data.py` 中把
`clean_text_features` 转为 `np.float16` 的那一处）；本脚本统一按主模型口径**在线编码文本**，
得到 float32。两者数学校验等价、只差 fp16 舍入，**实测 12 个未翻转模型的最大偏差为 1.25e-04**
（多数 ≤2e-05；B0-T/A/V、V3、B3、B1、B2 恰为 0）。取 5e-4 是留约 4 倍余量，避免把舍入误差
误报成「复现失败」，**不是为了让不匹配的数字过关**：拿错 epoch、用错数据集或掩码 bank，
差异都在 1e-2 量级以上。脚本会把每个模型的最大差打印出来，实际吻合程度一眼可见。

**一个例外：B4（`prmf_iid`）单独放宽到 2e-3。** 这 13 个模型里有且只有 B4 在 fp16→fp32 的
舍入下翻转了 1 条边界样本的 `argmax`，clean Accuracy 因此出现 1/728 = 1.374e-03 的离散跳变
（在线 fp32 0.6223 对论文 0.6209；Macro-F1 差 1.15e-03，MAE/Pearson 与 masked 半边均在 1e-5 内）。
**该 checkpoint 本身没有错**：用 fp16 缓存重跑，四项与论文逐位相同（差 0.000000）。
`expected_output/comparison_recorded.csv` 因而增设一列**「容差」**，逐模型给出判定阈值——
只有 B4 填 2e-3 并在「说明」列写明理由，其余 12 个留空即用默认 5e-4；
**除 B4 外没有任何一行是靠放宽容差通过的**。

脚本还会比对 checkpoint 内的 `epoch` 与记录表中的 `selected_epoch`，不一致会在该行打印
`[注意]`，避免拿错 epoch 的权重在比。

### 步骤 5（可选）：校验本包完整性

```bash
python verify_assets.py
```

校验 `assets/`（主模型与对照 checkpoint / mask bank / normalizer）与 `code/`（源码）的 SHA256。

## 3 目录结构

```
methods/Q2/
├── README.md                      本文件
├── reproduce_v31_metrics.py       ★ 一键复现论文关键指标（主模型 V3.1）
├── reproduce_comparison.py        复现对照模型与单模态基线（13 个权重需自备）
├── prepare_bert.py                下载并校验 bert-base-uncased
├── verify_assets.py               校验本包 SHA256
├── reproduced_metrics.csv         主模型实跑一次的落盘结果（11 项差值均为 0）
├── reproduced_comparison.csv      对照模型实跑一次的落盘结果
├── assets/
│   ├── v31_best_seed1111_epoch16.pt    V3.1 checkpoint（4.0 MB，epoch 16）
│   ├── compare/                        （未随包）13 个对照 checkpoint 的存放位置，见 §1 表
│   ├── valid_mask_bank_seed3131.npz    固定验证掩码 bank（5 成员，seed 3131）
│   ├── normalizer.npz                  训练集标准化参数（语音 74 维 / 视觉 35 维）
│   └── SHA256SUMS.csv                  上述资产的哈希清单
├── code/
│   ├── v31_model.py               ★ 凝练版单文件模型（含中文注释，便于阅读）
│   ├── q2/                        生产代码：复现实际调用的模块
│   │   ├── models/                mtp_prmf.py（主模型定义）/ registry.py / baselines.py
│   │   ├── core/                  data / masking / mask_bank / metrics / objective / prediction / checkpoint
│   │   └── training/              train_core.py（训练入口 + 25 个变体）/ trainer.py / cache_bert.py / download_bert.py
│   ├── eval/                      附件3 / 附件4 推理与解释脚本（见 §5）
│   └── SHA256SUMS.csv             源码哈希清单
└── expected_output/
    ├── paper_table_v31.csv                论文 8 个数（机器可读）
    ├── comparison_recorded.csv            13 个对照模型的论文报告值 + 逐模型容差（复现脚本据此比对）
    ├── validation_metrics_all_models.csv  V3.1 与 B0–B6 的验证集全表
    ├── bank_reeval_authoritative.csv      25 个 run 的 bank 口径重评原始表
    ├── training_history_seed1111.json     逐 epoch 训练历史
    └── attachment3_predictions_v31.csv    ★ 附件3（30 条）全量预测结果，即最终提交件
```

两个模型代码入口的关系：

- **`code/q2/` 是权威路径**，`reproduce_v31_metrics.py` 调用它。它是训练与推理实际
  使用的模块，未经改写。
- **`code/v31_model.py` 是阅读辅助**，把 V3.1 前向实际经过的部分浓缩成单文件（约 386 行）
  并加中文注释，便于快速读懂结构。已实测与 `code/q2/` **逐位等价**：103 个生效权重张量
  全部相同、前向输出最大绝对差 0.0、目标函数值相同。论文附录收录的是这一份。

## 4 V3.1 模型与训练配置

**结构**：三模态各自独立的一层双向 Transformer 时序编码 → 掩码时间池化 →
样本级模态门控融合 `fused = Σ_m softmax(MLP(h_m))·h_m` → 共享预测层 → 分类头（3 类）
+ 回归头（`3·tanh`，值域 [−3, 3]）。文本编码器为冻结 `bert-base-uncased` + LoRA
（r=8，α/r=2，全部 12 层 Q/V）。

**相对 V3 的差别**只在目标函数：V3.1 增加轻度类别加权（平方根逆频率归一化）
与分类—回归一致性损失。结构完全相同。

| 项 | 值 |
|---|---|
| d_model / nhead / temporal_layers | 64 / 4 / 1 |
| dropout | 0.20 |
| freeze_bert / lora_rank / lora_alpha | True / 8 / 16.0 |
| use_local_proxy / use_global_fusion | False / False |
| use_modality_gate / use_uncertainty | True / False |
| 类别权重 | (1.03790848, 1.17229711, 0.78979442) |
| 一致性 λ / τ | 0.15 / 0.10 |
| 总参数 / 可训练参数 | 110,513,606 / 1,031,366 |
| 其中 LoRA | 294,912 |
| 冻结 BERT 基座 | 109,482,240（不计入可训练） |

**目标函数**：`L = L_WCE + L_MSE + 0.15 · L_con`。一致性项是 KL 散度，回归头以
**停止梯度软教师**身份约束分类头，软标签边界取相邻类别中心的中点 b₁ = −1/6、b₂ = 1/12。

**训练协议**：seed 1111，AdamW lr 1e-4，weight decay 1e-4，40 epoch，早停 patience 8，
batch 8 + 梯度累积 4，AMP fp16；掩码增强用 Balanced Block Mask
（`clean_probability=0.25`、缺失率 0.10–0.50、K∈{1,2,3}、同步概率 0.50）；
模型选择用固定 bank 口径的 `selection_quality`，最佳 epoch 16。

**掩码 bank**：固定 5 成员，seed 3131，掩码形状 `(5, 728, 3, 50)`；padding 与原生缺失
位置永不被人为损坏。bank 的样本编号与 valid 划分逐一对应，脚本会强制校验这一点。

## 5 附件3 / 附件4 推理（可选）

`code/eval/` 保留生产环境的推理与解释脚本，`PYTHONPATH` 指到 `code/` 即可运行：

| 脚本 | 用途 |
|---|---|
| `infer_attachment3.py` | 附件3 模态缺失专项测试集（30 条）推理 |
| `dump_predictions.py` | 逐样本预测导出（npz） |
| `infer_attachment4_modality_mask.py` | 附件4 整模态反事实遮蔽 |
| `infer_attachment4_sliding.py` | 附件4 滑动窗口遮蔽（window=5，stride=1） |

后两个脚本就是**问题三**（论文 §7）那套遮蔽实验在第二问包内的入口：第三问
`methods/Q3/code/` 下的脚本 **不重复模型代码**，同样 import 本目录的
`code/q2/`，用的是同一个 V3.1 checkpoint。两者的遮蔽算子、有效窗口判据完全一致，
区别只在输入怎么读与额外产出什么（第三问多出模态门控解释与 `window_id`）。
见 [methods/Q3/README.md](../Q3/README.md)。

```bash
PYTHONPATH=code python code/eval/infer_attachment3.py \
    --data "<附件3 解压位置>" \
    --normalizer assets/normalizer.npz \
    --bert bert-base-uncased \
    --checkpoint assets/v31_best_seed1111_epoch16.pt \
    --output attachment3_predictions.csv
```

**附件3 的全量预测结果随包**：`expected_output/attachment3_predictions_v31.csv`（30 行，
列 `sample_id, predicted_annotation, predicted_label, prob_negative, prob_neutral, prob_positive`
——三分类极性、连续情感强度、三类概率）。它就是上面这条命令产出的那份文件的**字节级副本**，
未经任何改写；重跑上面这条命令应当得到同样 30 行。

它可以当作**对照锚点**来核对两件事：

- **权重对得上**：生成这份结果时记录的 checkpoint 字节数与 SHA256 是 `4189996` /
  `931a286b332f97152e779a5e74e3300e4d31ea56bdc40b86cbb1cb4785b09056`，与随包的
  `assets/v31_best_seed1111_epoch16.pt` **逐字节相同**（`assets/SHA256SUMS.csv` 里也是这个哈希）；
- **文件没被改过**：这份 CSV 自身的 SHA256 为
  `da7246f09a78698ee53f0b3539a4377b5da6edae605442478495cd154ec7ee8f`。

其余两件落盘产物（`*_diagnostics.csv`、`*_metadata.json`）**未随包**：它们记录的是当时的
运行路径与输出路径（属本队工作目录信息），且不是题目要求提交的文件；其中可核查的部分
（checkpoint 哈希、行数 30、列名）已写在本节。

## 6 从头训练（可选）

若要验证训练过程本身，用 `code/q2/training/train_core.py` 的 `mtp_prmf_v31` 变体：

```bash
PYTHONPATH=code python -m q2.training.train_core \
    --data "<附件2 解压位置>/aligned_50.pkl" \
    --bert bert-base-uncased \
    --mask-bank assets/valid_mask_bank_seed3131.npz \
    --variant mtp_prmf_v31 --seed 1111 --epochs 40 --batch-size 8 \
    --output runs
```

输出 `runs/mtp_prmf_v31_seed1111/{best.pt, history.json}`。
实测该 run 的最佳 epoch 为 16，与随包 checkpoint 一致（`expected_output/training_history_seed1111.json`
为逐 epoch 完整记录）。训练耗时取决于设备：单卡 4 GB 显存下约数小时。

⚠️ **不要给该变体传 `--bert-cache`**。V3.1 带 LoRA 适配器，预计算缓存是冻结 BERT 的
产物，会绕过已训练的适配器。生产配置中该变体即在线编码文本。

复现 V3.1 需要三者齐备：`code/q2/models/mtp_prmf.py`、`code/q2/core/objective.py`、
`code/q2/training/train_core.py` 中的 `VARIANTS["mtp_prmf_v31"]`。
仅凭 checkpoint 无法区分 V3 与 V3.1 —— 两者的 `model_config`（19 个字段）完全相同，
而目标函数参数（类别权重 / 一致性 / 温度）**不存放在 checkpoint 里**。

## 7 与生产代码的差异

`code/q2/` 是从生产 `q2/` 包**原样复制**的子集，改动共 5 处，均已标注：

| 项 | 说明 |
|---|---|
| `q2/__init__.py` | 生产顶层有 `q2/data.py`、`q2/masking.py` 两个兼容垫片；本包删去垫片，直接从 `q2.core.*` 导入 |
| `q2/models/registry.py` | `cmad_local` 分支中的 `q2.checkpoint` 改为 `q2.core.checkpoint`。该分支仅 B6(CMAD) checkpoint 会进入，V3.1 的 `model_type == "prmf"` 不经过，改动不影响复现 |
| `q2/training/train_core.py`、`q2/training/train_baselines.py`、`q2/training/download_bert.py` | 提交前**去隐私化**：把默认落盘目录由本队运行目录名改为中性的 `runs/`、`valid_mask_bank.npz`，并去掉一处英文 docstring 里的同名字样。**只是默认值**，全部可用命令行参数覆盖；训练/推理逻辑一字未动 |

`code/` 下共 24 个 `.py`：`code/v31_model.py`（凝练版，新增）、`code/q2/` 下 19 个、
`code/eval/` 下 4 个。逐文件 SHA256 比对结果：**16 个与生产代码逐字节一致**，7 个有改动
（上表 5 个，外加 `code/eval/dump_predictions.py` 与 `code/eval/infer_attachment3.py`
同样只是默认落盘目录/示例文案的去隐私化）；`code/eval/infer_attachment4_*.py` 两个与
生产 `q2/evaluation/` 下的同名文件逐字节相同。未包含的部分及原因：

| 未包含 | 原因 |
|---|---|
| `q2/models/cmad_local/` | B6 基线（CMAD 蒸馏）专用，与 V3.1 无关 |
| `q2/reporting/`、`q2/automation/`、`q2/tests/` | 论文排版、训练队列、单元测试，与指标复现无关 |
| 顶层 41 个 CLI 转发垫片 | 命令入口而非核心代码；本包改用 `-m q2.training.train_core` |
| `bert-base-uncased`（421 MB） | 提交体积限制；由 `prepare_bert.py` 下载并校验 |
| `bert_cache`（356 MB） | LoRA 变体必须在线编码文本，缓存不可用（见 §6） |
| B6（CMAD-Local）checkpoint（12 MB×2） | 第三方蒸馏基线，与论文结论无关，且非本工作自训 |

## 8 复现范围与如实声明

**已随包、可复现**（代码与报告值随包；**权重是否随包逐项注明**）

- 主模型 **V3.1**：表 6.9「V3.1：两项均启用」与表 6.10「V3.1 完整模型」两行的 8 个分量
  指标 + 3 个综合分（`reproduce_v31_metrics.py`，容差 1e-4）。**权重随包**。
- **表 6.9** 的 V3 行，以及 **表 6.5 / 图 6.3 / §6.7.2–§6.7.4** 报告过的单模态基线与对照模型
  **B0-T / B0-A / B0-V / B1 / B2 / B3 / B4 / B5**（表 6.5 中除第三方基线 B6 外的全部行）：
  各 7 项指标（`reproduce_comparison.py`，容差 5e-4，理由见步骤 4）。
- 另有 4 个**内部结构迭代记录**（v1 / temporal_only / no_gate / global_nounc），
  论文正文与表格没有引用它们的数字，仅用于核对结构淘汰过程。
- **附件3 专项测试集的最终预测结果**：30 条全量预测（`expected_output/attachment3_predictions_v31.csv`，
  字节级副本，见 §5）。附件3 无标签，所以这不是性能指标，而是**推理结果的冻结记录**，
  用来核对"同一权重 + 同一输入接口"下的输出是否一致。

以上合计 **13 个 checkpoint——权重均未随包**（见下表第一行）：随包的是复现代码、
论文报告值与逐模型容差。自备这 13 个权重放到 `assets/compare/` 后，
`reproduce_comparison.py` 即可原样重跑。

**未随包、故不能仅凭本包复现（如实声明）**

| 内容 | 论文位置 | 未随包原因 |
|---|---|---|
| **上述 13 个对照模型的 checkpoint（22.52 MiB，含主模型之外的全部行）** | 表 6.5、表 6.9 的 V3 行、§6.7.2–§6.7.4 正文与图 6.3 | **为体积取舍移出提交范围**（腾出空间放第一问 100 条对齐产物）；代码、论文报告值与逐模型容差仍在包内 |
| 表 6.9 的 V3-WCE、V3-CON 两行 | §6.7.5 表 6.9 | 体积（各 4.19 MB） |
| 表 6.10 的"移除模态门控 / 移除时序编码 / 移除 LoRA"三行 | §6.7.5 表 6.10 | 体积（4.17 / 4.19 / 3.00 MB） |
| 表 8.2 的 $\lambda_{\mathrm{con}}$ 与 $\tau$ 单因素扫描（各 2 个新配置） | §8.2 表 8.2 | 体积（各 4.19 MB） |
| 表 6.5 的 B6（CMAD-Local） | §6.7.1 表 6.5 | 第三方蒸馏基线（12 MB×2），非本工作自训，且使用其公开预训练权重 |
| 表 6.6 / 表 6.7 / 表 6.8 的受控缺失场景 | §6.7.3–§6.7.4 | 需要与论文同一套情境掩码，本包只随附训练选点用的 seed 3131 五成员 bank；**不是** checkpoint 体积问题 |
| $\lambda_{\mathrm{con}}/\tau$ 取基准值（0.15 / 0.10）的那两行 | §8.2 表 8.2 | 即 V3.1 本身，已随包，可用主脚本复现 |

**关于表 6.6 / 表 6.7 的掩码口径。** 这两张表不是"再算一遍指标"，而是**换一套受控缺失掩码**
重跑：单区间、随机位置、缺失率 30\%，逐一遮住七种非空模态组合（表 6.6），以及改变位置、
区间数与同步性（表 6.7）。$Q_{select}$ 与表 6.8 的分层用的是随包的 seed 3131 五成员 bank；
受控场景则另有情景掩码（论文 §8.1 说明其 24 组预设场景的**掩码采样种子为 7171**，§6.7 的
受控表未在正文给出情景种子）。因此本包**不声称**这两张表可逐位复现——它们是同一协议下
换掩码重跑的结果，需要另附情景掩码文件与对应的评估脚本。

> **两个"去模态门控"不要混淆。** 结构筛选阶段训练过的 `no_gate`（**权重未随包**）是那一版
> 的 `no_gate`（$Q_{select}$ 0.7340，论文未单列）；表 6.10 的"移除模态门控"（0.7350）是在
> **V3.1 之上**另行重训的变体，**未随包**。两者**不是同一个 checkpoint**，数字也不应互相比对。

**关于"移除 LoRA"一行的数值口径（重要）。** 该变体 `lora_rank = 0`，文本侧不经过适配器，
当年训练与评估走的是**预计算的 fp16 文本缓存**；本包为省体积不含该缓存（356 MB），
按主模型口径在线 fp32 编码。两者在 728 条上有 1 条边界样本的 `argmax` 不同，clean
Accuracy 因此差 1/728 = 0.00137（实测 0.6415 对 0.6429）。**这不是 epoch 取错**：用缓存
重跑，四项指标与训练日志、论文表 6.10 逐位相同（差 0.0000）。同理，这 13 个对照
模型里凡不带 LoRA 的（B0-T/A/V、B1、B2、B3、B4、B5、v1、temporal_only、no_gate、global_nounc）
都存在同一量级的潜在翻转风险：**其中 12 个未发生翻转**（最大偏差 1.25e-04，故取 5e-4 容差），
**B4（`prmf_iid`）发生了 1 条样本的 `argmax` 翻转**，clean Accuracy 在线 fp32 得 0.6223、
论文 0.6209，差 1.374e-03。**该 checkpoint 本身没有错**——用 fp16 缓存重跑，四项与论文
逐位相同（差 0.000000）。为了让这一处如实通过而不放宽其余 12 个模型，`comparison_recorded.csv`
增设一列**逐模型"容差"**：只有 B4 填 2e-3 并注明理由，其余留空即用默认 5e-4。
**除 B4 外没有任何一行是靠放宽容差通过的**（见步骤 4 与 `reproduce_comparison.py` 的 docstring）。

- V3.1 为**单种子（1111）**结果，**没有多种子重复实验**；全部结论限定在这一单种子、固定验证集
  与既定缺失模拟协议内，不作统计显著性断言。与 V3 的取舍（$Q_{select}$ 0.7434 对 0.7441，
  而冲突率与 Pearson 更优）已在 §1.1 说明，本包把 V3 的 checkpoint 一并提供，正是为了让这一处
  可被独立核对。
- 附件4 为无标签专项测试集，仅用于最终推理与解释展示，不参与模型、阈值或集成选择。
- 附件3、附件4 的推理结果不影响上述验证集指标。

## 9 常见问题

**`[失败] valid 划分应有 728 条，实际 N 条`**
用的不是附件2 对齐版 (`aligned_50.pkl`)，或误用了 `unaligned_50.pkl`。

**`[失败] mask bank 的样本编号与 valid 划分不一致`**
数据集被替换或改动过。bank 与数据必须是同一版本。

**`[失败] BERT 权重校验未通过`**
`prepare_bert.py` 下载不完整或来源被改动。删除目录中对应文件后重跑；
网络不稳定时可先删 `.part` 残留文件。

**某个指标「不符」（超 1e-4）**
先确认 BERT 校验通过、`--data` 为对齐版附件2；再确认
`assets/v31_best_seed1111_epoch16.pt` 的 SHA256 与 `assets/SHA256SUMS.csv` 一致
（`python verify_assets.py`）。

**显存不足**
无需 GPU：加 `--device cpu`。CPU 上耗时较长但结果一致（fp32 推理，无 AMP）。

**`ModuleNotFoundError: No module named 'q2'`**
`reproduce_v31_metrics.py` 会自动把 `code/` 加入 `sys.path`；若手动调用
`code/eval/` 下的脚本，需自行设置 `PYTHONPATH=code`。
