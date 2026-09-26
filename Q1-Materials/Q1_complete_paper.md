# 基于词级时间锚点的三模态情感特征提取与时序对齐模型

## 摘要

针对附件1中视频、语音和文本三种模态采样机制不同、序列长度不一致且缺少显式词级时间戳的问题，本文建立一种以原文词为共同索引的三模态特征提取与时序对齐模型。文本侧采用冻结的 BERT-base-uncased 模型，按原词归并子词表示，得到 \(768\) 维词级语义特征；语音侧将16 kHz单声道音频输入 COVAREP，得到 \(74\) 维帧级声学特征；视觉侧使用 OpenFace 提取17项动作单元强度和18项动作单元出现标志，形成 \(35\) 维帧级面部动作特征。时间定位采用冻结的 Wav2Vec2 CTC 模型，在数据集已知转写约束下求解词级强制对齐路径，得到主时间锚点 M1；同时保留自由识别顺序匹配得到的 B1 作为辅助诊断。音频帧和视觉帧按照实际时间戳归入 M1 词区间，并以有效观测均值聚合，同时保存模态掩码、帧计数和原视频帧引用。

在附件1的100条视频上完成全量运行，共覆盖1925个原文词。100条样本均生成主路径和辅助路径，三模态词级输出形状分别为 \(N\times768\)、\(N\times74\) 和 \(N\times35\)，其中 \(N\) 为每条视频的实际词数。样本级视觉有效帧覆盖率均值为91.9%，范围为0%至100%；36条样本触发自由识别与数据集转写差异提示；2条样本的 COVAREP 提取失败，但未伪造音频值，而是保留全无效音频掩码和失败原因。结果表明，该模型能够将三种模态组织到可追溯的词级时间坐标中，并显式保留缺失与诊断风险。本文的结论限于 Q1 的特征提取、时间组织和质量控制，不将其解释为情感分类性能或模态因果贡献。

**关键词：** 多模态情感分析；词级时间对齐；CTC强制对齐；COVAREP；OpenFace；缺失掩码

## Abstract

This paper develops a word-anchored framework for extracting and temporally aligning textual, acoustic, and visual emotion-related features from the 100 videos in Attachment 1. The text branch uses a frozen BERT-base-uncased encoder and averages subword representations within each transcript word to obtain 768-dimensional word-level embeddings. The audio branch converts each video into 16-kHz mono audio and extracts 74-dimensional frame-level descriptors using COVAREP. The visual branch uses OpenFace to obtain 17 action-unit intensity features and 18 action-unit presence features, resulting in 35-dimensional frame-level facial-action representations. A frozen Wav2Vec2 CTC model performs transcript-constrained forced alignment to produce the primary word intervals, denoted M1. A second free-decode matching procedure, B1, is retained only as an auxiliary diagnostic. Audio and visual frames are pooled into the M1 intervals using their actual timestamps, while validity masks, frame counts, and source-frame references are preserved.

The complete run covers all 100 videos and 1,925 transcript words. Every sample produces primary and diagnostic outputs with shapes \(N\times768\), \(N\times74\), and \(N\times35\), where \(N\) is the number of transcript words in the sample. The mean sample-level visual valid-frame coverage is 91.9%, with a range from 0% to 100%. Thirty-six samples trigger transcript-mismatch warnings, and two samples have invalid COVAREP extraction; these samples retain explicit audio masks and failure reasons rather than imputed acoustic values. The results demonstrate that the proposed pipeline provides a traceable word-level coordinate system for multimodal feature organization and preserves missingness and diagnostic uncertainty. The conclusions are restricted to Q1 feature extraction, temporal organization, and quality control; no emotion-classification performance or causal modality contribution is claimed.

**Keywords:** multimodal sentiment analysis; word-level temporal alignment; CTC forced alignment; COVAREP; OpenFace; missingness mask

## 1 问题提出与任务分析

### 1.1 题目要求

问题一要求基于附件1中的原始视频建立文本、语音、视觉三模态情感特征提取与时序对齐模型，并输出覆盖全部样本的特征文件、汇总表、典型样本对应展示以及工具和参数说明。该任务的核心不是把三种数组机械地调整为相同长度，而是建立一个能够回到原始视频的共同时间坐标。

附件1包含100条英文视频及其数据集转写。文本天然以词或子词为单位；语音是连续波形，经声学工具处理后形成等间隔或近似等间隔的帧序列；视觉是按视频解码时间戳排列的图像帧。三者的采样间隔、序列长度和有效性定义均不同。若仅将三种特征重采样到同一长度，序列位置相同并不意味着语义内容相同，也无法回答“该词对应视频中的哪一段音频和哪些画面帧”。

### 1.2 建模难点

第一，数据集转写只给出了文本内容，没有提供每个词的起止时间，因此需要从波形中估计词级时间区间。第二，时间定位模型和情感相关声学特征提取模型的输入、输出目的不同，不能把 COVAREP 特征直接当成 CTC 对齐输入，也不能把自由识别结果直接当作数据集真值。第三，视频中可能出现无人脸、跟踪失败、帧数不足或目标人物不确定等情况，缺失值需要与真实零值区分。第四，COVAREP和OpenFace的特征物理含义不同，聚合时必须保留维度掩码和帧引用，避免后续把填充值当成观测值。

### 1.3 总体思路

本文采用“原文词作为索引、M1作为时间锚点、B1作为辅助诊断、有效帧按区间聚合”的方案。处理链分为五步：

1. 从 `label-100.xlsx` 读取原始转写，并完成大小写、标点和字符映射的规范化；
2. 用冻结 Wav2Vec2 CTC 模型在已知转写约束下求解 M1 词级区间；
3. 对同一视频提取 BERT 词级文本表示、COVAREP声学帧和OpenFace视觉帧；
4. 使用实际音频时间和视频解码PTS，将音频帧、视觉帧分别归入M1词区间；
5. 输出词级矩阵、逐模态掩码、帧计数、时间轴诊断和异常原因。

该方案的直接产物是可复用的三模态词级时序表示，而不是问题一中的情感分类器。情感预测效果需要在后续问题中通过训练集、验证集和专项测试独立评价。

## 2 数据、符号与基本假设

### 2.1 数据组织

附件1中的100条视频与 `label-100.xlsx` 逐条对应，原始视频和标签均不修改。视频有效时长范围为2.228至29.110秒，中位数为6.586秒；100条视频共包含1925个原文词，平均每条19.25词。每条样本由 `video_id` 与 `clip_id` 共同标识，最终输出继续使用原样本ID。

令第 \(q\) 条视频的原文词序列为

\[
W^{(q)}=(w^{(q)}_1,w^{(q)}_2,\ldots,w^{(q)}_{N_q}),
\]

其中 \(N_q\) 是该视频的实际词数。记音频波形为 \(A^{(q)}\)，视频为 \(V^{(q)}\)，视频时长为 \(D_q\)。第 \(k\) 个词的主时间区间写为

\[
I^{(q)}_k=[s^{(q)}_k,e^{(q)}_k),\quad
0\le s^{(q)}_k<e^{(q)}_k\le D_q.
\]

三种词级特征分别记为

\[
\mathbf h^{T,(q)}_k\in\mathbb R^{768},\quad
\mathbf h^{A,(q)}_k\in\mathbb R^{74},\quad
\mathbf h^{V,(q)}_k\in\mathbb R^{35}.
\]

### 2.2 记号

| 符号 | 含义 |
|---|---|
| \(w_k\) | 第 \(k\) 个原文词 |
| \(I_k=[s_k,e_k)\) | 第 \(k\) 个词的M1时间区间 |
| \(\tau^A_j\) | 第 \(j\) 个声学帧的时间戳 |
| \(\tau^V_j\) | 第 \(j\) 个视频帧的实际解码PTS |
| \(d_T,d_A,d_V\) | 文本、语音、视觉特征维度，分别为768、74、35 |
| \(u^m_{jr}\) | 模态 \(m\) 的第 \(j\) 帧第 \(r\) 维有效标志 |
| \(M^m_k\) | 词 \(k\) 的模态级有效掩码 |
| \(n^m_k\) | 词 \(k\) 区间内的有效帧数量 |
| \(a_k\) | B1是否为词 \(k\) 找到匹配锚点 |
| \(d_k\) | M1与B1在词 \(k\) 上的最大端点差 |

### 2.3 假设与适用条件

本文采用以下假设：

1. 数据集转写的词序与视频中的主要发言顺序基本一致；
2. 音频波形、视频PTS和对齐时间均能映射到同一素材时间原点；
3. OpenFace检测到的有效人脸主要对应目标发言者；
4. 对齐区间内的有效帧可作为该词的局部声学或视觉描述；
5. 无法确认的观测不被强制填充为有效值。

这些假设是工程实施条件，不是已被实验完全证明的事实。特别是，合法的 M1 区间只说明算法输出满足边界约束，不能单独证明每个词的毫秒级边界准确。

## 3 三模态特征提取模型

### 3.1 文本模态：BERT子词到原词的归并

BERT通过双向上下文编码得到每个子词的隐藏表示。本文冻结 `bert-base-uncased` 参数，使用最后一层隐藏状态。若原词 \(w_k\) 对应的子词位置集合为 \(S_k\)，第 \(l\) 个子词的隐藏向量为 \(\mathbf z_l\in\mathbb R^{768}\)，则原词表示定义为

\[
\mathbf h^T_k=
\frac{1}{|S_k|}
\sum_{l\in S_k}\mathbf z_l.
\tag{1}
\]

特殊词元不参与平均。原文词序由数据集转写决定，Wav2Vec2自由识别出的词不替换原文词。这样做的原因是 Q1 的目标是为已知样本建立稳定、可追溯的词级索引，而不是重新生成一份不确定的转写。

### 3.2 语音模态：COVAREP 74维帧级描述

视频音轨被转换为16 kHz、单声道波形。COVAREP输出74维声学特征，字段组成如下：

| 特征组 | 维数 | 代表字段 |
|---|---:|---|
| 音高、清浊音和发声描述 | 11 | F0、VUV、NAQ、QOQ、H1H2、PSP、MDQ、peakSlope、Rd、Rd_conf、creak |
| 倒谱包络 | 25 | MCEP\(_0\)–MCEP\(_{24}\) |
| 谐波相位差 | 25 | HMPDM\(_0\)–HMPDM\(_{24}\) |
| 谐波相位离散度 | 13 | HMPDD\(_0\)–HMPDD\(_{12}\) |

第 \(j\) 个声学帧的时间戳按 COVAREP的10 ms步长记录为

\[
\tau^A_j=0.005+0.01j.
\tag{2}
\]

实际输出中同时保存特征值、列名和音频掩码。COVAREP上游处理可能将某些未定义值转换为0，因此“数值为0”不自动等价于“有效观测”。整条样本运行失败时，音频矩阵保留存储形状，但 `audio_mask` 全为 False，帧数记为0，并写入 `audio_missing_reason`。

### 3.3 视觉模态：OpenFace动作单元

视觉分支使用OpenFace逐帧检测和跟踪人脸，提取17项动作单元强度和18项动作单元出现标志。视觉向量写为

\[
\mathbf h^V_j=
[
\text{AU01}_r,\ldots,\text{AU45}_r,
\text{AU01}_c,\ldots,\text{AU45}_c
]
\in\mathbb R^{35}.
\tag{3}
\]

其中 \(r\) 表示强度量，\(c\) 表示出现标志。检测程序的 `success`、帧号、CSV时间戳和实际视频解码PTS单独保存，不计入35维特征。只有 `success=1` 且35维数值均有限的帧才进入有效视觉帧集合。

动作单元用于描述面部局部动作，不直接等价于“正向”“负向”或某个具体情绪类别。因此本文在图表中展示 AU 的变化和有效性，不对单个 AU 作未经验证的情绪命名。

## 4 词级时间对齐模型

### 4.1 主路径M1：转写约束下的CTC强制对齐

本文使用冻结的 `wav2vec2-base-960h` CTC模型处理16 kHz波形。模型输出长度为 \(L\) 的字符后验序列：

\[
P_t(c\mid A),\quad t=1,\ldots,L.
\]

将原文转写规范化为字符序列 \(C(W)\)，令 \(\pi=(\pi_1,\ldots,\pi_L)\) 为CTC路径，\(B(\cdot)\) 为去除空白并合并重复字符的折叠算子。M1求解满足原文约束的最高分路径：

\[
\pi^\ast=
\arg\max_{\pi:B(\pi)=C(W)}
\sum_{t=1}^{L}\log P_t(\pi_t\mid A).
\tag{4}
\]

动态规划得到字符在声学时间步上的位置后，将属于同一词的字符位置合并为词区间。最后将声学时间步映射回视频素材的秒级时间原点，得到 \([s_k,e_k)\)。

M1的诊断值来自路径后验或词级路径分数，只用于排序复核优先级。它没有经过人工边界真值校准，因此不解释为边界准确率。M1的合法性检查包括：

\[
s_k\ge0,\quad e_k\le D,\quad e_k>s_k,\quad
s_{k+1}\ge s_k.
\tag{5}
\]

### 4.2 辅助路径B1：自由识别顺序匹配

B1先对波形做自由贪心识别，再将识别词按顺序与数据集原文匹配。若第 \(k\) 个原文词获得实测匹配锚点，则 \(a_k=1\)；否则 \(a_k=0\)。对于 \(a_k=1\) 的词，定义

\[
d_k=
\max\left(
|s^{M1}_k-s^{B1}_k|,
|e^{M1}_k-e^{B1}_k|
\right).
\tag{6}
\]

对于 \(a_k=0\)，\(d_k\) 保持缺失，不填0。B1与M1共用同一声学模型，因此二者不是独立真值。B1的作用是发现自由识别、词匹配和时间边界之间的潜在风险，不能覆盖M1，也不能对两种边界取平均。

### 4.3 视频时间轴与PTS绑定

OpenFace输出中的帧序号与实际视频解码顺序进行交叉核验。当OpenFace帧数和解码帧数一致、帧号为连续的一基序列时，视觉帧时间使用对应解码PTS，而不是简单用“帧号除以名义帧率”推算。这样可以处理视频容器中名义帧率与实际时间戳略有差异的情况。

全量结果中，100/100条样本满足：

- OpenFace帧数与视频解码帧数一致；
- 帧号连续且从1开始；
- 实际PTS严格递增。

CSV名义时间与解码PTS的最大绝对差在样本级统计中最高为0.100333 s，均值为0.042162 s；词内聚合使用解码PTS。

## 5 基于共同词区间的模态聚合

对于模态 \(m\in\{A,V\}\)，词 \(k\) 的区间帧集合定义为

\[
J_k^m=
\{j:s_k\le \tau_j^m<e_k\}.
\tag{7}
\]

设 \(u^m_{jr}\) 表示第 \(j\) 帧第 \(r\) 维是否有效，则逐维有效帧数为

\[
n^m_{kr}=\sum_{j\in J_k^m}u^m_{jr}.
\tag{8}
\]

当 \(n^m_{kr}>0\) 时，词级特征取有效值平均：

\[
h^m_{kr}=
\frac{\sum_{j\in J_k^m}u^m_{jr}x^m_{jr}}
{n^m_{kr}}.
\tag{9}
\]

当 \(n^m_{kr}=0\) 时，该坐标的掩码设为 False。计算副本中的零值只用于保持矩阵形状，不进入有效均值，也不代表真实观测。

视觉强度特征聚合为词内平均强度；视觉出现标志聚合为有效帧中的出现比例：

\[
\bar c_{kr}=
\frac{1}{n^V_k}
\sum_{j\in J^V_k}c_{jr},
\quad n^V_k>0.
\tag{10}
\]

这种词内平均将帧级变化压缩为紧凑的词级描述。它可能平滑短暂表情，因此输出同时保留帧级特征和帧引用，供后续检查。

## 6 输出文件与复现设计

每条样本输出：

\[
H^T\in\mathbb R^{N\times768},\quad
H^A\in\mathbb R^{N\times74},\quad
H^V\in\mathbb R^{N\times35}.
\tag{11}
\]

配套保存：

1. 样本ID、原文、词序和词级时间区间；
2. M1诊断值、B1匹配标志和边界分歧；
3. `audio_mask`、`vision_mask`、音频帧数和视觉有效帧数；
4. OpenFace实际帧号、PTS和词内视觉帧引用；
5. 特征列名、工具版本、模型目录和失败原因；
6. 主路径 `.npz`、B1对照 `.npz` 和样本级 `.json`。

输出目录为：

```text
workspace/data_clean/q1_full/
```

全量摘要为：

```text
methods/Q1/probes/q1_full_run_summary.json
```

制图脚本为：

```text
paper/figures/generate_q1_paper_figures.py
```

论文图和表分别为：

```text
paper/figures/q1_paper_fig1_representative_alignment.png
paper/figures/q1_paper_fig1_representative_alignment.pdf
paper/figures/q1_paper_fig2_full_run_diagnostics.png
paper/figures/q1_paper_fig2_full_run_diagnostics.pdf
paper/tables/q1_paper_summary_table.csv
```

## 7 实验设计与质量控制

### 7.1 实验对象与运行设置

实验对象为附件1中的100条英文视频及其数据集转写。文本编码器和声学CTC模型均冻结，不在附件1上训练或微调。音频统一转换为16 kHz单声道；COVAREP按10 ms步长产生帧级特征；OpenFace使用实际解码帧和对应PTS；M1作为生产边界，B1仅作辅助诊断。

本实验的评价对象不是情感预测性能，而是以下四类Q1质量：

1. **覆盖性：** 是否覆盖100条样本和全部原文词；
2. **合法性：** 词区间是否落在视频范围内、是否正向且单调；
3. **可用性：** 音频和视觉是否有有效帧，掩码是否与填充值区分；
4. **可追溯性：** 词区间能否对应原视频时间、OpenFace帧和异常原因。

### 7.2 人工复核

人工复核页面为 `methods/Q1/probes/manual_review.html`。由于部分视频只有约2秒，人工不要求判断毫秒级起止点，而采用三档判断：

- `PASS`：区间大体覆盖目标词发音；
- `FLAG`：区间明显落在其他词、静音或错误位置；
- `UNCERTAIN`：语速过快、音频不清或多人重叠，无法可靠判断。

人工复核还检查数据集原文与视频内容是否冲突，以及有效OpenFace帧是否主要属于目标说话人。该过程用于发现明显错误和风险片段，不被转写成边界准确率。

## 8 实验结果与图表解释

### 8.1 全量输出结果

100/100条样本完成主路径和B1对照输出，Python样本级失败数为0。全量共包含1925个原文词，所有样本的 M1 和 B1 区间均通过边界范围、正长度和顺序合法性检查。输出矩阵维度保持为 \(N\times768\)、\(N\times74\)、\(N\times35\)，没有为了适配后续固定长度接口而静默截断词序列。

全量视觉解码帧共23241帧，其中有效OpenFace帧21978帧，整体帧级覆盖率为94.6%；按样本覆盖率平均为91.9%，样本级范围为0%至100%。二者统计口径不同：前者按所有视频帧加权，后者先计算每条视频比例再取平均。本文同时报告两者，避免把短视频和长视频赋予相同或不同权重时产生歧义。

### 8.2 图1：代表样本的真实三模态对齐

![图1 代表样本的三模态时间对齐](figures/q1_paper_fig1_representative_alignment.png)

**图1说明。** 图1选取样本092（`-s9qJ7ATP7w$_$0`），视频时长6.71 s，共24个原文词。面板(a)显示M1根据数据集转写生成的词区间，颜色深浅表示CTC诊断值大小。该面板能检查词区间是否覆盖完整视频时间轴、是否存在大段空白或异常压缩。样本092的24个词区间均满足合法性约束，但低诊断值词仍需要人工优先复核，不能由颜色直接判定为错误。

面板(b)直接使用样本092的COVAREP原始帧级特征，展示F0与VUV随真实时间的变化。F0只在有效浊音位置绘制，VUV在右侧坐标轴显示。这样可以看出声学帧是否覆盖M1区间，并确认语音帧时间与词区间处于同一秒级坐标。样本092共有671个COVAREP帧，其中427个具有有效F0。图中声学曲线不用于判断情绪正负，而用于说明声学特征确实来自对应视频音轨并可按词区间聚合。

面板(c)展示OpenFace真实输出的35行AU特征和204个视频帧。横轴使用实际解码时间，竖轴标出AU列名，白色或空白位置表示该位置没有有效数值。样本092的204/204帧满足程序有效性条件，样本级视觉覆盖率为100%。这证明该样本的视觉提取完整，但不等于OpenFace对人脸身份或情绪类别的人工确认。

面板(d)按原文词序显示每个词区间内的音频帧数、视觉有效帧数和M1诊断值，红色叉号表示B1没有找到匹配锚点。它把“时间区间是否有足够帧支撑”和“自由识别是否能匹配原词”分开。样本092中第17个词 `A` 的视觉帧数为0，程序保留该缺失，不用0填充成有效视觉观测；B1未匹配标志也不覆盖M1。

图1支持的结论是：三种模态能够在同一原始时间轴上被追溯到词级区间，缺失和诊断风险可以定位到具体词。图1不支持情感分类准确率、情绪因果解释或单词边界的毫秒级误差结论。

### 8.3 图2：100条样本的全量质量评估

![图2 100条样本的提取与对齐质量评估](figures/q1_paper_fig2_full_run_diagnostics.png)

**图2说明。** 面板(a)给出100条视频的时长分布。中位时长为6.586 s，较长样本形成右侧长尾。该面板说明模型需要处理不同长度的输入，而不是只在固定长度短片段上运行。它不是性能曲线，也不表示时长越长质量越低。

面板(b)给出样本级视觉有效帧覆盖率。91.9%的平均覆盖率说明多数样本具有较充足的OpenFace有效帧，但0%至100%的范围说明不能把视觉完整性当作恒定条件。后续模型读取视觉特征时必须同时读取 `vision_mask`，不能仅根据矩阵中的零值判断缺失。

面板(c)显示原文词数与视频时长的关系。总词数为1925，词数随视频时长总体增加，但同等时长的词数仍有差异。该结果支持保留完整词序列 \(N\)，而不是假设每条视频都对应相同数量的时间位置。

面板(d)显示B1匹配词上的M1/B1最大端点差。匹配词分歧的中位数为0 s，最大为4.08 s。大量0值说明部分匹配词的两种程序边界一致；右侧离群值提醒我们，B1不能作为无条件真值。由于M1和B1共享声学模型，图中分歧只能用于筛查复核，不可解释为M1误差分布。

### 8.4 汇总结果

| 指标 | 结果 | Q1解释 |
|---|---:|---|
| 样本覆盖 | 100/100 | 原始样本未丢失 |
| 原文词总数 | 1,925 | 词级共同索引 |
| 平均词数/样本 | 19.25 | 每条样本保留实际 \(N\) |
| M1区间合法样本 | 100/100 | 范围、正长度、单调性通过 |
| B1区间合法样本 | 100/100 | 仅作为对照输出 |
| 视觉有效帧 | 21,978/23,241 | 总体帧级覆盖94.6% |
| 样本级视觉覆盖率 | 91.9% | 范围0%–100% |
| 视觉零帧词 | 126个 | 保留视觉缺失掩码 |
| 音频零帧词 | 24个 | 需结合音频有效性解释 |
| 文本差异提示 | 36条样本 | 触发人工核对 |
| COVAREP无效样本 | 2条 | 音频掩码全无效 |
| B1匹配/未匹配词 | 1,410/515 | 诊断锚点统计 |
| M1/B1分歧中位数/最大值 | 0.000/4.080 s | 仅在匹配词上计算 |

### 8.5 文本差异和自由识别的解释

36条样本触发 `CHECK_SOURCE_TRANSCRIPT_VS_VIDEO` 提示。该提示由自由识别与原文的相似度或匹配锚点比例触发。全量自由识别相似度均值为0.655，中位数为0.771。该统计衡量的是自由识别诊断风险，不是数据集转写错误率。

例如，样本 `-mJ2ud6oKI8$_$6` 的原文为 “They are all very safe”，自由识别输出为 “THAT WE ALL WANT A PROACH REALLY ANY”。这说明自由识别可能受到短音频、语音质量、口音或贪心解码的影响。因为用户人工回看后确认整体对齐效果良好，本文保留数据集原文作为M1约束，并把自由识别差异写入人工提示，而不是用 `decoded_words` 替换原文。

### 8.6 音频异常与缺失处理

两条样本 `-mJ2ud6oKI8$_$1` 和 `-mJ2ud6oKI8$_$2` 的COVAREP运行失败。失败原因来自工具运行阶段的 `blackman` 输入异常。对于这两条样本，程序没有使用均值、邻近帧或随机值伪造声学特征，而是：

1. 保留样本JSON和文本、视觉输出；
2. 保留音频矩阵的存储形状；
3. 将 `audio_mask` 全部设置为 False；
4. 将 `audio_frame_counts` 设置为0；
5. 在 `audio_missing_reason` 中保存失败说明。

这种处理使下游程序可以区分“有音频观测但某维无效”和“整条样本没有可用COVAREP输出”。代价是，后续若使用声学模态，必须显式利用掩码。

## 9 模型评价与讨论

### 9.1 对Q1要求的满足情况

从工程可验证性看，模型满足Q1的主要交付条件。100条原始样本均有对应输出，未通过删除异常样本来提高统计结果；每个词都有可回到原视频的M1时间区间；音频和视觉聚合均以时间戳为依据；缺失、异常和帧引用均被保存；代表样本可以通过图1和人工复核页面追溯。

从时间组织角度看，M1将已知原文与声学位置结合，避免了自由识别错误直接破坏词索引。B1提供了一个独立于原文约束形式不同的诊断视角，但它与M1共享声学模型且存在未匹配词，因此被限制为辅助信息。该角色划分降低了把“识别文本差异”误判为“数据集标签错误”的风险。

从缺失处理角度看，模型没有把零填充当成有效信息。视觉0帧词、音频失败样本和工具产生的零列均以不同字段区分。对于后续Q2/Q3，这种掩码和异常保留比单纯输出固定形状矩阵更重要。

### 9.2 不能由当前结果推出的结论

当前结果不能推出以下结论：

1. M1词边界的精确误差，因为没有建立覆盖全部词的人工毫秒级真值；
2. BERT、COVAREP和OpenFace对情感预测的相对贡献，因为尚未训练Q2/Q3模型；
3. AU变化对应的具体情绪类别，因为AU只是面部动作描述；
4. 视觉有效帧等价于人脸识别正确，因为OpenFace的 `success` 只是程序提取状态；
5. 100条样本的文本差异提示等价于100条标签错误，因为自由识别本身可能失败。

### 9.3 方法优点

本文方法具有三点直接优点。第一，词是具有语言语义的索引，比把全部模态压缩成无语义的等长时间格更便于解释。第二，M1只负责时间定位，BERT、COVAREP和OpenFace分别负责各自模态的描述，任务边界清晰。第三，输出包含掩码、帧数、PTS和异常原因，后续模型能够把“缺失”与“真实零值”区分开。

### 9.4 方法局限

第一，M1使用已知转写作为约束，因此它更适合建立“与给定原文一致的时间组织”，不等同于完全无监督转写。若标签文本与视频内容发生实质冲突，M1可能仍然输出合法但不准确的词区间。第二，词内等权平均会平滑快速变化，不能替代帧级动态模型。第三，OpenFace对目标人脸的身份归属和视觉质量仍需人工抽查，程序成功不等于语义有效。第四，COVAREP存在工具级兼容和未定义值问题，虽然本文保留了掩码和异常，但仍应在后续正式代码审查中检查零列语义。

## 10 结论

本文针对问题一建立了一个以原文词为共同索引的三模态特征提取与时间对齐模型。模型以M1转写约束CTC强制对齐生成词级时间区间，以B1自由识别匹配作为辅助诊断，并利用实际音频时间戳和视频解码PTS将COVAREP与OpenFace帧聚合到同一词区间。所有词级特征均配套保存模态掩码、帧计数和源帧引用。

在100条附件1视频上的全量运行覆盖1925个原文词，主路径和B1对照均完成输出。100/100条样本的词区间通过合法性检查；样本级视觉有效帧覆盖率均值为91.9%；36条样本触发文本差异提示；2条样本保留COVAREP无效状态而未进行伪造填充。由此，Q1形成了一个可以复现、可以定位、能够保留异常的三模态词级数据基础。

本文结论限于数据组织、时间对齐和质量控制。情感预测准确率、模态作用程度和可解释性结论应在Q2和Q3中按照相应训练、验证和专项测试协议另行评估。

## 11 数据、伦理与复现声明

**数据可用性。** 原始视频和标签来自竞赛提供的附件1，本文不重新分发原始数据。处理输出、全量摘要、图表脚本和论文图表均保存在项目目录中。

**伦理声明。** 本文仅对竞赛提供的视频数据进行特征提取和时间组织，不对视频人物身份作推断，不发布身份信息。面部动作单元只作为计算特征，不被解释为个体的临床、人格或心理诊断。

**利益冲突。** 未发现与本Q1方法相关的利益冲突。

**经费说明。** 本研究未使用外部经费。

**作者贡献。** 数据整理与问题定义、建模决策、程序实现、结果核验和论文撰写按项目组实际分工填写；当前版本仅保留方法和结果结构，不替代项目组最终署名确认。

**AI工具使用说明。** AI工具用于代码阅读、统计脚本辅助、图表脚本生成和文字组织。所有实验数字均来自本地运行结果；模型路线、异常处理、人工复核和最终结论由项目组核验后确定。

## 参考文献

[1] Devlin J, Chang M-W, Lee K, Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]//Proceedings of NAACL-HLT. 2019: 4171–4186. DOI: 10.18653/v1/N19-1423.

[2] Baevski A, Zhou H, Mohamed A, Auli M. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations[C]//Advances in Neural Information Processing Systems 33. 2020: 12449–12460.

[3] Degottex G, Kane J, Drugman T, Raitio T, Scherer S. COVAREP: A collaborative voice analysis repository for speech technologies[C]//2014 IEEE International Conference on Acoustics, Speech and Signal Processing. 2014.

[4] Baltrušaitis T, Zadeh A, Lim Y C, Morency L-P. OpenFace 2.0: Facial behavior analysis toolkit[C]//2018 13th IEEE International Conference on Automatic Face & Gesture Recognition. 2018.

[5] Graves A, Fernández S, Gomez F, Schmidhuber J. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks[C]//Proceedings of the 23rd International Conference on Machine Learning. 2006: 369–376.

## 附录A：Q1处理流程伪代码

```text
Input:
    100 videos V_q
    transcript W_q from label-100.xlsx

for each sample q:
    normalize W_q while preserving original word mapping
    convert audio to 16-kHz mono waveform A_q

    extract BERT subword states
    aggregate subword states to H_T_q in R^(N_q x 768)

    run frozen Wav2Vec2 CTC
    solve transcript-constrained M1 path
    obtain intervals I_q = {[s_k, e_k)}

    run free decode and sequential matching
    obtain B1 diagnostic anchors and disagreement d_k

    run COVAREP
    obtain audio frames X_A and timestamps tau_A

    run OpenFace
    bind OpenFace rows to decoded video PTS
    obtain visual frames X_V and validity mask U_V

    for each word interval I_k:
        pool valid audio frames into H_A[k]
        pool valid visual frames into H_V[k]
        save audio/vision masks and frame counts
        save source frame references and anomaly fields

    save H_T, H_A, H_V, masks, intervals, diagnostics

Output:
    q1_full/ sample-level JSON and NPZ files
    q1_full_run_summary.json
```

