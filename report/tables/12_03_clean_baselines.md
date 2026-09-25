### 表 12-3 完整输入（Clean）下的主模型与基线对比

| 编号 | 模型 | 模型类型 | 参数量 | 推理耗时(s) | Accuracy | Macro-F1 | MAE | Pearson | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| M | MTP-P-RMF | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 |
| B0-T | Text-only BiGRU | baseline | 68292 | 2.991 | 0.6429 | 0.6056 | 0.6186 | 0.6236 | 已完成 |
| B0-A | Audio-only BiGRU | baseline | 23876 | 0.698 | 0.4739 | 0.2967 | 0.8038 | 0.1157 | 已完成 |
| B0-V | Vision-only BiGRU | baseline | 21380 | 0.440 | 0.4753 | 0.3363 | 0.7603 | 0.2430 | 已完成 |
| B1 | Concat-BiGRU, clean training | baseline | 75396 | 2.863 | 0.6277 | 0.5720 | 0.6310 | 0.6245 | 已完成 |
| B2 | Concat-BiGRU + Balanced Block Mask | baseline | 75396 | 2.676 | 0.6429 | 0.5933 | 0.6195 | 0.6290 | 已完成 |
| B3 | Late Fusion-Avg + Block Mask | baseline | 113548 | 2.906 | 0.6429 | 0.6106 | 0.6435 | 0.5968 | 已完成 |
| B4 | P-RMF-IID | prmf | 732165 | 1.489 | 0.6374 | 0.5776 | 0.5871 | 0.6672 | 已完成 |
| B5 | P-RMF-Block | prmf | 732165 | 1.493 | 0.6223 | 0.5705 | 0.5879 | 0.6534 | 已完成 |
| B6 | CMAD-Local (adapted) student | cmad_local | 3009508 | 2.653 | 0.6154 | 0.4643 | 0.5715 | 0.6782 | 已完成 |

> 来源：q2_artifacts/predictions/<run>.npz 的 clean 验证集前向（728 条验证样本）。
> 参数量为可训练参数，不含被冻结、且不计入 compact checkpoint 的共享 bert-base-uncased 基座（109,482,240 参数）。若改计总参数量，含文本的模型一律约 1.10 亿、纯音频/视觉基线约 2 万，列间相差约 4600 倍而完全掩盖融合头之间的容量差异；故以可训练参数量为主列，共享基座在此说明。
> 推理耗时为一整轮验证集前向的墙钟时间（秒），硬件见各 dump 的 meta.device，仅作同一批 run 之间的横向比较。文本类模型在 clean 前向时走离线特征缓存，故其耗时反而低于每个 step 都在线编码文本的 Concat / LateFusion 基线。
> M (MTP-P-RMF) 为主模型预留行：主模型尚未训练，故该行全部标记 尚未产出。
