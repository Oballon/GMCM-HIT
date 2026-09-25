### 表 12-9 分类-回归冲突率（完整输入）

| 编号 | 模型 | 样本数 | 冲突数 | 冲突率 | 备注 |
|---|---|---|---|---|---|
| M | MTP-P-RMF | 尚未产出 | 尚未产出 | 尚未产出 | 主模型尚未训练 |
| B0-T | Text-only BiGRU | 728 | 153 | 0.2102 |  |
| B0-A | Audio-only BiGRU | 728 | 168 | 0.2308 |  |
| B0-V | Vision-only BiGRU | 728 | 169 | 0.2321 |  |
| B1 | Concat-BiGRU, clean training | 728 | 126 | 0.1731 |  |
| B2 | Concat-BiGRU + Balanced Block Mask | 728 | 143 | 0.1964 |  |
| B3 | Late Fusion-Avg + Block Mask | 728 | 163 | 0.2239 |  |
| B4 | P-RMF-IID | 728 | 95 | 0.1305 |  |
| B5 | P-RMF-Block | 728 | 101 | 0.1387 |  |
| B6 | CMAD-Local (adapted) student | 728 | 8 | 0.0110 |  |

> 冲突定义（plan 第 9 节口径）：分类头 argmax 的极性 (Neg=-1, Neu=0, Pos=+1) 与回归预测的符号（严格 >0 / <0，恰好为 0 记为 Neutral）不一致即计为一次冲突。
> 来源：clean 验证集前向；该率越高说明三分类头与回归头在同一模型内部越不自洽。
