### 表 12-3b 分类别 Precision/Recall/F1（完整输入）

| 编号 | 模型 | 类别 | Precision | Recall | F1 | 支持数 |
|---|---|---|---|---|---|---|
| M | MTP-P-RMF | Negative | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 |
| M | MTP-P-RMF | Neutral | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 |
| M | MTP-P-RMF | Positive | 尚未产出 | 尚未产出 | 尚未产出 | 尚未产出 |
| B0-T | Text-only BiGRU | Negative | 0.6514 | 0.6893 | 0.6698 | 206 |
| B0-T | Text-only BiGRU | Neutral | 0.5000 | 0.3641 | 0.4214 | 184 |
| B0-T | Text-only BiGRU | Positive | 0.6888 | 0.7663 | 0.7255 | 338 |
| B0-A | Audio-only BiGRU | Negative | 0.4419 | 0.1845 | 0.2603 | 206 |
| B0-A | Audio-only BiGRU | Neutral | 0.0000 | 0.0000 | 0.0000 | 184 |
| B0-A | Audio-only BiGRU | Positive | 0.4819 | 0.9083 | 0.6297 | 338 |
| B0-V | Vision-only BiGRU | Negative | 0.3942 | 0.2621 | 0.3149 | 206 |
| B0-V | Vision-only BiGRU | Neutral | 0.4667 | 0.0380 | 0.0704 | 184 |
| B0-V | Vision-only BiGRU | Positive | 0.4948 | 0.8432 | 0.6236 | 338 |
| B1 | Concat-BiGRU, clean training | Negative | 0.6300 | 0.6942 | 0.6605 | 206 |
| B1 | Concat-BiGRU, clean training | Neutral | 0.5109 | 0.2554 | 0.3406 | 184 |
| B1 | Concat-BiGRU, clean training | Positive | 0.6528 | 0.7899 | 0.7149 | 338 |
| B2 | Concat-BiGRU + Balanced Block Mask | Negative | 0.6478 | 0.7233 | 0.6835 | 206 |
| B2 | Concat-BiGRU + Balanced Block Mask | Neutral | 0.5354 | 0.2880 | 0.3746 | 184 |
| B2 | Concat-BiGRU + Balanced Block Mask | Positive | 0.6667 | 0.7870 | 0.7218 | 338 |
| B3 | Late Fusion-Avg + Block Mask | Negative | 0.6587 | 0.6650 | 0.6618 | 206 |
| B3 | Late Fusion-Avg + Block Mask | Neutral | 0.5034 | 0.4022 | 0.4471 | 184 |
| B3 | Late Fusion-Avg + Block Mask | Positive | 0.6890 | 0.7604 | 0.7229 | 338 |
| B4 | P-RMF-IID | Negative | 0.6407 | 0.7184 | 0.6773 | 206 |
| B4 | P-RMF-IID | Neutral | 0.4891 | 0.2446 | 0.3261 | 184 |
| B4 | P-RMF-IID | Positive | 0.6691 | 0.8018 | 0.7295 | 338 |
| B5 | P-RMF-Block | Negative | 0.5911 | 0.7087 | 0.6446 | 206 |
| B5 | P-RMF-Block | Neutral | 0.5000 | 0.2717 | 0.3521 | 184 |
| B5 | P-RMF-Block | Positive | 0.6745 | 0.7604 | 0.7149 | 338 |
| B6 | CMAD-Local (adapted) student | Negative | 0.6071 | 0.7427 | 0.6681 | 206 |
| B6 | CMAD-Local (adapted) student | Neutral | 0.0000 | 0.0000 | 0.0000 | 184 |
| B6 | CMAD-Local (adapted) student | Positive | 0.6197 | 0.8728 | 0.7248 | 338 |

> 来源：q2.metrics.per_class_metrics，clean 验证集前向，类别编码取自 plan 第 1 节。
> 支持数之和等于该模型验证样本数（728）。
