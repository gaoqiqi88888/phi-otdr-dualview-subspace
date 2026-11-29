# RTX 5060 Ti 完整复现检测报告

## 1. 检测结论

- 检测日期：2026-11-29
- 代码提交：`0e15697eeca1b9e5cf4e74e628459308a4480ead`
- 检测状态：**PASS**
- 范围：论文核心方法的固定数据、固定支持样本、固定验证/测试划分完整复现。
- 结论：20 个支持集 seed、5 种 K 值和 2 个分区均成功运行。闭集与开集汇总指标和仓库参考值高度一致，存在与 GPU/PyTorch 数值环境相符的微小差异，不是逐位一致的重放。
- 不包括：仓库未发布的五种基线训练脚本、完整消融、论文作图流程，以及新的独立采集数据验证。

本次实际重新计算了论文核心指标，不只是校验归档 CSV。目标数据上没有神经网络梯度更新。

## 2. 运行环境

| 项目 | 本次复现 | 仓库参考环境 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti，16 GB | NVIDIA GeForce RTX 4090 |
| GPU 驱动 | 610.88 | 未在此记录 |
| 操作系统 | Windows 11，10.0.26200 | Windows 11，10.0.26200 |
| Python | 3.13.14 | 3.14.6 |
| PyTorch | 2.11.0+cu128 | 2.12.1+cu132 |
| torchvision | 0.26.0+cu128 | 0.27.1+cu132 |
| CUDA runtime | 12.8 | 13.2 |
| NumPy | 2.5.3 | 2.4.4 |
| timm | 1.0.31 | 1.0.31 |
| pandas | 3.0.5 | 3.1.1 |
| scikit-learn | 1.9.1 | 1.9.0 |

计算设置：6 个 CPU 线程，TF32 matrix multiplication 关闭；DINOv2-S/14 编码器保持冻结，CUDA 编码采用 FP16 autocast，缓存按 FP16 保存，下游拟合恢复 FP32。

## 3. 输入完整性核验

三个输入均通过官方 `load_data` 加载器，且 SHA-256 与 `configs/paper_protocol.json` 完全一致。

| 输入 | 形状或分区 | SHA-256 |
|---|---|---|
| `traces.npy` | `(33415, 4096)`，`float32` | `7db5c5e210f296e9554ed0bcd55c4dbb1416d94d1c0af12943ec034e4a55ec1e` |
| `labels.npy` | `(33415,)`，六类整数标签 | `735972ca66bb3d401e148d6286945349d94c79b914d4d366601260286420464d` |
| `fair_split_indices.npz` | train 23,389；validation 5,013；test 5,013 | `9e7a9a83ca65ffaec34f272b6ce0d035aeb159f73b19e5fa6c395373efda2f97` |

三个分区互斥，合并后恰好覆盖索引 `0..33414`。DINOv2-S/14 权重 SHA-256：

`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`

## 4. 执行流程与规模

官方 4 项 CPU 单元测试、CLI 检查和归档结果校验先行通过。随后执行：

```bash
otdr-dualview extract \
  --config local/data.json \
  --weights weights/dinov2_vits14_pretrain.pth \
  --output outputs/rtx5060ti/cache \
  --device cuda:0

otdr-dualview evaluate \
  --config local/data.json \
  --cache outputs/rtx5060ti/cache \
  --output outputs/rtx5060ti/paper_full \
  --device cuda:0
```

本地 `local/data.json` 指向上述三个真实输入，协议使用 `configs/paper_protocol.json`。

- 特征缓存：11,817 条记录，两种视图各为 `(11817, 144, 384)`、FP16；总计约 2.5 GB。
- 特征提取观测用时：约 28 秒。
- 完整评估观测用时：约 5 分 26 秒。
- 输出：200 条闭集记录、200 条开集按 draw 汇总记录、1,000 条逐留出类别任务记录。
- 汇总均值和样本标准差已与本次原始逐 draw 记录重新核对，全部一致。

## 5. 测试集闭集结果

数值为百分比；SD 是 20 个支持集 draw 的样本标准差。

| K | 本次 Macro-F1，均值 ± SD | 参考 Macro-F1，均值 ± SD | 本次 Accuracy | 参考 Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 63.6130 ± 7.2804 | 63.6104 ± 7.3013 | 73.2815 | 73.2795 |
| 2 | 75.6453 ± 4.3528 | 75.6319 ± 4.3582 | 83.2226 | 83.2136 |
| 4 | 83.5654 ± 3.1423 | 83.5818 ± 3.1446 | 88.2994 | 88.3074 |
| 8 | 89.9526 ± 1.5604 | 89.9411 ± 1.5669 | 92.6631 | 92.6611 |
| 16 | **93.4351 ± 1.1188** | **93.4263 ± 1.1210** | **95.1167** | **95.1127** |

K=16 的 Macro-F1 均值差为 **+0.0088 个百分点**。本次 Balanced Accuracy 为 **94.0338 ± 1.0337%**，参考值为 **94.0222 ± 1.0383%**。

验证集 K=16 的本次 Macro-F1 为 **93.1986 ± 1.1427%**，参考值为 **93.2051 ± 1.1324%**。

## 6. 测试集开集结果

开集评估轮流留出一种事件类别，noise 始终保持已知。数值为百分比。

| K | 本次 AUROC，均值 ± SD | 参考 AUROC，均值 ± SD |
|---:|---:|---:|
| 1 | 81.6675 ± 4.0178 | 81.6681 ± 4.0451 |
| 2 | 85.3210 ± 2.8776 | 85.3052 ± 2.8866 |
| 4 | 88.5576 ± 2.4193 | 88.5616 ± 2.4362 |
| 8 | 90.7045 ± 1.2214 | 90.7079 ± 1.2199 |
| 16 | **91.9236 ± 0.7625** | **91.9235 ± 0.7629** |

K=16 的其他开集指标：

| 指标 | 本次复现，均值 ± SD | 参考值，均值 ± SD |
|---|---:|---:|
| AUPR | 53.4737 ± 1.7994 | 53.4769 ± 1.7908 |
| FPR95，越低越好 | 23.0569 ± 2.0528 | 23.0575 ± 2.0508 |
| OSCR | 88.6495 ± 0.9842 | 88.6476 ± 0.9935 |
| 已知类 Macro-F1 | 95.0293 ± 0.9099 | 95.0236 ± 0.9104 |

验证集 K=16 的本次 AUROC 为 **91.7206 ± 0.7029%**，参考值为 **91.7195 ± 0.7020%**。

## 7. 数值差异分析

以下差值均以比例转换为百分点后报告：

| 对照范围 | 指标 | 平均绝对差 | 最大绝对差 |
|---|---|---:|---:|
| 全部 200 条闭集 draw | Macro-F1 | 0.0286 | 0.1688 |
| 全部 200 条开集 draw | AUROC | 0.0385 | 0.2044 |
| 全部 1,000 条逐留出类别任务 | AUROC | 0.0639 | 0.6039 |
| 全部 1,000 条逐留出类别任务 | FPR95 | 0.1609 | 1.1164 |

这些差异远小于不同支持集 draw 之间的标准差。参考复现说明也明确指出，不同 GPU、PyTorch/timm 版本或批处理可能改变浮点结果，seed 不能保证逐位可移植。FPR95 等阈值型指标还会受到有限查询样本离散化的影响。

## 8. 随报告保存的结果附件

附件位于 [`reference_results/rtx5060ti/`](../reference_results/rtx5060ti/)：

- [`receipt.json`](../reference_results/rtx5060ti/receipt.json)：总体验证回执。
- [`manifest.json`](../reference_results/rtx5060ti/manifest.json)：缓存记录数、输入/权重/缓存哈希及运行环境。
- [`closed_summary.csv`](../reference_results/rtx5060ti/closed_summary.csv)：本次闭集汇总。
- [`open_summary.csv`](../reference_results/rtx5060ti/open_summary.csv)：本次开集汇总。
- [`closed_raw.csv`](../reference_results/rtx5060ti/closed_raw.csv)：200 条闭集逐 draw 指标。
- [`open_raw.csv`](../reference_results/rtx5060ti/open_raw.csv)：200 条开集按 draw 平均指标。
- [`open_heldout_raw.csv`](../reference_results/rtx5060ti/open_heldout_raw.csv)：1,000 条逐留出类别任务指标。
- [`test_key_metrics_comparison.csv`](../reference_results/rtx5060ti/test_key_metrics_comparison.csv)：测试集关键指标与参考值对照。
- [`paper_summary_comparison.csv`](../reference_results/rtx5060ti/paper_summary_comparison.csv)：全部汇总指标的长表对照。
- [`paper_comparison.json`](../reference_results/rtx5060ti/paper_comparison.json)：差异统计及 K=16 关键结果。

未将原始信号、标签文件、划分文件、DINOv2 权重、逐查询 NPZ、支持状态或大型特征缓存加入仓库。

## 9. 科学解释边界

本次结果确认的是：在作者给定的数据顺序、支持样本和验证/测试划分下，当前公开核心代码可在 RTX 5060 Ti 环境重现参考指标。它不构成新的独立采集泛化实验，也不改变原研究关于验证集参与配置选择、历史测试集曾被检查、缺少独立采集组和部署阈值校准的限制。
