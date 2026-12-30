# REPORT.md 报告资源说明

本目录是 [`REPORT.md`](../REPORT.md) 的随仓库附件，保存 2026-12-27 五组正式实验报告中实际引用的 27 个文件。它们由本地 `outputs/` 中的正式运行产物原样复制而来，没有重新运行、重绘或改写数值。其他成员克隆或下载仓库后，直接打开 `REPORT.md` 即可查看带图完整版，不需要本机 `outputs/`、数据集或虚拟环境。

本说明文档不计入上述 27 个引用附件。

## 目录结构

| 路径 | 数量 | 用途 |
| --- | ---: | --- |
| [`tables/`](tables/) | 2 | 清洗后的五组模型对比表：1 个机器可读 JSON、1 个 Markdown 表格 |
| [`figures/`](figures/) | 20 | 五个正式组各 4 张图：训练/验证曲线、混淆矩阵、正确样本拼图、错误样本拼图（均为 PNG） |
| [`predictions/`](predictions/) | 5 | 每组 128 条逐图预测 CSV，含相对图片路径、真实/预测标签和置信度 |

合计：20 张 PNG、5 个 CSV、1 个 JSON、1 个 Markdown，共 27 个引用附件。模型权重 `best_model.pth`、原始数据集、逐轮历史文件、训练日志、本地诊断与自检文件不在报告资源目录内，也不随仓库上传。

最终版另增 [`reproduction/`](reproduction/README.md)，保存 2026-12-30 独立执行代理在干净克隆重跑 A/B/C 的文本证据、与正式运行逐字节同哈希的对照和 SHA-256 清单。它是最终版新增的复验证据（29 个文件，不含 `SHA256SUMS.txt` 自身），不是上面 27 个原始报告附件的替身，也不包含模型权重或重复的 PNG；成员 5 主会话未把该自动执行写进任何队友名下。

## 来源映射

五组均为 2026-12-27 的 CPU 16 线程正式运行。原始目录保留在本地 `outputs/`（被 `.gitignore` 忽略），报告资源使用不带时间戳的稳定目录名，原始目录名保留在总报告附录中用于追溯。

| 组别 | 原始本地正式目录 | 报告资源目录 |
| --- | --- | --- |
| A | `outputs/A_20261227-152411/` | [`figures/A/`](figures/A/)、[`predictions/A.csv`](predictions/A.csv) |
| B | `outputs/B_20261227-152542/` | [`figures/B/`](figures/B/)、[`predictions/B.csv`](predictions/B.csv) |
| C | `outputs/C_20261227-152658/` | [`figures/C/`](figures/C/)、[`predictions/C.csv`](predictions/C.csv) |
| T3-optimized | `outputs/T3-optimized_20261227-152854/` | [`figures/T3-optimized/`](figures/T3-optimized/)、[`predictions/T3-optimized.csv`](predictions/T3-optimized.csv) |
| T3-optimized-weighted | `outputs/T3-optimized-weighted_20261227-153028/` | [`figures/T3-optimized-weighted/`](figures/T3-optimized-weighted/)、[`predictions/T3-optimized-weighted.csv`](predictions/T3-optimized-weighted.csv) |

模型对比表来自本地 `outputs/model_comparison_20261227-153310.json` 与 `.md`，原文件名不变，存放在 [`tables/`](tables/)。

## 完整资源清单

### 模型对比表

- [`tables/model_comparison_20261227-153310.json`](tables/model_comparison_20261227-153310.json)：五组实验的完整机器可读记录。
- [`tables/model_comparison_20261227-153310.md`](tables/model_comparison_20261227-153310.md)：报告第 5.1 节对比表的 Markdown 源。

### 五组图表与预测

| 组别 | 训练/验证曲线 | 混淆矩阵 | 正确样本图 | 错误样本图 | 逐图预测 |
| --- | --- | --- | --- | --- | --- |
| A | [training_curves.png](figures/A/training_curves.png) | [confusion_matrix.png](figures/A/confusion_matrix.png) | [correct_predictions.png](figures/A/correct_predictions.png) | [wrong_predictions.png](figures/A/wrong_predictions.png) | [predictions.csv](predictions/A.csv) |
| B | [training_curves.png](figures/B/training_curves.png) | [confusion_matrix.png](figures/B/confusion_matrix.png) | [correct_predictions.png](figures/B/correct_predictions.png) | [wrong_predictions.png](figures/B/wrong_predictions.png) | [predictions.csv](predictions/B.csv) |
| C | [training_curves.png](figures/C/training_curves.png) | [confusion_matrix.png](figures/C/confusion_matrix.png) | [correct_predictions.png](figures/C/correct_predictions.png) | [wrong_predictions.png](figures/C/wrong_predictions.png) | [predictions.csv](predictions/C.csv) |
| T3-optimized | [training_curves.png](figures/T3-optimized/training_curves.png) | [confusion_matrix.png](figures/T3-optimized/confusion_matrix.png) | [correct_predictions.png](figures/T3-optimized/correct_predictions.png) | [wrong_predictions.png](figures/T3-optimized/wrong_predictions.png) | [predictions.csv](predictions/T3-optimized.csv) |
| T3-optimized-weighted | [training_curves.png](figures/T3-optimized-weighted/training_curves.png) | [confusion_matrix.png](figures/T3-optimized-weighted/confusion_matrix.png) | [correct_predictions.png](figures/T3-optimized-weighted/correct_predictions.png) | [wrong_predictions.png](figures/T3-optimized-weighted/wrong_predictions.png) | [predictions.csv](predictions/T3-optimized-weighted.csv) |

## 查看与完整性说明

- **在 GitHub 查看**：打开仓库中的 `REPORT.md`，12 处 Markdown 图片引用会直接内嵌显示；其余图片、CSV、JSON 和模型对比 Markdown 均为相对路径链接，点击即可打开对应文件。`REPORT.md` 共有 39 处附件引用：12 处内嵌图，另有 27 处普通链接（2 个对比表、10 个样本图链接、5 个预测 CSV，以及附录重复指向的 5 条曲线和 5 个矩阵）；去重后正好是本目录的 27 个附件。
- **离线查看**：完整克隆或下载仓库压缩包后，保持 `REPORT.md` 与 `report_assets/` 的相对位置不变，用任意支持相对路径的 Markdown 阅读器打开 `REPORT.md`。报告资源为静态文件，查看时不需要安装 PyTorch、下载数据集或运行训练。
- **数据边界**：PNG 为报告图示（非原始数据集）；CSV 每条路径是相对于数据根目录的 `datasets\beans\test\...` 路径，不是本机绝对路径。JSON 的命令字段是仓库相对的 `.venv/Scripts/python.exe` 路径；Markdown 为清洗后的对比表。复制时已逐文件核对内容一致，文本附件不含本机用户名、绝对路径或账号信息，PNG 仅含 Matplotlib/DPI 常规元数据。
- **后续运行**：重新执行 `main.py` 只会写入被忽略的 `outputs/` 新目录，不会覆盖或更新本目录的静态报告副本。如产生新的正式结果并更新报告，应同步复核并替换这里的对应附件。
