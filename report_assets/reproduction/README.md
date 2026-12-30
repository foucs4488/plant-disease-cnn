# 独立副本复验结果（最终报告定稿增补）

> 执行日期：2026-12-30（Asia/Shanghai）。范围：正式对比组 **A、B、C**；不包含 Task 3 两个变体。

## 1. 这次复验独立在哪里

- **独立目录**：重新从官方地址 `https://github.com/foucs4488/plant-disease-cnn.git` 克隆到桌面另一目录，检出 `c38c179d1eed7a4d194aca44f0aff57d6de6e04c`（`main`，PR #5 合并提交），复验前后 `git status --short` 为空，没有改动源码、配置或依赖清单。
- **独立环境**：新建虚拟环境，未复用原目录的 `.venv` 或已安装包。Python 3.11.9；安装得到 torch 2.16.0+cpu、torchvision 0.29.2+cpu、NumPy 2.4.6、Matplotlib 3.11.2、scikit-learn 1.9.1、Pillow 13.0.0；`pip check` 退出码 0。`requirements.txt` 未固定版本，因此这是全新环境按清单实际安装的版本记录。
- **独立数据副本**：把原始 `datasets/beans` 原样复制到新克隆，仅作为输入；没有重新下载数据。原始数据 `train/healthy` 中有一个非图像杂项 `healthy_train.120tore`，原样保留，ImageFolder 按图像扩展名过滤后实际读取 train/val/test = 1,034/133/128 张，共 1,295 张。
- **独立执行**：由另一个独立运行的执行代理在新克隆中完成；它没有读取原仓库 `outputs/` 或旧报告结果，没有修改原仓库，也没有提交或推送。**它不是本项目的人类组员，不能代替组员本人签字**；这是可供组员复核的干净副本独立复跑证据，不冒充成员 4 或任何队友的原始结果。

## 2. 实际命令、环境和结果

在新克隆根目录执行：

```powershell
.\.venv\Scripts\python.exe main.py --experiments A,B,C --device cpu --threads 16
```

运行开始 2026-12-30 16:49:48，结束 16:54:53（Asia/Shanghai），主运行耗时 304.487 秒，日志退出码 **0**。三组各完整训练 10 epochs，seed 42、Adam 学习率 0.001、batch size 32、CPU 16 线程，没有减少轮数、覆盖超参数，也没有运行 T3。全部在 CPU 上真实训练、按验证集选模、重载后测试。

| 组别 | 独立运行目录（新克隆 `outputs/`） | 最佳轮次 | 验证 Accuracy | 验证损失 | 测试 Accuracy | 宏 Precision | 宏 Recall | Macro-F1 | 参数量 | 独立训练秒数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `A_20261230-164957` | 6 | 80.45% | 0.635675 | 78.12% | 80.15% | 78.09% | 0.7844 | 2,121,251 | 87.30 |
| B | `B_20261230-165129` | 10 | 84.21% | 0.472509 | 82.81% | 82.78% | 82.93% | 0.8246 | 2,121,251 | 78.46 |
| C | `C_20261230-165250` | 9 | 77.44% | 0.580934 | 75.00% | 75.67% | 74.99% | 0.7518 | 94,083 | 119.00 |

B 仍是三组中验证与测试 Accuracy 最高的方案，A 其次，C 的测试 Macro-F1 最低；这一排序与正式运行一致。三组测试混淆矩阵（行真实、列预测，顺序角斑病/豆锈病/健康）为：

- A：`[[33,10,0],[5,36,2],[4,7,31]]`
- B：`[[36,5,2],[10,29,4],[0,1,41]]`
- C：`[[34,8,1],[7,31,5],[3,8,31]]`

## 3. 与 2026-12-27 正式运行的逐项对照

独立执行结束后，成员 5 主会话才读取其产物与原正式产物比较，没有修改独立产物去迎合旧值。以下 9 个产物在 A、B、C 每组中均 **SHA-256 完全相同**（不是仅显示两位小数一致）：

1. `best_model.pth` 权重；
2. `test_metrics.json`；
3. `predictions.csv` 全部 128 条逐图预测与置信度；
4. `history.csv`、`history.json` 全部 10 轮记录；
5. `confusion_matrix.png`、`training_curves.png`、`correct_predictions.png`、`wrong_predictions.png`。

因此最佳轮次、验证 Accuracy/损失、测试 Accuracy/宏精确率/宏召回率/Macro-F1、逐类指标、原始计数混淆矩阵、参数量以及训练轨迹、权重与四类图像均逐字节复现。机器可读对照见 [`equivalence_to_formal_run.json`](equivalence_to_formal_run.json)，其中保存了各文件哈希相同的布尔结果和精确指标。

只有运行元数据存在预期中的、非结果的差别：

- `config.json`：正式运行没有显式传 `--device`，记录 `device: null`（自动选择 CPU）；独立运行显式传 `--device cpu`，记录 `"cpu"`，其余配置相同。
- `summary.json` 与 `record.json` 的训练秒数：独立副本 A/B/C 为 87.30/78.46/119.00 秒，原正式运行为 60.52/71.55/112.74 秒。计时会随环境负载变化，不是复现指标；报告正文比较仍采用原正式运行计时。
- `record.json` 中嵌入的产物路径、带新时间戳的运行目录与相应说明文字随目录改变；不涉及任何指标或内容。

除此之外，上列指标、轨迹、预测、图像和权重均精确一致。README 的独立复验目标（另一位成员配合从干净副本安装、放数据、运行 `python main.py` 并记录环境/命令/结果）在**独立执行技术层面**已得到满足；仍需组员本人确认其参与与验收结论。

## 4. 目录内容与核验方式

| 路径 | 用途 |
| --- | --- |
| [`independent_reproduction_summary.json`](independent_reproduction_summary.json) | 独立执行代理生成的完整机器可读摘要：环境版本、8 条实际命令及退出码、Git 状态、数据计数、三组精确指标/逐类指标/混淆矩阵/一致性检查、运行与模型哈希。22 项×3 组一致性检查全部通过。 |
| [`independent_repro_run.log`](independent_repro_run.log) | 主运行 16 行 stdout/stderr 合并日志，含三组完成摘要和对比表。 |
| [`independent_repro_run_meta.json`](independent_repro_run_meta.json) | 运行起止时间、耗时和日志退出码。 |
| [`installed_packages.txt`](installed_packages.txt) | 新虚拟环境实际安装包版本（`pip freeze`）。 |
| [`environment_setup.log`](environment_setup.log) | 全新环境创建依赖的安装日志；含下载/解压进度，体积较其他文本大但无需联网即可审计。 |
| `runs/A/`、`runs/B/`、`runs/C/` | 从独立新克隆各自带时间戳的目录按稳定组别名归档的 7 个文本产物：`config.json`、`history.csv`、`history.json`、`predictions.csv`、`record.json`、`summary.json`、`test_metrics.json`。归档是逐字节复制。 |
| [`equivalence_to_formal_run.json`](equivalence_to_formal_run.json) | 独立结果与正式结果的逐组同哈希清单、精确值、配置/计时差异说明。 |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | 本目录除清单自身外的 29 个归档文件（含本说明）的 SHA-256；可在本目录用 `Get-FileHash -Algorithm SHA256` 核对。同目录 `.gitattributes` 对本目录禁用 Git 文本换行转换，保证跨系统检出后仍逐字节校验通过。 |

独立运行生成的权重和 PNG 没有在这里再复制一份：四类 PNG 与 `report_assets/figures/` 正式附件逐字节相同，权重哈希已记入 JSON，权重原始文件与原正式权重均只留在本机各自 `outputs/`，不随 Git 上传。原始 `independent_reproduction_summary.json`、日志和 JSON 产物里保留了当时的本机绝对路径（证据原文，未清洗），阅读定位时以本目录相对路径及上表映射为准。
