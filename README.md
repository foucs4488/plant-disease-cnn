# 基于 CNN 的植物叶片病害识别

用 PyTorch 将豆类叶片分为角斑病、豆锈病和健康三类。成员 5 已把数据、模型、训练、测试和可视化接口接通：`main.py` 可以完成端到端训练、仅用验证集选模、测试集最终评估和逐图可视化；`experiments.py` 提供 Task 3 的固定配置和对比表工具。实际运行结果、独立复验与限制见[最终实验报告](REPORT.md)，报告引用的图表、预测和对比表已收录在[报告资源目录](report_assets/README.md)，克隆仓库后即可离线查看完整报告。五人的分工、分支、提交和公开验收依据另见[成员分工与交付索引](TEAM_CONTRIBUTIONS.md)。

## 运行入口（成员 5 集成）

在仓库根目录运行。以下以 Windows PowerShell 为例；Linux/macOS 把解释器路径换成 `.venv/bin/python` 即可。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py --list

# 先用 A 组一轮确认全链路；标签和目录会明确带 e1 / smoke，不会冒充正式结果。
.\.venv\Scripts\python main.py --experiments A --epochs 1 --tag smoke

# 正式复跑：默认依次运行 A、B、C、T3-optimized、T3-optimized-weighted，各 10 轮。
.\.venv\Scripts\python main.py
```

可使用 `--experiments A,B,C` 只跑指定组，`--device cpu` 明确设备，`--threads 16` 设置 CPU 线程，`--output-dir` 指定新的输出根目录；完整选项见 `python main.py --help`。默认 `--device` 为自动（有可用 CUDA 则用 GPU，否则 CPU），默认 `--threads 16`（对齐成员 3 报告的对照口径；线程数会改变 CPU 浮点归约顺序，24 线程的试跑得到过不同轨迹），默认沿用 `Config` 的 `batch_size=32, learning_rate=1e-3, seed=42, epochs=10`。正式对比时不要只对某一组改轮次、种子或数据划分。

每次实验创建全新的 `outputs/<组别>_<时间戳>/`，绝不覆盖已有目录。目录中保留：`config.json`、`history.json`/`history.csv`、`summary.json`、`best_model.pth`（验证集选中轮次）、`predictions.csv`、`test_metrics.json`、`record.json`、`training_curves.png`、`confusion_matrix.png`、`correct_predictions.png`、`wrong_predictions.png`。逐图预测记录全部 128 条样本。CLI 还在 `outputs/model_comparison_<时间戳>*.md/.json` 写新建的对比表与记录；`outputs/` 是重新训练时再生的目录，已被忽略，不随源码提交整个目录、权重、数据或虚拟环境。为让报告可独立阅读，初版报告引用的 20 张 PNG、5 份 CSV、1 份 JSON 和 1 份 Markdown 已单独复制并提交到 `report_assets/`；最终版另增 `report_assets/reproduction/` 保存独立复验的机器可读记录和来源说明。来源和清单见[报告资源说明](report_assets/README.md)。

训练和选模不读取测试集；`best_model.pth` 保存后会被重新载入模型并复验验证集准确率，通过后才调用成员 4 的 `evaluate_test`。Task 3 在运行前固定为轻量化 `optimized` + 与 B 相同的默认增强，并另跑一组只切换逆频率类别加权的消融；不按测试集结果挑模型。程序化汇总可这样使用：

```python
from pathlib import Path

from experiments import format_markdown_table, summarize_results

# 取 outputs 中时间戳最新的 model_comparison_*.json（可换成具体文件）
comparison_json = sorted(Path("outputs").glob("model_comparison_*.json"))[-1]
rows = summarize_results(comparison_json)
print(format_markdown_table(rows))
```

当前实测环境、命令、结果、独立复验与证据边界见[最终报告](REPORT.md)。PR #1–#5（各成员原始成果）及 [PR #6](https://github.com/foucs4488/plant-disease-cnn/pull/6)（报告定稿、独立副本复验证据与排版）均已合入 `main`；PR #6 经用户在本会话明确授权后合并，记录的是成员 5 的最终文档与交付资源修订。成员 5 没有改写其他成员负责的模块源码，贡献与问题归因以各成员交付为准。

## 开工前先确认成员和分支

**`main` 是主干。五位成员都在自己的分支开发，包括负责集成的成员 5。** 先告诉 AI 你是几号成员，再让它读取 [AGENTS.md](AGENTS.md)。只说“帮我完成实验”时，AI 应先询问成员编号，不能凭当前分支猜身份。

| 成员 | 唯一开发分支 | 负责文件 | 对这位成员的 AI 的要求 |
| --- | --- | --- | --- |
| 1 · 数据 | [`feature/data`](https://github.com/foucs4488/plant-disease-cnn/tree/feature/data) | `data.py`、`transforms.py` | 核对样本数和类别映射，只增强训练集。保留官方划分，不改原图。 |
| 2 · 模型 | [`feature/model`](https://github.com/foucs4488/plant-disease-cnn/tree/feature/model) | `models/*.py` | 验证两种网络的输出形状与参数量。保留基线，不擅自改训练配置。 |
| 3 · 训练 | [`feature/train`](https://github.com/foucs4488/plant-disease-cnn/tree/feature/train) | `config.py`、`train.py` | 分开保存三组训练记录，只用验证集选模型，不能用测试集调参。 |
| 4 · 评估 | [`feature/test`](https://github.com/foucs4488/plant-disease-cnn/tree/feature/test) | `test.py`、`visualize.py` | 核对 128 条预测与原图的对应关系。报告真实指标，不修改训练逻辑。 |
| 5 · 集成 | [`feature/integration`](https://github.com/foucs4488/plant-disease-cnn/tree/feature/integration) | `main.py`、`experiments.py`、`README.md` 和指定的报告源文件 | 串联接口、复现结果并汇总报告。遇到模块问题交给负责人，不代改、不直接推主干。 |

### 复制给自己的 AI

把下面的成员编号和任务换成自己的。首次下载或切换分支请看[分支操作指南](#五人分支与拉取推送指南)。

> 我是成员【填写 1–5】，本次任务是【填写具体任务】。先读仓库根目录的 AGENTS.md 和 README.md，报告当前分支、应在分支、计划修改的文件和验收方法。若分支不符、已有改动来源不明或需要改别人的文件，先停下并告诉我。只完成本次任务，未经我要求不要提交或推送。

例如，成员 3 的 AI 发现当前是 `feature/test` 时，应提示“当前是成员 4 的评估分支，成员 3 应使用 `feature/train`”，然后停止写入。不要把评估分支上的代码推到训练分支。

这些约定不会改变 GitHub 写权限。若工具不会自动读取 `AGENTS.md`，请把该文件作为上下文提供给它。

## 实验安排

| 组别 | 网络 | 训练时增强 | 重点 |
| --- | --- | --- | --- |
| A 基线 | SimpleCNN | 否 | 交叉熵和 Adam 训练 5–10 轮，记录训练和验证曲线 |
| B 增强 | SimpleCNN | 是 | 与 A 比较，判断增强能否提高验证和测试表现 |
| C 改进 | ImprovedCNN | 与 B 相同 | 与 B 比较训练稳定性、过拟合及各类错分情况 |

固定随机种子、数据划分、轮次、学习率和批大小。仅训练集做随机增强，用验证集选择模型，方案确定后再评估测试集。C 同时改变了通道数和池化方式，不能把变化全部归因于 BatchNorm 或 Dropout。

Task 3 根据前两项结果选一个问题优化。例如角斑病容易被判为健康时，可以减弱裁剪以保留边缘病斑，比较角斑病召回率和其他类别的误判情况。额外的对比与消融可加分。详见[作业清单](ASSIGNMENT.md)。

## 本地准备

使用 Python 3.9 或更高版本，在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
```

图片不随仓库发布。可使用课程包或从 [Beans 数据集](https://huggingface.co/datasets/AI-Lab-Makerere/beans/tree/main/data) 获取官方划分。将 train、validation、test 分别放到 datasets/beans/train、datasets/beans/val、datasets/beans/test。保留类别子目录，禁止重新划分。参见[数据说明](datasets/README.md)。

| 划分 | 角斑病 | 豆锈病 | 健康 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| train | 345 | 348 | 341 | 1034 |
| val | 44 | 45 | 44 | 133 |
| test | 43 | 43 | 42 | 128 |

## 五人分工与验收目标

成员用 1–5 编号，A、B、C 指上面的三组实验。每人提交代码时，在 Pull Request 中附上验证步骤、实际结果和自己负责的报告内容。下方清单供组内验收时勾选。

### 成员 1｜数据加载与增强

负责 `data.py`、`transforms.py`。实现 `build_dataloaders` 和 `build_transforms`，按配置切换基础预处理和随机增强。交付可调用的数据加载器、类别统计表和预处理说明。

- [ ] 训练、验证、测试集分别为 1,034、133、128 张，各类别数量与上表一致，三份数据的 `class_to_idx` 完全相同。
- [ ] 默认首批图像形状为 `[32, 3, 128, 128]`，标签形状为 `[32]`，类别编号为 0–2。
- [ ] 仅训练集打乱顺序。A 组关闭随机增强，B、C 组使用相同增强。重复读取同一验证或测试样本，图像张量和标签一致。

### 成员 2｜模型构建与结构分析

负责 `models/`。实现 `build_model`，按配置选择 SimpleCNN 或 ImprovedCNN。交付两种模型的前向运行结果、参数量和网络结构说明。根据错分分析牵头设计 Task 3 的一项优化，涉及其他模块时与对应成员协作。

- [ ] 用形状为 `[4, 3, 128, 128]` 的输入分别运行两个模型，均输出 `[4, 3]` 的原始分类分数，可直接计算交叉熵。
- [ ] 实测 SimpleCNN 三次池化后的单张特征形状依次为 `16×64×64`、`32×32×32`、`64×16×16`。列出两种模型的参数量，解释 BatchNorm、Dropout 和池化方式的变化。
- [ ] Task 3 写明要解决的问题、对照组、改动和观察指标。与成员 3、4 复测后记录结果，即使没有提升也解释原因。

### 成员 3｜训练与验证

负责 `config.py`、`train.py`。实现损失函数、优化器、单轮训练、通用评估和 `fit`。先用一个批次验证参数更新，再负责 A、B、C 三组正式训练。交付各组配置、训练记录和验证集选出的模型。

- [ ] 基线使用交叉熵和 Adam。三组统一训练 5–10 轮，固定种子、学习率和批大小，记录实际取值。
- [ ] 每组每轮都有训练与验证的损失、准确率，记录条数等于轮次。训练时参数更新，验证时关闭梯度且参数不变。
- [ ] 每组记录参数量、训练秒数和选中轮次。用返回模型重新验证，准确率与该轮记录一致。训练与选模均不读取测试集。

### 成员 4｜测试评估与可视化

负责 `test.py`、`visualize.py`。复用成员 3 的 `evaluate`，在各组模型确定后测试。交付指标表、逐图预测记录、曲线、混淆矩阵和错分分析。

- [ ] 每组输出 Accuracy、Precision、Recall、Macro-F1 和各类指标，注明 Precision、Recall 的平均方式。每组 128 条预测均能对应原图、真实类别、预测类别和置信度。
- [ ] 每组原始计数混淆矩阵为 3×3，行是真实类别，列是预测类别。全部格子之和为 128，对角线之和除以 128 等于 Accuracy。
- [ ] 每组绘制训练与验证的损失、准确率曲线，展示正确及错误样本。结合具体图片和矩阵说明最常见的错分方向，无错分时如实注明。

### 成员 5｜流程集成、复现与报告

负责 `main.py`、`README.md` 和最终报告，按需使用 `experiments.py`。串联设备与种子设置、数据加载、模型构建、训练、测试和绘图。交付运行说明、模型对比表和完整报告。

- [x] 先用一轮训练验证完整流程，再交给成员 3 正式训练。A、B、C 配置和输出分别保存，切换实验不会覆盖已有结果。成员 5 的一轮真实数据冒烟和随后的五组正式运行均已完成，详见[最终报告](REPORT.md)。
- [ ] **组员本人的参与确认仍待完成；独立的自动代理技术复验已完成。** 独立执行代理于 2026-12-30 从官方仓库新克隆，在新虚拟环境按说明安装、复制原始数据并运行 `python main.py --experiments A,B,C --device cpu --threads 16`；A/B/C 的 9 类产物与正式运行逐字节一致，环境、命令、结果和原始记录已归档在[独立复验说明](report_assets/reproduction/README.md)，并汇总于[最终报告](REPORT.md)第 6.5 节。该自动代理不是本项目的人类成员，因此不能代替另一位组员本人确认或签字。
- [x] 对比表逐组列出验证准确率、测试四项指标、参数量和训练时间，与成员 3、4 的公开记录逐项核对。报告覆盖下方提交清单，分别解释 A 与 B、B 与 C 的差异，并汇总 Task 3 的结论。成员 3 的 PR #2 公开训练记录及成员 4 的 PR #4 公开复核评论已与本次正式实跑对照；未公开的原始目录不能审计，数值差异和证据边界据实保留，详见[最终报告](REPORT.md)第 6 节。

### 交接顺序

1. 成员 1、2 分别提供数据批次和模型，成员 3、4 按现有函数签名开发，成员 5 先接通入口。
2. 成员 5 完成一轮试跑后，成员 3 正式训练，成员 4 接收选定模型及训练记录，完成测试和绘图。
3. 成员 2 根据结果提出优化方案，成员 3、4 复测。成员 5 汇总材料并组织复现验收。

## 五人分支与拉取推送指南

先用自己的 GitHub 账号接受协作者邀请。公开仓库可以直接下载，向本仓库推送需要写权限。每人只操作自己的分支，`main` 用于合并通过验收的改动。

### 第一次下载

还没有本地仓库时，只执行一次以下命令。已有仓库的同学直接在项目根目录打开终端，跳过这一步。

```bash
git clone https://github.com/foucs4488/plant-disease-cnn.git
cd plant-disease-cnn
```

### 按成员选择命令

以下命令供组员本人操作。只用自己编号下的两段命令。每条命令逐行执行，分支不符或命令报错时立即停止。第一段在每次开工前执行，首次切换时 Git 会自动跟踪对应的远端分支。若已有未提交的改动，先用 `git status` 确认归属并保存，再切换分支。

第二段在修改和自测后执行。推送前检查 `git branch --show-current` 输出与标题一致，检查 `git diff --cached --stat` 只列出本次要提交的文件，再执行提交和推送。提交说明请按实际改动填写。

#### 成员 1｜数据加载与增强 · `feature/data`

拉取自己的分支

```bash
git fetch origin
git switch feature/data
git branch --show-current
git pull --ff-only origin feature/data
```

提交并推送

```bash
git add -- data.py transforms.py
git diff --cached --stat
git commit -m "完善数据加载与增强"
git push origin feature/data
```

#### 成员 2｜模型构建与优化 · `feature/model`

拉取自己的分支

```bash
git fetch origin
git switch feature/model
git branch --show-current
git pull --ff-only origin feature/model
```

提交并推送

```bash
git add -- models/*.py
git diff --cached --stat
git commit -m "完善模型构建与结构验证"
git push origin feature/model
```

#### 成员 3｜训练与验证 · `feature/train`

拉取自己的分支

```bash
git fetch origin
git switch feature/train
git branch --show-current
git pull --ff-only origin feature/train
```

提交并推送

```bash
git add -- config.py train.py
git diff --cached --stat
git commit -m "完善训练与验证流程"
git push origin feature/train
```

#### 成员 4｜测试评估与可视化 · `feature/test`

拉取自己的分支

```bash
git fetch origin
git switch feature/test
git branch --show-current
git pull --ff-only origin feature/test
```

提交并推送

```bash
git add -- test.py visualize.py
git diff --cached --stat
git commit -m "完善测试指标与绘图"
git push origin feature/test
```

#### 成员 5｜流程集成、复现与报告 · `feature/integration`

拉取自己的分支

```bash
git fetch origin
git switch feature/integration
git branch --show-current
git pull --ff-only origin feature/integration
```

提交并推送（如有独立报告，另用 `git add -- "报告文件路径"` 添加已脱敏的报告源文件）

```bash
git add -- main.py experiments.py README.md
git diff --cached --stat
git commit -m "更新实验入口与复现说明"
git push origin feature/integration
```

### 同步其他成员的成果

上面的 `git pull` 只同步个人分支。其他成员的代码合入 `main` 后，在自己的分支上确认工作区干净，再执行以下命令。

```bash
git branch --show-current
git fetch origin
git merge origin/main
```

如有冲突，先与相关成员确认要保留的内容。解决后提交并重新测试，再执行自己分支的推送命令。推送被拒绝时不要强制推送，先检查协作者权限和远端更新。

### 提交验收

推送不会自动合入主分支。在 GitHub 的 **Pull requests → New pull request** 中，选择 `base: main` 和 `compare: 自己的分支`，检查文件差异后点击 **Create pull request**。按上方三项验收目标附上实测结果，请组员复核后合并。

请勿提交账号信息、原始图片、模型权重或个人环境文件。

## 验收与提交

接口已接通，按上方“运行入口”在**自己的、与队友成果同步后的干净工作树**运行 `python main.py`。每组分别保存配置和结果，程序自动避免覆盖基线；独立复现前请核对分支和暂存的他人文件归属。

- 可复现 Task 1、Task 2 的完整代码或 Notebook。
- 模型对比表，列出验证和测试指标、参数量及训练时间。
- 报告包含背景、数据集、CNN 原理、实验设置、结果分析与结论，附训练和验证损失及准确率曲线、混淆矩阵和错分样本图。说明优化目标和实际效果。
