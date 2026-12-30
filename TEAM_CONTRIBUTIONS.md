# 五名成员分工与交付索引（最终版）

> 核对日期：2026-12-30（Asia/Shanghai）。本表以仓库提交、已合并的 Pull Request（PR）和公开复核评论为依据，区分代码作者、测试执行者与成员 5 的集成工作。

## 1. 分工总览

| 成员 | 负责模块 | 唯一开发分支 | 核心交付 | Pull Request / 合并结果 |
| --- | --- | --- | --- | --- |
| 成员 1 · 数据 | `data.py`、`transforms.py` | `feature/data` | Beans 官方划分加载、类别映射、训练集增强与确定性验证 | [PR #1](https://github.com/foucs4488/plant-disease-cnn/pull/1)，提交 `739fd35`，合并提交 `e6e4823`；已合并 |
| 成员 2 · 模型 | `models/` | `feature/model` | 模型工厂、SimpleCNN / ImprovedCNN 说明、Task 3 的轻量化 OptimizedCNN | [PR #3](https://github.com/foucs4488/plant-disease-cnn/pull/3)，提交 `47b4b41`，合并提交 `35f0e61`；已合并 |
| 成员 3 · 训练 | `config.py`、`train.py` | `feature/train` | 损失与优化器、逐轮训练/验证、按验证集选模与产物保存；A/B/C 联调训练记录 | [PR #2](https://github.com/foucs4488/plant-disease-cnn/pull/2)，提交 `73a32d4`，合并提交 `ac9c974`；已合并 |
| 成员 4 · 评估 | `test.py`、`visualize.py` | `feature/test` | 测试指标、128 条逐图预测、混淆矩阵、曲线与错分样本可视化；公开复核记录 | [PR #4](https://github.com/foucs4488/plant-disease-cnn/pull/4)，提交 `eaae82e`，合并提交 `f3b0e62`；已合并 |
| 成员 5 · 集成 | `main.py`、`experiments.py`、`README.md`、报告及报告资源、最终交付文档与源码包 | `feature/integration` | 接通端到端流程、五组正式重跑、对比分析与报告、附件归档、最终排版和打包 | [PR #5](https://github.com/foucs4488/plant-disease-cnn/pull/5)，提交 `6d876cf`（前有集成提交 `2be199c`），合并提交 `c38c179`；已合并。最终交付 [PR #6](https://github.com/foucs4488/plant-disease-cnn/pull/6)，已合入 `main` |

截至 PR #6 合并前，`main` 为 `c38c179d1eed7a4d194aca44f0aff57d6de6e04c`，五条成员分支的原始成果均已通过 PR 合入。成员 5 最终版文档与资源修订由 PR #6 合入 `main`（经用户在本会话明确授权），没有改写其他成员负责的源码。

## 2. 各成员实际交付与验收依据

### 成员 1｜数据加载与增强

- 负责文件：`data.py`、`transforms.py`；提交 `739fd35`，PR #1。
- 实现 `build_dataloaders` 与 `build_transforms`：按官方划分读取 Beans，类别映射为角斑病 `0`、豆锈病 `1`、健康 `2`。
- PR #1 公开记录：遍历真实 1,295 张 RGB 图片；train/val/test 为 1,034/133/128，三类训练样本为 345/348/341；首批图像形状 `[32, 3, 128, 128]`、标签形状 `[32]`。仅训练集打乱和随机增强，验证/测试使用固定变换。
- 集成时的接口使用：成员 5 的 `main.py` 调用数据加载器与变换，未改动成员 1 的源码。

### 成员 2｜模型构建与 Task 3 结构

- 负责目录：`models/`；提交 `47b4b41`，PR #3。该提交实现 `models/__init__.py` 的 `build_model` 与 `models/optimized_cnn.py` 的 OptimizedCNN，保留 SimpleCNN、ImprovedCNN 参考实现。
- PR #3 公开记录：三种结构对 `[4, 3, 128, 128]` 输入均返回 `[4, 3]` logits；参数量分别为 SimpleCNN 2,121,251、ImprovedCNN 94,083、OptimizedCNN 61,059。
- Task 3 方向：在 B 的增强设置下压缩参数量。OptimizedCNN 采用窄通道卷积、额外一层 64→64 卷积、全局平均池化与较小分类头；加权消融复用训练模块已有的类别权重接口。
- 结构边界：`models/optimized_cnn.py` 的顶部注释与实际前向层数表述不一致，报告按实际执行的四个 `Conv2d` 说明，成员 5 未改该源码。

### 成员 3｜训练、验证与公开训练记录

- 负责文件：`config.py`、`train.py`；提交 `73a32d4`，PR #2。
- 实现 A/B/C 配置（epochs=10、Adam、学习率 0.001、批大小 32、seed=42）、交叉熵/可选类别权重、优化器构造、逐轮训练与只读验证、按验证集准确率选模并恢复最佳权重、产物保存。
- PR #2 公开的是成员 3 本机的 A/B/C 联调训练记录：最佳轮次 6/9/9，验证 Accuracy 78.95%/81.20%/77.44%，训练秒数 131.0/152.5/234.4。该 PR 明确说明当时 `main.run_experiment` 尚未由成员 5 接通，因此训练是直接实例化当时已有的参考网络完成的，不是对最终 `python main.py` 的复现。
- 成员 5 后来接通入口并重新真实运行五组；成员 3 记录作为另一条训练结果保留对照，见 [`REPORT.md`](REPORT.md) 第 6.2 节，不替换成员 5 正式产物。

### 成员 4｜测试、可视化与公开复核

- 负责文件：`test.py`、`visualize.py`；提交 `eaae82e`，PR #4。
- 实现测试指标与原始计数矩阵、128 条逐图预测 CSV（含置信度）、训练曲线/混淆矩阵/正确与错误样本拼图。
- PR #4 正文最初只声明真实数据上的单批训练与评估接口自检，明确没有重新完整训练。随后成员 4 于 2026-12-30 在 [PR #4 公开评论](https://github.com/foucs4488/plant-disease-cnn/pull/4#issuecomment-8214465945) 报告使用成员 3 选定模型、基于 `feature/train@73a32d4` 与 `feature/test@eaae82e` 联调产出的三组正式结果，并用 `compute_metrics` 独立重算指标；A/B/C 测试 Accuracy 为 77.34%/84.38%/75.00%，并给出各类指标、完整矩阵与错分解释。
- 该评论是已归档的公开队友复核证据，但对应的权重、逐轮历史与逐图原始目录仍未提交；Task 3 的成员 4 复测也在评论中列为待办。因此报告把它作为队友独立评估记录，并用成员 5 的可审计正式产物交叉对照，见 [`REPORT.md`](REPORT.md) 第 6.3 节。

### 成员 5｜集成、最终实验与交付

- 负责文件：`main.py`、`experiments.py`、`README.md`、`REPORT.md`、`report_assets/`、最终报告文件与源码压缩包。
- 集成阶段提交 `2be199c` 接通端到端流程，在真实 Beans 数据上完成 A、B、C、T3-optimized、T3-optimized-weighted 五组正式运行，产出模型对比表、20 张图、5 份逐图预测及分析报告；该提交是集成提交，底层队友模块源码仍保留各自的分支提交，不是把队友代码改写为成员 5 原创。
- `6d876cf`（PR #5）把报告实际引用的 27 个附件整理入 `report_assets/` 并修复相对引用；成员 5 在最终版继续更新过时验收状态、补入队友公开记录、整理本分工索引，并真实执行 A/B/C 的独立干净副本复验。
- 最终版新增 [`report_assets/reproduction/`](report_assets/reproduction/README.md)：保存独立执行代理的原始环境/命令/日志、三组精确指标及纯文本产物、与正式产物的逐字节同哈希清单和 SHA-256 清单。A/B/C 每组 9 个结果产物（含权重、历史、预测与图）完全一致；该代理不是人类组员，组员本人确认仍单独标注。
- 最终版新增 [`final_report/`](final_report/README.md)：`build_report.py` 从 `REPORT.md` 生成带封面/目录/打印分页的 HTML；24 页 PDF、最终源码压缩包和校验和在仓库外 `plant-disease-cnn-final-delivery/` 统一交付，不把构建缓存、数据、权重或虚拟环境打入源码包。
- PR #5 已由组员于 2026-12-30 合并到 `main`；成员 5 未直接向 `main` 推送。上述最终版修订提交到 `feature/integration` 并通过最终交付 PR #6 合并；该次合并经用户在本会话明确授权，仍保留提交与 PR 记录供复核。

## 3. 验收证据在哪里看

1. [`REPORT.md`](REPORT.md)：完整实验设计、五组结果、曲线与矩阵、错分分析、可复现性边界和最终验收状态；直接由 Markdown 查看。
2. [`report_assets/README.md`](report_assets/README.md)：报告静态附件的来源、清单和完整性核验。
3. [`report_assets/tables/model_comparison_20261227-153310.md`](report_assets/tables/model_comparison_20261227-153310.md)：成员 5 正式五组的机器可读结果所对应的对比表。
4. GitHub 的 PR #1–#6：各成员的原始提交、说明和成员 4 的公开复核评论；成员 5 本轮最终交付由 [PR #6](https://github.com/foucs4488/plant-disease-cnn/pull/6) 记录。PR 可以在公开仓库中查看；本交付不把联网页面当作离线阅读的依赖。
5. [`final_report/plant_disease_cnn_final_report.html`](final_report/plant_disease_cnn_final_report.html)：由 `REPORT.md` 直接生成的最终排版浏览器版；打印校验后的 24 页 PDF、最终源码压缩包及 SHA-256 存放于仓库外 `plant-disease-cnn-final-delivery/`，不把 PDF/ZIP 二进制混入源码提交。
