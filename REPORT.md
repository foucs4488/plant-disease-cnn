# 基于卷积神经网络的植物叶片病害识别

**最终实验报告｜成员 5 集成、对比实验与错分分析**

- 项目：`plant-disease-cnn`；交付分支：`feature/integration`
- 版本：最终版，2026-12-30（Asia/Shanghai）；五组正式运行日期：2026-12-27
- 合并状态：成员 5 的集成与附件归档已通过 [PR #5](https://github.com/foucs4488/plant-disease-cnn/pull/5) 合入 `main`（`c38c179`）；成员 1–4 的 PR #1–#4 也均已合并。本最终版在成员 5 的 `feature/integration` 分支继续修订，未直接向 `main` 推送
- 可复现性：成员 4 的独立测试复核已公开归档于 [PR #4 评论](https://github.com/foucs4488/plant-disease-cnn/pull/4#issuecomment-8214465945)；最终版另补入在全新克隆、全新虚拟环境中真实重跑 A/B/C 的独立复验结果，见 6.5
- 数据与代码：使用同步后的真实 Beans 数据和队友已合入的模块；未改写其他成员负责的模块源码
- 原始报告附件：[`report_assets/`](report_assets/README.md) 收录初版报告引用的 20 张 PNG、5 份 CSV、1 份 JSON 和 1 份 Markdown，共 27 个文件；克隆仓库后即可离线查看。最终版另在 [`report_assets/reproduction/`](report_assets/reproduction/README.md) 保存可审计的复验记录
- 五名成员的分工、分支、提交与公开验收依据：[`TEAM_CONTRIBUTIONS.md`](TEAM_CONTRIBUTIONS.md)

## 摘要

本文将成员 1 的数据加载与增强、成员 2 的模型、成员 3 的训练与验证、成员 4 的测试评估与可视化接通为一条可复跑的流程，并在真实数据上完成五组正式实验。全部实验固定随机种子 42、10 个 epoch、批大小 32、Adam 初始学习率 0.001、CPU 16 线程；仅用验证集选择最佳轮次，重新载入模型后才在 128 张测试图片上评估。

主要结论如下。

1. **B（SimpleCNN + 增强）是本次实验中验证和测试表现最好的方案**：验证 Accuracy 84.21%，测试 Accuracy 82.81%，Macro-F1 0.8246。相比无增强的 A，测试 Accuracy 提高 4.69 个百分点，Macro-F1 提高 0.0403。
2. **C 的测试 Accuracy 为 75.00%，低于 B 的 82.81%**。C 的参数量仅为 B 的 4.44%，但验证和测试表现更弱；C 同时改变了通道宽度、分类头和归一化/正则化，因此不能把差异归因于某一个部件。
3. **Task 3 的 `optimized` 以 61,059 个参数达到与 C 相同的验证 Accuracy 77.44% 和测试 Accuracy 75.00%**，参数比 C 少 35.10%，比 B 少 97.12%；但相对 B 仍损失 7.81 个百分点的测试 Accuracy。它体现了“小幅牺牲精度换取显著轻量化”的取舍，并没有超过 B。
4. **逆频率类别加权的消融没有带来收益**：加权组的测试 Accuracy 为 74.22%，比不加权的 optimized 低 0.78 个百分点；训练集三类样本数几乎相同，加权只让 1 张角斑病测试图从正确变为误判为豆锈病。

B 是本次单机、单一种子、10 轮设置下的首选方案；optimized 是参数量受限时的候选。成员 3、4 的原始训练/测试目录未随仓库提供；成员 3 的 PR #2 训练记录和成员 4 在 PR #4 的公开复核评论作为队友独立记录，与成员 5 的正式重跑对照但不替换正式值。成员 5 的最终版还补充了干净克隆独立复验；各条证据的来源、数值一致程度和边界见第 6、7 节。

## 1. 任务背景与集成范围

豆类叶片病害图像有三类：`angular_leaf_spot`（角斑病，索引 0）、`bean_rust`（豆锈病，索引 1）和 `healthy`（健康，索引 2）。任务要求用卷积神经网络完成三分类，并交付可复现的完整流程、模型对比表和包含曲线、混淆矩阵及错分样本图的报告。

成员 5 只修改了自己负责的 `main.py`、`experiments.py`、`README.md` 和本报告 `REPORT.md`，并只调用队友约定的接口：

| 环节 | 使用接口/文件 | 集成作用 |
| --- | --- | --- |
| 数据 | `data.build_dataloaders`、`transforms.build_transforms` | 保持 1034/133/128 官方划分，只对训练集随机增强 |
| 模型 | `models.build_model` 及 Simple/Improved/OptimizedCNN | 按配置构建网络，记录参数量 |
| 训练 | `train.build_criterion`、`build_optimizer_and_scheduler`、`fit`、`evaluate`、`save_training_artifacts` | 训练、按验证集选模、保存模型和记录 |
| 测试 | `test.evaluate_test` | 重载最佳模型后评估 128 张测试图及逐类指标 |
| 可视化 | `visualize.plot_history`、`plot_confusion_matrix`、`plot_prediction_examples` | 输出曲线、原始计数矩阵、正确/错误样本图 |

`experiments.py` 增加 Task 3 的两个固定配置和汇总工具；`main.py` 负责设备、种子、目录、产物归档及对比表。集成没有改动队友源码；不同组使用独立目录，不覆盖已有输出。

## 2. 数据集

使用 Beans 的官方划分，没有重新划分，也没有把测试图片用于训练、调参或选模。

| 划分 | `angular_leaf_spot` | `bean_rust` | `healthy` | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 训练（train） | 345 | 348 | 341 | 1,034 |
| 验证（val） | 44 | 45 | 44 | 133 |
| 测试（test） | 43 | 43 | 42 | 128 |
| 合计 | 432 | 436 | 427 | 1,295 |

三类真实分布较均衡，但训练集、验证集、测试集较小；测试集中 1 张图片就对应 0.78125 个百分点，比较结果时必须考虑这一粒度。所有图片为 RGB，统一到 128×128，并按 ImageNet 的均值 `[0.485, 0.456, 0.406]`、标准差 `[0.229, 0.224, 0.225]` 归一化。

## 3. CNN 原理与所用模型

### 3.1 原理简述

卷积层用可学习的局部卷积核在图像上滑动，同一卷积核共享权重，因此能以较少参数提取局部纹理、边缘和病斑；多层卷积由低级纹理逐层组合成更抽象的病害特征。ReLU 提供非线性，最大池化降低特征图空间尺寸并保留显著响应，也使表示对小幅位移更稳健。分类头的全连接层把特征映射为三个类别的未归一化分数（logits），交叉熵损失把 softmax 概率与真实标签比较，优化器 Adam 根据梯度的一、二阶矩估计更新参数。

BatchNorm 对中间特征做归一化以稳定优化；Dropout 在训练时随机置零激活以抑制过拟合。全局平均池化（GAP）对每个通道的空间响应取平均，能大幅减少分类头的参数量。本文的 SimpleCNN 使用大尺寸全连接头，ImprovedCNN 改为 GAP 和 Dropout，OptimizedCNN 进一步压缩卷积通道并用单层小分类头。

### 3.2 三种实际网络结构

| 网络 | 主要结构（均输入 3×128×128，输出 3 个 logits） | 参数量 |
| --- | --- | ---: |
| SimpleCNN | 3 个卷积块，通道 16/32/64，每个卷积为 3×3、padding=1，接 ReLU 和 2×2 最大池化；压平为 16,384 维后接 Linear(16384→128)+ReLU+Linear(128→3) | 2,121,251 |
| ImprovedCNN | 3 个卷积块，通道 32/64/128，均接 BatchNorm+ReLU，前两阶段后各接最大池化，第三阶段后接 GAP；再接 Dropout(0.3) 和 Linear(128→3) | 94,083 |
| OptimizedCNN | **4 个卷积层**，通道 16/32/64/64，均接 BatchNorm+ReLU；前三个卷积后各接最大池化，第四个卷积后接 GAP；再接 Dropout(0.2) 和 Linear(64→3) | 61,059 |

网络参数差异的关键是分类头：SimpleCNN 的第一个全连接层就有 2,097,280 个参数，约占其总参数的 98.87%；ImprovedCNN 用 GAP 去掉大矩阵，并用更深、更宽的特征通道取代；OptimizedCNN 则把通道压回 16/32/64、增加一层 64 通道卷积，最后用 64 维 GAP 特征直接分类。

> 结构说明以实际执行的模型代码为准。`models/optimized_cnn.py` 顶部注释写“三层卷积”，但 `features` 实际含四个 `Conv2d`；本报告按前向实际结构统计，未修改成员 2 的源码。

## 4. 实验设计

### 4.1 五组配置

| 组别 | 模型 | 训练增强 | 类别权重 | 比较目的 |
| --- | --- | --- | --- | --- |
| A | SimpleCNN | 关闭 | 不加权 | 无增强基线，观察拟合与泛化 |
| B | SimpleCNN | 开启 | 不加权 | 与 A 比较增强的总体效果 |
| C | ImprovedCNN | 与 B 相同 | 不加权 | 与 B 比较更深但更小的改进网络 |
| T3-optimized | OptimizedCNN | 与 B 相同 | 不加权 | Task 3：保持增强设置，压缩模型显著性参数量 |
| T3-optimized-weighted | OptimizedCNN | 与 B 相同 | 逆频率加权 | 可选消融：加权能否改善类别间漏判 |

“类别权重”只改变交叉熵的权重。加权组使用训练集频数计算 `w_c = N / (K·n_c)`，得到约 `[0.9990, 0.9904, 1.0108]`；因为三类接近均衡，权重都接近 1，这是后文只能观察到很小变化的背景之一。

### 4.2 固定设置与数据增强

- 优化器 Adam，初始学习率 0.001；不启用学习率调度器或早停；权重衰减为 0。批大小 32，每个 epoch 末尾评估验证集，五组均完整训练 10 个 epoch。
- 增强只作用于训练集：先缩放到 144，再随机裁剪 128×128（面积比例 0.8–1.0），水平翻转概率 0.5，并做亮度、对比度、饱和度各 0.2 的 ColorJitter；随后转为张量并归一化。A 直接缩放到 128×128；验证集、测试集不做随机增强。
- 每次实验固定随机种子 42。正式运行统一使用 CPU 的 16 个线程（`--threads 16` 是命令行默认值）；CPU 线程数会改变浮点归约顺序，因此没有把不同线程数的探索运行混入正式表。
- 以**验证集 Accuracy 最高的 epoch**作为选中轮次；并列时保留最早达到的轮次。`best_model.pth` 保存后重新载入新模型，复验验证集 Accuracy 一致，才由成员 4 的 `evaluate_test` 读取测试集一次。测试集没有参与反向传播、超参数调整或最佳轮次选择。

### 4.3 指标口径

- Accuracy = 对角线正确数 ÷ 128；Precision、Recall = 三个类别各自查准率、查全率的简单算术平均（macro）；Macro-F1 = 三个类别 F1 的算术平均。每类指标也单独保存。
- 混淆矩阵为原始样本数，行是真实类别、列是预测类别，顺序固定为角斑病、豆锈病、健康；每个矩阵总和为 128，对角线之和除以 128 等于 Accuracy。
- 训练时间为 `train.fit` 返回的 `training_seconds`。它是本机单次运行记录，包含数据增强带来的开销，受 CPU、系统负载等影响，不宜跨机器精确比较。

## 5. 实验结果与分析

### 5.1 模型对比总表

以下全部为本机 16 线程正式运行的实际值，来源是本地 `outputs/` 下五个正式目录的 `record.json`；随仓库发布的报告表格和图表副本位于 [`report_assets/`](report_assets/README.md)，不是成员 3 或成员 4 旧数值的抄录。

| 组别 | 模型 | 数据增强 | 类别加权 | 最佳轮次 | 验证 Accuracy | 测试 Accuracy | Precision | Recall | Macro-F1 | 参数量 | 训练时间 (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | SimpleCNN | 否 | 否 | 6 | 80.45% | 78.12% | 80.15% | 78.09% | 0.7844 | 2,121,251 | 60.52 |
| **B** | SimpleCNN | 是 | 否 | **10** | **84.21%** | **82.81%** | **82.78%** | **82.93%** | **0.8246** | 2,121,251 | 71.55 |
| C | ImprovedCNN | 是 | 否 | 9 | 77.44% | 75.00% | 75.67% | 74.99% | 0.7518 | 94,083 | 112.74 |
| T3-optimized | OptimizedCNN | 是 | 否 | 4 | 77.44% | 75.00% | 74.91% | 75.08% | 0.7481 | 61,059 | 91.32 |
| T3-optimized-weighted | OptimizedCNN | 是 | 是 | 4 | 77.44% | 74.22% | 74.17% | 74.31% | 0.7406 | 61,059 | 84.23 |

同一份机器可读对比另存为 [`report_assets/tables/model_comparison_20261227-153310.json`](report_assets/tables/model_comparison_20261227-153310.json) 和 [`report_assets/tables/model_comparison_20261227-153310.md`](report_assets/tables/model_comparison_20261227-153310.md)。百分比在总表中保留两位小数，精确浮点值保留在本地正式运行的 `record.json` 与 `test_metrics.json`。

为观察拟合与泛化，补充选中轮次和结束轮次的准确率、验证损失：

| 组别 | 最佳轮次 | 选中轮次验证损失 | 选中轮次训练 Accuracy | 选中轮次验证 Accuracy | 训练−验证（百分点） | 第 10 轮训练 Accuracy | 第 10 轮验证 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6 | 0.635675 | 84.33% | 80.45% | +3.88 | 95.26% | 77.44% |
| B | 10 | 0.472509 | 80.08% | 84.21% | −4.13 | 80.08% | 84.21% |
| C | 9 | 0.580934 | 73.21% | 77.44% | −4.23 | 74.95% | 67.67% |
| T3-optimized | 4 | 0.652735 | 70.21% | 77.44% | −7.23 | 73.79% | 71.43% |
| T3-optimized-weighted | 4 | 0.657525 | 69.92% | 77.44% | −7.52 | 73.89% | 70.68% |

训练 Accuracy 是在随机增强后的训练批次上统计，验证集完全确定，因此“训练−验证”只作拟合状态的描述，不是严格的泛化误差估计。五组测试 Accuracy 均比各自验证 Accuracy 低 1.40–3.22 个百分点，符合“验证用于选模、测试独立估计”的预期；验证集与测试集仅差 5 张图，这种差距本身也不大。

### 5.2 训练与验证曲线

图中左侧为训练/验证损失，右侧为训练/验证准确率；每个点是一个 epoch 的实测值。

**A：无增强 SimpleCNN**

![A组训练与验证曲线](report_assets/figures/A/training_curves.png)

A 的训练 Accuracy 从 53.97% 持续上升到 95.26%，训练损失不断下降；验证 Accuracy 在第 6 轮达到最高 80.45% 后回落，第 9–10 轮验证损失也上升到约 0.75，而训练损失继续降到约 0.14。这是明显的过拟合信号：模型越来越会拟合训练样本，但泛化没有同步改善，因此按验证集只保留第 6 轮的模型。

**B：SimpleCNN + 数据增强**

![B组训练与验证曲线](report_assets/figures/B/training_curves.png)

B 的训练和验证损失都总体下降，验证 Accuracy 虽有波动，却从第 1 轮的 62.41% 上升到第 10 轮的 84.21%，选中轮次就是最后一轮。第 10 轮训练 Accuracy 80.08% 甚至低于验证 Accuracy，说明在本轮设置中增强和 Dropout 带来的正则化使训练任务更难，不能简单说模型已经严重过拟合。曲线仍在改善，但 10 轮是预先固定上限，本报告不把“训练更久一定更好”当成已验证结论。

**C：ImprovedCNN + 数据增强**

![C组训练与验证曲线](report_assets/figures/C/training_curves.png)

C 的损失总体下降较慢，训练 Accuracy 到第 10 轮只有 74.95%。验证 Accuracy 起伏明显，第 9 轮达到最高 77.44%，随后第 10 轮降至 67.67%，验证损失由约 0.58 升至约 0.67。它没有出现 A 那种训练 Accuracy 95% 的过拟合形态，更像是在当前 10 轮、0.001 学习率下优化不足和验证波动并存；因此选中第 9 轮，而不是最后一轮。

**T3-optimized：轻量化 OptimizedCNN + 数据增强**

![T3-optimized训练与验证曲线](report_assets/figures/T3-optimized/training_curves.png)

optimized 在第 4 轮达到验证最高 77.44%，而后验证 Accuracy 在 65.41%–75.94% 间波动，第 10 轮为 71.43%。验证损失在第 4 轮为 0.652735，后续有更低值但 Accuracy 没有超过 77.44%，仍严格按 Accuracy 选第 4 轮。它的训练 Accuracy 较低（选中轮次 70.21%，结束 73.79%），说明这个更小的网络在前 10 轮内尚未充分拟合；更充分的训练可能是后续方向，但未在本次验证。

**T3-optimized-weighted：逆频率类别加权消融**

![T3-optimized-weighted训练与验证曲线](report_assets/figures/T3-optimized-weighted/training_curves.png)

加权组同样在第 4 轮达到最高的 77.44%，选中轮次验证损失 0.657525，结束轮次验证 Accuracy 70.68%。曲线的总体形态与不加权 optimized 接近；加入权重没有带来更好的准确率或更稳定的选择。

### 5.3 各类别指标

表中为测试集各类指标（%）。Precision = 该类预测正确数 ÷ 被预测为该类的样本数；Recall = 该类预测正确数 ÷ 该类真实样本数；F1 为该类 Precision 与 Recall 的调和平均。每类测试支持数固定为角斑病 43、豆锈病 43、健康 42。

| 组别 | 类别 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| A | 角斑病 | 78.57% | 76.74% | 0.7765 |
| A | 豆锈病 | 67.92% | 83.72% | 0.7500 |
| A | 健康 | 93.94% | 73.81% | 0.8267 |
| B | 角斑病 | 78.26% | 83.72% | 0.8090 |
| B | 豆锈病 | 82.86% | 67.44% | 0.7436 |
| B | 健康 | 87.23% | 97.62% | 0.9213 |
| C | 角斑病 | 77.27% | 79.07% | 0.7816 |
| C | 豆锈病 | 65.96% | 72.09% | 0.6889 |
| C | 健康 | 83.78% | 73.81% | 0.7848 |
| T3-optimized | 角斑病 | 80.49% | 76.74% | 0.7857 |
| T3-optimized | 豆锈病 | 69.23% | 62.79% | 0.6585 |
| T3-optimized | 健康 | 75.00% | 85.71% | 0.8000 |
| T3-optimized-weighted | 角斑病 | 80.00% | 74.42% | 0.7711 |
| T3-optimized-weighted | 豆锈病 | 67.50% | 62.79% | 0.6506 |
| T3-optimized-weighted | 健康 | 75.00% | 85.71% | 0.8000 |

总表的 Precision、Recall 是每行各类指标的宏平均。例如 B 的宏观 Recall = (0.837209 + 0.674419 + 0.976190) / 3 ≈ 0.829273；Macro-F1 同样为三类 F1 的算术平均。宏平均给每类相同权重，因此 B 即使整体 Accuracy 最高，豆锈病 Recall 只有 67.44% 的短板也没有被健康类的高召回掩盖。

### 5.4 混淆矩阵与主要错分方向

下表每格按“角斑病 / 豆锈病 / 健康”的预测顺序列出原始计数；图 5-1 至 5-5 为对应的可视化。

| 组别 | 真实角斑病 → 预测各类 | 真实豆锈病 → 预测各类 | 真实健康 → 预测各类 | 对角正确数 |
| --- | --- | --- | --- | ---: |
| A | [33, 10, 0] | [5, 36, 2] | [4, 7, 31] | 100 / 128 |
| B | [36, 5, 2] | [10, 29, 4] | [0, 1, 41] | 106 / 128 |
| C | [34, 8, 1] | [7, 31, 5] | [3, 8, 31] | 96 / 128 |
| T3-optimized | [33, 6, 4] | [8, 27, 8] | [0, 6, 36] | 96 / 128 |
| T3-optimized-weighted | [32, 7, 4] | [8, 27, 8] | [0, 6, 36] | 95 / 128 |

**图 5-1 A 的混淆矩阵**

![A组混淆矩阵](report_assets/figures/A/confusion_matrix.png)

**图 5-2 B 的混淆矩阵**

![B组混淆矩阵](report_assets/figures/B/confusion_matrix.png)

**图 5-3 C 的混淆矩阵**

![C组混淆矩阵](report_assets/figures/C/confusion_matrix.png)

**图 5-4 T3-optimized 的混淆矩阵**

![T3-optimized混淆矩阵](report_assets/figures/T3-optimized/confusion_matrix.png)

**图 5-5 T3-optimized-weighted 的混淆矩阵**

![T3-optimized-weighted混淆矩阵](report_assets/figures/T3-optimized-weighted/confusion_matrix.png)

逐组观察：

- **A**：28 张错分。角斑病被判成豆锈病 10 张，是最大误判方向；健康被判成豆锈病 7 张、豆锈病被判成角斑病 5 张。豆锈病预测数为 53（真实 43），Recall 较高但 Precision 只有 67.92%，表现为“宁可多报锈病”；健康 Recall 只有 73.81%。矩阵没有角斑病→健康错误。
- **B**：22 张错分，比 A 少 6 张。健康类 42 张中 41 张正确，Recall 97.62%；角斑病正确 36/43，较 A 多 3 张。豆锈病只有 29/43 正确，14 张漏判（10 张判成角斑病、4 张判成健康），Recall 67.44%，是 B 最弱的类别；同时它把 10 张真实角斑病判成豆锈病。B 的总体提升不是每一类都同向提升，而是健康类与角斑病召回改善大于豆锈病召回的下降。
- **C**：32 张错分。角斑病被判成豆锈病 8 张、健康被判成豆锈病 8 张，是最多的两个方向；豆锈病被判成角斑病 7 张。与 B 相比，健康 Recall 由 97.62% 降至 73.81%，是 Accuracy 下降的主要来源之一；豆锈病 Recall 反而由 67.44% 升至 72.09%，但 Precision 只有 65.96%，豆锈病仍是最弱类别（F1 0.6889）。
- **T3-optimized**：32 张错分。豆锈病 43 张中有 16 张漏判，8 张判成角斑病、8 张判成健康，Recall 62.79% 为五组中最低；健康类 42 张中 36 张正确，Recall 85.71%，但有 6 张被错判成豆锈病。与 C 的总体 Accuracy 同为 96/128，但错误在类别之间更不均衡，所以 Macro-F1 略低（0.7481 对 0.7518）。
- **T3-optimized-weighted**：33 张错分，比不加权多 1 张。与不加权的矩阵逐格比较，唯一变化是第一行：真实角斑病从 `[33, 6, 4]` 变成 `[32, 7, 4]`，即 1 张原本正确的角斑病被改判为豆锈病。豆锈病的 27/43 正确、8 张判角斑病、8 张判健康完全不变，健康类也完全不变。因此加权并没有提高表现最弱的豆锈病召回，反而降低了角斑病召回与总体 Accuracy。

### 5.5 正确与错误样本

**B 组正确样本示例（预测表顺序前 9 张）**

![B组正确样本](report_assets/figures/B/correct_predictions.png)

**B 组错分样本示例（预测表顺序前 9 张）**

![B组错误样本](report_assets/figures/B/wrong_predictions.png)

成员 4 的拼图函数按预测表原始顺序左右展开，绿色标题为正确、红色标题为错误；不是按置信度排序。B 的正确拼图前 9 张恰好都是角斑病，置信度约 0.72–0.997，显示清晰病斑可被高置信度识别，但它们不代表总体正确样本的类别比例。所有组全部 128 条预测均保存在各自的 `predictions.csv`，每条含相对路径、真实/预测标签、类别索引与预测类别置信度。

从 B 的红色错分图可以看到两类典型困难：

1. 前 9 张错分里有 7 张真实为角斑病。部分叶片只有细小、分散的褐色/紫褐色斑点，外观接近 Early 阶段的锈病；例如 `angular_leaf_spot_test.0.jpg`（真实角斑病）被判为豆锈病，置信度 0.7609；`angular_leaf_spot_test.20.jpg` 被判为豆锈病，置信度 0.6414。还有病斑不明显或对比度低、接近健康的图，如 `angular_leaf_spot_test.33.jpg` 被预测为健康，置信度 0.7820。病斑形态与颜色分布存在重叠，单看一张图并非总能可靠区分。
2. 错分图最后一行出现两张偏黄的豆锈病叶片被判成角斑病（置信度 0.8590、0.7501）。黄色、强光、阴影、背景土壤和鳞片状小病斑可能使类别信号混杂；这是一项基于样例的定性观察，未做显著性归因实验，不能当作因果结论。9 张示例只是前 9 条错分，不一定包含置信度最高的错误。完整 CSV 中 B 还有 `bean_rust_test.28.jpg` 以 0.9168 被判为健康、`bean_rust_test.36.jpg` 以 0.8689 被判为角斑病等高置信度错误，说明 softmax 置信度并非校准良好的正确率保证。

其余四组的同规格拼图如下（全部为真实本地产物）：

| 组别 | 正确样本图 | 错误样本图 | 错分数 |
| --- | --- | --- | ---: |
| A | [correct_predictions.png](report_assets/figures/A/correct_predictions.png) | [wrong_predictions.png](report_assets/figures/A/wrong_predictions.png) | 28 |
| B | [correct_predictions.png](report_assets/figures/B/correct_predictions.png) | [wrong_predictions.png](report_assets/figures/B/wrong_predictions.png) | 22 |
| C | [correct_predictions.png](report_assets/figures/C/correct_predictions.png) | [wrong_predictions.png](report_assets/figures/C/wrong_predictions.png) | 32 |
| T3-optimized | [correct_predictions.png](report_assets/figures/T3-optimized/correct_predictions.png) | [wrong_predictions.png](report_assets/figures/T3-optimized/wrong_predictions.png) | 32 |
| T3-optimized-weighted | [correct_predictions.png](report_assets/figures/T3-optimized-weighted/correct_predictions.png) | [wrong_predictions.png](report_assets/figures/T3-optimized-weighted/wrong_predictions.png) | 33 |

### 5.6 分项比较与解释

**A 与 B：增强提升了整体泛化，但类别召回有取舍。** 两组均为相同的 SimpleCNN、2,121,251 个参数、相同优化器、学习率、批大小、种子和 10 轮预算，唯一设计差异是训练时是否使用随机增强。B 的验证 Accuracy 比 A 高 3.76 个百分点，测试 Accuracy 高 4.69 个百分点（106 对 100 张正确），Precision、Recall、Macro-F1 分别高 2.64、4.84、0.0403。A 的训练准确率到 95.26% 而验证回落，B 的训练和验证损失同步下降，说明本实验中增强明显缓解了过拟合迹象。另一方面，B 的豆锈病 Recall 从 83.72% 降到 67.44%，而健康类从 73.81% 升到 97.62%；增强不是对每类均匀增益。一种合理但尚未单独验证的解释是强随机裁剪/颜色扰动会改变小病斑的局部外观；要确认原因需做增强强度或逐项增强消融，本报告不把猜测当作既成事实。

**B 与 C：更深、更小的 ImprovedCNN 没有胜过增强基线。** C 的参数量为 94,083，仅为 B 的约 4.44%（减少 95.56%），但验证 Accuracy 低 6.77 个百分点，测试 Accuracy 低 7.81 个百分点（96 对 106 张正确），Macro-F1 低约 0.0729；C 的训练 `training_seconds` 为 112.74 s，也高于 B 的 71.55 s。C 训练准确率较低、验证曲线波动大，提示其在该优化设置下容量利用/优化不足，验证损失也没有持续下降。C 相对于 B 同时改变了通道数（32/64/128）、池化方式（GAP）、分类头、BatchNorm 和 Dropout，因此不能把降低归因于“更深不好”或“BatchNorm 不好”等单一因素；也可能与只训练 10 轮、单一种子有关。参数更少不等于训练更快或更准。

**Task 3 的优化目标与实际效果。** 目标是在前两项对比后寻找更轻量的部署候选：以 B/C 的增强和训练预算不变为前提，采用 `optimized` 结构，把参数从 SimpleCNN 的 2.12 M 压到 61,059。实际结果：

- 相对 C：测试 Accuracy 同为 75.00%（均 96/128），验证 Accuracy 同为 77.44%，Macro-F1 0.7481 比 0.7518 低约 0.0037；参数量从 94,083 降到 61,059，减少 35.10%（保留约 64.90%），本机训练时间从 112.74 s 降到 91.32 s，约少 19.0%。也就是说，它以略低的宏平均 F1 换来了与 C 相同的总体准确率，同时模型显著更小、本次实测训练更快。
- 相对 B：参数量仅为 B 的 2.88%，但测试 Accuracy 低 7.81 个百分点，Macro-F1 低约 0.0766，训练时间反而比 B 的 71.55 s 多约 19.77 s（27.6%）。参数少不等于比所有基线都快：optimized 有四层卷积/BatchNorm，而 SimpleCNN 的卷积更浅、只是分类头参数巨大；本次没有做部署推理延迟基准，不能声称它在所有场景更快。
- 类别加权：在 optimized 基础上只改变 `use_class_weights`，测试正确数从 96 降到 95，Accuracy 低 0.78 个百分点，Macro-F1 低约 0.0075。变化只在一张角斑病图，原因是训练集近均匀时逆频率权重接近 1，此消融在本次数据上缺乏增益，不能据此推荐对豆锈病加权。

## 6. 可复现性、独立复验与队友记录对照

### 6.1 实际复跑与集成自检

正式运行命令（仓库根目录）：

```powershell
.\.venv\Scripts\python.exe main.py --experiments A --threads 16
.\.venv\Scripts\python.exe main.py --experiments B,C,T3-optimized,T3-optimized-weighted
```

第二条命令的默认线程也是 16；两次实际以 CPU、torch 2.16.0+cpu 完成。正式环境记录：Python 3.11.9、torch 2.16.0+cpu、torchvision 0.29.2+cpu、NumPy 2.4.6、scikit-learn 1.9.1、Matplotlib 3.11.2、Pillow 13.0.0，Windows 单机 CPU 16 线程。第一条命令只运行 A；第二条在同一个新进程中依次运行另外四组，每组重新设定随机种子。全部五组 `epochs_run=10`、`seed=42`、`cpu_threads=16`。

- 一 epoch 冒烟曾先用真实数据跑通完整流程（产物为 `A-smoke_...`，不列入正式表），并修复过汇总打印字段导致进程退出码非零的问题；随后正式的 16 线程运行退出码为 0，五组产物齐全。
- 正式自检读取五个目录的 `predictions.csv`、`test_metrics.json`、`record.json`、`history.json` 和 PNG：每组恰 128 条逐图记录、相对图片路径均存在；从 CSV 重算的混淆矩阵、Accuracy、各类 P/R/F1、宏平均与记录一致；对角和分别为 100、106、96、96、95；重新载入后的验证 Accuracy 与选中轮次完全一致；`best_epoch` 确为验证 Accuracy 最早达到最大值的轮次；12 类产物均存在非空且四类图像为有效 PNG。自检日志和脚本仅保存在本地 `outputs/member5_verify.txt`、`outputs/member5_verify.py`，不作为交付源码；报告引用的图表、预测和对比表副本已整理到 `report_assets/`。
- 24 线程的一次 A 探索及一 epoch 冒烟属于工程验证，不混入五组正式比较。正式 A 的本地原始目录是 `outputs/A_20261227-152411`，不要与探索目录混淆；报告所用副本在 `report_assets/figures/A/` 和 `report_assets/predictions/A.csv`。

### 6.2 与成员 3 公开记录对照

成员 3 的 [PR #2](https://github.com/foucs4488/plant-disease-cnn/pull/2) 已合并，提交为 `73a32d4`；PR 描述公开了 A/B/C 的验证记录，但其本地训练目录没有随 Git 提交。GitHub 上可追溯的这段公开记录可作为队友的另一条训练结果对照；它不是本报告已审计的逐轮原始日志，也不替换本机正式值。成员 5 重跑的验证结果如下：

| 组别 | 指标 | 成员 3 PR 文字记录 | 本机 16 线程实跑 | 对照说明 |
| --- | --- | ---: | ---: | --- |
| A | 最佳轮次 | 6 | 6 | 一致 |
| A | 验证 Accuracy | 78.95% | 80.45% | 本机高约 1.50 个百分点 |
| A | 选中轮次验证损失 | 0.6301 | 0.635675 | 接近，不完全相同 |
| A | 训练秒数 | 131.0 | 60.52 | 本机约为其 46% |
| B | 最佳轮次 | 9 | 10 | 不同 |
| B | 验证 Accuracy | 81.20% | 84.21% | 本机高约 3.01 个百分点 |
| B | 选中轮次验证损失 | 0.5175 | 0.472509 | 本机低约 0.0450 |
| B | 训练秒数 | 152.5 | 71.55 | 本机约为其 47% |
| C | 最佳轮次 | 9 | 9 | 一致 |
| C | 验证 Accuracy | 77.44% | 77.44% | 一致到显示的两位小数 |
| C | 选中轮次验证损失 | 0.5795 | 0.580934 | 接近，不完全相同 |
| C | 训练秒数 | 234.4 | 112.74 | 本机约为其 48% |

结论是：**流程、类别顺序、验证选模方式和 C 的验证准确率可以复现，但 A/B 的验证轨迹和三个耗时并非逐项数值一致。** 成员 3 的文字记录与本机使用的 torch 版本都标为 2.16.0+cpu、16 线程，但 CPU 型号、操作系统调度、并行库内核、其他系统负载等未必相同；CPU 浮点归约顺序也可能不同。本机 24 线程的 A 探索确实给出了另一条轨迹，说明线程数足以改变具体数值；但线程数不是唯一可能因素，且没有成员 3 的原始逐轮记录可进一步审计，因此不能声称“完全逐位复现”或编造一致。PR #2 还明确说明：当时成员 5 的 `main.run_experiment` 尚未接通，成员 3 是直接实例化参考网络并调用自己的训练函数完成联调训练，所以这组值尤其不能被当作对最终 `python main.py` 的独立验收。报告以本机实际输出作为正式五组值，并把成员 3 的数字标注为队友对照。

成员 3 的 PR 正文只报告训练与验证，并注明正式测试由成员 4 负责；成员 4 随后公开的独立评估记录见 6.3。成员 2 的 PR #3 正文中曾引用 B 测试 84.38%、C 75.00% 的联调参考值，数值与成员 4 公开复核表中的 B、C 相同，但 PR #3 没附原始产物，且成员 2 不负责测试模块，这段引用只能视作对同期队友联调结果的转述。本机重跑实测为 B 82.81%、C 75.00%。因此参考值既不能当作成员 2 独立复现，也不能当作本报告的已审计原始产物；测试部分的正式依据仍是成员 5 的完整 CSV、矩阵和图像。

### 6.3 成员 4 公开复核记录（PR #4 评论）

成员 4 的 [PR #4](https://github.com/foucs4488/plant-disease-cnn/pull/4) 正文最初报告的是真实测试集上的接口与可视化单批自检，并明确说明未重新完整训练；它没有把未训练模型的输出冒充正式结果。**2026-12-30 16:05:59（Asia/Shanghai），成员 4 在 PR #4 发表公开复核评论**（[原评论](https://github.com/foucs4488/plant-disease-cnn/pull/4#issuecomment-8214465945)，GitHub 评论 ID `8214465945`）。评论说明其对象是成员 3 在 `feature/train@73a32d4` 与 `feature/test@eaae82e` 联调产出的三组正式结果；成员 4 用 `test.py` 的 `compute_metrics` 独立重算三组混淆矩阵，报告 Accuracy、宏平均 Precision/Recall、Macro-F1、逐类指标和错分方向与 `sklearn` 一致，并核对矩阵总和为 128、对角和除以 128 等于 Accuracy。该评论已在 GitHub 公开归档，可随仓库线索长期追溯。

成员 4 的原始评估目录 `outputs/eval_eaae82e_...` 仍未随仓库提交，本机没有其权重、逐图 CSV 或压缩包；本报告的 `report_assets/` 是成员 5 重跑产物的报告副本，不是成员 4 的原始目录。因此下表把成员 4 的公开评论作为**已归档的队友独立评估记录**保留，不把它当作本报告已审计的原始逐图日志，也不替换本报告正式实测值。

| 组别 | 成员 4 PR #4 复核：Acc / 宏P / 宏R / Macro-F1 | 本机正式实跑：Acc / 宏P / 宏R / Macro-F1 | 对照说明 |
| --- | --- | --- | --- |
| A | 77.34% / 79.44% / 77.28% / 77.50% | 78.12% / 80.15% / 78.09% / 78.44% | 本机测试 Acc 高 0.78 个百分点（100 对 99 张正确） |
| B | 84.38% / 84.24% / 84.48% / 84.25% | 82.81% / 82.78% / 82.93% / 82.46% | 本机测试 Acc 低 1.57 个百分点（106 对 108 张正确） |
| C | 75.00% / 75.67% / 74.99% / 75.18% | 75.00% / 75.67% / 74.99% / 75.18% | 一致到汇报显示的两位小数 |

成员 4 公开评论中的混淆矩阵（行真实、列预测，类别顺序角斑病/豆锈病/健康）为：A `[[34,9,0],[5,36,2],[6,7,29]]`，B `[[35,7,1],[8,32,3],[1,0,41]]`，C `[[34,8,1],[7,31,5],[3,8,31]]`。本机正式矩阵见 5.4：C 的三行计数与成员 4 评论完全相同，A、B 则有个别样本计数不同。两条团队实跑都显示 B 的总体 Accuracy 最高，但具体正确张数、A/B 的领先幅度和部分逐类指标并不完全相同；由于成员 4 的原始逐图预测没有入库，不能把差异强行归因于某一个因素，也不能声称逐项复现了评论中的 A/B 数字。报告以本机完整产物为准，并保留上述差异供团队验收。

成员 4 评论的“待办”还写明：Task 3 的 OptimizedCNN 复测要等成员 3 训练出 `task3_optimized` 的最佳模型后，再由成员 4 补测。截至本最终版核对，PR #4 只有这一条评论，未看到成员 4 公开的 Task 3 评估结果或原始产物；本报告的两个 optimized 变体是成员 5 的正式实测，不能记在成员 4 名下，也不冒充队友对 Task 3 的独立复测。

### 6.4 验收状态

- [x] 一轮真实数据冒烟、全流程串联与故障排查完成；正式五组均实际完成训练、选模、重载验证、测试、指标保存、曲线/矩阵/样本图输出。
- [x] 每组配置独立保存且未覆盖其他组；A/B/C 超参数一致，T3 固定增强并清晰区分两个变体；验证集选模，测试集只用于最后评估。
- [x] 模型对比表逐组列出验证 Accuracy、测试 Accuracy/Precision/Recall/Macro-F1、参数量和训练时间；报告覆盖背景、数据、CNN 原理、设置、结果、A/B 与 B/C 差异、Task 3、曲线、矩阵、错分样本与限制。
- [x] **独立执行代理的干净副本技术复验已完成。** 2026-12-30 在全新克隆、全新虚拟环境真实重跑 A/B/C；每组 9 个结果产物与正式运行逐字节一致，见 6.5 与[复验证据说明](report_assets/reproduction/README.md)。执行代理不是成员 5 主会话，也不是本项目的人类组员。
- [ ] **组员本人的参与确认尚待完成。** 上述自动复验不能代替另一位成员亲自验收或签字，也不能记作成员 4 的原始复测；请组员按证据说明复核并确认，详见 6.5。

### 6.5 最终版独立副本复验（报告定稿增补）

初版验收清单中的技术复验在 2026-12-30 补做：独立执行代理从官方 GitHub 重新克隆到另一个本地目录，检出 `main`（`c38c179`，PR #5 合并提交），工作树干净；未复用原目录的虚拟环境、包、历史或模型。它在新虚拟环境按 `requirements.txt` 安装依赖，将原始数据原样复制一份作为输入，没有读取成员 5 旧 `outputs/` 或旧报告结果，也未改动原仓库。**它是另一次独立执行的自动代理，不是项目的人类组员，因此这份结果供组员复核，不能代替组员本人确认。**

实际命令如下。新克隆根目录 `outputs/` 下的运行目录依次为 A `A_20261230-164957`、B `B_20261230-165129`、C `C_20261230-165250`。A/B/C 每组完整训练 10 epochs，seed 42、Adam 学习率 0.001、batch size 32、CPU 16 线程，没有减少轮数、改超参数或用测试集选模。运行自 2026-12-30 16:49:48 到 16:54:53（Asia/Shanghai），主流程 304.487 秒，日志退出码 0，未运行 Task 3。

```powershell
.\.venv\Scripts\python.exe main.py --experiments A,B,C --device cpu --threads 16
```

| 组别 | 最佳轮次 | 验证 Accuracy | 验证损失 | 测试 Accuracy | Macro-F1 | 参数量 | 独立计时/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6 | 80.45% | 0.635675 | 78.12% | 0.7844 | 2,121,251 | 87.30 |
| B | 10 | 84.21% | 0.472509 | 82.81% | 0.8246 | 2,121,251 | 78.46 |
| C | 9 | 77.44% | 0.580934 | 75.00% | 0.7518 | 94,083 | 119.00 |

独立执行结束后，成员 5 主会话才把新产物与 2026-12-27 正式产物比较。A/B/C 每组以下 9 个文件的 SHA-256 全部相同：`best_model.pth` 权重、`test_metrics.json`、全部 128 条 `predictions.csv`、10 轮 `history.csv` 与 `history.json`，以及训练曲线、混淆矩阵、正确样本、错误样本 4 张 PNG。因此最佳轮次、验证与测试指标、混淆矩阵原始计数、参数量、训练轨迹、逐图预测、图像和权重都**逐字节复现**，不只是保留两位小数后相同。精确对照见[机器可读同哈希清单](report_assets/reproduction/equivalence_to_formal_run.json)及[复验归档说明](report_assets/reproduction/README.md)。

唯一差别是预期中的运行元数据：新运行显式传 `--device cpu`，`config.json` 的 `device` 从原来的 `null`（自动 CPU）变为 `"cpu"`；`summary.json`/`record.json` 的训练秒数与新时间戳目录路径改变，不涉及任何指标、预测、图像或权重。上表独立计时仅用于复验，正文对照表继续使用原正式运行计时；上表列出核心指标，宏 Precision/Recall 的独立全精度值同样与正式运行精确一致，见证据说明的运行总表。独立运行的权重仍只在新克隆的本机 `outputs/`；报告附件保存其哈希、完整文本记录与同哈希对照，不重复上传权重。环境细节、数据实际读取数 1,034/133/128、命令退出码、逐组精确指标及证据边界均可在该目录审计。

## 7. 结论、局限与建议

### 7.1 结论

1. 当前集成能够用一条命令从真实数据训练、验证、选模、重载、测试并产出可核查的对比表与图像；所有正式数值均来自实际运行。
2. 在固定 10 轮、seed 42、CPU 16 线程的本次实验中，B（SimpleCNN + 增强）综合最优，验证 Accuracy 84.21%、测试 Accuracy 82.81%、Macro-F1 0.8246；A 的无增强基线存在明显过拟合，测试 Accuracy 78.12%。
3. C（ImprovedCNN）参数少但本次表现不及 B（测试 Accuracy 75.00%），且不能把多个同时变化的因素单独归因。B 的主要遗留弱项是豆锈病 Recall 67.44%。
4. Task 3 的 optimized 通过 GAP 小分类头和四层窄卷积，把参数量降到 61,059，测试 Accuracy 75.00% 与 C 相同，相对 C 更轻、本机训练更快，但仍落后 B 7.81 个百分点；逆频率加权未改善结果，不建议在本次近均衡数据上采用该加权设置。

### 7.2 局限

- 只有单一种子、单次正式运行、固定 10 轮；没有多 seed 均值、标准差或置信区间。1295 张的总数据量较小，测试集仅 128 张，1 张等于 0.78 个百分点，几组之间的小差异可能受初始化和采样波动影响，不能声称统计显著或普遍最优。
- 只测 CPU 16 线程，训练时间是单机 wall-clock 的单次记录，受负载影响；没有 GPU 训练或推理延迟/模型体积基准，不能把参数量直接等同于推理速度。C/T3 两组曲线显示最佳轮次较早或验证波动，10 轮预算未必是各架构最佳预算，本报告没有用测试集回头调参。
- B 相对 A 同时只变增强，可较直接地比较增强效果；但 C 和 optimized 的架构变化较多，Task 3 未做学习率、轮数、增强强度或逐模块消融。错分原因（病斑相似、光照、背景等）为结合图像的定性分析，不是显著性检验或因果归因。类别加权只跑了一种逆频率方案和单一种子，结论仅限本次设置。
- 成员的原始训练/测试日志未全部随仓库提供；本报告做了公开成员 3 摘要和成员 4 群内文字汇报的对照，未取得成员 4 的原始评估产物。所有正式数值和图表基于本次真实重跑，没有用模拟数据冒充。最终版已由独立自动执行代理在干净副本完成 A/B/C 技术复验（6.5），但该代理不是人类组员，组员本人参与确认仍待完成；依赖清单未固定版本，复验记录的是实际安装的 CPU 环境，不能保证未来任意新版本组合均保持相同结果。

### 7.3 后续建议

若以准确率为先，保留 B 为交付默认；若要继续提升，应优先改善豆锈病召回并检查角斑病→豆锈病的混淆，可尝试更强的针对性增强（保留病斑形态的裁剪/亮度约束）、多 seed 与更长训练曲线后再决定。若以部署模型大小为约束，optimized 是比 C 更值得继续调参的起点，但需在更长训练、学习率调度和多 seed 下验证其稳定性，再决定是否替代 B。任何后续调整仍应只用验证集选方案、预留测试集最终报告，并在组员本人复核时再次验证干净副本复现。

## 附录：可追溯产物索引

为让其他成员克隆仓库后直接阅读完整报告，本报告引用的全部附件已按用途整理到随 Git 提交的 [`report_assets/`](report_assets/README.md)：`figures/` 存 20 张 PNG，`predictions/` 存 5 份逐图预测 CSV，`tables/` 存模型对比 JSON 与 Markdown。资源目录说明、来源映射和完整清单见 [`report_assets/README.md`](report_assets/README.md)。

| 组别 | 本地原始正式目录（仅本地，未提交） | 训练曲线（仓库内） | 混淆矩阵（仓库内） | 逐图预测（仓库内） |
| --- | --- | --- | --- | --- |
| A | `outputs/A_20261227-152411/` | [曲线](report_assets/figures/A/training_curves.png) | [矩阵](report_assets/figures/A/confusion_matrix.png) | [predictions.csv](report_assets/predictions/A.csv) |
| B | `outputs/B_20261227-152542/` | [曲线](report_assets/figures/B/training_curves.png) | [矩阵](report_assets/figures/B/confusion_matrix.png) | [predictions.csv](report_assets/predictions/B.csv) |
| C | `outputs/C_20261227-152658/` | [曲线](report_assets/figures/C/training_curves.png) | [矩阵](report_assets/figures/C/confusion_matrix.png) | [predictions.csv](report_assets/predictions/C.csv) |
| T3-optimized | `outputs/T3-optimized_20261227-152854/` | [曲线](report_assets/figures/T3-optimized/training_curves.png) | [矩阵](report_assets/figures/T3-optimized/confusion_matrix.png) | [predictions.csv](report_assets/predictions/T3-optimized.csv) |
| T3-optimized-weighted | `outputs/T3-optimized-weighted_20261227-153028/` | [曲线](report_assets/figures/T3-optimized-weighted/training_curves.png) | [矩阵](report_assets/figures/T3-optimized-weighted/confusion_matrix.png) | [predictions.csv](report_assets/predictions/T3-optimized-weighted.csv) |

每个原始正式目录还包含 `config.json`、`history.csv`、`history.json`、`summary.json`、`best_model.pth`、`test_metrics.json`、`record.json` 以及四张 PNG。其中报告引用的 `training_curves.png`、`confusion_matrix.png`、`correct_predictions.png`、`wrong_predictions.png` 已按组别复制到 `report_assets/figures/<组别>/`，清洗后的模型对比副本在 `report_assets/tables/`；权重、原始数据、逐轮历史、本地诊断 `outputs/member5_analysis.txt` 和自检 `outputs/member5_verify.txt` 仍只留在本机，不随仓库发布。

> 可移植性说明：`REPORT.md` 与 `report_assets/` 中的 27 个附件均已纳入 Git，链接是相对仓库根目录的路径；其他成员克隆或下载仓库后无需依赖本机 `outputs/`、`datasets/` 或虚拟环境即可查看全部图表与数据附件。`outputs/` 仍是被忽略的训练再生目录，重新运行 `main.py` 只会在其中创建新目录，不会覆盖随报告提交的资源。本次没有上传模型权重或原始数据集。
