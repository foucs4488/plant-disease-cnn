# 基于 CNN 的植物叶片病害识别

用 PyTorch 将豆类叶片分为角斑病、豆锈病和健康三类。当前为课程起始框架，已提供 SimpleCNN 和 ImprovedCNN。训练、测试和绘图接口尚待实现，直接运行 main.py 会触发 NotImplementedError。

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

## 建议分工

1. 数据处理（data.py、transforms.py）核对类别映射，统一缩放到 128×128 并归一化。默认首批输入应为 [32, 3, 128, 128]。
2. 模型与训练（models、train.py、config.py）补全模型选择、损失、优化器和训练验证循环。解释 SimpleCNN 三次池化后的形状变化，依次为 16×64×64、32×32×32、64×16×16。
3. 评估与绘图（test.py、visualize.py）输出 Accuracy、Precision、Recall、Macro-F1 和混淆矩阵，注明平均方式，展示正确和错误预测并分析原因。
4. 集成与报告（main.py、experiments.py）串联流程，设置种子和设备，汇总各组结果、参数量和训练时间。可手工整理对比表。

按模块建分支，提交 Pull Request 合并到 main。没有写权限的成员可先 Fork。请勿提交账号信息、原始图片、模型权重或个人环境文件。

## 验收与提交

补齐所需接口，在 config.py 填写轮次和学习率后运行 `python main.py`。每组分别保存配置和结果，避免覆盖基线。

- 可复现 Task 1、Task 2 的完整代码或 Notebook。
- 模型对比表，列出验证和测试指标、参数量及训练时间。
- 报告包含背景、数据集、CNN 原理、实验设置、结果分析与结论，附训练和验证损失及准确率曲线、混淆矩阵和错分样本图。说明优化目标和实际效果。
