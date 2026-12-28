# 五组正式实验模型对比

生成时间：2026-12-27 15:33:10 中国标准时间。数据来源：本机 2026-12-27 在 `feature/integration` 工作区实际生成的五份 `record.json`。

| 组别 | 模型 | 数据增强 | 类别加权 | 最佳轮次 | 验证 Accuracy | 测试 Accuracy | Precision | Recall | Macro-F1 | 参数量 | 训练时间 (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | simple | 否 | 否 | 6 | 80.45% | 78.12% | 80.15% | 78.09% | 0.7844 | 2,121,251 | 60.52 |
| B | simple | 是 | 否 | 10 | 84.21% | 82.81% | 82.78% | 82.93% | 0.8246 | 2,121,251 | 71.55 |
| C | improved | 是 | 否 | 9 | 77.44% | 75.00% | 75.67% | 74.99% | 0.7518 | 94,083 | 112.74 |
| T3-optimized | optimized | 是 | 否 | 4 | 77.44% | 75.00% | 74.91% | 75.08% | 0.7481 | 61,059 | 91.32 |
| T3-optimized-weighted | optimized | 是 | 是 | 4 | 77.44% | 74.22% | 74.17% | 74.31% | 0.7406 | 61,059 | 84.23 |

指标口径：Accuracy 为总体正确率；Precision、Recall 为三类指标的宏平均（macro）；Macro-F1 为三类 F1 的算术平均。类别顺序为 `angular_leaf_spot`、`bean_rust`、`healthy`。训练时间为 `train.fit` 返回的 `training_seconds`，仅作本机本次运行的参考。

A 单独运行，B/C/T3 两组由随后一条命令运行；五组均使用 CPU、16 线程、seed 42、10 epochs、batch size 32、Adam、learning rate 0.001。未提交、未推送。
