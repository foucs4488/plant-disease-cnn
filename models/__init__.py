"""模型工厂：按配置返回对应网络。

约定（与成员 3 的训练流程、成员 4 的评估流程对接）：
- 只返回网络实例，不在这里移动到设备、也不加载权重；设备由训练端处理。
- 返回的是原始 logits，形状 [N, num_classes]，可直接计算交叉熵。
- 三个可选值：simple（Task 1 基线 SimpleCNN）、improved（Task 2 改进
  ImprovedCNN）、optimized（Task 3 轻量化 OptimizedCNN）。
"""
from models.improved_cnn import ImprovedCNN
from models.optimized_cnn import OptimizedCNN
from models.simple_cnn import SimpleCNN


def build_model(config):
    """按 model_name 返回对应网络。SimpleCNN 的参考输入为 128×128。

    model_name 不区分大小写，可选 simple / improved / optimized；
    类别数取 config.num_classes（默认 3）。每次调用返回一个新的未训练实例。
    """
    model_name = getattr(config, "model_name", "simple")
    key = str(model_name).strip().lower()
    num_classes = getattr(config, "num_classes", 3)

    if key == "simple":
        return SimpleCNN(num_classes=num_classes)
    if key == "improved":
        return ImprovedCNN(num_classes=num_classes)
    if key == "optimized":
        return OptimizedCNN(num_classes=num_classes)
    raise ValueError(
        f"未知的 model_name：{model_name!r}，可选值为 simple、improved、optimized"
    )