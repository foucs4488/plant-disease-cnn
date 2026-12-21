"""三组对比实验的统一配置（成员 3）。

默认值是 A 组基线；B、C 组只在网络结构和训练增强上不同，其余训练口径
由 ``get_experiment_configs`` 统一给出，保证比较公平、结果可复现。
"""
from dataclasses import dataclass, replace
from typing import Dict, Optional


# 三组共同使用：10 轮在任务要求的 5–10 轮范围内，Adam + 1e-3 是基线常用值。
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_SEED = 42


@dataclass
class Config:
    data_dir: str = "datasets/beans"
    output_dir: str = "outputs"
    image_size: int = 128
    batch_size: int = 32
    num_classes: int = 3
    model_name: str = "simple"  # simple / improved / optimized
    augmentation: bool = False
    epochs: Optional[int] = DEFAULT_EPOCHS
    learning_rate: Optional[float] = DEFAULT_LEARNING_RATE
    optimizer_name: str = "Adam"
    seed: Optional[int] = DEFAULT_SEED
    device: Optional[str] = None  # None 表示自动选择

    # 以下设置按所选方案使用，None 表示沿用参考行为或关闭该功能。
    augmentation_strategy: Optional[str] = None
    use_batchnorm: Optional[bool] = None
    dropout: Optional[float] = None
    scheduler_name: Optional[str] = None
    early_stopping_patience: Optional[int] = None
    weight_decay: float = 0.0
    use_class_weights: bool = False
    sampler_strategy: Optional[str] = None


def get_experiment_configs() -> Dict[str, Config]:
    """返回 A、B、C 三组独立配置；每次调用都新建对象。

    - A 基线：SimpleCNN，无增强；
    - B 增强：SimpleCNN，训练集增强；
    - C 改进：ImprovedCNN，与 B 相同的训练集增强。

    三组的轮次、学习率、优化器、批大小和随机种子完全一致。
    """
    baseline = Config()
    return {
        "A": replace(baseline, model_name="simple", augmentation=False),
        "B": replace(baseline, model_name="simple", augmentation=True),
        "C": replace(baseline, model_name="improved", augmentation=True),
    }


def get_experiment_config(name: str) -> Config:
    """按组名（A/B/C，忽略大小写）取一份新的配置。"""
    key = str(name).strip().upper()
    configs = get_experiment_configs()
    if key not in configs:
        raise ValueError(f"未知实验组：{name!r}，可选值为 A、B、C")
    return configs[key]
