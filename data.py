"""加载 Beans 官方划分。直接运行 python data.py 可查看类别统计及首批形状。"""
from collections import Counter
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets

from transforms import build_transforms


def reference_loaders():
    """保留原课程示例的三个加载器返回顺序。"""
    from config import Config

    data = build_dataloaders(Config())
    print(data["classes"])
    return data["train_loader"], data["val_loader"], data["test_loader"]


def _counts(dataset):
    """按 ImageFolder 实际类别编号统计，保证和模型输出顺序一致。"""
    counts = Counter(dataset.targets)
    return [counts[i] for i in range(len(dataset.classes))]


def build_dataloaders(config):
    """按原有目录读取数据，不重新划分、不补样。仅打乱训练集。"""
    root = Path(config.data_dir)
    train_tf, eval_tf = build_transforms(config)
    train = datasets.ImageFolder(root / "train", transform=train_tf)
    val = datasets.ImageFolder(root / "val", transform=eval_tf)
    test = datasets.ImageFolder(root / "test", transform=eval_tf)

    if len(train.classes) != config.num_classes:
        raise ValueError(f"训练集类别 {train.classes} 与 num_classes={config.num_classes} 不符")
    for split, dataset in (("val", val), ("test", test)):
        if dataset.class_to_idx != train.class_to_idx:
            raise ValueError(
                f"{split} 类别映射 {dataset.class_to_idx} 与训练集 {train.class_to_idx} 不一致"
            )

    sampler = None
    if config.sampler_strategy is not None:
        sampler = build_custom_sampler(train, config)

    return {
        "train_loader": DataLoader(train, batch_size=config.batch_size,
                                   shuffle=sampler is None, sampler=sampler),
        "val_loader": DataLoader(val, batch_size=config.batch_size, shuffle=False),
        "test_loader": DataLoader(test, batch_size=config.batch_size, shuffle=False),
        "classes": train.classes,
        "class_to_idx": train.class_to_idx,
        "train_class_counts": _counts(train),
    }


def build_custom_sampler(train_dataset, config):
    """Task 3 采样方向。仅按所选方案实现，返回训练集采样器。"""
    raise NotImplementedError("TODO build_custom_sampler")


def check_data(config):
    """单独验收课程数据，避免正常训练前预读随机批次。"""
    data = build_dataloaders(config)
    print("类别编号", data["class_to_idx"])
    print("split", *data["classes"], "total", sep="\t")
    if data["classes"] != ["angular_leaf_spot", "bean_rust", "healthy"]:
        raise ValueError("请核对 Beans 数据集的三个类别目录名称")
    expected = {"train": [345, 348, 341], "val": [44, 45, 44], "test": [43, 43, 42]}
    for split, expected_counts in expected.items():
        dataset = data[f"{split}_loader"].dataset
        counts = _counts(dataset)
        print(split, *counts, len(dataset), sep="\t")
        if counts != expected_counts:
            raise ValueError(f"{split} 各类数量应为 {expected_counts}，实际为 {counts}，请核对原始目录")

    images, labels = next(iter(data["train_loader"]))
    print("训练首批图像", list(images.shape), "标签", list(labels.shape))
    batch = min(config.batch_size, len(data["train_loader"].dataset))
    if images.shape != (batch, 3, config.image_size, config.image_size) or labels.shape != (batch,):
        raise ValueError("首批图像或标签形状与配置不符")


if __name__ == "__main__":
    from config import Config

    check_data(Config())
