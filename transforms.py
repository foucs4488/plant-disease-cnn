"""Beans 图像预处理。A 组和评估使用固定变换，B、C 组只在训练时增强。"""
from torchvision import transforms


def _pipeline(size, augment):
    """先处理 RGB 图像，再转为 [0, 1] 张量并按 ImageNet 均值和标准差归一化。"""
    if augment:
        # 默认先缩放至 144×144，再随机裁出原面积的 80%–100%。
        enlarged = round(size * 144 / 128)
        steps = [
            transforms.Resize((enlarged, enlarged)),
            transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    else:
        steps = [transforms.Resize((size, size))]

    return transforms.Compose([
        *steps,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# 保留课程示例使用的默认变换。
train_tf = _pipeline(128, False)
train_tf_aug = _pipeline(128, True)
val_tf = _pipeline(128, False)


def build_transforms(config):
    """返回训练变换和验证、测试共用的确定性变换。"""
    size = config.image_size
    if not isinstance(size, int) or size <= 0:
        raise ValueError("image_size 必须为正整数")
    eval_transform = _pipeline(size, False)
    if not config.augmentation:
        return eval_transform, eval_transform
    if config.augmentation_strategy == "custom":
        return build_custom_transforms(config), eval_transform
    if config.augmentation_strategy not in (None, "default"):
        raise ValueError(f"未知增强策略：{config.augmentation_strategy}")
    return _pipeline(size, True), eval_transform


def build_custom_transforms(config):
    """Task 2 自主优化或 Task 3 增强方向。自行设计组合及强度，返回训练变换。"""
    raise NotImplementedError("TODO build_custom_transforms")
