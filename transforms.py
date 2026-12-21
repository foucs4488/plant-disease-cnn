"""【文档参考代码】Task 1和Task 2的预处理。仅整理变量名供模块调用。"""
from torchvision import transforms

train_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_tf_aug = transforms.Compose([
    transforms.Resize((144, 144)),
    transforms.RandomResizedCrop(128, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def build_transforms(config):
    """根据 augmentation 选择训练变换，返回 (train_transform, eval_transform)。
    验证和测试共用确定性变换。使用自拟策略时再调用 build_custom_transforms。"""
    raise NotImplementedError("TODO build_transforms")


def build_custom_transforms(config):
    """Task 2 自主优化或 Task 3 增强方向。自行设计组合及强度，返回训练变换。"""
    raise NotImplementedError("TODO build_custom_transforms")
