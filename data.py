"""数据加载：reference_loaders为文档代码的函数封装；正式接口由学生完成。"""
from torchvision import datasets
from torch.utils.data import DataLoader
from transforms import train_tf

def reference_loaders():
    """【文档参考代码】仅将路径调整到本项目datasets/beans下。
    不在模块导入时执行；此示例不承担最终配置化和数据检查。
    """
    train_dataset = datasets.ImageFolder('datasets/beans/train', transform=train_tf)
    val_dataset = datasets.ImageFolder('datasets/beans/val', transform=train_tf)
    test_dataset = datasets.ImageFolder('datasets/beans/test', transform=train_tf)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(train_dataset.classes)
    return train_loader, val_loader, test_loader

def build_dataloaders(config):
    """使用 build_transforms 和 ImageFolder，检查类别编号、样本数及首批形状。
    返回含 train_loader、val_loader、test_loader、classes、class_to_idx、
    train_class_counts 的字典。仅打乱训练集。若自定义 sampler，关闭 shuffle。
    类别频数按训练集的类别编号排列。"""
    raise NotImplementedError("TODO build_dataloaders")


def build_custom_sampler(train_dataset, config):
    """Task 3 采样方向。仅按所选方案实现，返回训练集采样器。"""
    raise NotImplementedError("TODO build_custom_sampler")
