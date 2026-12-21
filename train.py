"""学生完成训练流程。文档仅提供类别加权损失的示例代码。"""
import torch
import torch.nn as nn

def reference_weighted_loss(device):
    """【文档参考代码】示例权重，不是根据Beans数据验证后的最优值。
    顺序必须对应train_dataset.classes，不得直接假定中文介绍中的类别顺序。
    """
    class_weights = torch.tensor([1.0, 1.3, 1.2]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    return criterion

def build_criterion(config, train_class_counts, device):
    """基线使用交叉熵，直接输入 logits。Task 3 可按实际类别顺序设计加权方案。"""
    raise NotImplementedError("TODO build_criterion")


def build_optimizer_and_scheduler(model, config):
    """返回 (optimizer, scheduler)。基线使用 Adam，未选用调度器时返回 (optimizer, None)。"""
    raise NotImplementedError("TODO build_optimizer_and_scheduler")


def train_one_epoch(model, loader, criterion, optimizer, device):
    """切换到训练模式并更新参数。返回含 loss、accuracy 的字典。"""
    raise NotImplementedError("TODO train_one_epoch")


def evaluate(model, loader, criterion, device):
    """验证与测试共用。使用评估模式，关闭梯度，返回含 loss、accuracy、
    y_true、y_pred、y_prob 的字典，保留样本顺序。"""
    raise NotImplementedError("TODO evaluate")


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    """逐轮调用 train_one_epoch 和 evaluate，记录训练耗时与参数量。
    history 每轮保存 epoch、train_loss、val_loss、train_accuracy、val_accuracy。
    返回含 model、history、val_accuracy、training_seconds、parameters 的字典。
    返回模型与 val_accuracy 应对应同一轮，勿用测试集挑选模型。"""
    raise NotImplementedError("TODO fit")
