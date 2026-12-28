"""成员 3：训练与验证流程。

约定：
- ``train_one_epoch`` 只更新参数；``evaluate`` 是验证/测试共用的只读评估；
- ``fit`` 只看验证集，保存验证准确率最高一轮的权重，并记录每轮指标；
- 测试集不参与训练、调参或选模，正式测试由成员 4 的 ``test.py`` 完成。
"""
import copy
import csv
import json
import math
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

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
    """返回交叉熵损失。

    默认（A、B、C 三组）为不加权的 ``CrossEntropyLoss``。当 Task 3 的
    ``use_class_weights`` 打开时，按训练集类别频数（索引即类别编号）构造
    ``N / (类别数 * n_c)`` 的反频率权重，类别越少权重越大；权重放在 ``device``
    上。传入的是原始 logits，不需要先做 softmax。
    """
    if not getattr(config, "use_class_weights", False):
        return nn.CrossEntropyLoss()

    if train_class_counts is None:
        raise ValueError("启用类别权重时必须提供 train_class_counts")
    counts = [float(value) for value in train_class_counts]
    if not counts or any(count <= 0 for count in counts):
        raise ValueError(f"train_class_counts 必须为各类别的正样本数，实际为 {counts}")

    total = float(sum(counts))
    class_count = len(counts)
    weights = torch.tensor(
        [total / (class_count * count) for count in counts],
        dtype=torch.float32,
        device=device,
    )
    return nn.CrossEntropyLoss(weight=weights)


def build_optimizer_and_scheduler(model, config):
    """返回 ``(optimizer, scheduler)``；没有选择调度器时 scheduler 为 ``None``。

    基线固定使用 ``Adam``。额外的可选名称仅为 Task 3 的对照实验准备：
    optimizer 支持 Adam / AdamW / SGD（动量 0.9）；scheduler 支持
    CosineAnnealingLR / StepLR / ReduceLROnPlateau。三组正式对比均不启用
    可选调度器，以保持训练口径一致。
    """
    learning_rate = getattr(config, "learning_rate", None)
    if (
        learning_rate is None
        or isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0
    ):
        raise ValueError(f"learning_rate 必须为正数，实际为 {learning_rate!r}")
    learning_rate = float(learning_rate)
    weight_decay = float(getattr(config, "weight_decay", 0.0) or 0.0)
    if weight_decay < 0:
        raise ValueError(f"weight_decay 不能为负数，实际为 {weight_decay!r}")

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("模型没有可训练参数")

    optimizer_name = str(getattr(config, "optimizer_name", "Adam") or "Adam").strip().lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            trainable, lr=learning_rate, momentum=0.9, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器：{getattr(config, 'optimizer_name', None)!r}")

    scheduler_name = getattr(config, "scheduler_name", None)
    if scheduler_name is None or str(scheduler_name).strip() == "":
        return optimizer, None

    scheduler_key = str(scheduler_name).strip().lower()
    epochs = getattr(config, "epochs", None)
    epochs = int(epochs) if epochs is not None else 10
    if scheduler_key in ("cosineannealinglr", "cosine"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs)
        )
    elif scheduler_key == "steplr":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 3), gamma=0.1
        )
    elif scheduler_key in ("reducelronplateau", "plateau"):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
    else:
        raise ValueError(f"不支持的调度器：{scheduler_name!r}")
    return optimizer, scheduler


def train_one_epoch(model, loader, criterion, optimizer, device):
    """切换到训练模式并更新参数。返回含 loss、accuracy 的字典。

    loss 是按样本数加权汇总的数据集平均损失，accuracy 为 0–1 的准确率。
    """
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        batch_loss = float(loss.detach().item())
        if not math.isfinite(batch_loss):
            raise FloatingPointError("训练损失出现 NaN/Inf，已停止本轮训练")
        total_loss += batch_loss * batch_size
        correct += int(logits.detach().argmax(dim=1).eq(labels).sum().item())
        seen += batch_size

    if seen == 0:
        raise ValueError("训练数据加载器为空")
    return {"loss": total_loss / seen, "accuracy": correct / seen}


def evaluate(model, loader, criterion, device):
    """验证与测试共用。切换评估模式、关闭梯度，返回含 loss、accuracy、
    y_true、y_pred、y_prob 的字典，保留样本顺序。

    ``y_true``/``y_pred`` 是类别编号列表，``y_prob`` 是每个样本对各类别的
    softmax 概率（列表的列表）；整个过程不更新参数，也不打乱加载器顺序。
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    y_true = []
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.shape[0]
            batch_loss = float(loss.detach().item())
            if not math.isfinite(batch_loss):
                raise FloatingPointError("评估损失出现 NaN/Inf，请检查模型或数据")
            probabilities = torch.softmax(logits.detach().float(), dim=1)
            predictions = probabilities.argmax(dim=1)

            total_loss += batch_loss * batch_size
            correct += int(predictions.eq(labels).sum().item())
            seen += batch_size
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            y_prob.extend(probabilities.cpu().tolist())

    if seen == 0:
        raise ValueError("评估数据加载器为空")
    return {
        "loss": total_loss / seen,
        "accuracy": correct / seen,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def _synchronize(device):
    """让 CUDA 计时包含已排队但尚未执行完的核函数。"""
    try:
        target = torch.device(device)
        if target.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(target)
    except Exception:
        # 计时不应影响训练；CPU 或不可用的后端无需同步。
        pass


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    """逐轮调用 train_one_epoch 和 evaluate，记录训练耗时与参数量。

    history 每轮保存 epoch、train_loss、val_loss、train_accuracy、val_accuracy。
    返回含 model、history、val_accuracy、training_seconds、parameters 的字典，
    另外返回选中轮次 ``best_epoch`` 和实际完成轮数 ``epochs_run``。

    * epoch 从 1 开始计数，history 的条数等于实际训练轮数；
    * 以验证准确率严格变好作为唯一的选模标准（并列时保留更早一轮），
      最终把模型恢复为该轮的权重，因此返回模型与 ``val_accuracy`` 对应同一轮；
    * 全程不接触测试集。``early_stopping_patience`` 为 None 时跑满
      ``config.epochs``；设为正整数时，验证准确率连续这么多轮未提高就提前停止。
    """
    epochs = getattr(config, "epochs", None)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs 必须为正整数，实际为 {epochs!r}")

    patience = getattr(config, "early_stopping_patience", None)
    if patience is not None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError(f"early_stopping_patience 必须为非负整数或 None，实际为 {patience!r}")
        if patience == 0:
            patience = None

    model.to(device)
    parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    history = []
    best_accuracy = float("-inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0

    _synchronize(device)
    started_at = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        _synchronize(device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_metrics["loss"]),
                "val_loss": float(val_metrics["loss"]),
                "train_accuracy": float(train_metrics["accuracy"]),
                "val_accuracy": float(val_metrics["accuracy"]),
            }
        )

        if float(val_metrics["accuracy"]) > best_accuracy:
            best_accuracy = float(val_metrics["accuracy"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(float(val_metrics["loss"]))
            else:
                scheduler.step()

        if patience is not None and stale_epochs >= patience:
            break

    if best_state is None:  # epochs >= 1 时第一轮必定会保存，仅作防御性检查。
        raise RuntimeError("训练没有产生可用的模型权重")
    model.load_state_dict(best_state)
    model.eval()
    _synchronize(device)
    training_seconds = float(time.perf_counter() - started_at)

    return {
        "model": model,
        "history": history,
        "val_accuracy": float(best_accuracy),
        "training_seconds": training_seconds,
        "parameters": parameters,
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
    }


def save_training_artifacts(run_dir, config, result, experiment=None):
    """把一组训练结果保存到全新的独立目录，返回该目录的 ``Path``。

    写入 ``config.json``（实际超参数）、``history.json`` / ``history.csv``
    （每轮四条曲线数据）、``summary.json``（选中轮次、验证指标、参数量、耗时）
    和 ``best_model.pth``（验证集选出的 state_dict）。目标目录已存在时拒绝写入，
    避免覆盖其他成员或已有实验的结果；不写测试集信息，也不写本机绝对路径。
    """
    output_dir = Path(run_dir)
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    config_dict = asdict(config) if is_dataclass(config) else dict(vars(config))
    history = [dict(row) for row in result["history"]]
    best_epoch = int(result.get("best_epoch", 0))
    best_val_loss = None
    if 1 <= best_epoch <= len(history):
        best_val_loss = float(history[best_epoch - 1]["val_loss"])
    summary = {
        "experiment": experiment,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_accuracy": float(result["val_accuracy"]),
        "val_loss": best_val_loss,
        "parameters": int(result["parameters"]),
        "training_seconds": float(result["training_seconds"]),
    }

    (output_dir / "config.json").write_text(
        json.dumps(config_dict, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if history:
        with open(output_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    state_dict = {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in result["model"].state_dict().items()
    }
    torch.save(state_dict, output_dir / "best_model.pth")
    return output_dir
