"""绘图框架；图中要有标题、坐标名称、类别名称及图例。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无图形界面时也能保存图片
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 中文标签的字体回退（Windows 自带微软雅黑）；环境缺少时自动回退，不影响运行
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _prepare_output(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def plot_history(history, output_path):
    """绘制训练/验证损失与准确率曲线并保存为 PNG。

    history 为逐轮记录列表，每条含 epoch、train_loss、val_loss、
    train_accuracy、val_accuracy（见 train.fit 的文档约定）。
    """
    if not history:
        raise ValueError("history 为空，无法绘制曲线")
    keys = ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy")
    missing = [k for k in keys if k not in history[0]]
    if missing:
        raise ValueError(f"history 记录缺少字段：{missing}")

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="训练损失")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="o", label="验证损失")
    axes[0].set_xlabel("轮次")
    axes[0].set_ylabel("损失")
    axes[0].set_title("训练与验证损失曲线")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(epochs, [h["train_accuracy"] for h in history], marker="o", label="训练准确率")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], marker="o", label="验证准确率")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylabel("准确率")
    axes[1].set_title("训练与验证准确率曲线")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    fig.tight_layout()
    out = _prepare_output(output_path)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def plot_confusion_matrix(matrix, class_names, output_path):
    """绘制原始计数混淆矩阵（未归一化）并保存为 PNG。

    行是真实类别、列是预测类别，行列顺序均按 class_names 的类别编号排列。
    标题注明矩阵为原始计数及样本总数，并给出 Accuracy。
    """
    matrix = np.asarray(matrix, dtype=np.int64)
    n = len(class_names)
    if matrix.shape != (n, n):
        raise ValueError(f"混淆矩阵形状 {matrix.shape} 与类别数 {n} 不符")

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if matrix[i, j] > matrix.max() * 0.6 else "black")
    ax.set_xticks(range(n))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    total = int(matrix.sum())
    accuracy = float(matrix.diagonal().sum() / total) if total else 0.0
    ax.set_title(f"混淆矩阵（原始计数，共 {total} 张）\nAccuracy = {accuracy:.4f}")
    fig.colorbar(image, ax=ax, label="样本数")
    fig.tight_layout()
    out = _prepare_output(output_path)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def plot_prediction_examples(predictions, class_names, output_path,
                             correct=False, max_images=9):
    """展示正确（correct=True）或错误（correct=False）预测的样本并保存为 PNG。

    读取 predictions 中 path 指向的原图，标题给出真实类别、预测类别与置信度，
    正确样本标题为绿色、错误样本为红色。最多展示 max_images 张。
    没有符合要求的样本时不生成图片，返回说明文字（如“没有错误样本”）。
    图片无法读取时跳过该样本并在说明中注明。返回本次执行的结果说明。
    """
    selected = [p for p in predictions if (p["pred_index"] == p["true_index"]) == correct]
    kind = "正确" if correct else "错误"
    if not selected:
        message = f"没有{kind}样本，未生成图片。"
        print(message)
        return message

    shown = selected[:max_images]
    loaded = []
    skipped = 0
    for item in shown:
        img = _load_image(item["path"])
        if img is None:
            skipped += 1
            continue
        loaded.append((item, img))
    if not loaded:
        message = f"选出的 {len(shown)} 张{kind}样本图片都无法读取，未生成图片。"
        print(message)
        return message

    cols = 3
    rows = int(np.ceil(len(loaded) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows * cols == 1:
        axes = np.array([[axes]])
    axes = np.atleast_2d(axes)

    for k, (item, img) in enumerate(loaded):
        ax = axes[k // cols, k % cols]
        ax.imshow(img)
        ax.axis("off")
        conf = item.get("confidence")
        conf_text = f"，置信度 {conf:.4f}" if conf is not None else ""
        title = f"真实: {item['true_label']}\n预测: {item['pred_label']}{conf_text}"
        color = "green" if item["pred_index"] == item["true_index"] else "red"
        ax.set_title(title, fontsize=11, color=color)
    for k in range(len(loaded), rows * cols):
        axes[k // cols, k % cols].axis("off")

    fig.tight_layout()
    out = _prepare_output(output_path)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    message = f"已保存 {len(loaded)} 张{kind}样本到 {out}"
    if skipped:
        message += f"，跳过 {skipped} 张无法读取的图片"
    return message


def _load_image(path):
    """读取原图并转为 RGB；文件缺失或损坏时返回 None 并在控制台提示。"""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (OSError, ValueError) as exc:
        print(f"无法读取图片 {path}: {exc}")
        return None
