"""由 main.py 调用。复用 train.evaluate，无需额外命令行入口。"""
import csv
from pathlib import Path

import numpy as np
import torch

from train import evaluate


def _to_list(values):
    """把张量或数组统一转为 Python 列表，方便逐项处理。"""
    if torch.is_tensor(values):
        return values.detach().cpu().tolist()
    return np.asarray(values).tolist()


def _dataset_paths(dataset):
    """返回数据集样本路径列表，顺序与数据集样本顺序一致。

    依赖 ImageFolder 风格的 samples/imgs 属性（torchvision 0.17+ 为 samples，
    旧版本为 imgs）。test_loader 不打乱且 evaluate 保留样本顺序时，
    该顺序与 y_true/y_pred/y_prob 逐条对齐。
    """
    samples = getattr(dataset, "samples", None) or getattr(dataset, "imgs", None)
    if samples is None:
        raise ValueError(
            "无法从测试集获取图片路径（需要 ImageFolder 的 samples/imgs 属性）。"
            "若测试集被 Subset 等包装，请传入包装前的数据集。"
        )
    return [str(s[0]) for s in samples]


def compute_metrics(y_true, y_pred, class_names):
    """返回 accuracy、precision、recall、macro_f1、confusion_matrix 和 per_class。

    平均方式：precision 与 recall 均为宏平均（macro），即先计算每个类别的
    precision/recall，再对全部类别取简单平均，不按样本数加权；macro_f1 同理，
    先算各类 F1 再平均。某类别没有任何真实样本或被预测次数为 0 时，
    该类别的相应指标记为 0。

    混淆矩阵为原始计数（未归一化），形状 [类别数, 类别数]，
    行是真实类别、列是预测类别，行列顺序均按 class_names 的类别编号排列。
    """
    y_true = _to_list(y_true)
    y_pred = _to_list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true 与 y_pred 长度不一致：{len(y_true)} vs {len(y_pred)}")
    if not y_true:
        raise ValueError("y_true 为空，无法计算指标")
    num_classes = len(class_names)

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        t, p = int(t), int(p)
        if not (0 <= t < num_classes and 0 <= p < num_classes):
            raise ValueError(f"类别编号越界：true={t}, pred={p}，应在 0..{num_classes - 1} 内")
        matrix[t, p] += 1

    total = int(matrix.sum())
    accuracy = float(matrix.diagonal().sum() / total)

    per_class = []
    for i, name in enumerate(class_names):
        tp = int(matrix[i, i])
        true_count = int(matrix[i].sum())
        pred_count = int(matrix[:, i].sum())
        precision = tp / pred_count if pred_count else 0.0
        recall = tp / true_count if true_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": name,
                "index": i,
                "true_count": true_count,
                "pred_count": pred_count,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    return {
        "accuracy": accuracy,
        "precision": float(np.mean([c["precision"] for c in per_class])),
        "recall": float(np.mean([c["recall"] for c in per_class])),
        "macro_f1": float(np.mean([c["f1"] for c in per_class])),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "num_samples": total,
    }


def evaluate_test(model, test_loader, criterion, device, class_names):
    """调用 evaluate 和 compute_metrics，返回 (metrics, predictions)。

    predictions 为逐图预测记录列表，每条含 path、true_label、pred_label、
    true_index、pred_index、confidence，顺序与测试集图片顺序一致，
    供 visualize.py 绘图和逐图核对使用。

    要求：test_loader 的 shuffle=False，且 train.evaluate 保留样本顺序
    （y_true、y_pred、y_prob 按输入批次顺序排列）。
    约定 y_prob 为 softmax 后的类别概率，confidence 取预测类别的概率。
    """
    result = evaluate(model, test_loader, criterion, device)
    if not isinstance(result, dict):
        raise ValueError(
            f"train.evaluate 应返回字典，实际为 {type(result).__name__}；"
            "请核对 train.evaluate 的实现"
        )
    missing = [k for k in ("y_true", "y_pred", "y_prob") if k not in result]
    if missing:
        raise ValueError(f"train.evaluate 的返回值缺少字段：{missing}")

    y_true = _to_list(result["y_true"])
    y_pred = _to_list(result["y_pred"])
    y_prob = result["y_prob"]
    if torch.is_tensor(y_prob):
        y_prob = y_prob.detach().cpu().numpy()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    if y_prob.ndim != 2 or y_prob.shape[0] != n or y_prob.shape[1] != len(class_names):
        raise ValueError(
            f"y_prob 形状 {y_prob.shape} 与预测数 {n}、类别数 {len(class_names)} 不符，"
            "应为 [样本数, 类别数]"
        )

    paths = _dataset_paths(test_loader.dataset)
    if len(paths) != n:
        raise ValueError(
            f"测试集图片数 {len(paths)} 与预测数 {n} 不一致，"
            "请确认 test_loader 的 shuffle=False 且 evaluate 保留样本顺序"
        )

    confidences = [float(y_prob[i, int(y_pred[i])]) for i in range(n)]
    if any(not 0.0 <= c <= 1.0 for c in confidences):
        raise ValueError(
            "y_prob 中存在超出 [0, 1] 的值，应为 softmax 后的类别概率；"
            "若 train.evaluate 返回的是 logits，请先做 softmax 再返回 y_prob"
        )

    predictions = []
    for i, path in enumerate(paths):
        t, p = int(y_true[i]), int(y_pred[i])
        predictions.append(
            {
                "path": path,
                "true_label": class_names[t],
                "pred_label": class_names[p],
                "true_index": t,
                "pred_index": p,
                "confidence": confidences[i],
            }
        )

    metrics = compute_metrics(y_true, y_pred, class_names)
    matrix = metrics["confusion_matrix"]
    # 验收自检：矩阵格子之和等于样本数，对角线之和除以样本数等于 Accuracy
    if matrix.sum() != len(predictions):
        raise RuntimeError(
            f"内部校验失败：混淆矩阵之和 {matrix.sum()} 与样本数 {len(predictions)} 不一致"
        )
    if abs(float(matrix.diagonal().sum()) / len(predictions) - metrics["accuracy"]) > 1e-9:
        raise RuntimeError("内部校验失败：对角线之和/样本数与 Accuracy 不一致")
    return metrics, predictions


def most_confused_pairs(matrix, class_names, top_k=3):
    """返回最常见的错分方向，按错误次数降序排列。

    只统计非对角线格子，每条为 (真实类别, 预测类别, 次数)，
    用于验收目标中的错分方向说明；没有错分时返回空列表。
    """
    matrix = np.asarray(matrix, dtype=np.int64)
    pairs = []
    for t in range(matrix.shape[0]):
        for p in range(matrix.shape[1]):
            if t != p and matrix[t, p] > 0:
                pairs.append((class_names[t], class_names[p], int(matrix[t, p])))
    pairs.sort(key=lambda x: -x[2])
    return pairs[:top_k]


def save_predictions(predictions, output_path):
    """把逐图预测记录保存为 CSV，字段为 path、true_label、pred_label、
    true_index、pred_index、confidence，供报告与逐图核对使用。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "true_label", "pred_label", "true_index", "pred_index", "confidence"]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in predictions:
            writer.writerow({k: item[k] for k in fields})
    return str(output_path)


def format_metrics(metrics):
    """把 compute_metrics 的结果整理成可读文本，用于报告与验收核对。"""
    lines = [
        f"样本数: {metrics['num_samples']}",
        f"Accuracy: {metrics['accuracy']:.4f}",
        f"Precision (宏平均): {metrics['precision']:.4f}",
        f"Recall (宏平均): {metrics['recall']:.4f}",
        f"Macro-F1: {metrics['macro_f1']:.4f}",
        "各类别指标（各类自身 precision/recall/f1，不参与平均口径以外的换算）:",
    ]
    for c in metrics["per_class"]:
        lines.append(
            f"  {c['class']}: precision={c['precision']:.4f} "
            f"recall={c['recall']:.4f} f1={c['f1']:.4f} "
            f"(真实 {c['true_count']} / 预测 {c['pred_count']})"
        )
    return "\n".join(lines)
