"""由 main.py 调用。复用 train.evaluate，无需额外命令行入口。"""
from train import evaluate


def compute_metrics(y_true, y_pred, class_names):
    """返回 accuracy、precision、recall、macro_f1、confusion_matrix 和 per_class。
    明确精确率、召回率的平均方式。矩阵按类别编号排列，真实为行、预测为列。"""
    raise NotImplementedError("TODO compute_metrics")


def evaluate_test(model, test_loader, criterion, device, class_names):
    """调用 evaluate 和 compute_metrics，返回 (metrics, predictions)。
    predictions 为逐图记录列表，每条含 path、true_label、pred_label、confidence。
    使用未打乱的测试集对齐图像路径，供 visualize.py 使用。"""
    raise NotImplementedError("TODO evaluate_test")
