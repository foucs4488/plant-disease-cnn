"""绘图框架；图中要有标题、坐标名称、类别名称及图例。"""
def plot_history(history, output_path):
    """TODO：绘制训练/验证loss与accuracy曲线。"""
    raise NotImplementedError("TODO 训练曲线")

def plot_confusion_matrix(matrix, class_names, output_path):
    """TODO：绘制混淆矩阵，注明是否归一化，保持类别顺序一致。"""
    raise NotImplementedError("TODO 混淆矩阵")

def plot_prediction_examples(predictions, class_names, output_path,
                             correct=False, max_images=9):
    """TODO：读取逐图预测记录，展示正确/错误样本及真实、预测类别。
    优先读取原图；若使用归一化张量需反归一化。没有错误样本时合理提示。
    """
    raise NotImplementedError("TODO 样本展示")
