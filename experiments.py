"""实验矩阵与结果汇总（成员 5）。

* :func:`custom_experiments` 给出 Task 3 的两组独立配置，供成员 5 的入口运行；
* :func:`summarize_results` 把 ``main.run_experiment`` 返回的完整记录整理成
  可直接比较的字段，不重新计算或编造指标；
* :func:`format_markdown_table` 把整理后的行渲染为报告/终端可用的 Markdown。

测试集只用于最后报告。Task 3 的方案与对照在运行前固定，不按测试集结果挑模型。
"""
import json
import math
from dataclasses import replace
from pathlib import Path

from config import Config


def custom_experiments(config):
    """返回两组独立的 Task 3 配置（不修改传入的 ``config``）。

    对照组沿用官方 B（simple + 默认增强）与 C（improved + 默认增强）的共享训练
    设置；实验组只把模型替换为成员 2 交付的 ``optimized``，输入仍为 128x128
    并启用与 B 相同的默认增强，因此参数量与精度的差异可归因于模型结构：

    ``T3-optimized``
        optimized + 默认增强，不加类别权重。作为主要的轻量化候选。
    ``T3-optimized-weighted``
        在上一组基础上仅打开仓库原有的逆频率类别加权交叉熵，作为预先声明的
        可选消融（成员 2 的 PR 建议项）。它不修改模型结构，也不引入新决策规则。

    ``config`` 通常为默认 :class:`~config.Config`；共享字段（epochs、学习率、
    批大小、seed、设备、数据与输出目录等）沿用它，保证与成员 3 的公平对照。
    """
    if not isinstance(config, Config):
        raise TypeError("config 必须是 config.Config 实例")

    # dataclasses.replace 返回新实例；显式设置共用对照所需字段，避免受 base 的
    # 模型/增强/类别权重旧值或未实现的扩展策略影响。argparse 等动态属性不复制。
    optimized = replace(
        config,
        model_name="optimized",
        augmentation=True,
        augmentation_strategy=None,
        use_class_weights=False,
        sampler_strategy=None,
    )
    weighted = replace(optimized, use_class_weights=True)
    setattr(optimized, "_experiment_label", "T3-optimized")
    setattr(weighted, "_experiment_label", "T3-optimized-weighted")
    return {"T3-optimized": optimized, "T3-optimized-weighted": weighted}


def _as_records(records):
    """接受记录映射序列、``{"records": [...]}`` 包装或 JSON/目录路径。"""
    if isinstance(records, (str, Path)):
        path = Path(records)
        if path.is_dir():
            path = path / "record.json"
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return _as_records(loaded)
    if isinstance(records, dict):
        if "records" in records and "experiment" not in records:
            return _as_records(records["records"])
        if "experiment" in records:
            # 单条 record.json 或已整理的一行，不是“组别 -> 记录”的映射。
            return [records]
        return list(records.values())
    return list(records)


def _first(mapping, *keys, default=None):
    """从可能的扁平/嵌套记录中取第一个存在且非 None 的值。"""
    for key in keys:
        value = mapping.get(key) if isinstance(mapping, dict) else None
        if value is not None:
            return value
    return default


def _optional_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_int(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize_results(records):
    """返回模型对比表的行（``list[dict]``），按传入/文件顺序排列。

    ``records`` 可为 ``main.run_experiment`` 返回记录的列表，或
    ``model_comparison_*.json`` 的包装、目录/JSON 文件路径。每行包含：组别、
    模型、增强/加权开关、最佳轮次、验证与测试 Accuracy、Precision、Recall、
    Macro-F1、参数量、训练秒数以及产物路径。缺失字段写 ``None``，由排版函数
    显示为“待测”，不会编造数值。要打印/保存表格，用
    :func:`format_markdown_table`。
    """
    rows = []
    for raw in _as_records(records):
        if not isinstance(raw, dict):
            raise TypeError("每条实验记录必须是字典或 JSON 对象")
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
        raw_history = raw.get("history")
        val_loss = _first(raw, "val_loss", default=metrics.get("val_loss"))

        row = {
            "experiment": str(_first(raw, "experiment", "name", "label", default="未命名")),
            "model_name": str(_first(raw, "model_name", "model", default=metrics.get("model", "待测"))),
            "augmentation": _first(raw, "augmentation"),
            "use_class_weights": _first(raw, "use_class_weights", "class_weights"),
            "best_epoch": _optional_int(_first(raw, "best_epoch")),
            "val_accuracy": _optional_float(_first(raw, "val_accuracy", default=metrics.get("val_accuracy"))),
            "val_loss": _optional_float(val_loss),
            "test_accuracy": _optional_float(
                _first(raw, "test_accuracy", default=metrics.get("accuracy"))
            ),
            "precision": _optional_float(_first(raw, "precision", default=metrics.get("precision"))),
            "recall": _optional_float(_first(raw, "recall", default=metrics.get("recall"))),
            "macro_f1": _optional_float(_first(raw, "macro_f1", default=metrics.get("macro_f1"))),
            "parameters": _optional_int(_first(raw, "parameters", "num_parameters")),
            "training_seconds": _optional_float(_first(raw, "training_seconds", "train_seconds")),
            "seed": _optional_int(_first(raw, "seed")),
            "epochs_run": _optional_int(_first(raw, "epochs_run", "epochs")),
            "run_dir": _first(raw, "run_dir", default=(raw.get("artifacts") or {}).get("run_dir")),
        }
        # 只在输入确实提供了历史时补一个简短的早期停止信息，不臆造行数。
        if row["best_epoch"] is None and isinstance(raw_history, list) and raw_history:
            try:
                row["best_epoch"] = int(raw_history[int(_first(raw, "best_epoch_index", default=0))]["epoch"])
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        rows.append(row)
    return rows


def _bool_text(value):
    if value is None:
        return "待测"
    return "是" if bool(value) else "否"


def format_markdown_table(rows):
    """把 :func:`summarize_results` 的行排成 Markdown 对比表字符串。"""
    if isinstance(rows, dict):
        rows = [rows]
    headers = [
        "组别",
        "模型",
        "数据增强",
        "类别加权",
        "最佳轮次",
        "验证 Accuracy",
        "测试 Accuracy",
        "Precision",
        "Recall",
        "Macro-F1",
        "参数量",
        "训练时间 (s)",
    ]
    align = ["---"] * 4 + ["---:"] * 8
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]

    def safe(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    for row in rows:
        def pct(key):
            value = _optional_float(row.get(key))
            return "待测" if value is None else f"{value:.2%}"

        def decimal(key):
            value = _optional_float(row.get(key))
            return "待测" if value is None else f"{value:.4f}"

        best_epoch = row.get("best_epoch")
        parameters = _optional_int(row.get("parameters"))
        seconds = _optional_float(row.get("training_seconds"))
        cells = [
            safe(row.get("experiment", "未命名")),
            safe(row.get("model_name", "待测")),
            _bool_text(row.get("augmentation")),
            _bool_text(row.get("use_class_weights")),
            "待测" if best_epoch is None else str(int(best_epoch)),
            pct("val_accuracy"),
            pct("test_accuracy"),
            pct("precision"),
            pct("recall"),
            decimal("macro_f1"),
            "待测" if parameters is None else f"{parameters:,}",
            "待测" if seconds is None else f"{seconds:,.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
