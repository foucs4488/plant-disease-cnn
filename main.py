"""成员 5 的唯一实验入口：串联设备、数据、模型、训练、测试和可视化。

第一次联调（只验证流程，不代表正式结果）：

    python main.py --experiments A --epochs 1 --tag smoke

正式复跑（默认依次运行 A、B、C 和两项 Task 3 配置）：

    python main.py

脚本只使用各成员已约定的公开接口，不修改其他成员负责的代码。每次运行都在
``config.output_dir`` 下创建全新的目录，已有实验结果不会被覆盖。
"""
import argparse
import itertools
import json
import math
import random
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from config import Config, get_experiment_configs
from data import build_dataloaders
from experiments import custom_experiments, format_markdown_table, summarize_results
from models import build_model
from test import evaluate_test, most_confused_pairs, save_predictions
from train import (
    build_criterion,
    build_optimizer_and_scheduler,
    evaluate,
    fit,
    save_training_artifacts,
)
from visualize import (
    plot_confusion_matrix,
    plot_history,
    plot_prediction_examples,
)


DEFAULT_EPOCHS = 10
DEFAULT_CPU_THREADS = 16
DEFAULT_EXPERIMENT_KEYS = ("A", "B", "C", "T3-optimized", "T3-optimized-weighted")


def setup_device_and_seed(config):
    """选择可用设备并返回 ``torch.device``；若指定 seed，固定随机种子。

    ``config.device`` 为 None、空串或 ``"auto"`` 时优先 CUDA，否则 CPU。
    显式指定不可用的 CUDA 设备会报错，避免在用户不知情时改用 CPU。
    种子同时设置 Python、NumPy、PyTorch（有 CUDA 时也包括 CUDA）；None
    表示不固定随机性。在调用模型创建和 DataLoader 构造前调用本函数。
    """
    requested = getattr(config, "device", None)
    if requested is None or str(requested).strip().lower() in ("", "auto"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        try:
            device = torch.device(str(requested).strip())
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"无效的设备设置：{requested!r}") from exc
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"配置要求设备 {requested!r}，但当前环境 CUDA 不可用")
        if device.type == "meta":
            raise ValueError("不能使用 meta 设备训练模型")

    seed = getattr(config, "seed", None)
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
            raise ValueError(f"seed 必须为 0..2**32-1 的整数或 None，实际为 {seed!r}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if device.type == "cuda":
            # 让同一设备、同一种子下的卷积计算路径尽量一致。
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return device


def _validate_config(config):
    """在创建输出目录或开始训练前检查本入口会用到的参数。"""
    if not isinstance(config.output_dir, (str, Path)) or not str(config.output_dir).strip():
        raise ValueError("output_dir 必须为非空路径")
    if not isinstance(config.data_dir, (str, Path)) or not str(config.data_dir).strip():
        raise ValueError("data_dir 必须为非空路径")

    epochs = getattr(config, "epochs", None)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs 必须为正整数，实际为 {epochs!r}")

    learning_rate = getattr(config, "learning_rate", None)
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0
    ):
        raise ValueError(f"learning_rate 必须为正的有限数，实际为 {learning_rate!r}")

    batch_size = getattr(config, "batch_size", None)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size 必须为正整数，实际为 {batch_size!r}")

    image_size = getattr(config, "image_size", None)
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise ValueError(f"image_size 必须为正整数，实际为 {image_size!r}")

    if not isinstance(getattr(config, "model_name", None), str):
        raise ValueError("model_name 必须为字符串")
    if getattr(config, "augmentation", False) and getattr(config, "augmentation_strategy", None) not in (
        None,
        "default",
    ):
        raise ValueError(
            "当前集成仅接通成员已交付的默认增强；自定义增强策略仍待相应模块实现"
        )
    if getattr(config, "sampler_strategy", None) is not None:
        raise ValueError("当前集成不启用尚未交付的自定义采样器；请将 sampler_strategy 设为 None")


def _slug(value):
    """把标签转换成适合 Windows/Linux 目录名的短 ASCII 片段。"""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._")
    return text or "run"


def _experiment_label(config):
    """返回本次实验标签，用于 summary.json 和目录名（不改变 Config 字段）。"""
    explicit = getattr(config, "_experiment_label", None)
    if explicit:
        return _slug(explicit)

    model_name = str(getattr(config, "model_name", "simple")).strip().lower()
    augmented = bool(getattr(config, "augmentation", False))
    weighted = bool(getattr(config, "use_class_weights", False))
    if not weighted and model_name == "simple" and not augmented:
        return "A"
    if not weighted and model_name == "simple" and augmented:
        return "B"
    if not weighted and model_name == "improved" and augmented:
        return "C"
    if model_name == "optimized" and augmented:
        return "T3-optimized-weighted" if weighted else "T3-optimized"
    return _slug("-".join([model_name, "aug" if augmented else "noaug", "weighted" if weighted else "plain"]))


def _allocate_run_dir(config, label):
    """为一次运行预留一个尚不存在的目录名，拒绝覆盖已有结果。"""
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise NotADirectoryError(f"output_dir 不是目录：{root}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{_slug(label)}_{stamp}"
    tag = getattr(config, "_run_tag", None)
    if tag:
        stem += f"_{_slug(tag)}"
    for suffix in itertools.count(1):
        candidate = root / (stem if suffix == 1 else f"{stem}-{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("无法分配唯一的输出目录")


def _json_metrics(metrics):
    """把成员 4 的评估指标转换成可写入 JSON 的原生 Python 类型。"""
    return {
        "num_samples": int(metrics["num_samples"]),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "macro_f1": float(metrics["macro_f1"]),
        "confusion_matrix": np.asarray(metrics["confusion_matrix"], dtype=np.int64).tolist(),
        "per_class": [
            {
                "class": str(item["class"]),
                "index": int(item["index"]),
                "true_count": int(item["true_count"]),
                "pred_count": int(item["pred_count"]),
                "precision": float(item["precision"]),
                "recall": float(item["recall"]),
                "f1": float(item["f1"]),
            }
            for item in metrics["per_class"]
        ],
    }


def _load_best_state(model, checkpoint_path, device):
    """从磁盘重新载入验证集选出的权重，用同一模型重新验证。"""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def run_experiment(config):
    """完成一组实验并返回同时可供 ``experiments.summarize_results`` 使用的记录。

    流程：检查参数 -> 设备与种子 -> 数据加载 -> 模型/损失/优化器 -> 仅用验证集
    选模的 ``train.fit`` -> 保存训练产物 -> 从磁盘重载最佳权重并复验验证集 ->
    用 ``test.evaluate_test`` 正式测试 -> 保存逐图预测、指标、曲线、混淆矩阵、
    正确/错误样本图 -> 写 ``record.json``。测试集只出现在最后的评估阶段。
    """
    _validate_config(config)
    label = _experiment_label(config)
    device = setup_device_and_seed(config)
    data = build_dataloaders(config)
    model = build_model(config)
    criterion = build_criterion(config, data["train_class_counts"], device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    # 目录名在训练前分配但不创建；save_training_artifacts 会以 exist_ok=False 创建。
    run_dir = _allocate_run_dir(config, label)
    result = fit(
        model,
        data["train_loader"],
        data["val_loader"],
        criterion,
        optimizer,
        scheduler,
        config,
        device,
    )
    saved_dir = save_training_artifacts(run_dir, config, result, experiment=label)
    if saved_dir != run_dir:
        raise RuntimeError("训练产物保存目录与预期不一致")

    # 用重新构造的模型加载已落盘的权重，逐项验证选模记录和产物可用性。
    reloaded = _load_best_state(build_model(config), run_dir / "best_model.pth", device)
    reload_val = evaluate(reloaded, data["val_loader"], criterion, device)
    recorded_accuracy = float(result["val_accuracy"])
    reloaded_accuracy = float(reload_val["accuracy"])
    if abs(reloaded_accuracy - recorded_accuracy) > 1e-9:
        raise RuntimeError(
            "重载 best_model.pth 后验证准确率与训练记录不一致："
            f"{reloaded_accuracy!r} vs {recorded_accuracy!r}"
        )

    metrics, predictions = evaluate_test(
        reloaded, data["test_loader"], criterion, device, data["classes"]
    )
    if len(predictions) != len(data["test_loader"].dataset):
        raise RuntimeError("预测条数与测试集样本数不一致")
    save_predictions(predictions, run_dir / "predictions.csv")

    history_plot = Path(plot_history(result["history"], run_dir / "training_curves.png"))
    confusion_plot = Path(
        plot_confusion_matrix(
            metrics["confusion_matrix"], data["classes"], run_dir / "confusion_matrix.png"
        )
    )
    correct_message = plot_prediction_examples(
        predictions,
        data["classes"],
        run_dir / "correct_predictions.png",
        correct=True,
        max_images=9,
    )
    wrong_message = plot_prediction_examples(
        predictions,
        data["classes"],
        run_dir / "wrong_predictions.png",
        correct=False,
        max_images=9,
    )

    metrics_payload = _json_metrics(metrics)
    pairs = [
        {"true_label": true_label, "pred_label": pred_label, "count": int(count)}
        for true_label, pred_label, count in most_confused_pairs(
            metrics["confusion_matrix"],
            data["classes"],
            top_k=len(data["classes"]) * (len(data["classes"]) - 1),
        )
    ]
    training_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if training_summary["val_accuracy"] != recorded_accuracy:
        raise RuntimeError("summary.json 的验证准确率与 fit 返回值不一致")
    if training_summary["parameters"] != int(result["parameters"]):
        raise RuntimeError("summary.json 的参数量与 fit 返回值不一致")

    test_payload = {
        "experiment": label,
        "metrics": metrics_payload,
        "most_confused_pairs": pairs,
        "reload_check": {
            "val_accuracy": reloaded_accuracy,
            "recorded_val_accuracy": recorded_accuracy,
            "parameters": training_summary["parameters"],
            "best_epoch": training_summary["best_epoch"],
        },
        "device": str(device),
        "cpu_threads": int(torch.get_num_threads()),
        "torch_version": torch.__version__,
    }
    (run_dir / "test_metrics.json").write_text(
        json.dumps(test_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    artifacts = {
        "run_dir": run_dir.as_posix(),
        "config": (run_dir / "config.json").as_posix(),
        "history": (run_dir / "history.json").as_posix(),
        "history_csv": (run_dir / "history.csv").as_posix(),
        "model": (run_dir / "best_model.pth").as_posix(),
        "predictions": (run_dir / "predictions.csv").as_posix(),
        "metrics": (run_dir / "test_metrics.json").as_posix(),
        "history_plot": history_plot.as_posix(),
        "confusion_plot": confusion_plot.as_posix(),
        "correct_predictions": (
            (run_dir / "correct_predictions.png").as_posix()
            if (run_dir / "correct_predictions.png").exists()
            else None
        ),
        "wrong_predictions": (
            (run_dir / "wrong_predictions.png").as_posix()
            if (run_dir / "wrong_predictions.png").exists()
            else None
        ),
    }
    record = {
        "experiment": label,
        "model_name": str(config.model_name).strip().lower(),
        "augmentation": bool(config.augmentation),
        "use_class_weights": bool(getattr(config, "use_class_weights", False)),
        "epochs": int(config.epochs),
        "epochs_run": int(result["epochs_run"]),
        "best_epoch": int(result["best_epoch"]),
        "learning_rate": float(config.learning_rate),
        "batch_size": int(config.batch_size),
        "seed": config.seed,
        "val_accuracy": recorded_accuracy,
        "val_loss": float(training_summary["val_loss"]),
        "parameters": int(result["parameters"]),
        "training_seconds": float(result["training_seconds"]),
        "test_accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "macro_f1": float(metrics["macro_f1"]),
        "confusion_matrix": metrics_payload["confusion_matrix"],
        "per_class": metrics_payload["per_class"],
        "num_test_samples": int(metrics["num_samples"]),
        "most_confused_pairs": pairs,
        "reload_val_accuracy": reloaded_accuracy,
        "history": [dict(row) for row in result["history"]],
        "notes": {"correct_predictions": correct_message, "wrong_predictions": wrong_message},
        "device": str(device),
        "cpu_threads": int(torch.get_num_threads()),
        "torch_version": torch.__version__,
        "artifacts": artifacts,
    }
    artifacts["record"] = (run_dir / "record.json").as_posix()
    (run_dir / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


def _positive_int(value):
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是正整数") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def _experiment_catalog(epochs=None, tag=None):
    """返回本次命令行要运行的标签 -> 独立 Config 映射。"""
    official = get_experiment_configs()
    custom = custom_experiments(Config())
    catalog = {**official, **custom}
    for key, config in catalog.items():
        if epochs is not None:
            config = replace(config, epochs=epochs)
        effective_label = key
        if tag:
            effective_label = f"{key}-{tag}"
        elif epochs is not None and epochs != DEFAULT_EPOCHS:
            effective_label = f"{key}-e{epochs}"
        setattr(config, "_experiment_label", effective_label)
        catalog[key] = config
    return catalog


def _write_comparison(records, output_dir, tag=None):
    """写一份新建、可追溯的机器可读记录和 Markdown 对比表。"""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = f"_{_slug(tag)}" if tag else ""
    for index in itertools.count(1):
        stem = f"model_comparison_{stamp}{suffix}" + (f"-{index}" if index > 1 else "")
        markdown_path = root / f"{stem}.md"
        json_path = root / f"{stem}.json"
        if not markdown_path.exists() and not json_path.exists():
            break
    rows = summarize_results(records)
    markdown = format_markdown_table(rows)
    markdown_path.write_text(markdown + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"records": records, "summary": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rows, markdown_path, json_path


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="成员5集成入口：训练、按验证集选模、测试评估并保存全部结果。"
    )
    parser.add_argument(
        "--experiments",
        default="all",
        help="逗号分隔的实验键；all 表示 A,B,C 和两项 Task 3 配置（默认 all）",
    )
    parser.add_argument("--epochs", type=_positive_int, default=None, help="仅在明确覆盖时设置；默认沿用配置的 10 轮")
    parser.add_argument("--tag", default=None, help="给本轮运行的实验标签加后缀，如 smoke")
    parser.add_argument("--data-dir", default=None, help="默认 datasets/beans")
    parser.add_argument("--output-dir", default=None, help="默认 outputs")
    parser.add_argument("--device", default=None, help="cpu / cuda / cuda:0；默认自动选择")
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=DEFAULT_CPU_THREADS,
        help="CPU 线程数；默认 16（对齐成员 3 报告的对照口径），可用更大的核数加速",
    )
    parser.add_argument("--list", action="store_true", help="列出可选实验键后退出")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    catalog = _experiment_catalog(epochs=args.epochs, tag=args.tag)
    if args.list:
        for key, config in catalog.items():
            print(
                f"{key}: model={config.model_name}, augmentation={config.augmentation}, "
                f"use_class_weights={config.use_class_weights}, label={_experiment_label(config)}"
            )
        return 0

    requested = [part.strip() for part in str(args.experiments).split(",") if part.strip()]
    keys = list(catalog) if requested == ["all"] else requested
    unknown = [key for key in keys if key not in catalog]
    if unknown:
        raise SystemExit(f"未知实验键：{unknown}；可选：{list(catalog)}")

    # CPU 线程数会改变浮点累加顺序，进而影响小数据上的轨迹与选模轮次。
    # 固定在入口设置，而不是依赖机器的逻辑核数，便于复现与解释差异。
    torch.set_num_threads(args.threads)

    configs = []
    for key in keys:
        config = catalog[key]
        if args.data_dir is not None:
            config = replace(config, data_dir=args.data_dir)
        if args.output_dir is not None:
            config = replace(config, output_dir=args.output_dir)
        if args.device is not None:
            config = replace(config, device=args.device)
        # dataclasses.replace 不复制动态标签，重新写回供 run_experiment 记录。
        setattr(config, "_experiment_label", _experiment_label(catalog[key]))
        configs.append(config)

    records = []
    for key, config in zip(keys, configs):
        label = _experiment_label(config)
        print(
            f"[开始] {label}: model={config.model_name}, augmentation={config.augmentation}, "
            f"epochs={config.epochs}, params shared={config.batch_size}/{config.learning_rate}/{config.seed}",
            flush=True,
        )
        record = run_experiment(config)
        records.append(record)
        print(
            f"[完成] {label}: val_acc={record['val_accuracy']:.4%}, "
            f"test_acc={record['test_accuracy']:.4%}, macro_f1={record['macro_f1']:.4f}, "
            f"parameters={record['parameters']:,}, train_s={record['training_seconds']:.2f}, "
            f"dir={record['artifacts']['run_dir']}",
            flush=True,
        )

    rows, markdown_path, json_path = _write_comparison(records, args.output_dir or "outputs", args.tag)
    print("\n模型对比表（本次实际运行）\n" + format_markdown_table(rows))
    print(f"\n对比表：{markdown_path}")
    print(f"完整记录：{json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
