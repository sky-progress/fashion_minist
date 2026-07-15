"""
比较 CNN 在两种训练配置下的表现：

1. SGD，学习率 0.01
2. Adam，学习率 0.001

每种配置使用三个训练随机种子：
42、123、2026

输出：
- 每次实验的 Accuracy、Macro-Precision、Macro-Recall、Macro-F1
- 每种训练配置的平均值 ± 标准差
"""

import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from dataset import CLASS_NAMES, create_dataloaders
from models import build_model
from utils import save_json


OUTPUT_DIR = Path("./outputs")

TRAIN_SEEDS = [
    42,
    123,
    2026,
]

EXPERIMENTS = [
    {
        "model_name": "cnn",
        "optimizer_name": "sgd",
        "learning_rate": 0.01,
        "run_name_template": "cnn_seed{seed}",
    },
    {
        "model_name": "cnn",
        "optimizer_name": "adam",
        "learning_rate": 0.001,
        "run_name_template": "cnn_adam_seed{seed}",
    },
]


def safe_divide(numerator, denominator):
    """避免除数为 0。"""

    if denominator == 0:
        return 0.0

    return numerator / denominator


def evaluate_one_checkpoint(
    experiment,
    train_seed,
    test_dataloader,
    device,
):
    """
    评估一次指定训练配置和随机种子的实验。
    """

    model_name = experiment["model_name"]
    optimizer_name = experiment["optimizer_name"]
    learning_rate = experiment["learning_rate"]

    run_name = experiment[
        "run_name_template"
    ].format(seed=train_seed)

    run_dir = OUTPUT_DIR / run_name

    checkpoint_path = (
        run_dir / "best_model.pt"
    )

    if not checkpoint_path.exists():
        print(
            "缺少 checkpoint：",
            checkpoint_path,
        )
        return None

    print("\n================================")
    print("模型：", model_name)
    print("优化器：", optimizer_name)
    print("学习率：", learning_rate)
    print("训练种子：", train_seed)
    print("Checkpoint：", checkpoint_path)

    # 创建相同的 CNN 结构
    model = build_model(
        model_name
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    num_classes = len(CLASS_NAMES)

    # 行表示真实类别，列表示预测类别
    confusion_matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64,
    )

    # 测试集推理
    with torch.no_grad():
        for images, labels in test_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            )

            indices = (
                labels * num_classes
                + predictions
            )

            batch_matrix = torch.bincount(
                indices,
                minlength=(
                    num_classes
                    * num_classes
                ),
            ).reshape(
                num_classes,
                num_classes,
            )

            confusion_matrix += (
                batch_matrix.cpu()
            )

    # ------------------------------------------------------
    # 计算每个类别的指标
    # ------------------------------------------------------
    class_results = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):
        true_positive = confusion_matrix[
            class_index,
            class_index,
        ].item()

        actual_total = confusion_matrix[
            class_index,
            :
        ].sum().item()

        predicted_total = confusion_matrix[
            :,
            class_index
        ].sum().item()

        false_positive = (
            predicted_total
            - true_positive
        )

        false_negative = (
            actual_total
            - true_positive
        )

        precision = safe_divide(
            true_positive,
            predicted_total,
        )

        recall = safe_divide(
            true_positive,
            actual_total,
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        class_results.append(
            {
                "class_index": class_index,
                "class_name": class_name,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "actual_total": actual_total,
                "predicted_total": predicted_total,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    # ------------------------------------------------------
    # 计算整体指标
    # ------------------------------------------------------
    overall_correct = (
        confusion_matrix
        .diag()
        .sum()
        .item()
    )

    overall_total = (
        confusion_matrix
        .sum()
        .item()
    )

    overall_accuracy = safe_divide(
        overall_correct,
        overall_total,
    )

    macro_precision = mean(
        result["precision"]
        for result in class_results
    )

    macro_recall = mean(
        result["recall"]
        for result in class_results
    )

    macro_f1 = mean(
        result["f1"]
        for result in class_results
    )

    run_metrics = {
        "model_name": model_name,
        "optimizer_name": optimizer_name,
        "learning_rate": learning_rate,
        "train_seed": train_seed,
        "checkpoint_path": str(
            checkpoint_path
        ),
        "num_test_samples": overall_total,
        "overall_accuracy": overall_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    print(
        f"Accuracy：{overall_accuracy:.2%}"
    )
    print(
        f"Macro-Precision："
        f"{macro_precision:.2%}"
    )
    print(
        f"Macro-Recall："
        f"{macro_recall:.2%}"
    )
    print(
        f"Macro-F1：{macro_f1:.2%}"
    )

    # ------------------------------------------------------
    # 保存当前实验的每类别指标
    # ------------------------------------------------------
    class_metrics_path = (
        run_dir / "class_metrics.csv"
    )

    with class_metrics_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_index",
                "class_name",
                "true_positive",
                "false_positive",
                "false_negative",
                "actual_total",
                "predicted_total",
                "precision",
                "recall",
                "f1",
            ],
        )

        writer.writeheader()
        writer.writerows(
            class_results
        )

    # ------------------------------------------------------
    # 保存当前实验的混淆矩阵
    # ------------------------------------------------------
    confusion_matrix_path = (
        run_dir / "confusion_matrix.csv"
    )

    with confusion_matrix_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["true/pred"] + CLASS_NAMES
        )

        for class_index, row in enumerate(
            confusion_matrix.tolist()
        ):
            writer.writerow(
                [
                    CLASS_NAMES[class_index]
                ]
                + row
            )

    # ------------------------------------------------------
    # 保存当前实验的整体指标
    # ------------------------------------------------------
    analysis_metrics_path = (
        run_dir / "analysis_metrics.json"
    )

    save_json(
        data=run_metrics,
        save_path=analysis_metrics_path,
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return run_metrics


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("当前计算设备：", device)

    if torch.cuda.is_available():
        print(
            "GPU名称：",
            torch.cuda.get_device_name(0),
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 只使用测试集
    (
        _,
        _,
        _,
        _,
        _,
        test_dataloader,
    ) = create_dataloaders()

    all_results = []

    # ------------------------------------------------------
    # 评估 2 种配置 × 3 个随机种子
    # ------------------------------------------------------
    for experiment in EXPERIMENTS:
        for train_seed in TRAIN_SEEDS:
            result = evaluate_one_checkpoint(
                experiment=experiment,
                train_seed=train_seed,
                test_dataloader=test_dataloader,
                device=device,
            )

            if result is not None:
                all_results.append(result)

    if not all_results:
        raise RuntimeError(
            "没有成功评估任何 checkpoint。"
        )

    # ------------------------------------------------------
    # 保存每次实验结果
    # ------------------------------------------------------
    all_runs_path = (
        OUTPUT_DIR
        / "optimizer_comparison_all_runs.csv"
    )

    all_runs_fieldnames = [
        "model_name",
        "optimizer_name",
        "learning_rate",
        "train_seed",
        "checkpoint_path",
        "num_test_samples",
        "overall_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ]

    with all_runs_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_runs_fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            all_results
        )

    # ------------------------------------------------------
    # 按优化器汇总平均值和标准差
    # ------------------------------------------------------
    summary_results = []

    print("\n================================")
    print("===== 训练配置对比 =====")

    for experiment in EXPERIMENTS:
        optimizer_name = experiment[
            "optimizer_name"
        ]

        experiment_results = [
            result
            for result in all_results
            if result["optimizer_name"]
            == optimizer_name
        ]

        if len(experiment_results) < 2:
            print(
                f"{optimizer_name} 有效实验少于 2 次，"
                "无法计算标准差。"
            )
            continue

        accuracy_values = [
            result["overall_accuracy"]
            for result in experiment_results
        ]

        precision_values = [
            result["macro_precision"]
            for result in experiment_results
        ]

        recall_values = [
            result["macro_recall"]
            for result in experiment_results
        ]

        f1_values = [
            result["macro_f1"]
            for result in experiment_results
        ]

        summary = {
            "model_name": "cnn",
            "optimizer_name": optimizer_name,
            "learning_rate": experiment[
                "learning_rate"
            ],
            "num_runs": len(
                experiment_results
            ),
            "accuracy_mean": mean(
                accuracy_values
            ),
            "accuracy_std": stdev(
                accuracy_values
            ),
            "macro_precision_mean": mean(
                precision_values
            ),
            "macro_precision_std": stdev(
                precision_values
            ),
            "macro_recall_mean": mean(
                recall_values
            ),
            "macro_recall_std": stdev(
                recall_values
            ),
            "macro_f1_mean": mean(
                f1_values
            ),
            "macro_f1_std": stdev(
                f1_values
            ),
        }

        summary_results.append(summary)

        print(
            f"\nCNN + {optimizer_name.upper()}"
        )

        print(
            f"学习率："
            f"{summary['learning_rate']}"
        )

        print(
            f"Accuracy："
            f"{summary['accuracy_mean']:.2%} "
            f"± "
            f"{summary['accuracy_std']:.2%}"
        )

        print(
            f"Macro-Precision："
            f"{summary['macro_precision_mean']:.2%} "
            f"± "
            f"{summary['macro_precision_std']:.2%}"
        )

        print(
            f"Macro-Recall："
            f"{summary['macro_recall_mean']:.2%} "
            f"± "
            f"{summary['macro_recall_std']:.2%}"
        )

        print(
            f"Macro-F1："
            f"{summary['macro_f1_mean']:.2%} "
            f"± "
            f"{summary['macro_f1_std']:.2%}"
        )

    # ------------------------------------------------------
    # 保存汇总结果
    # ------------------------------------------------------
    summary_path = (
        OUTPUT_DIR
        / "optimizer_comparison_summary.csv"
    )

    summary_fieldnames = [
        "model_name",
        "optimizer_name",
        "learning_rate",
        "num_runs",
        "accuracy_mean",
        "accuracy_std",
        "macro_precision_mean",
        "macro_precision_std",
        "macro_recall_mean",
        "macro_recall_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]

    with summary_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary_fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            summary_results
        )

    # ------------------------------------------------------
    # 计算 Adam 相比 SGD 的平均提升
    # ------------------------------------------------------
    summary_by_optimizer = {
        result["optimizer_name"]: result
        for result in summary_results
    }

    if (
        "sgd" in summary_by_optimizer
        and "adam" in summary_by_optimizer
    ):
        sgd_result = summary_by_optimizer[
            "sgd"
        ]

        adam_result = summary_by_optimizer[
            "adam"
        ]

        accuracy_difference = (
            adam_result["accuracy_mean"]
            - sgd_result["accuracy_mean"]
        )

        macro_f1_difference = (
            adam_result["macro_f1_mean"]
            - sgd_result["macro_f1_mean"]
        )

        print("\n================================")
        print("===== Adam 相比 SGD =====")

        print(
            f"Accuracy 平均提升："
            f"{accuracy_difference:+.2%}"
        )

        print(
            f"Macro-F1 平均提升："
            f"{macro_f1_difference:+.2%}"
        )

    print("\n================================")
    print("每次实验结果：", all_runs_path)
    print("训练配置汇总：", summary_path)


if __name__ == "__main__":
    main()