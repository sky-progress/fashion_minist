"""
批量评估所有已经训练完成的模型 checkpoint。

评估对象：
- MLP：seed 42、123、2026
- CNN：seed 42、123、2026

完整流程：
创建测试集
→ 遍历所有 checkpoint
→ 加载模型
→ 测试集推理
→ 计算 Accuracy、Precision、Recall、F1
→ 保存每个实验的详细结果
→ 计算多个随机种子的平均值和标准差
"""

import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from dataset import CLASS_NAMES, create_dataloaders
from models import build_model
from utils import save_json


OUTPUT_DIR = Path("./outputs")

MODEL_NAMES = [
    "mlp",
    "cnn",
]

TRAIN_SEEDS = [
    42,
    123,
    2026,
]


def safe_divide(numerator, denominator):
    """
    安全除法。

    当分母为0时返回0，避免程序报错。
    """
    if denominator == 0:
        return 0.0

    return numerator / denominator


def evaluate_checkpoint(
    model_name,
    train_seed,
    test_dataloader,
    device,
):
    """
    评估一个指定模型和随机种子的 checkpoint。

    返回：
    - 整体评价指标
    - 每类别评价指标
    - 混淆矩阵
    """

    run_dir = (
        OUTPUT_DIR
        / f"{model_name}_seed{train_seed}"
    )

    checkpoint_path = (
        run_dir / "best_model.pt"
    )

    if not checkpoint_path.exists():
        print(
            "缺少 checkpoint：",
            checkpoint_path,
        )
        return None

    print(
        "\n================================"
    )
    print("模型：", model_name)
    print("训练种子：", train_seed)
    print("Checkpoint：", checkpoint_path)

    # 创建模型
    model = build_model(
        model_name
    ).to(device)

    # 加载最佳权重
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

    # 行：真实类别
    # 列：预测类别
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

    # 计算每类别指标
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

    # 计算整体指标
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
                    CLASS_NAMES[
                        class_index
                    ]
                ]
                + row
            )

    # ------------------------------------------------------
    # 保存当前实验的整体评价指标
    # ------------------------------------------------------
    analysis_metrics_path = (
        run_dir / "analysis_metrics.json"
    )

    save_json(
        data=run_metrics,
        save_path=analysis_metrics_path,
    )

    # 删除当前模型，释放显存
    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return run_metrics


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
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

    # 这里只使用测试集 DataLoader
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
    # 逐个评估六个 checkpoint
    # ------------------------------------------------------
    for model_name in MODEL_NAMES:
        for train_seed in TRAIN_SEEDS:
            result = evaluate_checkpoint(
                model_name=model_name,
                train_seed=train_seed,
                test_dataloader=test_dataloader,
                device=device,
            )

            if result is not None:
                all_results.append(result)

    if not all_results:
        raise RuntimeError(
            "没有成功读取任何 checkpoint。"
        )

    # ------------------------------------------------------
    # 保存六次独立实验结果
    # ------------------------------------------------------
    all_runs_path = (
        OUTPUT_DIR
        / "evaluation_all_runs.csv"
    )

    with all_runs_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model_name",
                "train_seed",
                "checkpoint_path",
                "num_test_samples",
                "overall_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ],
        )

        writer.writeheader()
        writer.writerows(
            all_results
        )

    # ------------------------------------------------------
    # 计算每个模型的平均值和标准差
    # ------------------------------------------------------
    summary_results = []

    print(
        "\n================================"
    )
    print("===== 多随机种子汇总 =====")

    for model_name in MODEL_NAMES:
        model_results = [
            result
            for result in all_results
            if result["model_name"]
            == model_name
        ]

        if len(model_results) < 2:
            print(
                f"{model_name} 的有效实验少于2次，"
                "无法计算标准差。"
            )
            continue

        accuracies = [
            result["overall_accuracy"]
            for result in model_results
        ]

        macro_precisions = [
            result["macro_precision"]
            for result in model_results
        ]

        macro_recalls = [
            result["macro_recall"]
            for result in model_results
        ]

        macro_f1_values = [
            result["macro_f1"]
            for result in model_results
        ]

        summary = {
            "model_name": model_name,
            "num_runs": len(model_results),
            "accuracy_mean": mean(
                accuracies
            ),
            "accuracy_std": stdev(
                accuracies
            ),
            "macro_precision_mean": mean(
                macro_precisions
            ),
            "macro_precision_std": stdev(
                macro_precisions
            ),
            "macro_recall_mean": mean(
                macro_recalls
            ),
            "macro_recall_std": stdev(
                macro_recalls
            ),
            "macro_f1_mean": mean(
                macro_f1_values
            ),
            "macro_f1_std": stdev(
                macro_f1_values
            ),
        }

        summary_results.append(summary)

        print(
            f"\n{model_name.upper()}"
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
    # 保存多随机种子汇总结果
    # ------------------------------------------------------
    summary_path = (
        OUTPUT_DIR
        / "evaluation_summary.csv"
    )

    with summary_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model_name",
                "num_runs",
                "accuracy_mean",
                "accuracy_std",
                "macro_precision_mean",
                "macro_precision_std",
                "macro_recall_mean",
                "macro_recall_std",
                "macro_f1_mean",
                "macro_f1_std",
            ],
        )

        writer.writeheader()
        writer.writerows(
            summary_results
        )

    print(
        "\n================================"
    )
    print(
        "单次实验汇总：",
        all_runs_path,
    )
    print(
        "多随机种子汇总：",
        summary_path,
    )


if __name__ == "__main__":
    main()