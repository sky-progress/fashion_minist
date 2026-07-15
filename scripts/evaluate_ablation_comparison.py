"""
比较完整 CNN 和删除第二卷积层后的 CNN。

完整模型：
cnn_adam_seed{seed}

消融模型：
cnn_one_block_adam_seed{seed}

评估指标：
- Accuracy
- Macro-Precision
- Macro-Recall
- Macro-F1
- 参数量
"""

import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from dataset import CLASS_NAMES, create_dataloaders
from models import build_model


OUTPUT_DIR = Path("./outputs")

TRAIN_SEEDS = [42, 123, 2026]

EXPERIMENTS = [
    {
        "variant_name": "full",
        "model_name": "cnn",
        "run_name_template": "cnn_adam_seed{seed}",
    },
    {
        "variant_name": "one_block",
        "model_name": "cnn_one_block",
        "run_name_template": "cnn_one_block_adam_seed{seed}",
    },
]


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator


def evaluate_checkpoint(
    experiment,
    train_seed,
    test_dataloader,
    device,
):
    variant_name = experiment["variant_name"]
    model_name = experiment["model_name"]

    run_name = experiment[
        "run_name_template"
    ].format(seed=train_seed)

    checkpoint_path = (
        OUTPUT_DIR
        / run_name
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        print("缺少 checkpoint：", checkpoint_path)
        return None

    print("\n================================")
    print("模型版本：", variant_name)
    print("模型名称：", model_name)
    print("训练种子：", train_seed)
    print("Checkpoint：", checkpoint_path)

    model = build_model(model_name).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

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

    confusion_matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64,
    )

    with torch.no_grad():
        for images, labels in test_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            indices = (
                labels * num_classes
                + predictions
            )

            batch_matrix = torch.bincount(
                indices,
                minlength=(
                    num_classes * num_classes
                ),
            ).reshape(
                num_classes,
                num_classes,
            )

            confusion_matrix += batch_matrix.cpu()

    class_metrics = []

    for class_index in range(num_classes):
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
            class_index,
        ].sum().item()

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

        class_metrics.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    correct = (
        confusion_matrix.diag().sum().item()
    )

    total = confusion_matrix.sum().item()

    accuracy = safe_divide(
        correct,
        total,
    )

    macro_precision = mean(
        result["precision"]
        for result in class_metrics
    )

    macro_recall = mean(
        result["recall"]
        for result in class_metrics
    )

    macro_f1 = mean(
        result["f1"]
        for result in class_metrics
    )

    result = {
        "variant_name": variant_name,
        "model_name": model_name,
        "optimizer_name": "adam",
        "learning_rate": 0.001,
        "train_seed": train_seed,
        "parameter_count": parameter_count,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "checkpoint_path": str(
            checkpoint_path
        ),
    }

    print("参数量：", parameter_count)
    print(f"Accuracy：{accuracy:.2%}")
    print(
        f"Macro-Precision："
        f"{macro_precision:.2%}"
    )
    print(
        f"Macro-Recall："
        f"{macro_recall:.2%}"
    )
    print(f"Macro-F1：{macro_f1:.2%}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("当前计算设备：", device)

    (
        _,
        _,
        _,
        _,
        _,
        test_dataloader,
    ) = create_dataloaders()

    all_results = []

    for experiment in EXPERIMENTS:
        for train_seed in TRAIN_SEEDS:
            result = evaluate_checkpoint(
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

    # 保存六次独立实验结果
    all_runs_path = (
        OUTPUT_DIR
        / "ablation_comparison_all_runs.csv"
    )

    fieldnames = [
        "variant_name",
        "model_name",
        "optimizer_name",
        "learning_rate",
        "train_seed",
        "parameter_count",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "checkpoint_path",
    ]

    with all_runs_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_results)

    # 多随机种子汇总
    summary_results = []

    print("\n================================")
    print("===== CNN 结构消融结果 =====")

    for experiment in EXPERIMENTS:
        variant_name = experiment[
            "variant_name"
        ]

        variant_results = [
            result
            for result in all_results
            if result["variant_name"]
            == variant_name
        ]

        if len(variant_results) < 2:
            print(
                f"{variant_name} 实验不足两次，"
                "无法计算标准差。"
            )
            continue

        accuracy_values = [
            result["accuracy"]
            for result in variant_results
        ]

        f1_values = [
            result["macro_f1"]
            for result in variant_results
        ]

        summary = {
            "variant_name": variant_name,
            "model_name": experiment[
                "model_name"
            ],
            "num_runs": len(
                variant_results
            ),
            "parameter_count": variant_results[
                0
            ]["parameter_count"],
            "accuracy_mean": mean(
                accuracy_values
            ),
            "accuracy_std": stdev(
                accuracy_values
            ),
            "macro_f1_mean": mean(
                f1_values
            ),
            "macro_f1_std": stdev(
                f1_values
            ),
        }

        summary_results.append(summary)

        print(f"\n{variant_name.upper()}")
        print(
            "参数量：",
            summary["parameter_count"],
        )
        print(
            f"Accuracy："
            f"{summary['accuracy_mean']:.2%} "
            f"± {summary['accuracy_std']:.2%}"
        )
        print(
            f"Macro-F1："
            f"{summary['macro_f1_mean']:.2%} "
            f"± {summary['macro_f1_std']:.2%}"
        )

    summary_path = (
        OUTPUT_DIR
        / "ablation_comparison_summary.csv"
    )

    summary_fieldnames = [
        "variant_name",
        "model_name",
        "num_runs",
        "parameter_count",
        "accuracy_mean",
        "accuracy_std",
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
        writer.writerows(summary_results)

    # 计算完整模型相对消融模型的提升
    summary_by_variant = {
        result["variant_name"]: result
        for result in summary_results
    }

    if (
        "full" in summary_by_variant
        and "one_block" in summary_by_variant
    ):
        full_result = summary_by_variant["full"]
        ablated_result = summary_by_variant[
            "one_block"
        ]

        accuracy_difference = (
            full_result["accuracy_mean"]
            - ablated_result["accuracy_mean"]
        )

        f1_difference = (
            full_result["macro_f1_mean"]
            - ablated_result["macro_f1_mean"]
        )

        parameter_difference = (
            full_result["parameter_count"]
            - ablated_result["parameter_count"]
        )

        print("\n================================")
        print("===== 第二卷积层的贡献 =====")
        print(
            f"Accuracy 差值："
            f"{accuracy_difference:+.2%}"
        )
        print(
            f"Macro-F1 差值："
            f"{f1_difference:+.2%}"
        )
        print(
            f"增加参数量："
            f"{parameter_difference}"
        )

    print("\n================================")
    print("单次实验结果：", all_runs_path)
    print("消融汇总结果：", summary_path)


if __name__ == "__main__":
    main()