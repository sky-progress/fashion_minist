"""
汇总 MLP 和 CNN 在多个随机种子下的逐类别评价指标。

输入：
outputs/
├── mlp_seed42/class_metrics.csv
├── mlp_seed123/class_metrics.csv
├── mlp_seed2026/class_metrics.csv
├── cnn_seed42/class_metrics.csv
├── cnn_seed123/class_metrics.csv
└── cnn_seed2026/class_metrics.csv

输出：
outputs/class_metrics_summary.csv

主要回答：
1. CNN 在哪些类别上优于 MLP？
2. 哪些类别上 CNN 反而更差？
3. 这些差异在多个随机种子下是否稳定？
"""

import csv
from pathlib import Path
from statistics import mean, stdev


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


def read_class_metrics(model_name, train_seed):
    """
    读取一次实验的 class_metrics.csv。
    """

    metrics_path = (
        OUTPUT_DIR
        / f"{model_name}_seed{train_seed}"
        / "class_metrics.csv"
    )

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"没有找到逐类别指标文件：{metrics_path}"
        )

    with metrics_path.open(
        mode="r",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        results = []

        for row in reader:
            results.append(
                {
                    "class_index": int(
                        row["class_index"]
                    ),
                    "class_name": row[
                        "class_name"
                    ],
                    "precision": float(
                        row["precision"]
                    ),
                    "recall": float(
                        row["recall"]
                    ),
                    "f1": float(
                        row["f1"]
                    ),
                }
            )

    return results


def calculate_mean_std(values):
    """
    计算平均值和样本标准差。
    """

    average = mean(values)

    if len(values) >= 2:
        standard_deviation = stdev(values)
    else:
        standard_deviation = 0.0

    return average, standard_deviation


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 保存所有模型、所有种子下的逐类别结果
    all_results = {
        model_name: {}
        for model_name in MODEL_NAMES
    }

    # ------------------------------------------------------
    # 1. 读取六组实验结果
    # ------------------------------------------------------
    for model_name in MODEL_NAMES:
        for train_seed in TRAIN_SEEDS:
            class_metrics = read_class_metrics(
                model_name=model_name,
                train_seed=train_seed,
            )

            for record in class_metrics:
                class_index = record[
                    "class_index"
                ]

                if class_index not in all_results[
                    model_name
                ]:
                    all_results[model_name][
                        class_index
                    ] = {
                        "class_name": record[
                            "class_name"
                        ],
                        "precision_values": [],
                        "recall_values": [],
                        "f1_values": [],
                    }

                class_record = all_results[
                    model_name
                ][class_index]

                class_record[
                    "precision_values"
                ].append(
                    record["precision"]
                )

                class_record[
                    "recall_values"
                ].append(
                    record["recall"]
                )

                class_record[
                    "f1_values"
                ].append(
                    record["f1"]
                )

    # ------------------------------------------------------
    # 2. 汇总每个类别的平均值和标准差
    # ------------------------------------------------------
    summary_results = []

    class_indices = sorted(
        all_results["mlp"].keys()
    )

    for class_index in class_indices:
        class_name = all_results[
            "mlp"
        ][class_index]["class_name"]

        mlp_record = all_results[
            "mlp"
        ][class_index]

        cnn_record = all_results[
            "cnn"
        ][class_index]

        (
            mlp_precision_mean,
            mlp_precision_std,
        ) = calculate_mean_std(
            mlp_record["precision_values"]
        )

        (
            mlp_recall_mean,
            mlp_recall_std,
        ) = calculate_mean_std(
            mlp_record["recall_values"]
        )

        (
            mlp_f1_mean,
            mlp_f1_std,
        ) = calculate_mean_std(
            mlp_record["f1_values"]
        )

        (
            cnn_precision_mean,
            cnn_precision_std,
        ) = calculate_mean_std(
            cnn_record["precision_values"]
        )

        (
            cnn_recall_mean,
            cnn_recall_std,
        ) = calculate_mean_std(
            cnn_record["recall_values"]
        )

        (
            cnn_f1_mean,
            cnn_f1_std,
        ) = calculate_mean_std(
            cnn_record["f1_values"]
        )

        summary_results.append(
            {
                "class_index": class_index,
                "class_name": class_name,

                "mlp_precision_mean":
                    mlp_precision_mean,
                "mlp_precision_std":
                    mlp_precision_std,

                "mlp_recall_mean":
                    mlp_recall_mean,
                "mlp_recall_std":
                    mlp_recall_std,

                "mlp_f1_mean":
                    mlp_f1_mean,
                "mlp_f1_std":
                    mlp_f1_std,

                "cnn_precision_mean":
                    cnn_precision_mean,
                "cnn_precision_std":
                    cnn_precision_std,

                "cnn_recall_mean":
                    cnn_recall_mean,
                "cnn_recall_std":
                    cnn_recall_std,

                "cnn_f1_mean":
                    cnn_f1_mean,
                "cnn_f1_std":
                    cnn_f1_std,

                # 正数表示 CNN 更好
                "precision_difference":
                    cnn_precision_mean
                    - mlp_precision_mean,

                "recall_difference":
                    cnn_recall_mean
                    - mlp_recall_mean,

                "f1_difference":
                    cnn_f1_mean
                    - mlp_f1_mean,
            }
        )

    # ------------------------------------------------------
    # 3. 保存汇总结果
    # ------------------------------------------------------
    summary_path = (
        OUTPUT_DIR
        / "class_metrics_summary.csv"
    )

    with summary_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_index",
                "class_name",

                "mlp_precision_mean",
                "mlp_precision_std",
                "mlp_recall_mean",
                "mlp_recall_std",
                "mlp_f1_mean",
                "mlp_f1_std",

                "cnn_precision_mean",
                "cnn_precision_std",
                "cnn_recall_mean",
                "cnn_recall_std",
                "cnn_f1_mean",
                "cnn_f1_std",

                "precision_difference",
                "recall_difference",
                "f1_difference",
            ],
        )

        writer.writeheader()
        writer.writerows(
            summary_results
        )

    # ------------------------------------------------------
    # 4. 按 F1 差值排序并打印
    # ------------------------------------------------------
    sorted_results = sorted(
        summary_results,
        key=lambda result: result[
            "f1_difference"
        ],
        reverse=True,
    )

    print(
        "===== CNN 与 MLP 的逐类别 F1 对比 ====="
    )

    for result in sorted_results:
        print(
            f"{result['class_name']:<12} "
            f"MLP={result['mlp_f1_mean']:.2%} "
            f"± {result['mlp_f1_std']:.2%}, "
            f"CNN={result['cnn_f1_mean']:.2%} "
            f"± {result['cnn_f1_std']:.2%}, "
            f"差值={result['f1_difference']:+.2%}"
        )

    print(
        "\n逐类别汇总结果：",
        summary_path,
    )


if __name__ == "__main__":
    main()