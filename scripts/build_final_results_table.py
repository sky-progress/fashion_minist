"""
整合当前项目已经生成的实验结果。

输出两张最终表：

1. final_performance_table.csv
   - MLP + SGD
   - Full CNN + SGD
   - Full CNN + Adam
   - One-Block CNN + Adam

2. final_efficiency_table.csv
   - Full CNN + Adam
   - One-Block CNN + Adam

说明：
性能表使用三个随机种子的平均值和标准差。
效率表使用 GTX 1650 Ti、batch_size=128 的微基准结果。
"""

import csv
from pathlib import Path

from models import build_model


OUTPUT_DIR = Path("./outputs")


def read_csv_rows(csv_path):
    """读取 CSV，并返回字典列表。"""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"没有找到结果文件：{csv_path}"
        )

    with csv_path.open(
        mode="r",
        encoding="utf-8-sig",
    ) as file:
        return list(csv.DictReader(file))


def find_row(rows, field_name, target_value):
    """根据指定字段寻找一行结果。"""

    for row in rows:
        if row[field_name] == target_value:
            return row

    raise ValueError(
        f"没有找到 {field_name}={target_value} 的结果。"
    )


def count_parameters(model_name):
    """统计模型总参数量。"""

    model = build_model(model_name)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    return parameter_count


def format_percentage(mean_value, std_value):
    """将小数格式化成百分比均值 ± 标准差。"""

    return (
        f"{float(mean_value):.2%} "
        f"± {float(std_value):.2%}"
    )


def build_performance_table():
    """
    生成最终性能对比表。
    """

    evaluation_summary = read_csv_rows(
        OUTPUT_DIR / "evaluation_summary.csv"
    )

    optimizer_summary = read_csv_rows(
        OUTPUT_DIR
        / "optimizer_comparison_summary.csv"
    )

    ablation_summary = read_csv_rows(
        OUTPUT_DIR
        / "ablation_comparison_summary.csv"
    )

    # ------------------------------------------------------
    # 1. MLP + SGD
    # ------------------------------------------------------
    mlp_row = find_row(
        evaluation_summary,
        "model_name",
        "mlp",
    )

    # ------------------------------------------------------
    # 2. Full CNN + SGD
    # ------------------------------------------------------
    cnn_sgd_row = find_row(
        optimizer_summary,
        "optimizer_name",
        "sgd",
    )

    # ------------------------------------------------------
    # 3. Full CNN + Adam
    # ------------------------------------------------------
    cnn_adam_row = find_row(
        optimizer_summary,
        "optimizer_name",
        "adam",
    )

    # ------------------------------------------------------
    # 4. One-Block CNN + Adam
    # ------------------------------------------------------
    one_block_row = find_row(
        ablation_summary,
        "variant_name",
        "one_block",
    )

    performance_results = [
        {
            "configuration":
                "MLP + SGD",
            "model_name":
                "mlp",
            "optimizer_name":
                "sgd",
            "learning_rate":
                0.01,
            "num_runs":
                int(mlp_row["num_runs"]),
            "parameter_count":
                count_parameters("mlp"),
            "accuracy_mean":
                float(mlp_row["accuracy_mean"]),
            "accuracy_std":
                float(mlp_row["accuracy_std"]),
            "macro_f1_mean":
                float(mlp_row["macro_f1_mean"]),
            "macro_f1_std":
                float(mlp_row["macro_f1_std"]),
        },
        {
            "configuration":
                "Full CNN + SGD",
            "model_name":
                "cnn",
            "optimizer_name":
                "sgd",
            "learning_rate":
                float(
                    cnn_sgd_row["learning_rate"]
                ),
            "num_runs":
                int(cnn_sgd_row["num_runs"]),
            "parameter_count":
                count_parameters("cnn"),
            "accuracy_mean":
                float(
                    cnn_sgd_row["accuracy_mean"]
                ),
            "accuracy_std":
                float(
                    cnn_sgd_row["accuracy_std"]
                ),
            "macro_f1_mean":
                float(
                    cnn_sgd_row["macro_f1_mean"]
                ),
            "macro_f1_std":
                float(
                    cnn_sgd_row["macro_f1_std"]
                ),
        },
        {
            "configuration":
                "Full CNN + Adam",
            "model_name":
                "cnn",
            "optimizer_name":
                "adam",
            "learning_rate":
                float(
                    cnn_adam_row["learning_rate"]
                ),
            "num_runs":
                int(cnn_adam_row["num_runs"]),
            "parameter_count":
                count_parameters("cnn"),
            "accuracy_mean":
                float(
                    cnn_adam_row["accuracy_mean"]
                ),
            "accuracy_std":
                float(
                    cnn_adam_row["accuracy_std"]
                ),
            "macro_f1_mean":
                float(
                    cnn_adam_row["macro_f1_mean"]
                ),
            "macro_f1_std":
                float(
                    cnn_adam_row["macro_f1_std"]
                ),
        },
        {
            "configuration":
                "One-Block CNN + Adam",
            "model_name":
                "cnn_one_block",
            "optimizer_name":
                "adam",
            "learning_rate":
                0.001,
            "num_runs":
                int(one_block_row["num_runs"]),
            "parameter_count":
                int(
                    one_block_row[
                        "parameter_count"
                    ]
                ),
            "accuracy_mean":
                float(
                    one_block_row["accuracy_mean"]
                ),
            "accuracy_std":
                float(
                    one_block_row["accuracy_std"]
                ),
            "macro_f1_mean":
                float(
                    one_block_row["macro_f1_mean"]
                ),
            "macro_f1_std":
                float(
                    one_block_row["macro_f1_std"]
                ),
        },
    ]

    output_path = (
        OUTPUT_DIR
        / "final_performance_table.csv"
    )

    fieldnames = [
        "configuration",
        "model_name",
        "optimizer_name",
        "learning_rate",
        "num_runs",
        "parameter_count",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]

    with output_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            performance_results
        )

    print("===== 最终性能表 =====")

    for result in performance_results:
        accuracy_text = format_percentage(
            result["accuracy_mean"],
            result["accuracy_std"],
        )

        macro_f1_text = format_percentage(
            result["macro_f1_mean"],
            result["macro_f1_std"],
        )

        print(
            f"{result['configuration']:<24} "
            f"参数量={result['parameter_count']:>7d}, "
            f"Accuracy={accuracy_text}, "
            f"Macro-F1={macro_f1_text}"
        )

    print("\n性能表已保存：", output_path)

    return performance_results


def build_efficiency_table(
    performance_results,
):
    """
    生成 Full CNN 与 One-Block CNN 的效率表。
    """

    inference_rows = read_csv_rows(
        OUTPUT_DIR
        / "model_efficiency_comparison.csv"
    )

    training_rows = read_csv_rows(
        OUTPUT_DIR
        / "training_efficiency_comparison.csv"
    )

    full_inference = find_row(
        inference_rows,
        "variant_name",
        "full",
    )

    one_block_inference = find_row(
        inference_rows,
        "variant_name",
        "one_block",
    )

    full_training = find_row(
        training_rows,
        "variant_name",
        "full",
    )

    one_block_training = find_row(
        training_rows,
        "variant_name",
        "one_block",
    )

    performance_by_configuration = {
        result["configuration"]: result
        for result in performance_results
    }

    full_performance = (
        performance_by_configuration[
            "Full CNN + Adam"
        ]
    )

    one_block_performance = (
        performance_by_configuration[
            "One-Block CNN + Adam"
        ]
    )

    efficiency_results = [
        {
            "variant_name":
                "full",
            "configuration":
                "Full CNN + Adam",
            "parameter_count":
                int(
                    full_inference[
                        "parameter_count"
                    ]
                ),
            "model_size_mb":
                float(
                    full_inference[
                        "model_size_mb"
                    ]
                ),
            "checkpoint_size_mb":
                float(
                    full_inference[
                        "checkpoint_size_mb"
                    ]
                ),
            "training_step_latency_ms":
                float(
                    full_training[
                        "step_latency_mean_ms"
                    ]
                ),
            "training_throughput":
                float(
                    full_training[
                        "throughput_mean_samples_per_sec"
                    ]
                ),
            "peak_gpu_memory_mb":
                float(
                    full_training[
                        "peak_gpu_memory_mb"
                    ]
                ),
            "inference_batch_latency_ms":
                float(
                    full_inference[
                        "batch_latency_mean_ms"
                    ]
                ),
            "inference_throughput":
                float(
                    full_inference[
                        "throughput_mean_samples_per_sec"
                    ]
                ),
            "accuracy_mean":
                full_performance[
                    "accuracy_mean"
                ],
            "macro_f1_mean":
                full_performance[
                    "macro_f1_mean"
                ],
        },
        {
            "variant_name":
                "one_block",
            "configuration":
                "One-Block CNN + Adam",
            "parameter_count":
                int(
                    one_block_inference[
                        "parameter_count"
                    ]
                ),
            "model_size_mb":
                float(
                    one_block_inference[
                        "model_size_mb"
                    ]
                ),
            "checkpoint_size_mb":
                float(
                    one_block_inference[
                        "checkpoint_size_mb"
                    ]
                ),
            "training_step_latency_ms":
                float(
                    one_block_training[
                        "step_latency_mean_ms"
                    ]
                ),
            "training_throughput":
                float(
                    one_block_training[
                        "throughput_mean_samples_per_sec"
                    ]
                ),
            "peak_gpu_memory_mb":
                float(
                    one_block_training[
                        "peak_gpu_memory_mb"
                    ]
                ),
            "inference_batch_latency_ms":
                float(
                    one_block_inference[
                        "batch_latency_mean_ms"
                    ]
                ),
            "inference_throughput":
                float(
                    one_block_inference[
                        "throughput_mean_samples_per_sec"
                    ]
                ),
            "accuracy_mean":
                one_block_performance[
                    "accuracy_mean"
                ],
            "macro_f1_mean":
                one_block_performance[
                    "macro_f1_mean"
                ],
        },
    ]

    output_path = (
        OUTPUT_DIR
        / "final_efficiency_table.csv"
    )

    fieldnames = [
        "variant_name",
        "configuration",
        "parameter_count",
        "model_size_mb",
        "checkpoint_size_mb",
        "training_step_latency_ms",
        "training_throughput",
        "peak_gpu_memory_mb",
        "inference_batch_latency_ms",
        "inference_throughput",
        "accuracy_mean",
        "macro_f1_mean",
    ]

    with output_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            efficiency_results
        )

    print("\n===== 最终效率表 =====")

    for result in efficiency_results:
        print(
            f"{result['configuration']:<24} "
            f"参数量={result['parameter_count']:>7d}, "
            f"训练延迟="
            f"{result['training_step_latency_ms']:.3f} ms, "
            f"推理延迟="
            f"{result['inference_batch_latency_ms']:.3f} ms, "
            f"显存="
            f"{result['peak_gpu_memory_mb']:.2f} MB"
        )

    print("\n效率表已保存：", output_path)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    performance_results = (
        build_performance_table()
    )

    build_efficiency_table(
        performance_results
    )


if __name__ == "__main__":
    main()