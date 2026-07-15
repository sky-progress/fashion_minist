import csv
import json
from pathlib import Path
from statistics import mean, stdev


OUTPUT_DIR = Path("./outputs")
MODELS = ["mlp", "cnn"]
SEEDS = [42, 123, 2026]

all_results = []


# 读取六组实验结果
for model_name in MODELS:
    for seed in SEEDS:
        metrics_path = (
            OUTPUT_DIR
            / f"{model_name}_seed{seed}"
            / "metrics.json"
        )

        if not metrics_path.exists():
            print("缺少实验结果：", metrics_path)
            continue

        with metrics_path.open(
            mode="r",
            encoding="utf-8",
        ) as file:
            metrics = json.load(file)

        all_results.append(metrics)


# 打印每次实验
print("===== 每次实验结果 =====")

for result in all_results:
    print(
        f"模型：{result['model_name']}, "
        f"seed：{result['train_seed']}, "
        f"最佳epoch：{result['best_epoch']}, "
        f"验证准确率：{result['best_val_accuracy']:.2%}, "
        f"测试准确率：{result['test_accuracy']:.2%}"
    )


# 按模型汇总
summary_results = []

print("\n===== 多随机种子汇总 =====")

for model_name in MODELS:
    model_results = [
        result
        for result in all_results
        if result["model_name"] == model_name
    ]

    test_accuracies = [
        result["test_accuracy"]
        for result in model_results
    ]

    val_accuracies = [
        result["best_val_accuracy"]
        for result in model_results
    ]

    test_mean = mean(test_accuracies)
    test_std = stdev(test_accuracies)

    val_mean = mean(val_accuracies)
    val_std = stdev(val_accuracies)

    summary = {
        "model_name": model_name,
        "num_runs": len(model_results),
        "val_accuracy_mean": val_mean,
        "val_accuracy_std": val_std,
        "test_accuracy_mean": test_mean,
        "test_accuracy_std": test_std,
    }

    summary_results.append(summary)

    print(
        f"{model_name.upper()}："
        f"验证准确率 {val_mean:.2%} ± {val_std:.2%}，"
        f"测试准确率 {test_mean:.2%} ± {test_std:.2%}"
    )


# 保存每次实验结果
runs_path = OUTPUT_DIR / "all_runs.csv"

with runs_path.open(
    mode="w",
    newline="",
    encoding="utf-8-sig",
) as file:
    fieldnames = list(all_results[0].keys())

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(all_results)


# 保存汇总结果
summary_path = OUTPUT_DIR / "summary_results.csv"

with summary_path.open(
    mode="w",
    newline="",
    encoding="utf-8-sig",
) as file:
    fieldnames = [
        "model_name",
        "num_runs",
        "val_accuracy_mean",
        "val_accuracy_std",
        "test_accuracy_mean",
        "test_accuracy_std",
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(summary_results)


print("\n每次实验结果：", runs_path)
print("汇总实验结果：", summary_path)