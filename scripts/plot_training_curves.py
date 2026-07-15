"""
绘制不同实验配置的训练曲线。

比较对象：
1. MLP + SGD
2. Full CNN + SGD
3. Full CNN + Adam
4. One-Block CNN + Adam

统一使用 seed=42 的训练记录作为代表性曲线。

输出：
- outputs/training_loss_comparison.png
- outputs/validation_accuracy_comparison.png
"""

import csv
from pathlib import Path

import matplotlib

# 使用非交互式后端，只保存图片，不弹出窗口。
# 同时避免之前 PyTorch 与 Matplotlib 同进程产生的 OpenMP 冲突。
matplotlib.use("Agg")

import matplotlib.pyplot as plt


OUTPUT_DIR = Path("./outputs")


EXPERIMENTS = [
    {
        "name": "MLP + SGD",
        "history_path": (
            OUTPUT_DIR
            / "mlp_seed42"
            / "history.csv"
        ),
    },
    {
        "name": "Full CNN + SGD",
        "history_path": (
            OUTPUT_DIR
            / "cnn_seed42"
            / "history.csv"
        ),
    },
    {
        "name": "Full CNN + Adam",
        "history_path": (
            OUTPUT_DIR
            / "cnn_adam_seed42"
            / "history.csv"
        ),
    },
    {
        "name": "One-Block CNN + Adam",
        "history_path": (
            OUTPUT_DIR
            / "cnn_one_block_adam_seed42"
            / "history.csv"
        ),
    },
]


def read_history(history_path):
    """
    读取一次实验的 history.csv。

    返回：
    {
        "epoch": [...],
        "train_loss": [...],
        "train_accuracy": [...],
        "val_loss": [...],
        "val_accuracy": [...]
    }
    """

    if not history_path.exists():
        raise FileNotFoundError(
            f"没有找到训练历史文件：{history_path}"
        )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    with history_path.open(
        mode="r",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            history["epoch"].append(
                int(row["epoch"])
            )

            history["train_loss"].append(
                float(row["train_loss"])
            )

            history["train_accuracy"].append(
                float(row["train_accuracy"])
            )

            history["val_loss"].append(
                float(row["val_loss"])
            )

            history["val_accuracy"].append(
                float(row["val_accuracy"])
            )

    return history


def load_all_histories():
    """
    读取所有实验的训练历史。
    """

    all_histories = []

    for experiment in EXPERIMENTS:
        history = read_history(
            experiment["history_path"]
        )

        all_histories.append(
            {
                "name": experiment["name"],
                "history": history,
            }
        )

        print(
            f"已读取：{experiment['name']} "
            f"({len(history['epoch'])} epochs)"
        )

    return all_histories


def plot_training_loss(all_histories):
    """
    绘制训练损失曲线。
    """

    plt.figure(figsize=(10, 6))

    for experiment in all_histories:
        history = experiment["history"]

        plt.plot(
            history["epoch"],
            history["train_loss"],
            marker="o",
            markersize=3,
            label=experiment["name"],
        )

    plt.title(
        "Training Loss Comparison (seed=42)"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.legend()
    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "training_loss_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("训练损失曲线：", output_path)


def plot_validation_accuracy(all_histories):
    """
    绘制验证准确率曲线。
    """

    plt.figure(figsize=(10, 6))

    for experiment in all_histories:
        history = experiment["history"]

        # CSV 中的准确率是 0～1，
        # 乘以 100 后显示为百分数。
        val_accuracy_percent = [
            accuracy * 100
            for accuracy in history[
                "val_accuracy"
            ]
        ]

        plt.plot(
            history["epoch"],
            val_accuracy_percent,
            marker="o",
            markersize=3,
            label=experiment["name"],
        )

    plt.title(
        "Validation Accuracy Comparison (seed=42)"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.legend()
    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "validation_accuracy_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("验证准确率曲线：", output_path)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_histories = load_all_histories()

    plot_training_loss(
        all_histories
    )

    plot_validation_accuracy(
        all_histories
    )

    print("\n===== 训练曲线生成完成 =====")


if __name__ == "__main__":
    main()