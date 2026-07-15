import csv

import matplotlib

# 非交互式后端，只保存图片
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import (
    MODEL_NAME,
    RUN_DIR,
    TRAIN_SEED,
)


def main():
    confusion_csv_path = (
        RUN_DIR / "confusion_matrix.csv"
    )

    if not confusion_csv_path.exists():
        raise FileNotFoundError(
            f"没有找到混淆矩阵：{confusion_csv_path}"
        )

    with confusion_csv_path.open(
        mode="r",
        encoding="utf-8-sig",
    ) as file:
        rows = list(csv.reader(file))

    # 第一行去掉 true/pred，剩下的是类别名称
    class_names = rows[0][1:]

    # 每行去掉第一个真实类别名称，剩下的是数字
    confusion_matrix = np.array(
        [
            [int(value) for value in row[1:]]
            for row in rows[1:]
        ]
    )

    num_classes = len(class_names)

    plt.figure(figsize=(10, 8))
    plt.imshow(confusion_matrix)

    plt.title(
        f"Confusion Matrix - "
        f"{MODEL_NAME.upper()} seed={TRAIN_SEED}"
    )

    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    plt.xticks(
        range(num_classes),
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        range(num_classes),
        class_names,
    )

    for true_index in range(num_classes):
        for pred_index in range(num_classes):
            value = confusion_matrix[
                true_index,
                pred_index
            ]

            plt.text(
                pred_index,
                true_index,
                str(value),
                ha="center",
                va="center",
                fontsize=7,
            )

    plt.tight_layout()

    output_path = (
        RUN_DIR / "confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("混淆矩阵图片已保存：", output_path)


if __name__ == "__main__":
    main()