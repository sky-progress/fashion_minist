import csv

import matplotlib.pyplot as plt


history_path = "./outputs/mlp_seed42/history.csv"

epochs = []
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []


# 读取CSV文件
with open(
    history_path,
    mode="r",
    encoding="utf-8-sig",
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        epochs.append(int(row["epoch"]))

        train_losses.append(
            float(row["train_loss"])
        )

        val_losses.append(
            float(row["val_loss"])
        )

        train_accuracies.append(
            float(row["train_accuracy"])
        )

        val_accuracies.append(
            float(row["val_accuracy"])
        )


# 绘制损失曲线
plt.figure()

plt.plot(
    epochs,
    train_losses,
    marker="o",
    label="Train Loss",
)

plt.plot(
    epochs,
    val_losses,
    marker="o",
    label="Validation Loss",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()

plt.savefig(
    "./outputs/loss_curve.png",
    dpi=150,
    bbox_inches="tight",
)

plt.show()


# 绘制准确率曲线
plt.figure()

plt.plot(
    epochs,
    train_accuracies,
    marker="o",
    label="Train Accuracy",
)

plt.plot(
    epochs,
    val_accuracies,
    marker="o",
    label="Validation Accuracy",
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    "./outputs/accuracy_curve.png",
    dpi=150,
    bbox_inches="tight",
)

plt.show()