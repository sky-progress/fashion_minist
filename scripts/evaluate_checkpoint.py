"""
评估已经训练完成的模型 checkpoint。

完整流程：
读取配置
→ 创建测试集 DataLoader
→ 创建模型
→ 加载最佳 checkpoint
→ 在测试集上推理
→ 生成混淆矩阵
→ 计算 Accuracy、Precision、Recall、F1
→ 保存详细评估结果
"""

import csv

import torch

from config import (
    BEST_MODEL_PATH,
    MODEL_NAME,
    RUN_DIR,
    TRAIN_SEED,
)
from dataset import CLASS_NAMES, create_dataloaders
from models import build_model
from utils import save_json


def safe_divide(numerator, denominator):
    """
    安全除法。

    当分母为 0 时返回 0，避免程序报错。
    """
    if denominator == 0:
        return 0.0

    return numerator / denominator


def main():
    # ----------------------------------------------------------
    # 1. 准备运行设备和输出目录
    # ----------------------------------------------------------
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("当前设备：", device)
    print("分析模型：", MODEL_NAME)
    print("训练种子：", TRAIN_SEED)
    print("Checkpoint：", BEST_MODEL_PATH)

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{BEST_MODEL_PATH}"
        )

    # ----------------------------------------------------------
    # 2. 创建测试集 DataLoader
    # ----------------------------------------------------------
    (
        _,
        _,
        _,
        _,
        _,
        test_dataloader,
    ) = create_dataloaders()

    # ----------------------------------------------------------
    # 3. 创建模型并加载最佳 checkpoint
    # ----------------------------------------------------------
    model = build_model(MODEL_NAME).to(device)

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 切换到评估模式
    model.eval()

    # ----------------------------------------------------------
    # 4. 创建混淆矩阵
    #
    # 行：真实类别
    # 列：预测类别
    # ----------------------------------------------------------
    num_classes = len(CLASS_NAMES)

    confusion_matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64,
    )

    # ----------------------------------------------------------
    # 5. 在测试集上推理
    # ----------------------------------------------------------
    with torch.no_grad():
        for images, labels in test_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            )

            # 将二维坐标：
            #   真实类别、预测类别
            # 转换成一维编号。
            #
            # 例如 num_classes=10：
            # 真实类别=2，预测类别=5
            # index = 2 * 10 + 5 = 25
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

    # ----------------------------------------------------------
    # 6. 计算每个类别的指标
    # ----------------------------------------------------------
    print(
        "\n===== 每个类别的评价指标 ====="
    )

    class_results = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):
        # TP：
        # 真实类别和预测类别都是当前类别
        true_positive = confusion_matrix[
            class_index,
            class_index,
        ].item()

        # 当前类别的真实样本总数
        # 即混淆矩阵当前行之和
        actual_total = confusion_matrix[
            class_index,
            :
        ].sum().item()

        # 被模型预测成当前类别的样本总数
        # 即混淆矩阵当前列之和
        predicted_total = confusion_matrix[
            :,
            class_index
        ].sum().item()

        # FP：
        # 真实不是当前类别，
        # 但模型预测成了当前类别
        false_positive = (
            predicted_total
            - true_positive
        )

        # FN：
        # 真实是当前类别，
        # 但模型预测成了其他类别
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

        class_record = {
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

        class_results.append(
            class_record
        )

        print(
            f"{class_index}: "
            f"{class_name:<12} "
            f"Precision={precision:.2%}, "
            f"Recall={recall:.2%}, "
            f"F1={f1:.2%}"
        )

    # ----------------------------------------------------------
    # 7. 计算整体指标
    # ----------------------------------------------------------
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

    macro_precision = (
        sum(
            result["precision"]
            for result in class_results
        )
        / len(class_results)
    )

    macro_recall = (
        sum(
            result["recall"]
            for result in class_results
        )
        / len(class_results)
    )

    macro_f1 = (
        sum(
            result["f1"]
            for result in class_results
        )
        / len(class_results)
    )

    print(
        "\n===== 整体评价指标 ====="
    )

    print(
        f"Accuracy："
        f"{overall_accuracy:.2%}"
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
        f"Macro-F1："
        f"{macro_f1:.2%}"
    )

    # ----------------------------------------------------------
    # 8. 保存每类别指标
    # ----------------------------------------------------------
    class_metrics_path = (
        RUN_DIR / "class_metrics.csv"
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

    # ----------------------------------------------------------
    # 9. 保存混淆矩阵 CSV
    # ----------------------------------------------------------
    confusion_csv_path = (
        RUN_DIR / "confusion_matrix.csv"
    )

    with confusion_csv_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)

        # 第一行写入预测类别名称
        writer.writerow(
            ["true/pred"]
            + CLASS_NAMES
        )

        # 每一行：
        # 真实类别名称 + 混淆矩阵数值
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

    # ----------------------------------------------------------
    # 10. 保存整体指标 JSON
    # ----------------------------------------------------------
    summary_metrics = {
        "model_name": MODEL_NAME,
        "train_seed": TRAIN_SEED,
        "checkpoint_path": str(
            BEST_MODEL_PATH
        ),
        "num_test_samples": overall_total,
        "overall_accuracy": overall_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    analysis_metrics_path = (
        RUN_DIR
        / "analysis_metrics.json"
    )

    save_json(
        data=summary_metrics,
        save_path=analysis_metrics_path,
    )

    # ----------------------------------------------------------
    # 11. 打印输出文件
    # ----------------------------------------------------------
    print(
        "\n===== 分析结果文件 ====="
    )

    print(
        "每类别指标：",
        class_metrics_path,
    )

    print(
        "整体指标：",
        analysis_metrics_path,
    )

    print(
        "混淆矩阵 CSV：",
        confusion_csv_path,
    )


if __name__ == "__main__":
    main()