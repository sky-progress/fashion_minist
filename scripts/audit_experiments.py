"""
审计项目中的正式实验结果。

检查内容：
1. 正式实验目录是否齐全
2. best_model.pt、history.csv、metrics.json 是否存在
3. 模型名称和训练种子是否正确
4. 数据划分种子是否固定为 42
5. history.csv 的 epoch 数是否完整
6. best_epoch 是否在合法范围内
7. metrics.json 与 checkpoint 中的最佳指标是否一致
8. 测试指标是否在合理范围内

输出：
- outputs/experiment_audit.csv
- outputs/experiment_audit_summary.json
"""

import csv
import json
from pathlib import Path

import torch


OUTPUT_DIR = Path("./outputs")

EXPECTED_DATA_SPLIT_SEED = 42

EXPECTED_RUNS = [
    # MLP + SGD
    {
        "run_name": "mlp_seed42",
        "model_name": "mlp",
        "optimizer_name": "sgd",
        "train_seed": 42,
    },
    {
        "run_name": "mlp_seed123",
        "model_name": "mlp",
        "optimizer_name": "sgd",
        "train_seed": 123,
    },
    {
        "run_name": "mlp_seed2026",
        "model_name": "mlp",
        "optimizer_name": "sgd",
        "train_seed": 2026,
    },

    # Full CNN + SGD
    {
        "run_name": "cnn_seed42",
        "model_name": "cnn",
        "optimizer_name": "sgd",
        "train_seed": 42,
    },
    {
        "run_name": "cnn_seed123",
        "model_name": "cnn",
        "optimizer_name": "sgd",
        "train_seed": 123,
    },
    {
        "run_name": "cnn_seed2026",
        "model_name": "cnn",
        "optimizer_name": "sgd",
        "train_seed": 2026,
    },

    # Full CNN + Adam
    {
        "run_name": "cnn_adam_seed42",
        "model_name": "cnn",
        "optimizer_name": "adam",
        "train_seed": 42,
    },
    {
        "run_name": "cnn_adam_seed123",
        "model_name": "cnn",
        "optimizer_name": "adam",
        "train_seed": 123,
    },
    {
        "run_name": "cnn_adam_seed2026",
        "model_name": "cnn",
        "optimizer_name": "adam",
        "train_seed": 2026,
    },

    # One-Block CNN + Adam
    {
        "run_name": "cnn_one_block_adam_seed42",
        "model_name": "cnn_one_block",
        "optimizer_name": "adam",
        "train_seed": 42,
    },
    {
        "run_name": "cnn_one_block_adam_seed123",
        "model_name": "cnn_one_block",
        "optimizer_name": "adam",
        "train_seed": 123,
    },
    {
        "run_name": "cnn_one_block_adam_seed2026",
        "model_name": "cnn_one_block",
        "optimizer_name": "adam",
        "train_seed": 2026,
    },
]


def read_json(path):
    """读取 JSON 文件。"""

    with path.open(
        mode="r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def read_history(path):
    """读取 history.csv。"""

    with path.open(
        mode="r",
        encoding="utf-8-sig",
    ) as file:
        return list(csv.DictReader(file))


def get_train_seed(data):
    """
    兼容新旧字段名称。

    新版：
    train_seed

    旧版：
    random_seed
    """

    if "train_seed" in data:
        return int(data["train_seed"])

    if "random_seed" in data:
        return int(data["random_seed"])

    return None


def values_close(value1, value2, tolerance=1e-8):
    """判断两个浮点数是否基本一致。"""

    return abs(
        float(value1) - float(value2)
    ) <= tolerance


def add_issue(issues, message):
    """记录审计问题。"""

    issues.append(message)


def audit_one_run(expected):
    """审计单个实验目录。"""

    run_name = expected["run_name"]
    run_dir = OUTPUT_DIR / run_name

    checkpoint_path = (
        run_dir / "best_model.pt"
    )

    history_path = (
        run_dir / "history.csv"
    )

    metrics_path = (
        run_dir / "metrics.json"
    )

    issues = []
    warnings = []

    result = {
        "run_name": run_name,
        "expected_model_name":
            expected["model_name"],
        "expected_optimizer_name":
            expected["optimizer_name"],
        "expected_train_seed":
            expected["train_seed"],
        "run_dir_exists":
            run_dir.exists(),
        "checkpoint_exists":
            checkpoint_path.exists(),
        "history_exists":
            history_path.exists(),
        "metrics_exists":
            metrics_path.exists(),
        "history_epochs": "",
        "expected_epochs": "",
        "best_epoch": "",
        "best_val_accuracy": "",
        "test_accuracy": "",
        "metrics_model_name": "",
        "metrics_optimizer_name": "",
        "metrics_train_seed": "",
        "metrics_data_split_seed": "",
        "checkpoint_epoch": "",
        "checkpoint_model_name": "",
        "checkpoint_train_seed": "",
        "status": "",
        "issues": "",
        "warnings": "",
    }

    # ------------------------------------------------------
    # 1. 检查目录和必要文件
    # ------------------------------------------------------
    if not run_dir.exists():
        add_issue(
            issues,
            f"实验目录不存在：{run_dir}",
        )

    if not checkpoint_path.exists():
        add_issue(
            issues,
            "缺少 best_model.pt",
        )

    if not history_path.exists():
        add_issue(
            issues,
            "缺少 history.csv",
        )

    if not metrics_path.exists():
        add_issue(
            issues,
            "缺少 metrics.json",
        )

    if issues:
        result["status"] = "FAIL"
        result["issues"] = " | ".join(issues)

        return result

    # ------------------------------------------------------
    # 2. 检查 metrics.json
    # ------------------------------------------------------
    try:
        metrics = read_json(
            metrics_path
        )
    except Exception as error:
        add_issue(
            issues,
            f"metrics.json 读取失败：{error}",
        )

        result["status"] = "FAIL"
        result["issues"] = " | ".join(issues)

        return result

    metrics_model_name = metrics.get(
        "model_name"
    )

    metrics_optimizer_name = metrics.get(
        "optimizer_name"
    )

    metrics_train_seed = get_train_seed(
        metrics
    )

    metrics_data_split_seed = metrics.get(
        "data_split_seed"
    )

    num_epochs = int(
        metrics.get("num_epochs", 0)
    )

    best_epoch = int(
        metrics.get("best_epoch", 0)
    )

    best_val_accuracy = float(
        metrics.get(
            "best_val_accuracy",
            -1.0,
        )
    )

    test_accuracy = float(
        metrics.get(
            "test_accuracy",
            -1.0,
        )
    )

    result[
        "metrics_model_name"
    ] = metrics_model_name

    result[
        "metrics_optimizer_name"
    ] = (
        metrics_optimizer_name
        if metrics_optimizer_name is not None
        else ""
    )

    result[
        "metrics_train_seed"
    ] = (
        metrics_train_seed
        if metrics_train_seed is not None
        else ""
    )

    result[
        "metrics_data_split_seed"
    ] = (
        metrics_data_split_seed
        if metrics_data_split_seed is not None
        else ""
    )

    result["expected_epochs"] = num_epochs
    result["best_epoch"] = best_epoch
    result[
        "best_val_accuracy"
    ] = best_val_accuracy
    result["test_accuracy"] = test_accuracy

    if (
        metrics_model_name
        != expected["model_name"]
    ):
        add_issue(
            issues,
            "metrics.json 中的模型名称错误："
            f"{metrics_model_name}",
        )

    if (
        metrics_train_seed
        != expected["train_seed"]
    ):
        add_issue(
            issues,
            "metrics.json 中的训练种子错误："
            f"{metrics_train_seed}",
        )

    if (
        metrics_data_split_seed
        != EXPECTED_DATA_SPLIT_SEED
    ):
        add_issue(
            issues,
            "数据划分种子不是 42："
            f"{metrics_data_split_seed}",
        )

    # 旧 SGD 实验可能还没有记录 optimizer_name
    if metrics_optimizer_name is None:
        warnings.append(
            "metrics.json 未记录 optimizer_name"
        )
    elif (
        metrics_optimizer_name
        != expected["optimizer_name"]
    ):
        add_issue(
            issues,
            "metrics.json 中的优化器错误："
            f"{metrics_optimizer_name}",
        )

    if num_epochs <= 0:
        add_issue(
            issues,
            f"num_epochs 非法：{num_epochs}",
        )

    if not (
        1 <= best_epoch <= num_epochs
    ):
        add_issue(
            issues,
            "best_epoch 超出合法范围："
            f"{best_epoch}/{num_epochs}",
        )

    if not (
        0.0 <= best_val_accuracy <= 1.0
    ):
        add_issue(
            issues,
            "best_val_accuracy 非法："
            f"{best_val_accuracy}",
        )

    if not (
        0.0 <= test_accuracy <= 1.0
    ):
        add_issue(
            issues,
            "test_accuracy 非法："
            f"{test_accuracy}",
        )

    # ------------------------------------------------------
    # 3. 检查 history.csv
    # ------------------------------------------------------
    try:
        history = read_history(
            history_path
        )
    except Exception as error:
        add_issue(
            issues,
            f"history.csv 读取失败：{error}",
        )
        history = []

    history_epochs = len(history)

    result[
        "history_epochs"
    ] = history_epochs

    if history_epochs != num_epochs:
        add_issue(
            issues,
            "history.csv 行数与 num_epochs 不一致："
            f"{history_epochs} != {num_epochs}",
        )

    if history:
        recorded_epochs = [
            int(row["epoch"])
            for row in history
        ]

        expected_epoch_sequence = list(
            range(
                1,
                history_epochs + 1,
            )
        )

        if (
            recorded_epochs
            != expected_epoch_sequence
        ):
            add_issue(
                issues,
                "history.csv 中的 epoch 序列不连续",
            )

        validation_accuracies = [
            float(
                row["val_accuracy"]
            )
            for row in history
        ]

        history_best_accuracy = max(
            validation_accuracies
        )

        history_best_epoch = (
            validation_accuracies.index(
                history_best_accuracy
            )
            + 1
        )

        if not values_close(
            history_best_accuracy,
            best_val_accuracy,
        ):
            add_issue(
                issues,
                "history.csv 最佳验证准确率与 "
                "metrics.json 不一致："
                f"{history_best_accuracy} != "
                f"{best_val_accuracy}",
            )

        if (
            history_best_epoch
            != best_epoch
        ):
            add_issue(
                issues,
                "history.csv 最佳 epoch 与 "
                "metrics.json 不一致："
                f"{history_best_epoch} != "
                f"{best_epoch}",
            )

    # ------------------------------------------------------
    # 4. 检查 checkpoint
    # ------------------------------------------------------
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as error:
        add_issue(
            issues,
            f"checkpoint 读取失败：{error}",
        )
        checkpoint = None

    if checkpoint is not None:
        checkpoint_epoch = checkpoint.get(
            "epoch"
        )

        checkpoint_model_name = (
            checkpoint.get("model_name")
        )

        checkpoint_train_seed = (
            get_train_seed(checkpoint)
        )

        checkpoint_val_accuracy = (
            checkpoint.get("val_accuracy")
        )

        checkpoint_data_split_seed = (
            checkpoint.get(
                "data_split_seed"
            )
        )

        checkpoint_optimizer_name = (
            checkpoint.get(
                "optimizer_name"
            )
        )

        result[
            "checkpoint_epoch"
        ] = (
            checkpoint_epoch
            if checkpoint_epoch is not None
            else ""
        )

        result[
            "checkpoint_model_name"
        ] = (
            checkpoint_model_name
            if checkpoint_model_name is not None
            else ""
        )

        result[
            "checkpoint_train_seed"
        ] = (
            checkpoint_train_seed
            if checkpoint_train_seed is not None
            else ""
        )

        if checkpoint_epoch != best_epoch:
            add_issue(
                issues,
                "checkpoint epoch 与 best_epoch "
                "不一致："
                f"{checkpoint_epoch} != "
                f"{best_epoch}",
            )

        if (
            checkpoint_model_name
            != expected["model_name"]
        ):
            add_issue(
                issues,
                "checkpoint 模型名称错误："
                f"{checkpoint_model_name}",
            )

        if (
            checkpoint_train_seed
            != expected["train_seed"]
        ):
            add_issue(
                issues,
                "checkpoint 训练种子错误："
                f"{checkpoint_train_seed}",
            )

        if (
            checkpoint_data_split_seed
            != EXPECTED_DATA_SPLIT_SEED
        ):
            add_issue(
                issues,
                "checkpoint 数据划分种子错误："
                f"{checkpoint_data_split_seed}",
            )

        if checkpoint_val_accuracy is None:
            add_issue(
                issues,
                "checkpoint 缺少 val_accuracy",
            )
        elif not values_close(
            checkpoint_val_accuracy,
            best_val_accuracy,
        ):
            add_issue(
                issues,
                "checkpoint 验证准确率与 "
                "metrics.json 不一致："
                f"{checkpoint_val_accuracy} != "
                f"{best_val_accuracy}",
            )

        if checkpoint_optimizer_name is None:
            warnings.append(
                "checkpoint 未记录 optimizer_name"
            )
        elif (
            checkpoint_optimizer_name
            != expected["optimizer_name"]
        ):
            add_issue(
                issues,
                "checkpoint 优化器错误："
                f"{checkpoint_optimizer_name}",
            )

        if "model_state_dict" not in checkpoint:
            add_issue(
                issues,
                "checkpoint 缺少 model_state_dict",
            )

    # ------------------------------------------------------
    # 5. 确定最终状态
    # ------------------------------------------------------
    if issues:
        status = "FAIL"
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"

    result["status"] = status
    result["issues"] = " | ".join(
        issues
    )
    result["warnings"] = " | ".join(
        warnings
    )

    return result


def save_csv(results, output_path):
    """保存逐实验审计结果。"""

    fieldnames = [
        "run_name",
        "expected_model_name",
        "expected_optimizer_name",
        "expected_train_seed",
        "run_dir_exists",
        "checkpoint_exists",
        "history_exists",
        "metrics_exists",
        "history_epochs",
        "expected_epochs",
        "best_epoch",
        "best_val_accuracy",
        "test_accuracy",
        "metrics_model_name",
        "metrics_optimizer_name",
        "metrics_train_seed",
        "metrics_data_split_seed",
        "checkpoint_epoch",
        "checkpoint_model_name",
        "checkpoint_train_seed",
        "status",
        "issues",
        "warnings",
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
        writer.writerows(results)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    print(
        "===== 正式实验完整性审计 ====="
    )

    for expected in EXPECTED_RUNS:
        result = audit_one_run(
            expected
        )

        results.append(result)

        print(
            f"{result['status']:<4} "
            f"{result['run_name']}"
        )

        if result["issues"]:
            print(
                "     问题：",
                result["issues"],
            )

        if result["warnings"]:
            print(
                "     警告：",
                result["warnings"],
            )

    pass_count = sum(
        result["status"] == "PASS"
        for result in results
    )

    warning_count = sum(
        result["status"] == "WARN"
        for result in results
    )

    fail_count = sum(
        result["status"] == "FAIL"
        for result in results
    )

    total_count = len(results)

    audit_csv_path = (
        OUTPUT_DIR
        / "experiment_audit.csv"
    )

    save_csv(
        results=results,
        output_path=audit_csv_path,
    )

    summary = {
        "total_runs": total_count,
        "pass_runs": pass_count,
        "warning_runs": warning_count,
        "failed_runs": fail_count,
        "all_required_runs_present": (
            pass_count + warning_count
            == total_count
        ),
        "all_runs_strictly_passed": (
            pass_count == total_count
        ),
        "expected_data_split_seed":
            EXPECTED_DATA_SPLIT_SEED,
        "audit_csv_path":
            str(audit_csv_path),
    }

    summary_path = (
        OUTPUT_DIR
        / "experiment_audit_summary.json"
    )

    with summary_path.open(
        mode="w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print(
        "\n===== 审计汇总 ====="
    )

    print(
        f"实验总数：{total_count}"
    )

    print(
        f"严格通过：{pass_count}"
    )

    print(
        f"带警告通过：{warning_count}"
    )

    print(
        f"失败：{fail_count}"
    )

    print(
        "\n逐实验审计：",
        audit_csv_path,
    )

    print(
        "审计摘要：",
        summary_path,
    )


if __name__ == "__main__":
    main()