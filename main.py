"""
Fashion-MNIST 分类实验主程序。

主要职责：
读取命令行参数
→ 创建输出目录
→ 创建数据集与 DataLoader
→ 创建模型
→ 训练和验证
→ 保存最佳 checkpoint
→ 加载最佳 checkpoint
→ 测试
→ 保存实验结果

运行示例：

python main.py --model cnn --optimizer adam --seed 42 --epochs 20

冒烟测试：

python main.py --model cnn --optimizer adam --seed 42 --epochs 1 --output-dir outputs_cli_test
"""

import torch
from torch import nn

from arguments import parse_args
from dataset import create_dataloaders
from engine import evaluate, train_one_epoch
from models import build_model
from utils import save_history, save_json, set_random_seed


def get_learning_rate(
    optimizer_name,
    specified_learning_rate,
):
    """
    确定本次实验使用的学习率。

    当命令行提供 --lr 时，优先使用指定值。

    未指定时：
    - SGD 默认使用 0.01
    - Adam 默认使用 0.001
    """

    if specified_learning_rate is not None:
        if specified_learning_rate <= 0:
            raise ValueError(
                "学习率必须大于 0。"
            )

        return specified_learning_rate

    if optimizer_name == "sgd":
        return 0.01

    if optimizer_name == "adam":
        return 0.001

    raise ValueError(
        f"不支持的优化器：{optimizer_name}"
    )


def build_optimizer(
    optimizer_name,
    model,
    learning_rate,
):
    """
    根据优化器名称创建优化器。
    """

    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
        )

    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
        )

    raise ValueError(
        f"不支持的优化器：{optimizer_name}"
    )


def build_run_paths(
    output_dir,
    model_name,
    optimizer_name,
    train_seed,
):
    """
    根据实验配置生成输出目录和文件路径。

    为了兼容之前的实验目录命名：

    SGD：
    outputs/cnn_seed42/

    Adam：
    outputs/cnn_adam_seed42/

    One-Block CNN + Adam：
    outputs/cnn_one_block_adam_seed42/
    """

    if optimizer_name == "sgd":
        run_name = (
            f"{model_name}_seed{train_seed}"
        )
    else:
        run_name = (
            f"{model_name}_"
            f"{optimizer_name}_"
            f"seed{train_seed}"
        )

    run_dir = output_dir / run_name

    return {
        "run_name": run_name,
        "run_dir": run_dir,
        "best_model_path":
            run_dir / "best_model.pt",
        "history_path":
            run_dir / "history.csv",
        "metrics_path":
            run_dir / "metrics.json",
    }


def validate_args(args):
    """
    检查命令行参数是否合法。
    """

    if args.batch_size <= 0:
        raise ValueError(
            "batch size 必须大于 0。"
        )

    if args.epochs <= 0:
        raise ValueError(
            "训练轮数必须大于 0。"
        )


def main():
    # ======================================================
    # 1. 读取和检查命令行参数
    # ======================================================
    args = parse_args()

    validate_args(args)

    learning_rate = get_learning_rate(
        optimizer_name=args.optimizer,
        specified_learning_rate=args.lr,
    )

    paths = build_run_paths(
        output_dir=args.output_dir,
        model_name=args.model,
        optimizer_name=args.optimizer,
        train_seed=args.seed,
    )

    run_name = paths["run_name"]
    run_dir = paths["run_dir"]

    best_model_path = paths[
        "best_model_path"
    ]

    history_path = paths[
        "history_path"
    ]

    metrics_path = paths[
        "metrics_path"
    ]

    # ======================================================
    # 2. 设置设备、随机种子和输出目录
    # ======================================================
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    set_random_seed(args.seed)

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("当前计算设备：", device)

    if device.type == "cuda":
        print(
            "GPU 名称：",
            torch.cuda.get_device_name(0),
        )

    print("\n===== 当前实验配置 =====")
    print("实验名称：", run_name)
    print("模型：", args.model)
    print("优化器：", args.optimizer)
    print("学习率：", learning_rate)
    print("训练随机种子：", args.seed)
    print(
        "数据划分种子：",
        args.data_split_seed,
    )
    print("Batch size：", args.batch_size)
    print("训练轮数：", args.epochs)
    print("输出目录：", run_dir)

    # ======================================================
    # 3. 创建数据集和 DataLoader
    # ======================================================
    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_dataloader,
        val_dataloader,
        test_dataloader,
    ) = create_dataloaders(
        batch_size=args.batch_size,
        data_split_seed=args.data_split_seed,
        train_seed=args.seed,
    )

    print("\n===== Dataset 信息 =====")
    print(
        "训练集样本数：",
        len(train_dataset),
    )
    print(
        "验证集样本数：",
        len(val_dataset),
    )
    print(
        "测试集样本数：",
        len(test_dataset),
    )

    # ======================================================
    # 4. 创建模型、损失函数和优化器
    # ======================================================
    model = build_model(
        args.model
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = build_optimizer(
        optimizer_name=args.optimizer,
        model=model,
        learning_rate=learning_rate,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n===== 模型信息 =====")
    print("模型名称：", args.model)
    print("总参数量：", parameter_count)
    print(
        "可训练参数量：",
        trainable_parameter_count,
    )

    # ======================================================
    # 5. 训练和验证
    # ======================================================
    best_val_accuracy = -float("inf")
    best_epoch = 0

    history = []

    print("\n===== 开始训练 =====")

    for epoch in range(args.epochs):
        train_loss, train_accuracy = (
            train_one_epoch(
                model=model,
                train_dataloader=
                    train_dataloader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                device=device,
            )
        )

        val_loss, val_accuracy = evaluate(
            model=model,
            dataloader=val_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        print(
            f"\nEpoch "
            f"[{epoch + 1}/{args.epochs}]"
        )

        print(
            f"训练损失：{train_loss:.4f}, "
            f"训练准确率："
            f"{train_accuracy:.2%}"
        )

        print(
            f"验证损失：{val_loss:.4f}, "
            f"验证准确率："
            f"{val_accuracy:.2%}"
        )

        # --------------------------------------------------
        # 记录当前 epoch
        # --------------------------------------------------
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy":
                train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }

        history.append(epoch_record)

        save_history(
            history=history,
            save_path=history_path,
        )

        # --------------------------------------------------
        # 保存验证集表现最好的 checkpoint
        # --------------------------------------------------
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            checkpoint = {
                "epoch": epoch + 1,
                "model_name": args.model,
                "optimizer_name":
                    args.optimizer,
                "learning_rate":
                    learning_rate,
                "batch_size":
                    args.batch_size,
                "num_epochs":
                    args.epochs,
                "train_seed":
                    args.seed,
                "data_split_seed":
                    args.data_split_seed,
                "parameter_count":
                    parameter_count,
                "trainable_parameter_count":
                    trainable_parameter_count,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_loss": val_loss,
                "val_accuracy":
                    val_accuracy,
            }

            torch.save(
                checkpoint,
                best_model_path,
            )

            print("保存新的最佳模型")

    # ======================================================
    # 6. 训练结束
    # ======================================================
    print("\n===== 训练结束 =====")
    print("最佳 epoch：", best_epoch)

    print(
        f"最佳验证准确率："
        f"{best_val_accuracy:.2%}"
    )

    # ======================================================
    # 7. 加载最佳 checkpoint
    # ======================================================
    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # ======================================================
    # 8. 使用最佳模型测试
    # ======================================================
    test_loss, test_accuracy = evaluate(
        model=model,
        dataloader=test_dataloader,
        loss_fn=loss_fn,
        device=device,
    )

    print("\n===== 最终测试结果 =====")
    print(
        f"测试损失：{test_loss:.4f}"
    )

    print(
        f"测试准确率："
        f"{test_accuracy:.2%}"
    )

    # ======================================================
    # 9. 保存实验摘要
    # ======================================================
    final_metrics = {
        "run_name": run_name,
        "model_name": args.model,
        "optimizer_name":
            args.optimizer,
        "learning_rate":
            learning_rate,
        "train_seed": args.seed,
        "data_split_seed":
            args.data_split_seed,
        "batch_size": args.batch_size,
        "num_epochs": args.epochs,
        "parameter_count":
            parameter_count,
        "trainable_parameter_count":
            trainable_parameter_count,
        "best_epoch": best_epoch,
        "best_val_accuracy":
            best_val_accuracy,
        "test_loss": test_loss,
        "test_accuracy":
            test_accuracy,
        "device": str(device),
    }

    if device.type == "cuda":
        final_metrics["gpu_name"] = (
            torch.cuda.get_device_name(0)
        )

    save_json(
        data=final_metrics,
        save_path=metrics_path,
    )

    # ======================================================
    # 10. 打印输出文件
    # ======================================================
    print("\n===== 实验文件 =====")
    print(
        "最佳模型：",
        best_model_path,
    )
    print(
        "训练历史：",
        history_path,
    )
    print(
        "最终指标：",
        metrics_path,
    )


if __name__ == "__main__":
    main()