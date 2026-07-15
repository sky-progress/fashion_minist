"""
定义 Fashion-MNIST 项目的命令行参数。

示例：
python main.py --model cnn --optimizer adam --seed 42
"""

import argparse
from pathlib import Path

from config import (
    BATCH_SIZE,
    DATA_SPLIT_SEED,
    MODEL_NAME,
    NUM_EPOCHS,
    OPTIMIZER_NAME,
    OUTPUT_DIR,
    TRAIN_SEED,
)


def parse_args():
    """
    读取命令行参数。

    config.py 中的值作为默认值，
    命令行参数可以覆盖这些默认值。
    """

    parser = argparse.ArgumentParser(
        description="Fashion-MNIST 分类实验"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        choices=[
            "mlp",
            "cnn",
            "cnn_one_block",
        ],
        help="模型名称",
    )

    parser.add_argument(
        "--optimizer",
        type=str,
        default=OPTIMIZER_NAME,
        choices=[
            "sgd",
            "adam",
        ],
        help="优化器名称",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=TRAIN_SEED,
        help="训练随机种子",
    )

    parser.add_argument(
        "--data-split-seed",
        type=int,
        default=DATA_SPLIT_SEED,
        help="训练集和验证集的划分种子",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="每个 batch 的样本数",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help="训练轮数",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=(
            "学习率。未指定时，"
            "SGD 使用 0.01，Adam 使用 0.001"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="实验结果根目录",
    )

    return parser.parse_args()