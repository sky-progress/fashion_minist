"""
这个文件只负责：

下载数据
→ 划分训练集和验证集
→ 创建 DataLoader
→ 将结果返回给主程序

它不负责模型，也不负责训练。
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from config import (
    BATCH_SIZE,
    DATA_DIR,
    DATA_SPLIT_SEED,
    TRAIN_SEED,
    TRAIN_SIZE,
    VAL_SIZE,
)


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def create_dataloaders(
    batch_size=BATCH_SIZE,
    data_split_seed=DATA_SPLIT_SEED,
    train_seed=TRAIN_SEED,
):
    """
    创建训练集、验证集、测试集及其 DataLoader。

    参数
    ----------
    batch_size:
        每个 batch 中包含的样本数量。

    data_split_seed:
        控制训练集和验证集的随机划分。
        正式对比实验中通常保持固定。

    train_seed:
        控制训练集 DataLoader 的随机打乱顺序。
        多随机种子实验中可以修改该值。

    返回
    ----------
    train_dataset:
        划分后的训练集。

    val_dataset:
        划分后的验证集。

    test_dataset:
        Fashion-MNIST 官方测试集。

    train_dataloader:
        训练集 DataLoader，使用 shuffle=True。

    val_dataloader:
        验证集 DataLoader，使用 shuffle=False。

    test_dataloader:
        测试集 DataLoader，使用 shuffle=False。
    """

    # ------------------------------------------------------
    # 1. 检查输入参数
    # ------------------------------------------------------
    if batch_size <= 0:
        raise ValueError(
            f"batch_size 必须大于 0，当前值为：{batch_size}"
        )

    if TRAIN_SIZE <= 0:
        raise ValueError(
            f"TRAIN_SIZE 必须大于 0，当前值为：{TRAIN_SIZE}"
        )

    if VAL_SIZE <= 0:
        raise ValueError(
            f"VAL_SIZE 必须大于 0，当前值为：{VAL_SIZE}"
        )

    # ------------------------------------------------------
    # 2. 定义图像预处理
    #
    # ToTensor 会：
    # - 将 PIL 图片转换成 PyTorch Tensor
    # - 将像素值从 0～255 缩放到 0～1
    #
    # 输出形状：
    # [1, 28, 28]
    # ------------------------------------------------------
    transform = transforms.ToTensor()

    # ------------------------------------------------------
    # 3. 下载并创建原始训练集
    #
    # Fashion-MNIST 官方训练集：
    # 60000 个样本
    # ------------------------------------------------------
    full_train_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        transform=transform,
        download=True,
    )

    # ------------------------------------------------------
    # 4. 下载并创建官方测试集
    #
    # Fashion-MNIST 官方测试集：
    # 10000 个样本
    # ------------------------------------------------------
    test_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        transform=transform,
        download=True,
    )

    # ------------------------------------------------------
    # 5. 检查训练集和验证集大小
    # ------------------------------------------------------
    expected_total_size = (
        TRAIN_SIZE + VAL_SIZE
    )

    actual_total_size = len(
        full_train_dataset
    )

    if expected_total_size != actual_total_size:
        raise ValueError(
            "TRAIN_SIZE + VAL_SIZE 必须等于原始训练集大小。"
            f"\n当前 TRAIN_SIZE：{TRAIN_SIZE}"
            f"\n当前 VAL_SIZE：{VAL_SIZE}"
            f"\n两者之和：{expected_total_size}"
            f"\n原始训练集大小：{actual_total_size}"
        )

    # ------------------------------------------------------
    # 6. 固定训练集和验证集划分
    #
    # DATA_SPLIT_SEED 决定：
    # 哪些样本进入训练集，
    # 哪些样本进入验证集。
    #
    # 所有正式对比实验应保持相同的划分种子。
    # ------------------------------------------------------
    split_generator = (
        torch.Generator()
        .manual_seed(data_split_seed)
    )

    train_dataset, val_dataset = random_split(
        dataset=full_train_dataset,
        lengths=[
            TRAIN_SIZE,
            VAL_SIZE,
        ],
        generator=split_generator,
    )

    # ------------------------------------------------------
    # 7. 创建训练集打乱生成器
    #
    # TRAIN_SEED 决定训练 DataLoader 的打乱顺序。
    # 不同训练种子会产生不同的 batch 顺序。
    # ------------------------------------------------------
    shuffle_generator = (
        torch.Generator()
        .manual_seed(train_seed)
    )

    # ------------------------------------------------------
    # 8. 创建训练 DataLoader
    #
    # shuffle=True：
    # 每个 epoch 都重新打乱训练样本顺序。
    # ------------------------------------------------------
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=shuffle_generator,
    )

    # ------------------------------------------------------
    # 9. 创建验证 DataLoader
    #
    # 验证时不需要打乱样本顺序。
    # ------------------------------------------------------
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ------------------------------------------------------
    # 10. 创建测试 DataLoader
    #
    # 测试时不需要打乱样本顺序。
    # ------------------------------------------------------
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ------------------------------------------------------
    # 11. 返回数据集和 DataLoader
    # ------------------------------------------------------
    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_dataloader,
        val_dataloader,
        test_dataloader,
    )