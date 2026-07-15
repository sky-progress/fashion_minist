"""
第一阶段：先在 main.py 中写完整个训练项目。

数据集：
Fashion-MNIST

模型：
MLP

完整流程：
读取数据 → 创建模型 → 训练 → 测试
"""
from pathlib import Path

from torch.utils.data import DataLoader, random_split
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------- 1. 全局配置 ----------------------------

BATCH_SIZE = 128
LEARNING_RATE = 0.01
NUM_EPOCHS = 5
RANDOM_SEED = 42

OUTPUT_DIR = Path("./outputs")
BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pt"


# Fashion-MNIST中的10个类别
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


# ---------------------------- 2. 读取数据集 ----------------------------

def create_dataloaders():
    transform = transforms.ToTensor()

    # Fashion-MNIST原始训练集：60000
    full_train_dataset = datasets.FashionMNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True,
    )

    # 独立测试集：10000
    test_dataset = datasets.FashionMNIST(
        root="./data",
        train=False,
        transform=transform,
        download=True,
    )

    # 训练集划分为：
    # 54000个训练样本
    # 6000个验证样本
    train_size = 54000
    val_size = 6000
    # generator和随机种子的作用是保证每次运行时，训练集和验证集划分一致。
    """
    设置了固定种子后，只要种子一样，随机序列就一样，这样你每次运行代码
    ，得到的结果（比如初始权重、数据顺序）都完全相同。
    """
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_dataloader,
        val_dataloader,
        test_dataloader,
    )

# ---------------------------- 3. 搭建MLP模型 ----------------------------

class MLP(nn.Module):
    """
    MLP：
    Flatten → Linear → ReLU → Linear
    """

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Flatten(),                  # [B, 1, 28, 28] → [B, 784]
            nn.Linear(28 * 28, 128),       # [B, 784] → [B, 128]
            nn.ReLU(),                     # 形状不变
            nn.Linear(128, 10),            # [B, 128] → [B, 10]
        )

    def forward(self, x):
        return self.layers(x)


# ---------------------------- 4. 训练一个epoch ----------------------------

def train_one_epoch(
    model,
    train_dataloader,
    loss_fn,
    optimizer,
):
    """
    使用完整训练集训练一个epoch。
    """

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_index, (images, labels) in enumerate(train_dataloader):

        # 1. 前向传播
        outputs = model(images)

        # outputs: [B, 10]
        # labels:  [B]

        # 2. 计算损失
        current_loss = loss_fn(outputs, labels)

        # 3. 清空旧梯度
        optimizer.zero_grad()

        # 4. 反向传播，计算梯度
        current_loss.backward()

        # 5. 根据梯度更新模型参数
        optimizer.step()

        # 当前batch实际样本数
        batch_size = labels.size(0)

        # current_loss是当前batch的平均损失
        total_loss += current_loss.item() * batch_size

        # 找到每个样本分数最大的类别
        predictions = outputs.argmax(dim=1)

        # 统计预测正确的样本数
        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        if (batch_index + 1) % 100 == 0:
            print(
                f"batch [{batch_index + 1}/"
                f"{len(train_dataloader)}], "
                f"loss={current_loss.item():.4f}"
            )

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy


# ---------------------------- 5. 测试和验证模型 ----------------------------

def evaluate(model, dataloader, loss_fn):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            current_loss = loss_fn(outputs, labels)

            batch_size = labels.size(0)

            total_loss += current_loss.item() * batch_size  # 这里计算的是每个batch的平均顺势

            predictions = outputs.argmax(dim=1)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy

# ---------------------------- 6. 主程序 ----------------------------

def main():
    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_dataloader,
        val_dataloader,
        test_dataloader,
    ) = create_dataloaders()

    print("===== Dataset信息 =====")
    print("训练集样本数：", len(train_dataset))
    print("验证集样本数：", len(val_dataset))
    print("测试集样本数：", len(test_dataset))

    image, label = train_dataset[0]

    print("\n===== 单个样本 =====")
    print("图片形状：", image.shape)
    print("数字标签：", label)
    print("类别名称：", CLASS_NAMES[label])

    images, labels = next(iter(train_dataloader))

    print("\n===== 一个batch =====")
    print("图片batch形状：", images.shape)
    print("标签batch形状：", labels.shape)

    model = MLP()

    print("\n===== 模型结构 =====")
    print(model)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0
    best_epoch = 0

    print("\n===== 开始训练 =====")

    for epoch in range(NUM_EPOCHS):
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            train_dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
        )

        val_loss, val_accuracy = evaluate(
            model=model,
            dataloader=val_dataloader,
            loss_fn=loss_fn,
        )

        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        print(
            f"训练损失：{train_loss:.4f}, "
            f"训练准确率：{train_accuracy:.2%}"
        )

        print(
            f"验证损失：{val_loss:.4f}, "
            f"验证准确率：{val_accuracy:.2%}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH,
            )

            print("保存新的最佳模型")

    print("\n===== 训练结束 =====")
    print("最佳epoch：", best_epoch)
    print(f"最佳验证准确率：{best_val_accuracy:.2%}")

    model.load_state_dict(
        torch.load(
            BEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
    )

    test_loss, test_accuracy = evaluate(
        model=model,
        dataloader=test_dataloader,
        loss_fn=loss_fn,
    )

    print("\n===== 最终测试结果 =====")
    print(f"测试损失：{test_loss:.4f}")
    print(f"测试准确率：{test_accuracy:.2%}")


if __name__ == "__main__":
    main()