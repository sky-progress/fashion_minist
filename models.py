"""
定义项目中使用的模型。

目前支持：
- mlp
- cnn
- cnn_one_block
"""

from torch import nn


class MLP(nn.Module):
    """
    多层感知机。

    输入：
    [batch_size, 1, 28, 28]

    输出：
    [batch_size, 10]
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)


class SimpleCNN(nn.Module):
    """
    完整 CNN。

    数据流：
    [B, 1, 28, 28]
    → Conv1
    → [B, 16, 28, 28]
    → Pool1
    → [B, 16, 14, 14]
    → Conv2
    → [B, 32, 14, 14]
    → Pool2
    → [B, 32, 7, 7]
    → Flatten
    → 全连接分类
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                32 * 7 * 7,
                128,
            ),
            nn.ReLU(),
            nn.Linear(
                128,
                10,
            ),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return x


class CNNOneBlock(nn.Module):
    """
    CNN 结构消融版本。

    相比完整 CNN：
    删除第二个卷积层和它后面的 ReLU。

    为了保持最终特征图尺寸仍为 7×7，
    保留第二次池化操作。

    数据流：
    [B, 1, 28, 28]
    → Conv1
    → [B, 16, 28, 28]
    → Pool1
    → [B, 16, 14, 14]
    → Pool2
    → [B, 16, 7, 7]
    → Flatten
    → 全连接分类
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            # 保留第二次下采样，
            # 但删除第二个卷积层。
            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                16 * 7 * 7,
                128,
            ),
            nn.ReLU(),
            nn.Linear(
                128,
                10,
            ),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return x


def build_model(model_name):
    """
    根据配置中的模型名称创建模型。
    """

    model_name = model_name.lower()

    if model_name == "mlp":
        return MLP()

    if model_name == "cnn":
        return SimpleCNN()

    if model_name == "cnn_one_block":
        return CNNOneBlock()

    raise ValueError(
        f"不支持的模型名称：{model_name}。"
        "可选值：mlp、cnn、cnn_one_block"
    )