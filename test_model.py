import torch

from models import SimpleCNN


# 模拟一个batch：
# 128张、1通道、28×28的图片
images = torch.randn(128, 1, 28, 28)

model = SimpleCNN()

outputs = model(images)

print("模型结构：")
print(model)

print("\n输入形状：", images.shape)
print("输出形状：", outputs.shape)