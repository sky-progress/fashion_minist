import torch


def train_one_epoch(model,train_dataloader,loss_fn,optimizer,device,):
    """
    使用完整训练集训练一个epoch。

    训练阶段：
    1. 前向传播
    2. 计算损失
    3. 梯度清零
    4. 反向传播
    5. 更新参数
    """
    # 模型切换到训练模式
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_index, (images, labels) in enumerate(
        train_dataloader
    ):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        current_loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        current_loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        # 按样本数累计损失
        total_loss += current_loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        total_correct += (predictions == labels).sum().item()

        total_samples += batch_size

        # 每100个batch打印一次
        if (batch_index + 1) % 100 == 0:
            print(
                f"batch [{batch_index + 1}/"
                f"{len(train_dataloader)}], "
                f"loss={current_loss.item():.4f}"
            )

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy


def evaluate(model,dataloader,loss_fn,device,):
    """
    在验证集或测试集上评价模型。

    评价阶段：
    不计算梯度，不更新模型参数。
    """
    # 切换到验证、测试模型
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)

            current_loss = loss_fn(
                outputs,
                labels,
            )

            batch_size = labels.size(0)

            total_loss += (
                current_loss.item() * batch_size
            )

            predictions = outputs.argmax(dim=1)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy