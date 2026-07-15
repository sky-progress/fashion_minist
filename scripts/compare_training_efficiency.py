"""
比较 Full CNN 和 One-Block CNN 的训练效率。

测试内容：
1. 参数量
2. 单个训练 batch 的平均耗时
3. 每秒训练样本数
4. GPU 峰值显存占用

注意：
这里只测量模型训练计算过程：

前向传播
→ 损失计算
→ 反向传播
→ 优化器更新

不包含：
- 磁盘读取
- DataLoader 构造
- CPU 到 GPU 的数据传输
"""

import csv
import gc
import time
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn

from dataset import create_dataloaders
from models import build_model


OUTPUT_DIR = Path("./outputs")

EXPERIMENTS = [
    {
        "variant_name": "full",
        "model_name": "cnn",
    },
    {
        "variant_name": "one_block",
        "model_name": "cnn_one_block",
    },
]

# 与正式实验保持一致
LEARNING_RATE = 0.001

# GPU 预热次数
WARMUP_STEPS = 20

# 每轮正式测量的训练 step 数
BENCHMARK_STEPS = 100

# 重复测量轮数
BENCHMARK_ROUNDS = 5


def synchronize_device(device):
    """
    CUDA 运算默认是异步执行的。

    计时前后进行同步，确保测量完成的真实耗时。
    """
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_training(
    model,
    images,
    labels,
    device,
):
    """
    测量模型的纯训练计算效率。
    """

    model.train()

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    batch_size = images.shape[0]

    # ------------------------------------------------------
    # 1. GPU 预热
    #
    # Adam 的状态在第一次 optimizer.step() 时才会创建，
    # 因此预热必须包含完整训练步骤。
    # ------------------------------------------------------
    for _ in range(WARMUP_STEPS):
        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

        loss = loss_fn(
            outputs,
            labels,
        )

        loss.backward()

        optimizer.step()

    synchronize_device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    step_latency_values = []
    throughput_values = []

    # ------------------------------------------------------
    # 2. 正式计时
    # ------------------------------------------------------
    for _ in range(BENCHMARK_ROUNDS):
        synchronize_device(device)

        start_time = time.perf_counter()

        for _ in range(BENCHMARK_STEPS):
            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(images)

            loss = loss_fn(
                outputs,
                labels,
            )

            loss.backward()

            optimizer.step()

        synchronize_device(device)

        elapsed_time = (
            time.perf_counter()
            - start_time
        )

        step_latency_ms = (
            elapsed_time
            / BENCHMARK_STEPS
            * 1000
        )

        total_samples = (
            BENCHMARK_STEPS
            * batch_size
        )

        throughput = (
            total_samples
            / elapsed_time
        )

        step_latency_values.append(
            step_latency_ms
        )

        throughput_values.append(
            throughput
        )

    # ------------------------------------------------------
    # 3. 峰值显存
    # ------------------------------------------------------
    if device.type == "cuda":
        peak_memory_mb = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )
    else:
        peak_memory_mb = 0.0

    return {
        "batch_size": batch_size,
        "step_latency_mean_ms": mean(
            step_latency_values
        ),
        "step_latency_std_ms": stdev(
            step_latency_values
        ),
        "sample_latency_mean_ms": (
            mean(step_latency_values)
            / batch_size
        ),
        "throughput_mean_samples_per_sec": mean(
            throughput_values
        ),
        "throughput_std_samples_per_sec": stdev(
            throughput_values
        ),
        "peak_gpu_memory_mb": peak_memory_mb,
    }


def evaluate_training_efficiency(
    experiment,
    images,
    labels,
    device,
):
    """
    测量一个模型版本的训练效率。
    """

    variant_name = experiment[
        "variant_name"
    ]

    model_name = experiment[
        "model_name"
    ]

    print("\n================================")
    print("模型版本：", variant_name)
    print("模型名称：", model_name)

    model = build_model(
        model_name
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    training_results = benchmark_training(
        model=model,
        images=images,
        labels=labels,
        device=device,
    )

    result = {
        "variant_name": variant_name,
        "model_name": model_name,
        "optimizer_name": "adam",
        "learning_rate": LEARNING_RATE,
        "parameter_count": parameter_count,
        "trainable_parameter_count":
            trainable_parameter_count,
        **training_results,
    }

    print("参数量：", parameter_count)

    print(
        f"单训练 step 延迟："
        f"{result['step_latency_mean_ms']:.3f} "
        f"± "
        f"{result['step_latency_std_ms']:.3f} ms"
    )

    print(
        f"单样本训练延迟："
        f"{result['sample_latency_mean_ms']:.6f} ms"
    )

    print(
        f"训练吞吐量："
        f"{result['throughput_mean_samples_per_sec']:.1f} "
        f"± "
        f"{result['throughput_std_samples_per_sec']:.1f} "
        f"samples/s"
    )

    if device.type == "cuda":
        print(
            f"峰值 GPU 显存："
            f"{result['peak_gpu_memory_mb']:.2f} MB"
        )

    del model

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("当前计算设备：", device)

    if device.type == "cuda":
        print(
            "GPU名称：",
            torch.cuda.get_device_name(0),
        )

    # ------------------------------------------------------
    # 获取一个固定训练 batch
    #
    # 数据先移动到 GPU，正式计时不包含数据传输。
    # ------------------------------------------------------
    (
        _,
        _,
        _,
        train_dataloader,
        _,
        _,
    ) = create_dataloaders()

    images, labels = next(
        iter(train_dataloader)
    )

    images = images.to(device)
    labels = labels.to(device)

    print("训练 batch 形状：", images.shape)

    results = []

    for experiment in EXPERIMENTS:
        result = evaluate_training_efficiency(
            experiment=experiment,
            images=images,
            labels=labels,
            device=device,
        )

        results.append(result)

    # ------------------------------------------------------
    # 保存结果
    # ------------------------------------------------------
    output_path = (
        OUTPUT_DIR
        / "training_efficiency_comparison.csv"
    )

    fieldnames = [
        "variant_name",
        "model_name",
        "optimizer_name",
        "learning_rate",
        "parameter_count",
        "trainable_parameter_count",
        "batch_size",
        "step_latency_mean_ms",
        "step_latency_std_ms",
        "sample_latency_mean_ms",
        "throughput_mean_samples_per_sec",
        "throughput_std_samples_per_sec",
        "peak_gpu_memory_mb",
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

    # ------------------------------------------------------
    # 计算 One-Block 相对 Full CNN 的效率变化
    # ------------------------------------------------------
    results_by_variant = {
        result["variant_name"]: result
        for result in results
    }

    full_result = results_by_variant[
        "full"
    ]

    one_block_result = results_by_variant[
        "one_block"
    ]

    latency_reduction = (
        full_result[
            "step_latency_mean_ms"
        ]
        - one_block_result[
            "step_latency_mean_ms"
        ]
    )

    latency_reduction_ratio = (
        latency_reduction
        / full_result[
            "step_latency_mean_ms"
        ]
    )

    throughput_change_ratio = (
        one_block_result[
            "throughput_mean_samples_per_sec"
        ]
        / full_result[
            "throughput_mean_samples_per_sec"
        ]
        - 1
    )

    memory_reduction = (
        full_result[
            "peak_gpu_memory_mb"
        ]
        - one_block_result[
            "peak_gpu_memory_mb"
        ]
    )

    print("\n================================")
    print("===== One-Block 训练效率变化 =====")

    print(
        f"训练 step 延迟减少："
        f"{latency_reduction:.3f} ms"
    )

    print(
        f"训练 step 延迟降低比例："
        f"{latency_reduction_ratio:.2%}"
    )

    print(
        f"训练吞吐量变化："
        f"{throughput_change_ratio:+.2%}"
    )

    if device.type == "cuda":
        print(
            f"峰值显存减少："
            f"{memory_reduction:.2f} MB"
        )

    print(
        "\n训练效率结果已保存：",
        output_path,
    )


if __name__ == "__main__":
    main()