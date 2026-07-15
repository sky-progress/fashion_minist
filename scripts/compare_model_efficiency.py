"""
比较完整 CNN 与 One-Block CNN 的模型效率。

不重新训练，直接加载已有 checkpoint。

比较内容：
1. 参数量
2. 模型参数理论存储空间
3. checkpoint 文件大小
4. GPU 单批次推理延迟
5. 单样本推理延迟
6. 推理吞吐量
"""

import csv
import time
from pathlib import Path
from statistics import mean, stdev

import torch

from dataset import create_dataloaders
from models import build_model


OUTPUT_DIR = Path("./outputs")

# 推理效率主要由模型结构决定，
# 因此选用同一个代表性随机种子即可。
BENCHMARK_SEED = 42

EXPERIMENTS = [
    {
        "variant_name": "full",
        "model_name": "cnn",
        "checkpoint_path": (
            OUTPUT_DIR
            / f"cnn_adam_seed{BENCHMARK_SEED}"
            / "best_model.pt"
        ),
    },
    {
        "variant_name": "one_block",
        "model_name": "cnn_one_block",
        "checkpoint_path": (
            OUTPUT_DIR
            / f"cnn_one_block_adam_seed{BENCHMARK_SEED}"
            / "best_model.pt"
        ),
    },
]

# GPU预热次数
WARMUP_STEPS = 50

# 每轮正式计时次数
BENCHMARK_STEPS = 200

# 重复计时轮数，用来计算平均值和标准差
BENCHMARK_ROUNDS = 5


def synchronize_device(device):
    """
    CUDA计算是异步的。

    计时前后必须同步GPU，
    否则测到的时间可能不准确。
    """
    if device.type == "cuda":
        torch.cuda.synchronize()


def calculate_model_size(model):
    """
    计算模型参数和缓冲区占用的字节数。

    参数：
    例如卷积层和全连接层中的weight、bias。

    缓冲区：
    例如BatchNorm中的running_mean。
    当前模型没有BatchNorm，但仍保留通用写法。
    """
    parameter_bytes = sum(
        parameter.numel()
        * parameter.element_size()
        for parameter in model.parameters()
    )

    buffer_bytes = sum(
        buffer.numel()
        * buffer.element_size()
        for buffer in model.buffers()
    )

    total_bytes = (
        parameter_bytes
        + buffer_bytes
    )

    return total_bytes


def benchmark_inference(
    model,
    images,
    device,
):
    """
    测量模型纯前向传播速度。

    images已经提前移动到GPU，
    因此这里不包括磁盘读取和CPU到GPU的数据传输时间。
    """
    model.eval()

    # ------------------------------------------------------
    # 1. GPU预热
    # ------------------------------------------------------
    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            model(images)

    synchronize_device(device)

    batch_latency_values = []
    throughput_values = []

    batch_size = images.shape[0]

    # ------------------------------------------------------
    # 2. 多轮正式计时
    # ------------------------------------------------------
    with torch.inference_mode():
        for _ in range(BENCHMARK_ROUNDS):
            synchronize_device(device)

            start_time = time.perf_counter()

            for _ in range(BENCHMARK_STEPS):
                model(images)

            synchronize_device(device)

            elapsed_time = (
                time.perf_counter()
                - start_time
            )

            total_batches = BENCHMARK_STEPS
            total_samples = (
                BENCHMARK_STEPS
                * batch_size
            )

            latency_per_batch_ms = (
                elapsed_time
                / total_batches
                * 1000
            )

            throughput_samples_per_second = (
                total_samples
                / elapsed_time
            )

            batch_latency_values.append(
                latency_per_batch_ms
            )

            throughput_values.append(
                throughput_samples_per_second
            )

    batch_latency_mean = mean(
        batch_latency_values
    )

    batch_latency_std = stdev(
        batch_latency_values
    )

    throughput_mean = mean(
        throughput_values
    )

    throughput_std = stdev(
        throughput_values
    )

    latency_per_sample_ms = (
        batch_latency_mean
        / batch_size
    )

    return {
        "batch_size": batch_size,
        "batch_latency_mean_ms":
            batch_latency_mean,
        "batch_latency_std_ms":
            batch_latency_std,
        "sample_latency_mean_ms":
            latency_per_sample_ms,
        "throughput_mean_samples_per_sec":
            throughput_mean,
        "throughput_std_samples_per_sec":
            throughput_std,
    }


def evaluate_model_efficiency(
    experiment,
    images,
    device,
):
    """
    统计一个模型版本的规模和推理效率。
    """
    variant_name = experiment[
        "variant_name"
    ]

    model_name = experiment[
        "model_name"
    ]

    checkpoint_path = experiment[
        "checkpoint_path"
    ]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"没有找到checkpoint："
            f"{checkpoint_path}"
        )

    print("\n================================")
    print("模型版本：", variant_name)
    print("模型名称：", model_name)
    print("Checkpoint：", checkpoint_path)

    # 创建模型并放到运行设备
    model = build_model(
        model_name
    ).to(device)

    # 统计参数量
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # 理论模型大小
    model_size_bytes = calculate_model_size(
        model
    )

    model_size_mb = (
        model_size_bytes
        / 1024 ** 2
    )

    # checkpoint文件大小
    checkpoint_size_mb = (
        checkpoint_path.stat().st_size
        / 1024 ** 2
    )

    # 加载权重
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 推理速度
    inference_results = benchmark_inference(
        model=model,
        images=images,
        device=device,
    )

    result = {
        "variant_name": variant_name,
        "model_name": model_name,
        "parameter_count": parameter_count,
        "trainable_parameter_count":
            trainable_parameter_count,
        "model_size_mb": model_size_mb,
        "checkpoint_size_mb":
            checkpoint_size_mb,
        **inference_results,
        "checkpoint_path": str(
            checkpoint_path
        ),
    }

    print("参数量：", parameter_count)
    print(
        f"模型参数理论大小："
        f"{model_size_mb:.3f} MB"
    )
    print(
        f"Checkpoint文件大小："
        f"{checkpoint_size_mb:.3f} MB"
    )
    print(
        f"单批次推理延迟："
        f"{result['batch_latency_mean_ms']:.3f} "
        f"± "
        f"{result['batch_latency_std_ms']:.3f} ms"
    )
    print(
        f"单样本平均延迟："
        f"{result['sample_latency_mean_ms']:.6f} ms"
    )
    print(
        f"推理吞吐量："
        f"{result['throughput_mean_samples_per_sec']:.1f} "
        f"± "
        f"{result['throughput_std_samples_per_sec']:.1f} "
        f"samples/s"
    )

    del model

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
    # 获取一个固定测试batch
    # ------------------------------------------------------
    (
        _,
        _,
        _,
        _,
        _,
        test_dataloader,
    ) = create_dataloaders()

    images, _ = next(
        iter(test_dataloader)
    )

    images = images.to(device)

    print("测试batch形状：", images.shape)

    results = []

    for experiment in EXPERIMENTS:
        result = evaluate_model_efficiency(
            experiment=experiment,
            images=images,
            device=device,
        )

        results.append(result)

    # ------------------------------------------------------
    # 保存结果
    # ------------------------------------------------------
    output_path = (
        OUTPUT_DIR
        / "model_efficiency_comparison.csv"
    )

    fieldnames = [
        "variant_name",
        "model_name",
        "parameter_count",
        "trainable_parameter_count",
        "model_size_mb",
        "checkpoint_size_mb",
        "batch_size",
        "batch_latency_mean_ms",
        "batch_latency_std_ms",
        "sample_latency_mean_ms",
        "throughput_mean_samples_per_sec",
        "throughput_std_samples_per_sec",
        "checkpoint_path",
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
    # 计算One-Block相对完整CNN的变化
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

    parameter_reduction = (
        full_result["parameter_count"]
        - one_block_result[
            "parameter_count"
        ]
    )

    parameter_reduction_ratio = (
        parameter_reduction
        / full_result["parameter_count"]
    )

    latency_change = (
        one_block_result[
            "batch_latency_mean_ms"
        ]
        - full_result[
            "batch_latency_mean_ms"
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

    print("\n================================")
    print("===== One-Block效率变化 =====")
    print(
        f"参数减少："
        f"{parameter_reduction}"
    )
    print(
        f"参数减少比例："
        f"{parameter_reduction_ratio:.2%}"
    )
    print(
        f"单批次延迟变化："
        f"{latency_change:+.3f} ms"
    )
    print(
        f"吞吐量变化："
        f"{throughput_change_ratio:+.2%}"
    )

    print("\n效率结果已保存：", output_path)


if __name__ == "__main__":
    main()