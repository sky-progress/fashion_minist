# Fashion-MNIST 分类实验项目

这是一个用于学习 **PyTorch 工程结构、完整训练流程和科研实验规范** 的小型图像分类项目。

项目以 Fashion-MNIST 为数据集，完成了：

- MLP 与 CNN 基线对比
- 多随机种子重复实验
- Accuracy、Precision、Recall、F1 等指标评估
- 混淆矩阵与逐类别误差分析
- SGD 与 Adam 训练配置对比
- CNN 结构消融实验
- 参数量、模型大小、训练效率与推理效率分析
- 训练曲线和最终实验表生成

---

## 1. 研究问题

本项目主要回答以下问题：

1. CNN 是否比 MLP 更适合 Fashion-MNIST 图像分类？
2. 不同训练配置是否会明显影响 CNN 的性能？
3. 完整 CNN 中的第二个卷积块是否真正有效？
4. 模型性能提升需要付出多少参数量、训练时间和推理成本？
5. 不同类别的识别难度是否存在明显差异？

---

## 2. 数据集

使用 Fashion-MNIST，共 10 个类别：

| 编号 | 类别 |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

数据划分：

| 数据集 | 样本数 |
|---|---:|
| 训练集 | 54,000 |
| 验证集 | 6,000 |
| 测试集 | 10,000 |

原始 60,000 个训练样本通过固定的 `DATA_SPLIT_SEED=42` 划分为训练集和验证集。

---

## 3. 项目结构

```text
fashion_minist/
├── config.py
├── dataset.py
├── models.py
├── engine.py
├── utils.py
├── main.py
│
├── scripts/
│   ├── __init__.py
│   ├── compare_results.py
│   ├── evaluate_checkpoint.py
│   ├── evaluate_all_checkpoints.py
│   ├── evaluate_optimizer_comparison.py
│   ├── evaluate_ablation_comparison.py
│   ├── summarize_class_metrics.py
│   ├── compare_model_efficiency.py
│   ├── compare_training_efficiency.py
│   ├── build_final_results_table.py
│   ├── plot_confusion_matrix.py
│   └── plot_training_curves.py
│
├── outputs/
├── data/
└── README.md
```

各核心文件职责：

| 文件 | 作用 |
|---|---|
| `config.py` | 保存模型、优化器、学习率、随机种子和输出路径等配置 |
| `dataset.py` | 下载数据、划分训练集和验证集、创建 DataLoader |
| `models.py` | 定义 MLP、完整 CNN 和 One-Block CNN |
| `engine.py` | 实现单个 epoch 的训练和模型评估 |
| `utils.py` | 固定随机种子、保存 CSV 和 JSON |
| `main.py` | 组织完整训练、验证、保存、加载和测试流程 |
| `scripts/` | 保存评估、汇总、绘图、消融和效率分析脚本 |

---

## 4. 数据流

完整训练数据流如下：

```text
config.py
    ↓
dataset.py
    ↓
train / val / test DataLoader
    ↓
models.py
    ↓
模型前向传播
    ↓
CrossEntropyLoss
    ↓
反向传播与优化器更新
    ↓
验证集选择最佳 checkpoint
    ↓
加载最佳 checkpoint
    ↓
测试集最终评估
    ↓
保存 history.csv、metrics.json 和 best_model.pt
```

输入张量形状：

```text
[batch_size, 1, 28, 28]
```

模型输出形状：

```text
[batch_size, 10]
```

---

## 5. 模型结构

### 5.1 MLP

```text
Flatten
→ Linear(784, 128)
→ ReLU
→ Linear(128, 10)
```

参数量：

```text
101,770
```

### 5.2 Full CNN

```text
Conv2d(1, 16, 3×3)
→ ReLU
→ MaxPool2d

→ Conv2d(16, 32, 3×3)
→ ReLU
→ MaxPool2d

→ Flatten
→ Linear(32×7×7, 128)
→ ReLU
→ Linear(128, 10)
```

参数量：

```text
206,922
```

### 5.3 One-Block CNN

结构消融版本，删除第二个卷积层及其 ReLU，但保留第二次池化：

```text
Conv2d(1, 16, 3×3)
→ ReLU
→ MaxPool2d
→ MaxPool2d

→ Flatten
→ Linear(16×7×7, 128)
→ ReLU
→ Linear(128, 10)
```

参数量：

```text
101,930
```

---

## 6. 实验设置

主要训练配置：

| 配置项 | 数值 |
|---|---|
| Batch size | 128 |
| Epoch | 20 |
| Loss | CrossEntropyLoss |
| 数据划分种子 | 42 |
| 训练随机种子 | 42、123、2026 |
| SGD 学习率 | 0.01 |
| Adam 学习率 | 0.001 |
| 设备 | NVIDIA GeForce GTX 1650 Ti |

说明：

- `DATA_SPLIT_SEED` 固定为 42，保证所有实验使用相同的数据划分。
- `TRAIN_SEED` 使用 42、123、2026，控制模型初始化和训练集打乱顺序。
- 最终结果使用 3 个随机种子的平均值和样本标准差。
- 测试集只用于最终评估，最佳模型根据验证集准确率选择。

---

## 7. 运行训练

在项目根目录执行：

```powershell
python main.py
```

训练前修改 `config.py` 中的配置，例如：

```python
MODEL_NAME = "cnn"
OPTIMIZER_NAME = "adam"
TRAIN_SEED = 42
DATA_SPLIT_SEED = 42
NUM_EPOCHS = 20
```

支持的模型名称：

```text
mlp
cnn
cnn_one_block
```

支持的优化器：

```text
sgd
adam
```

实验输出目录示例：

```text
outputs/cnn_adam_seed42/
├── best_model.pt
├── history.csv
└── metrics.json
```

---

## 8. 评估与分析命令

所有脚本均应在项目根目录运行。

### 8.1 评估当前配置对应的 checkpoint

```powershell
python -m scripts.evaluate_checkpoint
```

输出：

```text
class_metrics.csv
analysis_metrics.json
confusion_matrix.csv
```

### 8.2 批量评估 MLP 与 CNN

```powershell
python -m scripts.evaluate_all_checkpoints
```

输出：

```text
outputs/evaluation_all_runs.csv
outputs/evaluation_summary.csv
```

### 8.3 比较 SGD 与 Adam

```powershell
python -m scripts.evaluate_optimizer_comparison
```

输出：

```text
outputs/optimizer_comparison_all_runs.csv
outputs/optimizer_comparison_summary.csv
```

### 8.4 结构消融评估

```powershell
python -m scripts.evaluate_ablation_comparison
```

输出：

```text
outputs/ablation_comparison_all_runs.csv
outputs/ablation_comparison_summary.csv
```

### 8.5 汇总逐类别指标

```powershell
python -m scripts.summarize_class_metrics
```

输出：

```text
outputs/class_metrics_summary.csv
```

### 8.6 绘制混淆矩阵

```powershell
python -m scripts.plot_confusion_matrix
```

### 8.7 比较推理效率

```powershell
python -m scripts.compare_model_efficiency
```

输出：

```text
outputs/model_efficiency_comparison.csv
```

### 8.8 比较训练效率

```powershell
python -m scripts.compare_training_efficiency
```

输出：

```text
outputs/training_efficiency_comparison.csv
```

### 8.9 生成最终结果表

```powershell
python -m scripts.build_final_results_table
```

输出：

```text
outputs/final_performance_table.csv
outputs/final_efficiency_table.csv
```

### 8.10 绘制训练曲线

```powershell
python -m scripts.plot_training_curves
```

输出：

```text
outputs/training_loss_comparison.png
outputs/validation_accuracy_comparison.png
```

---

## 9. 最终性能结果

3 个训练随机种子的平均结果：

| 配置 | 参数量 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| MLP + SGD | 101,770 | 83.21% ± 0.06% | 83.16% ± 0.08% |
| Full CNN + SGD | 206,922 | 85.83% ± 0.17% | 85.86% ± 0.08% |
| Full CNN + Adam | 206,922 | 90.14% ± 0.15% | 90.11% ± 0.15% |
| One-Block CNN + Adam | **101,930** | **90.41% ± 0.17%** | **90.42% ± 0.18%** |

主要结论：

1. CNN 明显优于 MLP，说明利用图像局部空间结构是有效的。
2. `Adam + lr=0.001` 明显优于当前的 `SGD + lr=0.01` 配置。
3. One-Block CNN 参数量约为 Full CNN 的一半，但性能没有下降，反而略有提高。
4. 当前实验中，第二个卷积块没有表现出明确的有效贡献。

---

## 10. 逐类别分析

CNN 相比 MLP 的逐类别 F1 平均提升：

| 类别 | F1 提升 |
|---|---:|
| Shirt | +6.47 个百分点 |
| Pullover | +5.01 个百分点 |
| Sandal | +3.62 个百分点 |
| Ankle boot | +2.54 个百分点 |
| Sneaker | +2.34 个百分点 |
| Bag | +2.33 个百分点 |
| Dress | +2.08 个百分点 |
| Coat | +1.45 个百分点 |
| Trouser | +1.15 个百分点 |
| T-shirt/top | +0.02 个百分点 |

困难类别主要集中在外观相似的上衣类别：

```text
T-shirt/top
Pullover
Coat
Shirt
```

多随机种子结果说明，单次实验中的类别性能下降不一定代表稳定趋势，因此类别级结论也应基于多次重复实验。

---

## 11. 效率分析

硬件和测试口径：

```text
GPU：NVIDIA GeForce GTX 1650 Ti
Batch size：128
```

### 11.1 模型规模与推理效率

| 指标 | Full CNN | One-Block CNN |
|---|---:|---:|
| 参数量 | 206,922 | 101,930 |
| 参数理论大小 | 0.789 MB | 0.389 MB |
| Checkpoint 大小 | 2.378 MB | 1.174 MB |
| 批次推理延迟 | 0.710 ms | 0.357 ms |
| 推理吞吐量 | 180,642 samples/s | 358,640 samples/s |

One-Block CNN：

- 参数量减少 50.74%
- 推理延迟降低约 49.7%
- 推理吞吐量提高约 98.5%

### 11.2 训练效率

| 指标 | Full CNN | One-Block CNN |
|---|---:|---:|
| 单训练 step 延迟 | 2.432 ms | 1.474 ms |
| 训练吞吐量 | 52,778 samples/s | 86,881 samples/s |
| 峰值 GPU 显存 | 48.67 MB | 36.57 MB |

One-Block CNN：

- 训练 step 延迟降低 39.38%
- 训练吞吐量提高 64.61%
- 峰值显存减少 12.09 MB

说明 One-Block CNN 具有更好的性能—效率权衡。

---

## 12. 结果解释边界

需要注意以下实验口径：

1. SGD 与 Adam 对比同时改变了优化器和学习率，因此应称为“训练配置对比”，不能把全部提升严格归因于优化器名称。
2. 训练和推理效率测试属于纯计算微基准，不包含磁盘读取、DataLoader 等待和 CPU 到 GPU 的数据传输。
3. 推理速度结果对应 GTX 1650 Ti 和 batch size 128，不能直接推广到所有硬件。
4. 代表性训练曲线使用 seed=42，最终数值结论使用 3 个随机种子的平均值和标准差。
5. One-Block CNN 与 Full CNN 的平均性能差距较小，因此更准确的结论是：当前实验没有证据证明第二个卷积块有效。

---

## 13. OpenMP 绘图问题

当前 Windows Conda 环境中，PyTorch 与 NumPy/Matplotlib 分别加载了不同位置的 `libiomp5md.dll`，可能触发：

```text
OMP: Error #15
```

因此项目将模型评估和绘图拆成不同进程：

```text
evaluate_checkpoint.py
→ 使用 PyTorch 生成 CSV

plot_confusion_matrix.py
→ 不导入 PyTorch，只读取 CSV 绘图
```

不建议永久设置：

```text
KMP_DUPLICATE_LIB_OK=TRUE
```

也不建议直接删除环境中的 DLL 文件。

---

## 14. 当前结论

本项目完成了一次从工程实现到科研实验分析的完整流程：

```text
提出问题
→ 搭建项目
→ 训练基线
→ 多随机种子重复实验
→ 详细指标评估
→ 误差分析
→ 训练配置对比
→ 结构消融
→ 效率分析
→ 生成最终结果表
```

最终结果表明：

> One-Block CNN + Adam 在当前 Fashion-MNIST 实验中取得了最好的综合表现。它的参数量与 MLP 接近，但 Accuracy 和 Macro-F1 均超过 90%，同时比 Full CNN 具有更低的训练、推理和显存成本。

---

## 15. 后续改进

后续可继续完善：

- 使用命令行参数替代手动修改 `config.py`
- 增加 Early Stopping
- 记录完整 epoch 墙钟时间
- 保存环境依赖文件
- 增加归一化、数据增强和学习率调度器
- 比较更多模型结构
- 对不同学习率进行系统搜索
- 将完整实验整理为迷你论文式报告