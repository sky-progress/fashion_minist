"""
    config.py文件主要负责统一保存实验的参数和路径
    大写代表是常量，与变量做区分
"""
from pathlib import Path


# -------------------- 实验超参数 --------------------

MODEL_NAME = "cnn_one_block"


# 优化器
OPTIMIZER_NAME = "adam"

# 不同优化器使用各自常见的学习率
if OPTIMIZER_NAME == "sgd":
    LEARNING_RATE = 0.01
elif OPTIMIZER_NAME == "adam":
    LEARNING_RATE = 0.001
else:
    raise ValueError(
        f"不支持的优化器：{OPTIMIZER_NAME}"
    )

BATCH_SIZE = 128            # batch_size
LEARNING_RATE = 0.01        # learning rate
NUM_EPOCHS = 20             # num_epoch

# 固定哪些样本属于训练集、哪些属于验证集，保证所有模型面对完全相同的数据划分
DATA_SPLIT_SEED = 42

# → 改变模型初始参数和训练数据打乱顺序， 用于观察实验结果是否稳定
TRAIN_SEED = 42


# -------------------- 数据集划分 --------------------

TRAIN_SIZE = 54000          # train_size
VAL_SIZE = 6000             # val_size


# -------------------- 文件路径 --------------------

DATA_DIR = Path("./data")                           # data_dir
OUTPUT_DIR = Path("./outputs")                      # output_dir

# 实验目录设置
if OPTIMIZER_NAME == "sgd":
    RUN_NAME = (
        f"{MODEL_NAME}_seed{TRAIN_SEED}"
    )
else:
    RUN_NAME = (
        f"{MODEL_NAME}_{OPTIMIZER_NAME}"
        f"_seed{TRAIN_SEED}"
    )

RUN_DIR = OUTPUT_DIR / RUN_NAME                     # run_dir

BEST_MODEL_PATH = RUN_DIR / "best_model.pt"         # best_model_path
HISTORY_PATH = RUN_DIR / "history.csv"              # history_path
METRICS_PATH = RUN_DIR / "metrics.json"             # metrics_path