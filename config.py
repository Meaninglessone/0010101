from pathlib import Path

# 数据来源：当前仅用 Operation_csv_data；Dose_csv_data 存在且文件数 1:1，若任务需“运行+剂量”联合再考虑融合
# 数据集共 18 类；当前使用其中 10 类作为 Known，其余 8 类作为 Unknown/OOD
ALL_LABELS_IN_DATASET = [
    "LOCA", "LOCAC", "FLB", "MD", "RI", "RW", "SGATR", "SGBTR", "SLBIC", "SLBOC",  # 10 类 Known
    "LLB", "LR", "ATWS", "LACP", "LOF", "Normal", "SP", "TT",
]
KNOWN_LABELS = ["LOCA", "LOCAC", "FLB", "MD", "RI", "RW", "SGATR", "SGBTR", "SLBIC", "SLBOC"]

# =========================
# 数据切窗参数（文件级评估更稳定的默认值）
# =========================
WINDOW_SIZE = 50      # LOCA/LOCAC 难分时可试 80 或 100（更长上下文看演化过程）
STRIDE = 20           # 原来 10 的窗口高度重叠会让训练样本强相关，容易过拟合；建议先用 20
MAX_ROWS = 800


# 文件级划分（按“文件”划分，避免同一文件既在 train 又在 val/test）
TEST_SIZE = 0.2       # 约 20% 文件 → test；Val 波动大时可试 VAL_SIZE=0.15、TEST_SIZE=0.15
VAL_SIZE = 0.1        # 约 10% 文件 → val；Val(file) 天生方差大，可略增以稳选模
SEED = 42
# 是否允许从 runs/last.pt 自动续训（建议仅在确认配置未变时开启）
AUTO_RESUME = False
# 续训时是否严格校验关键配置（窗口参数/类别/分割比例等）
STRICT_RESUME_CHECK = True
# 复现性优先：开启 cudnn deterministic（速度略慢但结果更稳定）
DETERMINISTIC_TRAINING = True
# 早停/学习率调度用窗口级 Val（样本量=窗口数，远大于文件数，更稳）；False 则用文件级 Val
USE_VAL_WINDOW_ACC_FOR_SCHEDULER = True

# =========================
# 训练超参（激进版：更快收敛 + 更强泛化）
# =========================
EPOCHS = 150
BATCH_SIZE = 48          # 略小 batch 增加梯度噪声，利于泛化
LR = 2e-3                # 提高学习率，配合下方 LR_WARMUP_EPOCHS 使用
WEIGHT_DECAY = 2e-4      # 略强 L2 正则
LR_WARMUP_EPOCHS = 8     # 前 8 个 epoch 线性 warmup，前 20 epoch 更稳

# 早停 + 学习率调度（Val 文件少、波动大，用滑动平均减噪）
VAL_SMOOTH_WINDOW = 5      # Val 近 5 轮均值用于调度与早停，减少单轮波动
EARLY_STOP_PATIENCE = 25   # 平滑后 Val 连续 25 轮未提升再停
LR_SCHED_PATIENCE = 6      # 6 轮平滑 Val 不升再降 LR
LR_SCHED_FACTOR = 0.5

# 多轮不同 seed 训练，最后输出 Test(file) mean±std；空列表表示单次训练
MULTI_RUN_SEEDS = []       # 例如 [42, 43, 44] 跑 3 次并打 mean±std

# 贝叶斯 MC 次数
NUM_TRAIN_SAMPLES = 4
NUM_TEST_SAMPLES = 25      # 评估时多采几次，文件级准确率更稳

# KL warm-up（避免前期 KL 把 CE “压住”）
KL_WARMUP_EPOCHS = 25
KL_BETA = 0.9             # 略降 KL 让 NLL 主导，利于准确率

# label smoothing（随 train 升高略加强，减轻过拟合倾向）
LABEL_SMOOTHING = 0.1

# 数据增强（更强，提升泛化）
NOISE_STD = 0.03
SCALE_STD = 0.08
DROP_PROB = 0.03

# OOD 阈值分位数（用 val 的 entropy 来定）
OOD_QUANTILE = 0.95

# 易混类（LOCA/LOCAC）在 loss 中加大权重，减少互相错分
CLASS_WEIGHT_HARD = 1.8   # 易混类 CE 权重，其余类为 1.0
HARD_CLASS_IDS = [0, 1]    # 对应 KNOWN_LABELS 中的 LOCA(0)、LOCAC(1)

# 少文件类（如 SLBOC）在 loss 中的权重；默认 1.0=不加重（若 MD 被大量判成 SLBOC，先保持 1.0 排除“权重过补偿”）
MINORITY_CLASS_IDS = [9]   # SLBOC 在 KNOWN_LABELS 中索引 9
MINORITY_CLASS_WEIGHT = 1.0

# 是否根据训练集每类“文件数”自动计算 loss 权重（逆频率，sqrt 平滑）；为 True 时与上方的 HARD/MINORITY 叠加
USE_FILE_COUNT_CLASS_WEIGHTS = False
# 类别不平衡策略："sampler"（重采样）、"loss"（仅损失加权）、"both"（两者都用）
IMBALANCE_STRATEGY = "sampler"

def default_root_project_data():
    return Path(__file__).resolve().parents[1] / "data" / "NuclearPowerPlantAccidentData-main"
