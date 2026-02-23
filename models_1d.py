"""
1D 时序分支：贝叶斯 1D CNN（Bayesian 1D CNN）。
- CNN 部分：传感器当 channel，只沿时间做 1D 卷积（Conv1d），无 2D 空间邻接假设。
- 贝叶斯部分：与 2D 版一致——分类头为 FlipoutLinear、ELBO 训练、MC 采样（entropy/MI/OOD）。
- 训练协议与 train.py 一致：best.pt 由 Val 决定，训练循环内不跑 Test，Test 仅最后评一次；
  类别权重（HARD/MINORITY 等）来自 config，MINORITY_CLASS_WEIGHT 默认 1.0。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import FlipoutLinear, elbo_loss, mc_predict

__all__ = ["BayesianFaultDiagnosisNet1D", "elbo_loss", "mc_predict"]


class SEBlock1d(nn.Module):
    """对“通道维”（即传感器维）做注意力，突出判别性强的传感器。"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C, L)
        b, c, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1)
        return x * w


class BayesianFaultDiagnosisNet1D(nn.Module):
    """
    传感器当 channel、只沿时间 1D 卷积。
    输入 (B, num_sensors, seq_len)，卷积核只在时间维滑动，不依赖传感器顺序的“邻接”意义。
    """
    def __init__(self, num_classes: int, num_sensors: int = 96, seq_len: int = 50, dropout_p: float = 0.35):
        super().__init__()
        self.num_sensors = num_sensors
        self.seq_len = seq_len

        # 沿时间维 1D 卷积；通道 = 传感器
        self.features = nn.Sequential(
            nn.Conv1d(num_sensors, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),   # (B,64,T/2)

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),    # (B,128,T/4)

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock1d(256, reduction=16)
        # T/4 = 50/4 = 12
        self.pool = nn.AdaptiveAvgPool1d(6)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(256 * 6, 256)
        self.fc2 = FlipoutLinear(256, num_classes)

    def forward(self, x):
        # x: (B, C_sensors, T)
        x = self.features(x)
        x = self.se(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

    def total_kl_loss(self):
        kl = 0.0
        for m in self.modules():
            if isinstance(m, FlipoutLinear):
                kl = kl + m.kl_loss()
        return kl
