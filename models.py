import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FlipoutLinear(nn.Module):
    """
    VI Bayesian Linear：参数为 (mu, rho)，sigma=softplus(rho)，前向采样权重
    """
    def __init__(self, in_features, out_features, bias=True, prior_sigma: float = 1.0):
        super().__init__()
        self.prior_sigma = float(prior_sigma)

        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features))

        if bias:
            self.bias_mu = nn.Parameter(torch.Tensor(out_features))
            self.bias_rho = nn.Parameter(torch.Tensor(out_features))
        else:
            self.bias_mu = None
            self.bias_rho = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        nn.init.constant_(self.weight_rho, -5.0)
        if self.bias_mu is not None:
            bound = 1 / math.sqrt(self.weight_mu.size(1))
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_rho, -5.0)

    def _kl_normal(self, mu, sigma):
        # KL( N(mu, sigma^2) || N(0, prior_sigma^2) )
        prior_sigma = self.prior_sigma
        return 0.5 * torch.sum(
            (sigma**2 + mu**2) / (prior_sigma**2)
            - 1.0
            + 2.0 * torch.log(torch.tensor(prior_sigma, device=mu.device))
            - 2.0 * torch.log(sigma + 1e-8)
        )

    def kl_loss(self):
        w_sigma = F.softplus(self.weight_rho)
        kl_w = self._kl_normal(self.weight_mu, w_sigma)
        kl_b = 0.0
        if self.bias_mu is not None:
            b_sigma = F.softplus(self.bias_rho)
            kl_b = self._kl_normal(self.bias_mu, b_sigma)
        return kl_w + kl_b

    def forward(self, x):
        w_sigma = F.softplus(self.weight_rho)
        w = self.weight_mu + w_sigma * torch.randn_like(self.weight_mu)

        b = None
        if self.bias_mu is not None:
            b_sigma = F.softplus(self.bias_rho)
            b = self.bias_mu + b_sigma * torch.randn_like(self.bias_mu)

        return F.linear(x, w, b)


# ------------------------- 通道注意力：突出判别性传感器（96 维中不同事故依赖不同传感器）-----------------
class SEBlock(nn.Module):
    """Squeeze-and-Excitation: 对通道维做注意力，让模型强调判别性强的传感器"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# ------------------------- 残差块：加深网络且稳定训练 -----------------
class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class BayesianFaultDiagnosisNet(nn.Module):
    """
    针对核电事故多变量时序的改进结构：
    - 时间维多尺度：首层 (3,3)+(5,3) 并行，同时看短/中时间窗，利于区分不同事故演化
    - 残差块：加深且梯度更稳
    - 通道注意力 SE：96 个传感器中突出判别性强的通道
    - 分类头：Bayesian Linear（保留不确定性）
    """
    def __init__(self, num_classes: int, dropout_p: float = 0.35):
        super().__init__()
        # 首层：时间维多尺度 (3,3) 看 3 步、(5,3) 看 5 步，concat 成 32 通道
        self.conv1_3 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.conv1_5 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # (50,W)->(25,W/2)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64),
            nn.MaxPool2d(2),  # (25,W/2)->(12,W/4)

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(256, reduction=16)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 12))
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(256 * 6 * 12, 256)
        self.fc2 = FlipoutLinear(256, num_classes)

    def forward(self, x):
        x = torch.cat([self.conv1_3(x), self.conv1_5(x)], dim=1)  # (B,32,50,W)
        x = self.features(x)
        x = self.se(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

    def total_kl_loss(self):
        kl = 0.0
        for m in self.modules():
            if isinstance(m, FlipoutLinear):
                kl = kl + m.kl_loss()
        return kl


def elbo_loss(model, outputs_list, y_true, kl_weight=1.0, label_smoothing: float = 0.0, weight=None):
    """weight: (C,) 类别权重，用于易混类（如 LOCA/LOCAC）加大 loss"""
    nll = 0.0
    for o in outputs_list:
        try:
            nll = nll + F.cross_entropy(o, y_true, label_smoothing=label_smoothing, weight=weight)
        except TypeError:
            # 部分版本不支持 weight 与 label_smoothing 同用，或缺少 label_smoothing
            nll = nll + F.cross_entropy(o, y_true, weight=weight)
    nll = nll / max(1, len(outputs_list))

    kl = model.total_kl_loss()
    return nll + kl_weight * kl


@torch.no_grad()
def mc_predict(model, x, num_samples=20):
    probs = []
    for _ in range(num_samples):
        logits = model(x)
        probs.append(F.softmax(logits, dim=1))
    probs = torch.stack(probs, dim=0)  # (S,B,C)

    mean_prob = probs.mean(dim=0)
    entropy = -(mean_prob * (mean_prob + 1e-10).log()).sum(dim=1)         # H(E[p])
    exp_entropy = -(probs * (probs + 1e-10).log()).sum(dim=2).mean(dim=0) # E[H(p)]
    mi = entropy - exp_entropy

    preds = mean_prob.argmax(dim=1)
    return preds, mean_prob, entropy, mi
