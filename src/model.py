"""热成像 2.5x 超分网络（ThermalImagingDemo 专用）。

输入  (B, 1, 192, 256)  float32 [0,1]  —— YUYV 中的 Y 平面（旋转域，W=256 H=192）
输出  (B, 1, 480, 640)  float32 ≈[0,1] —— 经 rotateRight90 后即 480x640 竖屏显示

2.5x 非整数缩放的实现：
    Conv(feats -> 25ch) + PixelShuffle(5)  得到 5x
    -> AvgPool2d(2)                        得到 2.5x
全部为 Conv / depth_to_space / avg_pool，TFLite 原生支持。

结构沿用 STM32N6 项目 ESPCNResLight 的设计结论：
    - 残差块不带 BatchNorm（BN 会抹除像素级亮度对比度）
    - ReLU 激活（量化友好）
    - 融合层全局残差 fused = body + feat
    - 全卷积，对输入尺寸只要求 H/W 能被 2 整除（x5 后再 /2）
256x192 远高于参考项目的 24x32，浅层改用 3x3 卷积即可覆盖足够上下文。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 5          # 像素重排倍率
DOWN = 2           # 池化倍率
TOTAL_SCALE = SCALE / DOWN  # 2.5


class ResidualBlock(nn.Module):
    """Conv-ReLU-Conv + 跳连，无 BN。"""

    def __init__(self, feats: int):
        super().__init__()
        self.conv1 = nn.Conv2d(feats, feats, 3, padding=1)
        self.conv2 = nn.Conv2d(feats, feats, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class EspcnThermalSR(nn.Module):
    """feats=16 / n_res=3 约 21k 参数、~1.0 GMAC/帧（流畅优先档）。
    feats=8 即得 ~6k 参数、~0.3 GMAC 的小变体，命令行一键重训。"""

    def __init__(self, feats: int = 16, n_res: int = 3):
        super().__init__()
        self.shallow = nn.Sequential(
            nn.Conv2d(1, feats, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(feats) for _ in range(n_res)])
        self.fusion = nn.Conv2d(feats, feats, 3, padding=1)
        self.upsample = nn.Conv2d(feats, SCALE * SCALE, 3, padding=1)
        self.shuffle = nn.PixelShuffle(SCALE)
        self.downsample = nn.AvgPool2d(DOWN)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.shallow(x)
        fused = self.fusion(self.body(feat)) + feat
        out = self.shuffle(self.upsample(fused))
        return self.downsample(out)


# ---------------------------------------------------------------- 评估指标
# 逐张 PSNR/SSIM（沿用参考项目 compare_sr_vs_bicubic.py 的口径，逐张算再平均）

def calc_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return -10.0 * torch.log10(torch.tensor(mse)).item()


def calc_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """11x11 均值窗口 SSIM，C1=0.01^2 C2=0.03^2，输入 [0,1]。"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 11)
    mu_t = F.avg_pool2d(target, 11)
    var_p = F.avg_pool2d(pred * pred, 11) - mu_p * mu_p
    var_t = F.avg_pool2d(target * target, 11) - mu_t * mu_t
    cov = F.avg_pool2d(pred * target, 11) - mu_p * mu_t
    ssim = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / \
           ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
    return ssim.mean().item()


def load_model(ckpt_path: str, feats: int = 16, n_res: int = 3,
               device: str = "cpu") -> EspcnThermalSR:
    model = EspcnThermalSR(feats, n_res).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model
