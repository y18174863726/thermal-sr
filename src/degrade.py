"""LR 仿真退化管线：HR 480x640 -> LR 192x256。

沿用参考项目 dataset_v2.py 的管线结构与顺序：
    blur -> 降采样 -> 高斯噪声 -> 亮度扰动 -> 行条带噪声 -> 坏点

与参考项目（MLX90640 特化）的差异：
    - 降采样改用 INTER_AREA：非制冷微测热像仪像素是面元积分，抗锯齿降采样
      比参考项目的 NEAREST 点采样更贴近真实成像
    - 噪声幅度放宽（std 1~6/255）：256x192 微测热像的时域噪声比 MLX90640 高
    - 行条带/坏点保留但概率与幅度调低：非制冷 FPA 仍有残余 FPN，但厂商
      ISP（本机 TNR 出图）已消化大部分
所有参数可配；eval 模式参数固定、结果可复现。
"""
from __future__ import annotations

import random

import cv2
import numpy as np

HR_W, HR_H = 640, 480      # 竖屏显示前的旋转域：W=640 H=480（landscape）
LR_W, LR_H = 256, 192      # HR / 2.5
TOTAL_SCALE = 2.5


class DegradationPipeline:
    def __init__(self,
                 blur_sigma_range=(0.4, 1.2),
                 blur_sigma_eval=0.8,
                 noise_std_range=(1.0, 6.0),
                 noise_std_eval=3.0,
                 brightness_prob=0.5,
                 brightness_gain_range=(0.94, 1.06),
                 brightness_offset_range=(-6.0, 6.0),
                 row_noise_prob=0.10,
                 row_noise_shift=4,
                 dead_pixel_prob=0.05,
                 dead_pixel_count=3,
                 train: bool = True,
                 seed: int | None = None):
        self.rng = random.Random(seed) if seed is not None else random.Random()
        self.train = train
        self.p = dict(
            blur_sigma_range=blur_sigma_range, blur_sigma_eval=blur_sigma_eval,
            noise_std_range=noise_std_range, noise_std_eval=noise_std_eval,
            brightness_prob=brightness_prob,
            brightness_gain_range=brightness_gain_range,
            brightness_offset_range=brightness_offset_range,
            row_noise_prob=row_noise_prob, row_noise_shift=row_noise_shift,
            dead_pixel_prob=dead_pixel_prob, dead_pixel_count=dead_pixel_count,
        )

    # ------------------------------------------------ 单步退化
    def _blur(self, img: np.ndarray, sigma: float) -> np.ndarray:
        ksize = int(max(3, round(sigma * 3) * 2 + 1))
        return cv2.GaussianBlur(img, (ksize, ksize), sigma)

    def _downsample(self, img: np.ndarray) -> np.ndarray:
        # 按输入尺寸 /2.5 动态计算：全帧 640x480->256x192，
        # 训练 patch 320x240->128x96
        h, w = img.shape[:2]
        return cv2.resize(img, (int(round(w / TOTAL_SCALE)), int(round(h / TOTAL_SCALE))),
                          interpolation=cv2.INTER_AREA)

    # ------------------------------------------------ 主入口
    def degrade(self, hr: np.ndarray) -> np.ndarray:
        """hr: uint8 (HR_H, HR_W) 灰度 -> uint8 (LR_H, LR_W)。"""
        img = hr.astype(np.float32)
        p = self.p

        # 1. 高斯模糊
        if self.train:
            sigma = self.rng.uniform(*p["blur_sigma_range"])
        else:
            sigma = p["blur_sigma_eval"]
        img = self._blur(img, sigma)

        # 2. 2.5x 降采样
        img = self._downsample(img)

        # 3. 高斯噪声
        std = self.rng.uniform(*p["noise_std_range"]) if self.train \
            else p["noise_std_eval"]
        img = img + np.random.default_rng(self.rng.randrange(1 << 30)).normal(
            0.0, std, img.shape).astype(np.float32)

        # 4. 亮度扰动
        if self.train and self.rng.random() < p["brightness_prob"]:
            gain = self.rng.uniform(*p["brightness_gain_range"])
            offset = self.rng.uniform(*p["brightness_offset_range"])
            img = img * gain + offset

        # 5. 行条带噪声（残余 FPN）
        if self.train and self.rng.random() < p["row_noise_prob"]:
            for _ in range(self.rng.randint(1, 2)):
                row = self.rng.randrange(img.shape[0])
                img[row, :] += self.rng.choice([-1, 1]) * self.rng.uniform(
                    1, p["row_noise_shift"])

        # 6. 坏点
        if self.train and self.rng.random() < p["dead_pixel_prob"]:
            for _ in range(self.rng.randint(1, p["dead_pixel_count"])):
                y = self.rng.randrange(img.shape[0])
                x = self.rng.randrange(img.shape[1])
                img[y, x] = self.rng.choice([0.0, 255.0])

        return np.clip(np.round(img), 0, 255).astype(np.uint8)
