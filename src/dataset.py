"""公开热成像数据集加载：统一成 (LR 192x256, HR 480x640) 配对。

数据根目录约定 data/raw/ 下每个子目录是一个数据集，再往下每个目录视为
一个"序列"（视频片段/场景），按序列哈希划分训练/测试，防止相邻帧泄漏：

    data/raw/
    ├── LLVIP/IR/p000863/...jpg     序列 = p000863 的上一级目录名
    ├── KAIST/lwir/set00/...png
    └── .../

任意分辨率的图片统一处理：中心裁成 4:3 -> 缩放到 480x640 灰度（HR），
再由 DegradationPipeline 在线生成 LR。只取红外/热通道目录（调用方控制
放什么进来，本模块不做可见光/红外判别）。
"""
from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from degrade import DegradationPipeline, HR_W, HR_H, LR_W, LR_H

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# 模型输出几何（旋转域 landscape）：(高2.5x, 宽3.125x) 各向异性，
# 旋转后即 480x800 竖屏满屏（H5 屏幕分辨率），显示端 1:1 直绘
OUT_W, OUT_H = 800, 480


def stretch_to_out(hr: np.ndarray) -> np.ndarray:
    """4:3 HR -> 5:3 目标域：宽度 1.25x 拉伸（高不变，按比例而非定尺寸）。

    全帧 480x640 -> 480x800；训练 patch 240x320 -> 240x400（与模型 patch
    输出一致）。训练映射与真机显示行为一致：LR 是 4:3 场景的均匀 2.5x
    采样（传感器真实行为，退化管线不变），目标是该场景按屏幕比例拉伸后
    的理想图。模型一步学会"超分+拉伸"，显示时不再经 createScaledBitmap
    二次拉伸（会抹锐度）。
    """
    h, w = hr.shape[:2]
    return cv2.resize(hr, (int(round(w * 5 / 4)), h), interpolation=cv2.INTER_CUBIC)


@dataclass
class IndexEntry:
    path: str
    seq: str      # 序列名：文件向上第二级目录（数据集目录的下一级）


def build_index(data_root: str) -> list[IndexEntry]:
    entries = []
    for ds in sorted(os.listdir(data_root)):
        ds_dir = os.path.join(data_root, ds)
        if not os.path.isdir(ds_dir):
            continue
        for seq in sorted(os.listdir(ds_dir)):
            seq_dir = os.path.join(ds_dir, seq)
            if not os.path.isdir(seq_dir):
                continue
            for dirpath, _, files in os.walk(seq_dir):
                for f in sorted(files):
                    if f.lower().endswith(IMG_EXTS):
                        entries.append(IndexEntry(
                            os.path.join(dirpath, f), seq))
    return entries


def split_by_sequence(entries: list[IndexEntry], test_ratio: float = 0.1,
                      seed: int = 42) -> tuple[list[IndexEntry], list[IndexEntry]]:
    """同一序列的帧只出现在一侧，评估结果不虚高。"""
    seqs = sorted({e.seq for e in entries})
    rng = random.Random(seed)
    rng.shuffle(seqs)
    n_test = max(1, int(len(seqs) * test_ratio))
    test_seqs = set(seqs[:n_test])
    train = [e for e in entries if e.seq not in test_seqs]
    test = [e for e in entries if e.seq in test_seqs]
    return train, test


def load_hr(path: str) -> np.ndarray:
    """任意图片 -> uint8 (HR_H, HR_W) 灰度。"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read {path}")
    h, w = img.shape[:2]
    # 中心裁 4:3
    target_ratio = HR_W / HR_H
    if w / h > target_ratio:
        nw = int(round(h * target_ratio))
        x0 = (w - nw) // 2
        img = img[:, x0:x0 + nw]
    else:
        nh = int(round(w / target_ratio))
        y0 = (h - nh) // 2
        img = img[y0:y0 + nh, :]
    interp = cv2.INTER_AREA if img.shape[1] > HR_W else cv2.INTER_CUBIC
    img = cv2.resize(img, (HR_W, HR_H), interpolation=interp)
    return img


class ThermalSrDataset(Dataset):
    """训练用随机 patch：HR 裁 CROP_H x CROP_W（LR 为 96x128，模型输出 240x400），
    相比全帧训练 CPU 计算量降到 1/4，是 SR 的常规做法。
    输入缓存目录（480x640 PNG）可跳过大图解码，见 scripts/make_cache.py。

    回归目标 = stretch_to_out(HR)（4:3 -> 480x800 拉伸域）；LR 仍从原始
    4:3 HR 均匀 2.5x 退化（如实模拟传感器采样）。
    sharp_alpha > 0 时目标再叠加 unsharp 锐化（float 域）：回归式 SR 偏软，
    故意让目标比真值更锐可显著提升观感清晰度，代价是对原始 HR 的 PSNR
    下降（观感与 PSNR 的经典取舍）。"""

    CROP_H = 240
    CROP_W = 320

    def __init__(self, entries: list[IndexEntry], train: bool = True,
                 flip: bool = True, use_patches: bool = True,
                 sharp_alpha: float = 0.0,
                 degrade_params: dict | None = None):
        self.entries = entries
        self.train = train
        self.flip = flip
        self.use_patches = use_patches
        self.sharp_alpha = sharp_alpha
        self.degrade_params = degrade_params or {}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        hr = load_hr(self.entries[idx].path)
        if self.use_patches:
            y0 = random.randrange(0, hr.shape[0] - self.CROP_H + 1)
            x0 = random.randrange(0, hr.shape[1] - self.CROP_W + 1)
            hr = hr[y0:y0 + self.CROP_H, x0:x0 + self.CROP_W]
        if self.flip and self.train and random.random() < 0.5:
            hr = cv2.flip(hr, 1)
        # Windows 多进程是 spawn 复制，数据集实例里的 Random 会被原样复制，
        # 因此这里每次新建管线，种子取自 worker 各自播种的全局 random
        lr = DegradationPipeline(train=self.train,
                                 seed=random.randrange(1 << 30),
                                 **self.degrade_params).degrade(hr)
        # 目标 = 拉伸到输出域的 HR（先拉伸后锐化：锐化作用于最终想要的样子）
        target = stretch_to_out(hr)
        if self.sharp_alpha > 0:
            # 必须 float 域做差：uint8 减法在 numpy 里会回绕（暗边变 250+），
            # 之前两版训练烂掉正是这个原因
            h = target.astype(np.float32)
            blur = cv2.GaussianBlur(h, (0, 0), 1.0)
            target = np.clip(h + self.sharp_alpha * (h - blur), 0, 255)
        lr_t = torch.from_numpy(lr.astype(np.float32) / 255.0).unsqueeze(0)
        hr_t = torch.from_numpy(target.astype(np.float32) / 255.0).unsqueeze(0)
        return lr_t, hr_t


def deterministic_lr(entry: IndexEntry) -> tuple[np.ndarray, np.ndarray]:
    """评估用：按文件名哈希定种子，LR 可复现（沿用参考项目做法）。"""
    hr = load_hr(entry.path)
    seed = int(hashlib.md5(entry.path.encode("utf-8")).hexdigest()[:8], 16)
    lr = DegradationPipeline(train=False, seed=seed).degrade(hr)
    return lr, hr


def worker_init(worker_id: int):
    seed = torch.initial_seed() % (1 << 30)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)
