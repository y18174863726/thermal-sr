"""训练入口（沿用参考项目 v2 的组合损失与训练协议）。

用法：
    python train.py --data_root ../data/raw --epochs 60 --feats 16
    python train.py --feats 8            # 小变体（硬件跑分不足时替换）
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (ThermalSrDataset, IndexEntry, build_index,
                     split_by_sequence, deterministic_lr, stretch_to_out,
                     worker_init)
from model import EspcnThermalSR, calc_psnr, calc_ssim


# ---------------------------------------------------------------- 损失
class CharbonnierLoss(torch.nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps2))


class GradientLoss(torch.nn.Module):
    """Sobel 梯度差，约束边缘锐度。"""

    def forward(self, pred, target):
        px = pred[..., :, 1:] - pred[..., :, :-1]
        py = pred[..., 1:, :] - pred[..., :-1, :]
        tx = target[..., :, 1:] - target[..., :, :-1]
        ty = target[..., 1:, :] - target[..., :-1, :]
        return torch.mean(torch.abs(px - tx)) + torch.mean(torch.abs(py - ty))


class BoundaryLoss(torch.nn.Module):
    """惩罚超出 [0,1] 的输出，保证可直接映射回 8bit。"""

    def forward(self, pred):
        return torch.mean(F.relu(pred - 1.0)) + torch.mean(F.relu(-pred))


# ---------------------------------------------------------------- 验证
@torch.no_grad()
def validate(model, test_entries, device, max_images: int = 60) -> tuple[float, float]:
    model.eval()
    psnrs, ssims = [], []
    step = max(1, len(test_entries) // max_images)
    for entry in test_entries[::step][:max_images]:
        lr, hr = deterministic_lr(entry)
        lr_t = torch.from_numpy(lr.astype(np.float32) / 255.0)[None, None].to(device)
        pred = model(lr_t).clamp(0, 1)
        # 模型输出 480x800（拉伸域），对比目标也须拉伸
        gt = stretch_to_out(hr)
        hr_t = torch.from_numpy(gt.astype(np.float32) / 255.0)[None, None].to(device)
        psnrs.append(calc_psnr(pred, hr_t))
        ssims.append(calc_ssim(pred, hr_t))
    model.train()
    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="../data/raw")
    ap.add_argument("--data_cache", default="../data/cache",
                    help="make_cache.py 生成的 480x640 PNG 缓存，存在则训练集读缓存")
    ap.add_argument("--out", default="../checkpoints")
    ap.add_argument("--feats", type=int, default=16)
    ap.add_argument("--n_res", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--val_images", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset_best", action="store_true",
                    help="热启动时重置 best_psnr 基线（目标域改变时用）")
    # ---- 清晰度配方（v6）：锐化目标 + 边缘损失加权 + 更强模糊退化 ----
    ap.add_argument("--sharp_alpha", type=float, default=0.0,
                    help=">0 时用 unsharp 后的 HR 作为回归目标，观感更锐")
    ap.add_argument("--grad_weight", type=float, default=0.05)
    ap.add_argument("--blur_min", type=float, default=0.4)
    ap.add_argument("--blur_max", type=float, default=1.2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        pass
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    entries = build_index(args.data_root)
    train_entries, test_entries = split_by_sequence(entries, args.test_ratio, args.seed)
    # 训练集映射到缓存路径（同结构同文件名 .png），无缓存则回退原图
    if os.path.isdir(args.data_cache):
        mapped, n_cached = [], 0
        for e in train_entries:
            rel = os.path.relpath(e.path, args.data_root)
            p = os.path.join(args.data_cache, os.path.splitext(rel)[0] + ".png")
            if os.path.exists(p):
                mapped.append(IndexEntry(p, e.seq))
                n_cached += 1
            else:
                mapped.append(e)
        train_entries = mapped
        print(f"cache: {n_cached}/{len(train_entries)} train images from cache")
    print(f"index: {len(entries)} images, train {len(train_entries)}, "
          f"test {len(test_entries)} (by sequence)")

    train_set = ThermalSrDataset(
        train_entries, train=True, sharp_alpha=args.sharp_alpha,
        degrade_params=dict(blur_sigma_range=(args.blur_min, args.blur_max)))
    loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        worker_init_fn=worker_init, pin_memory=(device == "cuda"))

    model = EspcnThermalSR(args.feats, args.n_res).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: feats={args.feats} n_res={args.n_res}, params={n_params}")

    start_epoch = 1
    best_psnr = -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        # strict=False：支持跨架构热启动（如旧 2.5x 检查点进 480x800 新架构，
        # 缺失的 width_* 层随机初始化，其余全部继承）
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if missing:
            print(f"resume: new-layer keys random-init: {missing}")
        if unexpected:
            print(f"resume: dropped unexpected keys: {unexpected}")
        start_epoch = ck.get("epoch", 0) + 1
        best_psnr = -1.0 if args.reset_best else ck.get("best_psnr", -1.0)
        print(f"resumed from {args.resume} epoch={start_epoch} "
              f"best_psnr={'reset' if args.reset_best else best_psnr}")

    l1_char = CharbonnierLoss()
    l_grad = GradientLoss()
    l_bound = BoundaryLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_psnr", "val_ssim", "lr", "seconds"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for it, (lr_b, hr_b) in enumerate(loader):
            lr_b, hr_b = lr_b.to(device), hr_b.to(device)
            pred = model(lr_b)
            loss = l1_char(pred, hr_b) + args.grad_weight * l_grad(pred, hr_b) \
                + 0.01 * l_bound(pred)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if it % 50 == 0:
                print(f"  epoch {epoch} it {it}/{len(loader)} loss {loss.item():.5f}",
                      flush=True)
        scheduler.step()
        val_psnr, val_ssim = validate(model, test_entries, device, args.val_images)
        dt = time.time() - t0
        print(f"epoch {epoch}: loss {np.mean(losses):.5f}  val PSNR {val_psnr:.3f} dB  "
              f"SSIM {val_ssim:.5f}  ({dt:.0f}s)", flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{np.mean(losses):.5f}",
                                    f"{val_psnr:.3f}", f"{val_ssim:.5f}",
                                    optimizer.param_groups[0]["lr"], f"{dt:.0f}"])
        ck = dict(model=model.state_dict(), epoch=epoch, best_psnr=best_psnr,
                  feats=args.feats, n_res=args.n_res)
        torch.save(ck, os.path.join(args.out, "last.pth"))
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            ck["best_psnr"] = best_psnr
            torch.save(ck, os.path.join(args.out, "best.pth"))
            print(f"  ** new best {best_psnr:.3f} dB, saved best.pth")

    print(f"done. best val PSNR {best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
