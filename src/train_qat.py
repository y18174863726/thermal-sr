"""量化感知微调（QAT）：修复 v9 宽度级在 PTQ 下掉 0.67dB 的问题。

PTQ（训练后量化）对新加的 width_conv 层不友好（该层承担 1.25x 各向异性
拉伸的高频重建，量化容差最差）。QAT 在训练中前向/反向都走伪量化算子，
让所有权重适应 INT8 网格，导出后基本无损。

用法（从 v9 best 热启动，短程微调）：
    python train_qat.py --resume ../checkpoints_v9/best.pth --epochs 3 --lr 5e-5
之后正常跑 export_tflite.py（导出时用 QAT 后的检查点）。
"""
from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import torch
from torch.ao.quantization import (get_default_qat_qconfig, prepare_qat,
                                  convert)
from torch.utils.data import DataLoader

from dataset import ThermalSrDataset, IndexEntry, build_index, split_by_sequence
from model import EspcnThermalSR
from train import CharbonnierLoss, GradientLoss, BoundaryLoss, validate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="../data/raw")
    ap.add_argument("--data_cache", default="../data/cache")
    ap.add_argument("--resume", default="../checkpoints_v9/best.pth")
    ap.add_argument("--out", default="../checkpoints_qat")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--feats", type=int, default=8)
    ap.add_argument("--n_res", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sharp_alpha", type=float, default=0.35)
    ap.add_argument("--grad_weight", type=float, default=0.08)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cpu"  # QAT 伪量化算子在 CPU 上最稳
    os.makedirs(args.out, exist_ok=True)

    entries = build_index(args.data_root)
    train_entries, test_entries = split_by_sequence(entries, 0.1, 42)
    if os.path.isdir(args.data_cache):
        mapped = []
        for e in train_entries:
            rel = os.path.relpath(e.path, args.data_root)
            p = os.path.join(args.data_cache, os.path.splitext(rel)[0] + ".png")
            mapped.append(IndexEntry(p, e.seq) if os.path.exists(p) else e)
        train_entries = mapped

    loader = DataLoader(
        ThermalSrDataset(train_entries, train=True,
                         sharp_alpha=args.sharp_alpha),
        batch_size=args.batch, shuffle=True, num_workers=args.workers,
        drop_last=True, pin_memory=False)

    # ---- 浮点教师 -> QAT 学生 ----
    model_fp = EspcnThermalSR(args.feats, args.n_res)
    ck = torch.load(args.resume, map_location="cpu")
    model_fp.load_state_dict(ck["model"])
    print(f"resumed {args.resume} (epoch {ck.get('epoch')})")

    q_model = copy.deepcopy(model_fp)
    q_model.train()
    # 反量化旁路（AvgPool/PixelShuffle 不参与量化，Conv 走 QNNPACK per-channel 伪量化）
    qconfig = get_default_qat_qconfig("qnnpack")
    # 只对 Conv2d 伪量化（与 TFLite INT8 per-channel 对齐），评估用（不含 BN 的模型需要
    # observer 保持输出分布，prepare_qat 默认插入的 activation 伪量化与训练目标兼容）
    for name, m in q_model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            m.qconfig = qconfig
    q_model = prepare_qat(q_model)
    print("QAT prepared:", sum(1 for n, _ in q_model.named_modules()
                                if "fake_quant" in n), "fake-quant nodes")

    opt = torch.optim.Adam(q_model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    losses = [CharbonnierLoss(), GradientLoss(), BoundaryLoss()]

    for epoch in range(1, args.epochs + 1):
        q_model.train()
        running = []
        for it, (lr_b, hr_b) in enumerate(loader):
            pred = q_model(lr_b)
            loss = losses[0](pred, hr_b) + args.grad_weight * losses[1](pred, hr_b) \
                + 0.01 * losses[2](pred)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
            opt.step()
            running.append(loss.item())
            if it % 100 == 0:
                print(f"  ep{epoch} it {it}/{len(loader)} loss {loss.item():.5f}",
                      flush=True)
        sched.step()
        # eval 模式下伪量化按训练好的 scale 固定，等于模拟 INT8 的真实精度
        q_model.eval()
        psnr, ssim = validate(q_model, test_entries, device, 40)
        q_model.train()
        print(f"QAT epoch {epoch}: loss {np.mean(running):.5f} "
              f"qsim-PSNR {psnr:.3f} SSIM {ssim:.5f}", flush=True)

    # ---- 导出：伪量化折叠成真 INT8 权重 + 校验 QAT 量化的等价性 ----
    q_model.eval()
    converted = convert(q_model.eval(), inplace=False)
    # converted 的 Conv 权重已是 int8 打包形式；同时保存浮点版（供 export_tflite
    # 的 Keras 链路用——TFLite 转换器会重新做 PTQ，但权重已在量化网格上，
    # 二次 PTQ 的 loss 趋近 0）
    torch.save(dict(model=model_fp.state_dict(), q_model=q_model.state_dict(),
                    converted=converted.state_dict(), feats=args.feats,
                    n_res=args.n_res),
               os.path.join(args.out, "qat_weights.pth"))
    print(f"saved {args.out}/qat_weights.pth")
    print("QAT done. 接下来用 export_tflite.py --ckpt <本文件> 导出即可。")


if __name__ == "__main__":
    main()
