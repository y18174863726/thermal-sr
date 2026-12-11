"""评估：SR vs bicubic/bilinear（逐张 PSNR/SSIM）+ INT8 链路校验 + 拼图可视化。

用法：
    python evaluate.py --ckpt ../checkpoints/best.pth --tflite ../exports/sr_2_5x_int8.tflite
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np
import torch

from dataset import (build_index, split_by_sequence, deterministic_lr,
                     stretch_to_out, OUT_W, OUT_H)
from degrade import LR_W, LR_H
from model import load_model, calc_psnr, calc_ssim


def sharpness(gray_u8: np.ndarray) -> float:
    """平均 Sobel 梯度幅值，观感清晰度/边缘强度的粗代理指标。"""
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def tflite_predict(interp, in_d, out_d, gray_u8: np.ndarray) -> np.ndarray:
    """gray uint8 (LR_H,LR_W) -> uint8 (OUT_H,OUT_W)，完整模拟 Android 链路：
    /255 -> int8 量化 -> 推理 -> 反量化 -> clamp 回 8bit。"""
    x = gray_u8.astype(np.float32) / 255.0
    in_scale, in_zp = in_d["quantization"]
    out_scale, out_zp = out_d["quantization"]
    q = np.clip(np.round(x.reshape(1, LR_H, LR_W, 1) / in_scale + in_zp),
                -128, 127).astype(np.int8)
    interp.set_tensor(in_d["index"], q)
    interp.invoke()
    y = interp.get_tensor(out_d["index"]).astype(np.float32)
    out = (y - out_zp) * out_scale
    return np.clip(np.round(out.reshape(OUT_H, OUT_W) * 255.0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../checkpoints/best.pth")
    ap.add_argument("--tflite", default="")
    ap.add_argument("--data_root", default="../data/raw")
    ap.add_argument("--out", default="../exports")
    ap.add_argument("--max_images", type=int, default=120)
    ap.add_argument("--panels", type=int, default=4, help="拼图样例数")
    args = ap.parse_args()

    import tensorflow as tf
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(args.ckpt, map_location=device)
    model = load_model(args.ckpt, ck.get("feats", 16), ck.get("n_res", 3), device)

    interp = in_d = out_d = None
    if args.tflite and os.path.exists(args.tflite):
        interp = tf.lite.Interpreter(model_path=args.tflite)
        interp.allocate_tensors()
        in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    entries = build_index(args.data_root)
    _, test_e = split_by_sequence(entries, test_ratio=0.1)
    step = max(1, len(test_e) // args.max_images)
    sel = test_e[::step][:args.max_images]
    print(f"eval on {len(sel)} held-out images")

    rows, panels = [], []
    for i, entry in enumerate(sel):
        lr, hr = deterministic_lr(entry)
        lr_f = torch.from_numpy(lr.astype(np.float32) / 255.0)[None, None].to(device)
        with torch.no_grad():
            sr = model(lr_f).clamp(0, 1)
        sr_u8 = (sr[0, 0].cpu().numpy() * 255.0).round().astype(np.uint8)

        # 目标域 = 480x800 拉伸域；基线 bicubic/bilinear 同域对比（模拟
        # 旧显示链路"超分 480x640 再拉伸"的等效上界）
        gt = stretch_to_out(hr)
        bic = cv2.resize(lr, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        bil = cv2.resize(lr, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        hr_f = torch.from_numpy(gt.astype(np.float32) / 255.0)[None, None].to(device)

        def m(img_u8):
            t = torch.from_numpy(img_u8.astype(np.float32) / 255.0)[None, None].to(device)
            return calc_psnr(t, hr_f), calc_ssim(t, hr_f)

        row = dict(name=entry.path)
        for tag, img in (("bilinear", bil), ("bicubic", bic), ("sr", sr_u8)):
            p, s = m(img)
            row[f"{tag}_psnr"], row[f"{tag}_ssim"] = p, s
            row[f"{tag}_sharp"] = sharpness(img)
        if interp is not None:
            q8 = tflite_predict(interp, in_d, out_d, lr)
            p, s = m(q8)
            row["int8_psnr"], row["int8_ssim"] = p, s
            row["int8_sharp"] = sharpness(q8)
        rows.append(row)
        if i < args.panels:
            panels.append((lr, bic, sr_u8, gt))

    # ------------------------------------------------ 汇总
    def stat(key):
        v = np.array([r[key] for r in rows])
        return v.mean(), np.median(v), np.percentile(v, 5)

    print(f"\n{'method':<10} {'PSNR mean':>10} {'median':>8} {'P5':>8}   {'SSIM mean':>10}   {'Sharpness':>10}")
    for tag in ("bilinear", "bicubic", "sr", "int8"):
        if f"{tag}_psnr" not in rows[0]:
            continue
        pm, pd, p5 = stat(f"{tag}_psnr")
        sm, _, _ = stat(f"{tag}_ssim")
        shm, _, _ = stat(f"{tag}_sharp")
        print(f"{tag:<10} {pm:>10.3f} {pd:>8.3f} {p5:>8.3f}   {sm:>10.5f}   {shm:>10.2f}")

    if "int8_psnr" in rows[0]:
        win_bc = np.mean([r["sr_psnr"] > r["bicubic_psnr"] for r in rows])
        win_bl = np.mean([r["sr_psnr"] > r["bilinear_psnr"] for r in rows])
        drop = np.mean([r["int8_psnr"] - r["sr_psnr"] for r in rows])
        print(f"\nSR win-rate vs bicubic {win_bc*100:.1f}% | vs bilinear "
              f"{win_bl*100:.1f}% | INT8-vs-FP32 PSNR Δ {drop:+.3f} dB")
        target = ("PASS" if win_bc > 0.5 and np.mean([r['sr_psnr'] for r in rows])
                  - np.mean([r['bicubic_psnr'] for r in rows]) >= 0.3 else "BELOW TARGET")
        print(f"acceptance (SR-bicubic >= +0.3dB): {target}")

    with open(os.path.join(args.out, "eval_detail.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------ 拼图 LR / bicubic / SR / HR
    if panels:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(panels)
        fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
        if n == 1:
            axes = axes[None, :]
        for r, (lr, bic, sr, gt) in enumerate(panels):
            show_lr = cv2.resize(lr, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)
            for c, (img, title) in enumerate((
                    (show_lr, "LR (nearest, 480x800)"), (bic, "Bicubic (480x800)"),
                    (sr, "SR (480x800)"), (gt, "Target (480x800)"))):
                axes[r, c].imshow(img, cmap="inferno", vmin=0, vmax=255)
                axes[r, c].set_title(title, fontsize=10)
                axes[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "compare_panels.png"), dpi=110)
        print(f"\nsaved {args.out}/compare_panels.png and eval_detail.csv")


if __name__ == "__main__":
    main()
