"""导出 TFLite（INT8 / FP16）并校验 INT8 数值一致性。

链路沿用参考项目 export_int8_v2.py 的成熟配方：PyTorch 权重 -> 手工重建
Keras(NHWC) 模型 -> 逐层拷贝权重 -> TFLite 全整数量化。改进两点：
    1. 代表数据集用真实退化样本（参考项目用的是合成随机图）
    2. Conv 权重量化保持 per-channel（Android XNNPACK 首选；参考项目因
       NPU 限制只用 per-tensor）

用法：
    python export_tflite.py --ckpt ../checkpoints/best.pth \
        --data_root ../data/raw --out ../exports
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import tensorflow as tf

from dataset import build_index, split_by_sequence, deterministic_lr
from model import EspcnThermalSR, load_model, calc_psnr

IN_H, IN_W = 192, 256
OUT_H, OUT_W = 480, 800


# ---------------------------------------------------------------- Keras 重建
def build_keras(feats: int, n_res: int) -> tuple[tf.keras.Model, list[tf.keras.layers.Conv2D]]:
    """与 EspcnThermalSR 逐层对应的 NHWC 模型；返回 (model, conv层列表按torch顺序)。"""
    k = tf.keras
    convs: list[k.layers.Conv2D] = []

    def conv(filters, activation=None):
        c = k.layers.Conv2D(filters, 3, padding="same", activation=activation)
        convs.append(c)
        return c

    # batch_size=1 锁死 batch 维：动态 batch（signature 含 -1）会让 TFLite Java
    # 的 ByteBuffer 传参走 reshape 分支，FP32 下元素数推断错误直接
    # BufferOverflowException——模型必须完全静态
    inp = k.Input(shape=(IN_H, IN_W, 1), batch_size=1, name="input")
    feat = conv(feats, "relu")(inp)
    x = feat
    for _ in range(n_res):
        y = conv(feats, "relu")(x)
        y = conv(feats)(y)
        x = k.layers.Add()([x, y])
    x = conv(feats)(x)
    x = k.layers.Add()([x, feat])                       # 全局残差
    x = conv(25)(x)                                     # -> 25 通道
    x = tf.nn.depth_to_space(x, 5)                      # PixelShuffle(5) -> 5x
    x = k.layers.AveragePooling2D(pool_size=2, strides=2)(x)  # /2 -> 2.5x
    # 宽度级联：4:3 -> 5:3（480x640 -> 480x800），宽净 5/4
    x = conv(25)(x)                                     # 1 -> 25 通道
    x = tf.nn.depth_to_space(x, 5)                      # -> 5x
    out = k.layers.AveragePooling2D(pool_size=(5, 4), strides=(5, 4))(x)  # 高/5 宽/4
    model = k.Model(inp, out, name="espcn_thermal_2_5x")
    return model, convs


def copy_weights(torch_model: EspcnThermalSR,
                 convs: list[tf.keras.layers.Conv2D]) -> None:
    """torch Conv2d (out,in,kh,kw) -> keras (kh,kw,in,out)：transpose(2,3,1,0)。"""
    t_convs = [torch_model.shallow[0]]
    for blk in torch_model.body:
        t_convs += [blk.conv1, blk.conv2]
    t_convs += [torch_model.fusion, torch_model.upsample, torch_model.width_conv]
    assert len(t_convs) == len(convs), f"{len(t_convs)} vs {len(convs)}"
    for tc, kc in zip(t_convs, convs):
        w = tc.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
        kc.set_weights([w, tc.bias.detach().cpu().numpy()])
    print(f"copied weights for {len(convs)} conv layers")


# ---------------------------------------------------------------- 量化
def representative_gen(data_root: str, n_samples: int = 200, seed: int = 42):
    entries = build_index(data_root)
    train_e, _ = split_by_sequence(entries, test_ratio=0.1, seed=seed)
    step = max(1, len(train_e) // n_samples)
    for entry in train_e[::step][:n_samples]:
        lr, _ = deterministic_lr(entry)
        x = (lr.astype(np.float32) / 255.0).reshape(1, IN_H, IN_W, 1)
        yield [x]


def export_int8(k_model, rep) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(k_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def export_fp32(k_model) -> bytes:
    """无优化 FP32：清晰度优先（无量化损失），速度约为 INT8 一半。"""
    conv = tf.lite.TFLiteConverter.from_keras_model(k_model)
    return conv.convert()


def export_fp16(k_model) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(k_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    return conv.convert()


# ---------------------------------------------------------------- 校验
def verify_int8(tflite_path: str, torch_model, data_root: str,
                device: str = "cpu", n: int = 30) -> dict:
    """同一批输入分别过 FP32(PyTorch) 与 INT8(TFLite)，比较输出。"""
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    assert tuple(in_d["shape"]) == (1, IN_H, IN_W, 1), in_d["shape"]
    assert tuple(out_d["shape"]) == (1, OUT_H, OUT_W, 1), out_d["shape"]
    in_scale, in_zp = in_d["quantization"]
    out_scale, out_zp = out_d["quantization"]

    entries = build_index(data_root)
    _, test_e = split_by_sequence(entries, test_ratio=0.1)
    step = max(1, len(test_e) // n)
    max_abs, max_rel, psnrs = 0.0, 0.0, []
    for entry in test_e[::step][:n]:
        lr, _ = deterministic_lr(entry)
        x = lr.astype(np.float32) / 255.0
        import torch
        with torch.no_grad():
            fp32 = torch_model(
                torch.from_numpy(x)[None, None].to(device)
            ).squeeze().cpu().numpy()

        q = np.clip(np.round(x.reshape(1, IN_H, IN_W, 1) / in_scale + in_zp),
                    -128, 127).astype(np.int8)
        interp.set_tensor(in_d["index"], q)
        interp.invoke()
        y = interp.get_tensor(out_d["index"]).astype(np.float32)
        int8 = ((y - out_zp) * out_scale).reshape(fp32.shape)  # 反量化并对齐形状

        diff = np.abs(int8 - fp32)
        max_abs = max(max_abs, float(diff.max()))
        # 相对误差只在非暗部统计（接近 0 的暗像素会让相对值虚高失真）
        mask = np.abs(fp32) > 0.05
        if mask.any():
            max_rel = max(max_rel, float((diff[mask] / np.abs(fp32[mask])).max()))
        psnrs.append(calc_psnr(torch.from_numpy(int8), torch.from_numpy(fp32)))
    # 图像域以绝对误差 + fp32/int8 一致性 PSNR 为准
    ok = np.mean(psnrs) >= 35.0 and max_abs <= 0.06
    print(f"INT8 verify: n={n} max_abs={max_abs:.5f} max_rel(non-dark)={max_rel:.5f} "
          f"psnr(fp32~int8)={np.mean(psnrs):.2f} dB -> {'PASS' if ok else 'FAIL'}")
    return dict(max_abs=max_abs, max_rel=max_rel, psnr=float(np.mean(psnrs)),
                ok=ok)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../checkpoints/best.pth")
    ap.add_argument("--data_root", default="../data/raw")
    ap.add_argument("--out", default="../exports")
    ap.add_argument("--rep_samples", type=int, default=200)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    feats, n_res = ck.get("feats", 16), ck.get("n_res", 3)
    torch_model = load_model(args.ckpt, feats, n_res)
    print(f"loaded ckpt feats={feats} n_res={n_res} best_psnr={ck.get('best_psnr')}")

    k_model, convs = build_keras(feats, n_res)
    copy_weights(torch_model, convs)

    # Keras FP32 与 PyTorch 前向一致性（防止拷错权重）
    probe = np.random.default_rng(0).random((1, IN_H, IN_W, 1)).astype(np.float32)
    with torch.no_grad():
        ref = torch_model(torch.from_numpy(probe.transpose(0, 3, 1, 2))).numpy()
    ref = ref.transpose(0, 2, 3, 1)  # NCHW -> NHWC，与 Keras 对齐
    got = k_model(probe).numpy()
    d = float(np.abs(got - ref).max())
    print(f"keras-vs-torch max_abs={d:.6f} -> {'OK' if d < 1e-4 else 'MISMATCH'}")
    assert d < 1e-4, "Keras rebuild does not match PyTorch"

    os.makedirs(args.out, exist_ok=True)
    rep = lambda: representative_gen(args.data_root, args.rep_samples)  # noqa: E731

    tfl = export_int8(k_model, rep)
    p8 = os.path.join(args.out, "sr_2_5x_int8.tflite")
    open(p8, "wb").write(tfl)
    print(f"INT8 -> {p8} ({len(tfl)/1024:.1f} KB)")

    tflf = export_fp32(k_model)
    pf = os.path.join(args.out, "sr_2_5x_fp32.tflite")
    open(pf, "wb").write(tflf)
    print(f"FP32 -> {pf} ({len(tflf)/1024:.1f} KB)")

    tfl16 = export_fp16(k_model)
    p16 = os.path.join(args.out, "sr_2_5x_fp16.tflite")
    open(p16, "wb").write(tfl16)
    print(f"FP16 -> {p16} ({len(tfl16)/1024:.1f} KB)")

    verify_int8(p8, torch_model, args.data_root)


if __name__ == "__main__":
    main()
