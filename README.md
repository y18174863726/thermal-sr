# 热成像 2.5x 超分（ThermalImagingDemo 配套训练工程）

为 ThermalImagingDemo（256x192 微测热像模块）训练 2.5x 超分模型，输出
640x480，导出 TFLite INT8 供 Android 端 `ir/sr/SrEngine.java` 加载。

设计要点见 `src/model.py` 模块注释。训练配方移植自
`STM32N6-Based-Sleep-Monitoring-System-main/ai`（ESPCNResLight 结构、
组合损失、退化管线、Keras 重建 + INT8 导出），针对 2.5x 非整数缩放
（PixelShuffle(5) + AvgPool(2)）与新传感器重新设计。

## 环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # 国内网络可加 -i https://mirrors.aliyun.com/pypi/simple/
```

## 数据

LLVIP 红外图（15,488 张，ModelScope 镜像 `OmniData/LLVIP`）：

```bash
cd data
curl -L -o LLVIP.tar.gz "https://www.modelscope.cn/api/v1/datasets/OmniData/LLVIP/repo?FilePath=raw/LLVIP.tar.gz.00&Revision=master"
tar -xzf LLVIP.tar.gz            # 得到 LLVIP/LLVIP.zip
python ../scripts/prep_llvip.py LLVIP/LLVIP.zip raw/LLVIP   # 按场景号重组
```

配对方式：HR 640x480（LLVIP 裁剪/缩放）→ 在线退化（模糊 + INTER_AREA
降采样 + 噪声 + 亮度/FPN 扰动）→ LR 256x192。退化参数见 `src/degrade.py`。

## 训练 / 评估 / 导出

```bash
cd src
python train.py --data_root ../data/raw --feats 16          # 标准档（默认）
python evaluate.py --ckpt ../checkpoints/best.pth           # PSNR/SSIM vs bicubic + 拼图
python export_tflite.py --ckpt ../checkpoints/best.pth      # INT8/FP16 + 一致性校验
```

- 实机跑分不足 15fps 时：`python train.py --feats 8` 重训小变体，替换
  App assets 里的 `sr_2_5x_int8.tflite` 即可（输入输出不变）。
- 真实设备数据微调：把现场抓的 Y 平面灰度图放进 `data/raw/<来源>/<序列>/`
  重新训练即可，接口不变。

## 产出

| 文件 | 说明 |
|---|---|
| `checkpoints/best.pth` | PyTorch 最优权重 |
| `exports/sr_2_5x_int8.tflite` | Android 部署模型（INT8 per-channel，XNNPACK） |
| `exports/sr_2_5x_fp16.tflite` | FP16 备用（GPU delegate 路径预留） |
| `exports/compare_panels.png` | LR/Bicubic/SR/HR 四联对比图 |
| `exports/eval_detail.csv` | 逐张评估明细 |

## 已知折衷

- 公开数据集（夜间行人场景）与真实测温场景存在域差距；模型收益主要是
  去噪 + 边缘锐化，不会无中生有创造细节。
- 评估基于仿真退化（blur_sigma=0.8 / noise_std=3.0，eval 固定种子可复现）。
