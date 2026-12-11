# master —— 热成像端侧超分 App

基于 Infisense 256×192 SPI 热成像模组的 Android 演示应用，集成端侧实时超分辨率：
**192×256（竖屏原生）→ 480×800（屏幕原生分辨率）**，TFLite INT8 推理，
模型输出满屏尺寸、显示端 1:1 直绘。

本工程与配套训练工程 `../thermal-sr/` 组成完整方案：

| 工程 | 职责 |
|---|---|
| `master/`（本工程） | 采集、推理引擎、渲染、开关/状态 UI、模型打包（assets） |
| `../thermal-sr/` | 数据准备、模型训练/微调、量化感知（QAT）、TFLite 导出与评估 |

> 迁移历史与逐版本修订记录见 `../thermal-sr/DELIVERY.md`（v1 → v9.1 全程）。

## 1. 系统架构

```mermaid
flowchart LR
    IR[SPI 传感器\n256x192 YUYV] --> CB[IRSPICamera 原生回调\n25fps]
    CB --> IRD[ImageReader]
    IRD --> CV[CameraView\ncamera_view_thread]
    CV -->|提取 Y 平面| SR[SrEngine\nTFLite INT8 推理\n800x480 旋转域]
    SR --> FUSE[单遍融合\n反量化+伪彩LUT+右旋90°]
    FUSE --> BM[Bitmap 480x800] --> DRAW[lockCanvas 直绘]
    CV -.超分关闭.-> NAT[原生路径\n厂商伪彩+旋转\n192x256 + 缩放]
```

要点：

- 每帧渲染跑在独立 `HandlerThread`（主线程零参与图像处理）
- 超分开启且模型可用走 SR 路径；关闭/加载失败/渲染异常**自动回落原生路径**，不断流
- 伪彩 LUT 通过一次主线程调用厂商原生函数「学习」得到（256 字节渐变条），
  色彩与原生路径完全一致；之后 SR 路径不再对大缓冲调用厂商原生函数

## 2. 分辨率与几何

- 传感器原生 4:3（旋转域 256×192），屏幕 5:3（480×800 竖屏）
- 模型做**各向异性超分**：高 2.5×、宽 3.125×（= 2.5 × 1.25），一步输出满屏 480×800
- 旧方案（v5-v8）输出 480×640 后靠 `createScaledBitmap` 双线性拉伸到屏幕，
  二次拉伸会抹掉超分锐度；v9 起显示端零缩放直绘
- 横向 1.25× 拉伸由屏幕几何决定（与旧显示链路行为一致），LR 退化训练时
  仍按传感器真实 4:3 均匀 2.5× 采样模拟，目标图为按屏幕比例拉伸后的理想图

## 3. 模型

### 3.1 结构（ESPCN 变体，纯卷积）

```
输入 1×192×256 灰度（YUYV 的 Y 平面，[0,1]）
 → Conv3×3(→feats) + ReLU                浅层特征
 → n_res × 残差块（Conv-ReLU-Conv+跳连）  去噪/去模糊主体（无 BN）
 → Conv3×3 + 全局残差                     特征融合
 → Conv(→25ch) + PixelShuffle(5) + 池化÷2  均匀 2.5× 级
 → Conv(1→25ch) + PixelShuffle(5) + 池化(高÷5, 宽÷4)  宽度 1.25× 级
输出 1×480×800 灰度
```

- 全部算子（CONV_2D / DEPTH_TO_SPACE / AVERAGE_POOL）TFLite 原生支持
- 当前默认档 feats=8 / n_res=3：**6.2k 参数，INT8 后 17.3KB**
- 训练：LLVIP 红外 15,488 张，按场景划分防泄漏；目标图 = 拉伸域 + 0.35 unsharp
  锐化目标（观感优先）；Charbonnier + Sobel 梯度 + 边界损失

### 3.2 画质指标（120 张留出场景图，480×800 域）

| 方法 | PSNR | SSIM | 锐度(平均Sobel) |
|---|---|---|---|
| 双线性（无超分） | 28.25 | 0.883 | 39.8 |
| Bicubic 直拉 480×800 | 29.75 | 0.911 | 46.7 |
| **SR INT8（部署档）** | **30.07** | **0.903** | **54.2** |
| SR FP32（画质档） | 30.64 | 0.932 | 52.0 |

### 3.3 真机性能史（armeabi-v7a 32 位，8 核 MTK）

| 版本 | 配置 | 实测 |
|---|---|---|
| v5/v6 | feats16 INT8，参考内核 | 88ms / 13.6fps |
| v7 | feats32 FP32，参考内核 | 370ms / 2.7fps |
| v7.3 | feats32 INT8 + XNNPACK | 250ms / 3.9fps |
| v8 | feats8，四维数组传参（有 ~150ms JNI IO 税） | 170ms / 5.4fps |
| v9 | 480×800 feats8，参考内核（单核占满） | 7-8fps |
| **v9.1（当前）** | feats8 INT8 + **XNNPACK 多核** + 单遍融合后处理 | 预期 11-14fps |

## 4. 超分相关代码结构

| 文件 | 职责 |
|---|---|
| `ir/sr/SrEngine.java` | TFLite 推理引擎：assets 加载（INT8 优先、FP32 兜底自动降级）、量化参数读取、双精度传参分岔、自检×2 |
| `ir/view/CameraView.java` | 双路径渲染：SR 路径（Y 提取→推理→单遍融合→直绘）与原生路径；伪彩 LUT 学习；FPS/状态统计 |
| `MainActivity.java` | 超分开关按钮（MMKV 持久化 `KVConstant.SR_ENABLED`）+ 状态行绑定 |
| `constant/KVConstant.java` | SR_ENABLED 键 |
| `res/layout/activity_main.xml` | `sr_toggle` 按钮 + `sr_fps_text` 文本 |
| `app/build.gradle.kts` | `org.tensorflow:tensorflow-lite:2.14.0` 依赖 + `noCompress "tflite"` |
| `app/src/main/assets/` | `sr_2_5x_int8.tflite`（默认）+ `sr_2_5x_fp32.tflite`（兜底） |

未改动：IrManager / IRSPICamera / TemperatureView / CrossView——超分对采集、
温度 overlay、十字线链路零侵入。

## 5. 构建

- 环境：JDK 17、Android SDK（platforms;android-36、build-tools;36.0.0）
- `local.properties` 指向本机 SDK（不提交，每人自己的）
- 命令：`./gradlew assembleH5rDebug` / `assembleH5rRelease`（唯一 flavor：h5r）
- **系统应用**：manifest 声明 `android:sharedUserId="android.uid.system"` 且
  MainActivity 是 HOME launcher——普通设备装不上，需平台签名（`keystore/release_h5.jks`）

## 6. 换模型档位

assets 里的 `sr_2_5x_int8.tflite` 就是档位开关——替换文件重打包即可，
代码零改动：

| 档位 | 模型来源（thermal-sr） | 特点 |
|---|---|---|
| 速度（当前） | `checkpoints_v9` + QAT 导出 | feats8，17KB，最快 |
| 画质 | 删掉 assets 里的 int8 文件 → 自动用 `sr_2_5x_fp32.tflite` | -0.5dB 无量化损失，约慢一倍 |

> ⚠️ v6/v7 时代的 **480×640 模型与当前 App 不兼容**（输出几何不同）。
> 需要 feats16/feats32 高档位时，按 v9 同样方法从 `checkpoints_v6`/`checkpoints_v7`
> 热启动加宽度级微调重出 480×800 版本（见下节）。

## 7. 再训练（thermal-sr 工程）

```bash
# 环境（Windows，Python 3.11）
py -3.11 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt

# 数据：LLVIP 红外集（ModelScope 镜像 OmniData/LLVIP，约 4GB）
cd data && curl -L -o LLVIP.tar.gz "<ModelScope raw 链接>" && tar -xzf LLVIP.tar.gz
python ../scripts/prep_llvip.py LLVIP/LLVIP.zip raw/LLVIP    # 按场景号重组
python ../scripts/make_cache.py ../data/raw ../data/cache    # 480x640 PNG 缓存

# 训练/微调（热启动示例：v9 满屏版）
cd src && python train.py \
    --resume ../checkpoints_v8_fast/best.pth --reset_best \
    --out ../checkpoints_v9 --epochs 22 --feats 8 --n_res 3 \
    --sharp_alpha 0.35 --grad_weight 0.08 --blur_min 0.5 --blur_max 1.6

# 可选：量化感知微调（缓解新层量化损失）
python train_qat.py --resume ../checkpoints_v9/best.pth --epochs 3 --lr 5e-5

# 导出（自动 batch_size=1；产 INT8/FP32/FP16 + 数值一致性校验）
python export_tflite.py --ckpt ../checkpoints_qat/best.pth --data_root ../data/raw

# 评估（PSNR/SSIM/锐度 + 四联对比拼图）
python evaluate.py --ckpt ../checkpoints_v9/best.pth --tflite ../exports/sr_2_5x_int8.tflite
```

真机数据回灌：把现场抓的 Y 平面灰度图按 `data/raw/<来源>/<场景>/` 放入，
同样命令重训即可——**这是当前最大的画质提升空间**（训练集为公开夜间
行人红外数据，与实际测温场景存在域差距）。

## 8. 调优旋钮（都在代码常量里，改后重编译）

| 旋钮 | 位置 | 说明 |
|---|---|---|
| `TRY_XNNPACK_ON_32BIT` | SrEngine | 32 位多核推理开关（当前 true）。参考内核在本机单线程；若极端情况闪退改回 false |
| 推理线程数 | SrEngine（`setNumThreads(6)`） | 8 核设备建议 6，留 2 核给系统 |
| `SR_USM_AMOUNT` | CameraView | 推理后 USM 锐化，默认 0（v9 模型自带锐化目标）；偏软可调 0.35 |
| 模型档位 | assets 文件替换 | 见第 6 节 |

## 9. 状态行与排障

屏幕左下角实时显示 `fps | 推理 ms | SR 状态`：

| 状态 | 含义 | 处理 |
|---|---|---|
| `SR ON` | 正常渲染 | — |
| `SR OFF` | 超分关闭 | — |
| `SR NO-MODEL` | assets 缺模型文件 | 检查打包 |
| `SR INIT-ERR:xxx` | 加载/自检失败 | 看 xxx 异常类 |
| `SR RENDER-ERR:环节:异常` | 渲染某环节失败已回落 | 环节已精确标记 |

日志：`adb logcat -s SrEngine CameraView`（Timber 标签）。

### 设备相关坑（改推理代码前必读）

1. **INT8 传参必须用与张量等长的直接 ByteBuffer**：扁平 `byte[]` 会被推断成
   1 维触发 `conv.cc dims!=4`；四维 `byte[][][][]` 数组在本机会被原生层逐叶
   JNI 访问（输出 38.4 万次 ≈150ms 纯 IO 税）
2. **FP32 模型 + ByteBuffer 在本机 TFLite 2.14 运行时必抛
   BufferOverflowException**（静态 batch、rewind、resizeInput 均无效）——
   FP32 只能用四维 float 数组传参，故仅作兜底路径
3. 输出 ByteBuffer 在每次 `run()` 前必须 `rewind()`（否则下一帧
   BufferOverflowException）
4. 自检必须**连跑两次**（暴露 position 类有状态 bug）
5. 导出模型必须 `batch_size=1`（动态 batch 签名会引发运行期异常）
6. 厂商 `libirprocess` 只在 256×192 验证过——不要对超分大缓冲调用它，
   伪彩/旋转走 Java LUT + Java 循环（已实现）
7. TFLite 2.15 量化器用自己的激活校准、不采纳 QAT 的 scale：INT8 激活量化
   固有 -0.5dB；int16 激活被 DEPTH_TO_SPACE 挡死；极致画质用 FP32 资产

## 10. 已知限制与后续方向

- 超分不创造传感器没有的信息：收益是去噪 + 去模糊 + 边缘重建
- 公开数据集域差距：**真机数据回灌微调**是下一步最大的画质来源
- INT8 比模型上限低 ~0.5dB（激活量化固有损失）
- 候选优化（按性价比）：时域多帧融合（热像场景运动慢，降噪收益大）→
  `--sharp_alpha 0.5` 更锐配方 → 高档位模型热启动重训
- 不建议：GAN 感知损失（热像缺纹理易出伪影）、继续堆模型容量
  （实测容量不是锐度瓶颈，目标配方才是）

## 许可与第三方

应用本身未声明开源许可（默认保留所有权利）。依赖：Infisense 红外 SDK
（预编译 AAR，受上游条款约束）、TensorFlow Lite（Apache-2.0）、MMKV、
Timber、Guava 等。数据集 LLVIP 受其发布条款约束，仅限研究用途。
-------------------------------------------------------------------------------------------------
# model-test（ThermalImagingDemo-SR 配套）

> **⚠️ 本文件写于 v5 时代（输出 640×480），参数示例已过时，仅作流程参考。**
> 当前状态（v9，输出满屏 480×800、各向异性两级上采样）的权威文档：
> - 总览 + App 集成：`../ThermalImagingDemo-SR/README.md`
> - 逐版本修订与迁移记录：`DELIVERY.md`
> - 训练命令以第 7 节（再训练）中的 v9 示例为准

为 ThermalImagingDemo（256x192 微测热像模块）训练超分模型，导出 TFLite
INT8 供 Android 端 `ir/sr/SrEngine.java` 加载。

设计要点见 `src/model.py` 模块注释。训练配方移植自
`STM32N6-Based-Sleep-Monitoring-System-main/ai`（ESPCNResLight 结构、
组合损失、退化管线、Keras 重建 + INT8 导出），针对非整数/各向异性缩放
（PixelShuffle(5) + 非对称池化）与新传感器重新设计。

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
