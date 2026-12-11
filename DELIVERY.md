# ThermalImagingDemo 热成像超分 —— 交付说明与设备实测指引

## 已交付内容

| 位置 | 内容 |
|---|---|
| `E:\AIwork\thermal-sr\` | 训练工程（模型/退化/训练/导出/评估脚本 + README） |
| `E:\AIwork\thermal-sr\checkpoints\best.pth` | PyTorch 最优权重 |
| `E:\AIwork\thermal-sr\exports\sr_2_5x_int8.tflite` | Android INT8 模型（放入 assets） |
| `E:\AIwork\thermal-sr\exports\compare_panels.png` | LR/Bicubic/SR/HR 对比图 |
| `ThermalImagingDemo` | App 已集成：右下角「超分:开/关」按钮 + 左下角 FPS/推理耗时显示 |

## 设备实测步骤

1. 安装 APK：`adb install -r app/build/outputs/apk/h5r/debug/app-h5r-debug.apk`
   （本机构建产物路径；设备为系统应用 `android.uid.system`，普通设备装不上需系统签名推送）
2. 打开 App，正常出图后点右下角 **超分:关 → 开**：
   - 画面应从 192×256 双线性放大变为 480×640 超分渲染（更细腻、噪点更少、边缘更锐）
   - 左下角实时显示 `fps | 推理 xx ms | SR ON/OFF`
3. 采集两组数据对比：同一场景 SR 开/关各录屏或拍照，对比边缘（人体轮廓、地面标线）与噪点。
4. 性能判断标准（MTK 板子 CPU 未知，按实测）：
   - ≥ 20 fps：达标，保持现状
   - 15~20 fps：可接受（热像画面变化慢）
   - < 15 fps：执行降级——`cd thermal-sr/src && python train.py --feats 8 --epochs 30`
     重训小模型后替换 `app/src/main/assets/sr_2_5x_int8.tflite` 重新构建

## 档位选择（按需重出：cp 对应 tflite 到 assets/sr_2_5x_int8.tflite 后重新打包）

| 档位 | 模型（checkpoints） | 指标（60图） | 设备速度 | 适合 |
|---|---|---|---|---|
| **v8-speed**（当前源码/默认） | feats8/3RB 锐化（`checkpoints_v8_fast/best.pth`） | 31.34dB / SSIM 0.940 / 锐度 60.1 | 预计 **~35-50ms / 17-22fps** | 流畅优先 |
| 平衡 | feats16/3RB 锐化（`checkpoints_v6/last.pth`） | 32.09 / 0.949 / 62.6 | ~88-120ms / 8-13fps | 速度画质均衡 |
| 画质 | feats32/4RB 锐化（`checkpoints_v7/last.pth`） | 32.15 / 0.951 / 64.3 | 250ms / 3.9fps（实测） | 画质绝对优先 |

三档均为 INT8（15/31/107KB，量化损失 ≤0.22dB）；assets 里的 `sr_2_5x_fp32.tflite`
始终是 v7-FP32（362KB），删掉 int8 资产即自动用它（回落到 3.9fps 画质档）。

## 修订记录

- **v9.1（12fps 优化版）**：针对真机 top 实测（App 172% CPU、单核占满、
  565% 空闲、7-8fps）的四项优化：
  1. **INT8 开 XNNPACK**（`TRY_XNNPACK_ON_32BIT=true`）：参考内核在本机
     基本单线程（单核占满的元凶）；v7.3 已证明 XNNPACK+INT8+ByteBuffer
     稳定。旧「XNNPACK 拖累小模型 5 倍」结论是被数组 IO 税污染的误判。
  2. 推理线程 4→6（8 核设备，留 2 核给系统/合成）。
  3. 渲染后处理融合：反量化+LUT 着色+右旋 90° 合为**单遍**全图循环
     （原 3 遍各 384K + 中间数组）；`runInfer` 暴露原始 int8 输出。
  4. 满屏 1:1 时跳过 createScaledBitmap（省 384K 双线性 + 每帧 1.5MB
     分配/GC）；绘制改在处理线程直接 lockCanvas（省主线程投递）；
     acquireLatestImage 取最新帧降延迟；USM 默认 0（v9 模型自带锐化
     目标，USM 再叠两遍全图循环纯属浪费，偏软可调回 0.35）。
  预期：推理 ~50-80ms（多核铺开）、后处理 ~10-15ms → **11-14fps**，
  单核负载显著下降。

- **v9（480×800 满屏版，当前默认）**：应"输出屏幕原生分辨率"需求重构。
  - 架构：原 2.5× 级不变 + 新增宽度级联（Conv1→25 + PixelShuffle(5) +
    高/5宽/4 非对称池化 = 宽 1.25×），合计 (高2.5×, 宽3.125×) = 480×800，
    显示端 1:1 直绘，消除旧链路 createScaledBitmap 二次拉伸的锐度损失。
    热启动自 v8 全部权重（仅 width_conv 随机初始化），22 轮微调。
  - 训练目标：4:3 HR 按 5:3 比例拉伸后的理想图（LR 退化管线不变）。
  - 指标（120 张留出图，480×800 域）：FP32 30.64dB/SSIM 0.932/锐度 52.0；
    INT8(QAT 后再 PTQ) 30.07dB/0.903/54.2；bicubic 直拉基线 29.75dB/46.7。
    SR 对 bicubic +0.3~0.9dB、锐度 +16~20%，验收 PASS。
  - 量化调查结论：激活量化是主要损失源（权重 per-channel 无改善，
    int16 激活被 DEPTH_TO_SPACE 挡死，QAT 后 TFLite 转换器仍用自己的
    校准），INT8 固有 -0.5dB；速度档用 INT8，画质档删 int8 资产即用 FP32。
  - **旧 480×640 模型（v6/v7 tflite）不再与新 App 兼容**（输出几何不同）；
    v6/v7 基础网络未变，需要高档位时用同样方法热启动微调即可。
  - APK：`app-h5r-release-v9-480x800-speed.apk`（feats8+INT8 默认）。

- **v8.2（IO 税修复，关键）**：v8/v8.1 实测 feats8=170ms 与 XNNPACK 开关无关
  ——确诊为**四维数组传参的 JNI 逐叶访问税**：`byte[1][480][640][1]` 最内层
  是 1 字节叶子数组，原生层逐叶临界区访问 30.7 万次 ≈150ms（纯 IO，与计算
  无关）。修复：INT8 恢复 ByteBuffer 传参（v5 已实测 88ms 无 IO 税），FP32
  保留数组路径（该设备 ByteBuffer+FP32 必崩，仅作兜底）。预计 feats8 回到
  ~25-35ms 计算 + ~15ms 后处理 → 18-25fps。
- **v8.1**：关 XNNPACK（对 feats32 略有益、feats8 反而 5 倍拖累的结论保留，
  但 v8.2 证明当时 170ms 主因是数组 IO 税而非 XNNPACK）。

- **v7.3（18:22）速度回调**：设备实测 FP32 370ms/2.7fps 太慢。默认模型换
  INT8（量化损失仅 0.22dB，预计 ~185ms/5fps），同时打开 32 位 XNNPACK
  实验（若稳定可达 60~120ms/8~15fps；若闪退把 `TRY_XNNPACK_ON_32BIT`
  改回 false 重编译）。FP32 仍在 assets，删掉 int8 资产即回最清晰档。
  v7.2 实测确认：四维数组传参 + FP32 在该设备清晰度达标。
- **v7.2（18:09）**：传参改四维原始数组——ByteBuffer 路径在该 32 位设备
  的 2.14 运行时上 FP32 必抛 BufferOverflowException（静态形状也未解决）。
  加 FP32→INT8 自动降级链。

- **v7（17:45）最大清晰度版（帧率不敏感）**：feats 32 / 4 残差块（容量 4.5 倍，
  ~90k 参数），15 轮从零训练（v6 同款锐化配方）。**默认加载 FP32 模型**
  （无量化损失，比 INT8 再 +0.2dB；速度约为 INT8 一半，32 位参考内核预计
  350~900ms/帧 ≈ 1~3fps——按「不考虑帧率」的要求取舍）。assets 同时打包
  INT8 版，删掉 `sr_2_5x_fp32.tflite` 资产即自动回落 INT8（约 2 倍速）。
  指标（60 张留出图）：PSNR 32.15 / SSIM 0.951 / 锐度 64.3（v6 为
  32.09/0.949/62.6）。诚实结论：容量不是当前瓶颈，锐度上限由目标配方
  （--sharp_alpha 0.35）决定；想再锐需 `--sharp_alpha 0.5` 微调而非更大模型。
  模型选择：last.pth（末轮，锐度 64.3）优于 best.pth（第 6 轮，锐度 59.7）。
- **v6（10:12）清晰度增强版**：模型微调（锐化目标 α0.35）+ App USM 0.35。
  锐度 56.2→62.6（+11.4%）。修复 uint8 减法回绕 bug。
- **v5（19:34）**：修复输出 ByteBuffer 未 rewind 的 BufferOverflowException。
- **v3/v4**：ByteBuffer 传参修复 dims!=4；渲染分环节诊断。

## 性能调优入口

- **速度/画质切换**：assets 里有 `sr_2_5x_fp32.tflite`（默认，最清晰）与
  `sr_2_5x_int8.tflite`（约 2 倍速，-0.2dB）。想用 INT8：删除/改名 fp32 资产
  重新打包即可，SrEngine 自动回落。
- **更锐**：`CameraView.SR_USM_AMOUNT`（现 0.35，可到 0.6）；模型侧重训
  `--sharp_alpha 0.5`（在 v7 last.pth 上微调 3-4 轮即可，约 1h）。
- **更快**：回 v6 模型（checkpoints_v6/last.pth 重导出）或 `--feats 8` 小模型。
- **提速实验（32 位）**：`SrEngine.TRY_XNNPACK_ON_32BIT = true` 重编译。

## 常见问题

- **左下角状态行含义**（超分开启后）：
  - `SR ON`：超分渲染中，`推理 xx ms` 为每帧模型耗时
  - `SR OFF`：超分已关闭
  - `SR NO-MODEL`：APK 里没有 `assets/sr_2_5x_int8.tflite`（装了不带模型的旧包）
  - `SR INIT-ERR:xxx`：模型加载/自检失败，xxx 为异常类名（如 UnsatisfiedLinkError）
  - `SR RENDER-ERR`：模型跑了但渲染异常回落原生（logcat 搜 `SR render failed`）
- **32 位设备（armeabi-v7a）**：已默认关闭 XNNPACK（32 位 INT8 内核有崩溃记录），
  走 TFLite 参考内核；速度偏慢属预期，稳定后可尝试把 SrEngine 中
  `options.setUseXNNPACK(is64Bit)` 改为 true 实验开启。
- 超分路径的伪彩/旋转已改为 Java 实现（LUT 从原生函数学习一次，色彩与原生路径一致），
  不再对 640x480 大缓冲调用厂商原生函数。
- 抓日志：`adb logcat -s SrEngine:* CameraView:*`（Timber 标签），
  原生崩溃另看 `adb logcat -b crash`。
- **想换伪彩色**：目前色板固定铁红（原工程即如此），改 `MainActivity.colorTypeIndex`
  即可，两条路径（含超分 LUT）都会同步切换。
- **温度点/最高最低温框位置**：温度 overlay 走独立 Y14 通路，未受超分影响；
  如需让它贴合超分画面几何，只需把 `TemperatureView` 的 xScale/yScale 乘 2.5。

## 最终评估结果（120 张 held-out 场景图，仿真退化 blur σ=0.8 / noise σ=3.0）

| 方法 | PSNR mean | SSIM mean |
|---|---|---|
| 双线性（App 原路径） | 28.29 dB | 0.891 |
| Bicubic 2.5x | 29.79 dB | 0.917 |
| **SR FP32** | **32.69 dB** | **0.951** |
| **SR INT8（部署版）** | **32.49 dB** | **0.946** |

- SR 对 bicubic **+2.9 dB**、对现网双线性 **+4.4 dB**，逐张胜率 100%
- INT8 量化损失仅 0.20 dB；量化校验 max_abs 0.029、fp32~int8 一致性 PSNR 45.9 dB
- 训练在第 19 epoch 提前收敛停止（val 32.72 dB，best.pth），如需继续：
  `python train.py --resume ../checkpoints/last.pth --epochs 40`

## 模型规格

- 输入 1×192×256 灰度（YUYV 的 Y 平面，旋转域）→ 输出 1×480×640
- ESPCN 变体：3×3 浅层 + 3 残差块（16ch，无 BN）+ Conv→25ch + PixelShuffle(5)
  + AvgPool(2)，共 2.5×；参数量约 20k，INT8 后 <100KB
- 训练：LLVIP 红外 15,488 张（26 场景按序列划分，held-out 场景评估），
  Charbonnier + 0.05·Sobel 梯度 + 0.01·边界损失
- 预期收益：主要是去噪 + 边缘锐化 + 恢复 2.5× 混叠细节（PSNR 增益见
  exports/eval 汇总），不创造传感器没有的真实细节
