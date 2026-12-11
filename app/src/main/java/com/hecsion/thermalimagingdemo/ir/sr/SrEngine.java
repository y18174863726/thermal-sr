package com.hecsion.thermalimagingdemo.ir.sr;

import android.content.Context;
import android.os.Build;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import timber.log.Timber;

/**
 * 热成像超分推理引擎（TFLite，支持 INT8 与 FLOAT32 模型，输出满屏 480x800）。
 *
 * 输入：YUYV 中的 Y 平面（旋转域 landscape，W=256 H=192），uint8。
 * 输出：480x800 uint8 灰度（旋转域 W=800 H=480），旋转后即 480x800 竖屏
 * 满屏，显示端 1:1 直绘、无二次拉伸。各向异性倍率 (高2.5x, 宽3.125x)。
 * 默认加载 INT8（速度优先，量化损失仅 0.2dB）；删掉 int8 资产即用 FP32
 * （最清晰但约慢一倍）。传参按精度分岔（真机实测教训）：INT8 用直接
 * ByteBuffer（无 IO 税）；FP32 用四维数组（该 32 位设备的 2.14 运行时
 * ByteBuffer 对 FP32 必抛 BufferOverflowException）。
 */
public final class SrEngine {
    /** 默认 INT8（速度优先，-0.2dB）；删掉 int8 资产即回落 FP32（最清晰，约慢一倍）。 */
    private static final String MODEL_FILE_FP32 = "sr_2_5x_fp32.tflite";
    private static final String MODEL_FILE_INT8 = "sr_2_5x_int8.tflite";
    /**
     * 32 位设备 XNNPACK 开关（默认开）。
     * 证据链修正：v7.3 实测 feats32-INT8 + XNNPACK + ByteBuffer 在本机稳定运行
     * （250ms，无闪退无异常）；v8/v8.1「XNNPACK 拖累小模型 5 倍」的结论是被
     * 四维数组 ~150ms IO 税污染的误判（当时开关前后同为 170ms，被税掩盖）。
     * XNNPACK 是本机唯一能把卷积铺到多核的路径（参考内核基本单线程）。
     * 若极端情况下闪退，改回 false 即回落参考内核。
     */
    public static final boolean TRY_XNNPACK_ON_32BIT = true;
    public static final int IN_W = 256;
    public static final int IN_H = 192;
    /** 旋转域 landscape：W=800 H=480；rotateRight90 后为竖屏 480 宽 x 800 高满屏。 */
    public static final int OUT_W = 800;
    public static final int OUT_H = 480;
    private static final int IN_PIXELS = IN_W * IN_H;
    private static final int OUT_PIXELS = OUT_W * OUT_H;

    private Interpreter interpreter;
    private boolean isFloat;
    private float inScale = 1f;
    private int inZeroPoint;
    private float outScale = 1f;
    private int outZeroPoint;
    private volatile boolean ready;
    private volatile boolean initFailed;
    private volatile String failReason = "";
    private volatile float lastInferenceMs;
    // 传参路径按精度分岔（真机实测教训）：
    // INT8 -> 直接 ByteBuffer：一次 memcpy 级搬运，v5 时代实测 88ms 纯计算无 IO 税。
    //         四维数组在此 dtype 下最内层是 1 字节叶子数组，原生层要做 30.7 万次
    //         逐叶 JNI 临界区访问，实测白交 ~150ms（feats8 实测 170ms 里计算只占 ~25ms）。
    // FP32  -> 四维数组：该设备 2.14 运行时 ByteBuffer 对 FP32 模型必抛
    //         BufferOverflowException（静态形状也无效），数组是唯一能跑的方式；
    //         FP32 只作 INT8 缺失时的兜底，慢点可接受。
    private ByteBuffer inBuf;
    private ByteBuffer outBuf;
    private final byte[] inScratch = new byte[IN_PIXELS];
    private final byte[] outScratch = new byte[OUT_PIXELS];
    private float[][][][] inArrF;    // [1][IN_H][IN_W][1]
    private float[][][][] outArrF;   // [1][OUT_H][OUT_W][1]

    /** 从 assets 加载模型；失败（如未打包模型）时标记失败不再重试，调用方回落原生路径。
     * FP32 初始化或自检失败时自动降级尝试 INT8，两个都失败才报错。 */
    public synchronized boolean init(Context context) {
        if (ready) {
            return true;
        }
        if (initFailed) {
            return false;
        }
        if (tryInit(context, MODEL_FILE_INT8)) {
            return true;
        }
        if (tryInit(context, MODEL_FILE_FP32)) {
            return true;
        }
        initFailed = true;
        Timber.e("SrEngine init failed for both models, fallback to native path");
        return false;
    }

    private boolean tryInit(Context context, String modelFile) {
        try {
            ByteBuffer model = readAsset(context, modelFile);
            Interpreter.Options options = new Interpreter.Options();
            // 8 核设备：6 线程铺开卷积，留 2 核给采集/合成/系统
            options.setNumThreads(6);
            boolean is64Bit = Build.SUPPORTED_64_BIT_ABIS != null
                    && Build.SUPPORTED_64_BIT_ABIS.length > 0;
            options.setUseXNNPACK(is64Bit || TRY_XNNPACK_ON_32BIT);
            Timber.i("SrEngine init: model=%s abi=%s xnnpack=%b",
                    modelFile, java.util.Arrays.toString(Build.SUPPORTED_ABIS),
                    is64Bit || TRY_XNNPACK_ON_32BIT);
            interpreter = new Interpreter(model, options);
            // 双保险：无论模型签名是否含动态维，运行期强制锁死输入形状
            interpreter.resizeInput(0, new int[]{1, IN_H, IN_W, 1});
            interpreter.allocateTensors();
            Tensor inTensor = interpreter.getInputTensor(0);
            Tensor outTensor = interpreter.getOutputTensor(0);
            isFloat = inTensor.dataType() == org.tensorflow.lite.DataType.FLOAT32;
            Timber.i("SrEngine tensors: dtype=%s in=%s out=%s",
                    inTensor.dataType(),
                    java.util.Arrays.toString(inTensor.shape()),
                    java.util.Arrays.toString(outTensor.shape()));
            if (isFloat) {
                inArrF = new float[1][IN_H][IN_W][1];
                outArrF = new float[1][OUT_H][OUT_W][1];
            } else {
                Tensor.QuantizationParams inQ = inTensor.quantizationParams();
                Tensor.QuantizationParams outQ = outTensor.quantizationParams();
                inScale = inQ.getScale();
                inZeroPoint = inQ.getZeroPoint();
                outScale = outQ.getScale();
                outZeroPoint = outQ.getZeroPoint();
                Timber.i("SrEngine quant: in(scale=%f zp=%d) out(scale=%f zp=%d)",
                        inScale, inZeroPoint, outScale, outZeroPoint);
                inBuf = ByteBuffer.allocateDirect(IN_PIXELS).order(ByteOrder.nativeOrder());
                outBuf = ByteBuffer.allocateDirect(OUT_PIXELS).order(ByteOrder.nativeOrder());
            }
            // 自检：连续跑两次完整推理——第二次专门暴露有状态 bug（单次自检会漏掉）
            run(new byte[IN_PIXELS], new byte[OUT_PIXELS]);
            run(new byte[IN_PIXELS], new byte[OUT_PIXELS]);
            ready = true;
            Timber.i("SrEngine self-test ok x2 (%s, %.1f ms)", modelFile, lastInferenceMs);
            return true;
        } catch (Throwable t) {
            failReason = (t instanceof IOException)
                    ? "no-model" : t.getClass().getSimpleName()
                    + (t.getMessage() != null ? ":" + t.getMessage() : "");
            Timber.e(t, "SrEngine init failed for %s", modelFile);
            close();
            return false;
        }
    }

    public boolean isReady() {
        return ready;
    }

    /** init 是否已失败（含模型缺失），失败后不再重试。 */
    public boolean isFailed() {
        return initFailed;
    }

    /** 失败原因短描述：no-model 或异常类名，显示在状态行用于定位。 */
    public String getFailReason() {
        return failReason;
    }

    /**
     * @param yPlane  长度 IN_PIXELS 的 Y 平面
     * @param outGray 长度 OUT_PIXELS 的输出灰度
     */
    public void run(byte[] yPlane, byte[] outGray) {
        runInfer(yPlane);
        if (isFloat) {
            final float[][][] oplane = outArrF[0];
            for (int y = 0; y < OUT_H; y++) {
                final int base = y * OUT_W;
                for (int x = 0; x < OUT_W; x++) {
                    int v = Math.round(oplane[y][x][0] * 255f);
                    outGray[base + x] = (byte) Math.max(0, Math.min(255, v));
                }
            }
        } else {
            // int8 -> uint8 反量化
            for (int i = 0; i < OUT_PIXELS; i++) {
                int v = Math.round((outScratch[i] - outZeroPoint) * outScale * 255f);
                outGray[i] = (byte) Math.max(0, Math.min(255, v));
            }
        }
    }

    /** 只做 量化+推理+回拷，反量化留给渲染层与其着色/旋转单遍融合（省 2 遍全图循环）。 */
    public void runInfer(byte[] yPlane) {
        long t0 = System.nanoTime();
        if (isFloat) {
            final float[][][] plane = inArrF[0];
            for (int y = 0; y < IN_H; y++) {
                final int base = y * IN_W;
                for (int x = 0; x < IN_W; x++) {
                    plane[y][x][0] = (yPlane[base + x] & 0xFF) / 255f;
                }
            }
            interpreter.run(inArrF, outArrF);
        } else {
            // /255 -> int8 量化
            for (int i = 0; i < IN_PIXELS; i++) {
                int q = Math.round((yPlane[i] & 0xFF) / 255f / inScale) + inZeroPoint;
                inScratch[i] = (byte) Math.max(-128, Math.min(127, q));
            }
            inBuf.rewind();
            inBuf.put(inScratch);
            // 输出缓冲推理前必须归位：上一帧 get() 读完后 position 在末尾，
            // 不 rewind 的话 TFLite 写输出时 remaining=0 -> BufferOverflowException
            outBuf.rewind();
            interpreter.run(inBuf, outBuf);
            outBuf.rewind();
            outBuf.get(outScratch);
        }
        lastInferenceMs = (System.nanoTime() - t0) / 1_000_000f;
    }

    /** runInfer 后的原始 int8 输出（有符号字节，OUT_PIXELS 长），供融合反量化。 */
    public byte[] rawOutput() {
        return outScratch;
    }

    public float getOutScale() {
        return outScale;
    }

    public int getOutZeroPoint() {
        return outZeroPoint;
    }

    /** 最近一次 run() 的量化+推理+反量化耗时（毫秒），供 FPS 调试显示。 */
    public float lastInferenceMs() {
        return lastInferenceMs;
    }

    public synchronized void close() {
        ready = false;
        if (interpreter != null) {
            interpreter.close();
            interpreter = null;
        }
    }

    private static ByteBuffer readAsset(Context context, String name) throws IOException {
        try (InputStream is = context.getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream(1 << 20);
            byte[] chunk = new byte[64 * 1024];
            int n;
            while ((n = is.read(chunk)) > 0) {
                bos.write(chunk, 0, n);
            }
            ByteBuffer bb = ByteBuffer.allocateDirect(bos.size())
                    .order(ByteOrder.nativeOrder());
            bb.put(bos.toByteArray());
            bb.rewind();
            return bb;
        }
    }
}
