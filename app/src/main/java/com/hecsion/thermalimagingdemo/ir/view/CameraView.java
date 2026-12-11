package com.hecsion.thermalimagingdemo.ir.view;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.AttributeSet;
import android.view.TextureView;

import com.hecsion.thermalimagingdemo.MainActivity;
import com.hecsion.thermalimagingdemo.ir.sr.SrEngine;
import com.hecsion.thermalimagingdemo.util.CommonUtils;
import com.infisense.iruvc.sdkisp.LibIRProcess;
import com.infisense.iruvc.utils.CommonParams;

import java.nio.ByteBuffer;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import timber.log.Timber;

/**
 * 图像展示控件，可以为TextureView或SurfaceView。
 *
 * 渲染路径（onImageAvailable，运行在独立处理线程）：
 * 原生路径：YUYV 256x192 -> 原生伪彩 -> 原生右旋 -> 192x256 -> 双线性放大绘制
 * 超分路径：Y平面 -> SrEngine（W800xH480 各向异性）-> Java 伪彩LUT + Java 右旋 -> 480x800
 *
 * 超分路径的伪彩与旋转在 Java 侧实现：LUT 只用原生函数对 256 字节渐变条
 * 「学习」一次（与原生路径色彩完全一致），之后不再对 800x480 大缓冲调用
 * 厂商原生函数——其内部实现只对传感器原始尺寸(256x192)验证过。
 */
public class CameraView extends TextureView implements ImageReader.OnImageAvailableListener {
    private final byte[] imageYUV = new byte[256 * 192 * 2];
    private final byte[] imageRGB = new byte[256 * 192 * 4];
    private final byte[] imageDst = new byte[256 * 192 * 4];
    private final Bitmap bitmap = Bitmap.createBitmap(192, 256, Bitmap.Config.ARGB_8888);

    // 超分路径缓冲（旋转域 landscape：256x192 -> 800x480）
    private final SrEngine srEngine = new SrEngine();
    private final byte[] srY = new byte[SrEngine.IN_W * SrEngine.IN_H];
    private final byte[] srGray = new byte[SrEngine.OUT_W * SrEngine.OUT_H];
    private final int[] srRotPixels = new int[SrEngine.OUT_H * SrEngine.OUT_W];
    private final Bitmap srBitmap = Bitmap.createBitmap(SrEngine.OUT_H, SrEngine.OUT_W,
            Bitmap.Config.ARGB_8888);
    private int[] pseudoLut;
    private CommonParams.PseudoColorType lutMode;
    private boolean lutFailed;
    /**
     * 推理后反锐化强度，默认 0（关闭）：v9 模型的回归目标本身已含锐化成分，
     * 再叠 USM 属双重锐化且费 2 遍全图循环（480x800 下约 20-30ms/帧）。
     * 若观感偏软可调回 0.35 实验。
     */
    public static float SR_USM_AMOUNT = 0f;
    private final int[] usmH = new int[SrEngine.OUT_W * SrEngine.OUT_H];

    private final HandlerThread processThread = new HandlerThread("camera_view_thread");

    /** 每秒回调一次渲染统计；state 见 getState() 说明。 */
    private StatsCallback statsCallback;
    private long frameCount;
    private long statsWindowStart;
    private float lastInferenceMs;
    private String lastState = "OFF";
    private int renderFailCount;
    private volatile String renderStage;
    private volatile String lastRenderError = "";

    public interface StatsCallback {
        void onStats(float fps, float inferenceMs, String state);
    }

    public CameraView(Context context) {
        this(context, null, 0);
    }

    public CameraView(Context context, AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public CameraView(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        processThread.start();
    }

    public void setStatsCallback(StatsCallback callback) {
        statsCallback = callback;
    }

    /**
     * 设置红外数据ImageReader
     *
     * @param reader 红外数据ImageReader
     */
    public void setImageReader(ImageReader reader) {
        // 伪彩/超分/缩放都在处理线程完成，主线程只负责最终绘制
        reader.setOnImageAvailableListener(this, new Handler(processThread.getLooper()));
    }

    @Override
    public void onImageAvailable(ImageReader reader) {
        if (getVisibility() != VISIBLE || getWidth() * getHeight() == 0) return;
        // convert YUV422 I420
        // acquireLatestImage：SR 慢于出帧率时直接取最新帧，丢弃积压的旧帧，
        // 降低延迟（maxImages=2 时旧帧自动释放）
        try (Image image = reader.acquireLatestImage()) {
            if (image == null) {
                return;
            }
            // 取出数据
            Image.Plane[] planes = image.getPlanes();
            ByteBuffer buffer = planes[0].getBuffer();
            buffer.get(imageYUV);
            CommonParams.PseudoColorType pseudoColorMode = MainActivity.getColorType();
            Bitmap result;
            if (MainActivity.srEnabled && (srEngine.isReady() || srEngine.init(getContext()))) {
                result = renderSuperResolved(pseudoColorMode);
            } else {
                result = renderNative(pseudoColorMode);
            }
            // 满屏 1:1 时直绘（省一次 384K 像素双线性缩放 + 每帧 ~1.5MB 位图分配），
            // 仅在视图几何与输出不一致时才走缩放
            final Bitmap toDraw;
            if (result.getWidth() == getWidth() && result.getHeight() == getHeight()) {
                toDraw = result;
            } else {
                toDraw = Bitmap.createScaledBitmap(result, getWidth(), getHeight(), true);
            }
            // TextureView.lockCanvas 允许任意线程：直接在本处理线程绘制，
            // 省一次主线程投递往返（降低抖动），主线程零参与
            Canvas canvas = lockCanvas();
            if (canvas != null) {
                canvas.drawBitmap(toDraw, 0, 0, null);
                unlockCanvasAndPost(canvas);
            }
            updateStats();
        }
    }

    /** 原生路径：YUYV 伪彩 -> 右旋 -> 192x256。 */
    private Bitmap renderNative(CommonParams.PseudoColorType pseudoColorMode) {
        LibIRProcess.convertYuyvMapToARGBPseudocolor(imageYUV, 256 * 192, pseudoColorMode, imageRGB);
        LibIRProcess.ImageRes_t imageRes = new LibIRProcess.ImageRes_t();
        imageRes.height = (char) 192;
        imageRes.width = (char) 256;
        LibIRProcess.rotateRight90(imageRGB, imageRes, CommonParams.IRPROCSRCFMTType.IRPROC_SRC_FMT_ARGB8888, imageDst);
        bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(imageDst));
        return bitmap;
    }

    /** 超分路径：Y 平面 -> 各向异性 SR -> Java 伪彩LUT -> Java 右旋90 -> 480x800。 */
    private Bitmap renderSuperResolved(CommonParams.PseudoColorType pseudoColorMode) {
        try {
            // YUYV 中 Y 在偶数下标
            renderStage = "y-extract";
            for (int i = 0; i < srY.length; i++) {
                srY[i] = imageYUV[i * 2];
            }
            renderStage = "infer";
            // runInfer 只做量化+推理，反量化留给下面的融合遍（省 2 遍全图循环）
            srEngine.runInfer(srY);
            lastInferenceMs = srEngine.lastInferenceMs();
            renderStage = "lut";
            int[] lut = getPseudoLut(pseudoColorMode);
            renderStage = "fuse-rotate";
            // 单遍融合：int8 反量化 -> LUT 着色 -> 右旋 90°，直接写最终像素。
            // 旧实现是 反量化/着色/旋转 三遍各 384K 循环 + 中间数组，现在一遍完成
            // 右旋90度：src W=800 H=480 -> dst W'=480 H'=800（竖屏满屏）
            final int SW = SrEngine.OUT_W, SH = SrEngine.OUT_H;
            final int DW = SrEngine.OUT_H;
            final byte[] raw = srEngine.rawOutput();
            final float osc = srEngine.getOutScale();
            final int ozp = srEngine.getOutZeroPoint();
            if (SR_USM_AMOUNT > 0f) {
                // 可选锐化路径：需要灰度中间量，从 raw 反量化（不再重复推理）
                renderStage = "usm";
                for (int i = 0; i < srGray.length; i++) {
                    int v = Math.round((raw[i] - ozp) * osc * 255f);
                    srGray[i] = (byte) Math.max(0, Math.min(255, v));
                }
                unsharpMask(srGray);
                for (int y = 0; y < SW; y++) {
                    for (int x = 0; x < DW; x++) {
                        srRotPixels[y * DW + x] = lut[srGray[(SH - 1 - x) * SW + y] & 0xFF];
                    }
                }
            } else {
                for (int y = 0; y < SW; y++) {
                    for (int x = 0; x < DW; x++) {
                        int v = Math.round((raw[(SH - 1 - x) * SW + y] - ozp) * osc * 255f);
                        if (v < 0) v = 0;
                        else if (v > 255) v = 255;
                        srRotPixels[y * DW + x] = lut[v];
                    }
                }
            }
            renderStage = "bitmap";
            srBitmap.setPixels(srRotPixels, 0, DW, 0, 0, DW, SrEngine.OUT_W);
            renderFailCount = 0;
            renderStage = null;
            return srBitmap;
        } catch (Throwable t) {
            // 超分异常时立即回落原生路径，不断流；状态行标记 RENDER-ERR:环节:异常
            renderFailCount++;
            lastRenderError = renderStage + ":" + t.getClass().getSimpleName();
            if (renderFailCount <= 3 || renderFailCount % 60 == 0) {
                Timber.e(t, "SR render failed at %s (count=%d)", renderStage, renderFailCount);
            }
            renderStage = null;
            return renderNative(pseudoColorMode);
        }
    }

    /**
     * 3x3 盒式反锐化掩模（可分离两次 1x3，边界用钳位索引），原地作用于 gray。
     * out = clamp(v + amount * (v - blur3x3(v)))
     */
    private void unsharpMask(byte[] gray) {
        final int W = SrEngine.OUT_W, H = SrEngine.OUT_H, n = W * H;
        final float amt = SR_USM_AMOUNT;
        for (int y = 0; y < H; y++) {
            final int row = y * W;
            for (int x = 0; x < W; x++) {
                final int l = gray[row + Math.max(0, x - 1)] & 0xFF;
                final int c = gray[row + x] & 0xFF;
                final int r = gray[row + Math.min(W - 1, x + 1)] & 0xFF;
                usmH[row + x] = (l + c + r) / 3;
            }
        }
        for (int y = 0; y < H; y++) {
            final int up = Math.max(0, y - 1) * W;
            final int row = y * W;
            final int dn = Math.min(H - 1, y + 1) * W;
            for (int x = 0; x < W; x++) {
                final int v = gray[row + x] & 0xFF;
                final int blur = (usmH[up + x] + usmH[row + x] + usmH[dn + x]) / 3;
                int o = Math.round(v + amt * (v - blur));
                gray[row + x] = (byte) Math.max(0, Math.min(255, o));
            }
        }
    }

    /**
     * 用原生伪彩函数对 256 级灰度渐变条学习 LUT（只在已知安全的 256 像素
     * 尺寸上调用一次，与原生路径色彩一致），之后任意尺寸查表着色。
     * 原生调用安排在主线程执行——原工程只在主线程调用过该函数，
     * 防御其内部可能的线程亲和性；相机线程等待结果。
     */
    private int[] getPseudoLut(CommonParams.PseudoColorType mode) {
        if (pseudoLut != null && lutMode == mode) {
            return pseudoLut;
        }
        if (lutFailed) {
            throw new IllegalStateException("LUT learn failed before");
        }
        final CommonParams.PseudoColorType fMode = mode;
        final CountDownLatch latch = new CountDownLatch(1);
        final AtomicReference<int[]> result = new AtomicReference<>();
        final AtomicReference<Throwable> error = new AtomicReference<>();
        CommonUtils.mainExecute(() -> {
            try {
                byte[] ramp = new byte[256 * 2];
                for (int i = 0; i < 256; i++) {
                    ramp[i * 2] = (byte) i;
                    ramp[i * 2 + 1] = (byte) 0x80;
                }
                byte[] out = new byte[256 * 4];
                LibIRProcess.convertYuyvMapToARGBPseudocolor(ramp, 256, fMode, out);
                int[] lut = new int[256];
                for (int i = 0; i < 256; i++) {
                    // 原生 ARGB8888 输出字节序与 Bitmap 内存序一致：R,G,B,A
                    lut[i] = 0xFF000000 | (out[i * 4] & 0xFF) << 16
                            | (out[i * 4 + 1] & 0xFF) << 8 | (out[i * 4 + 2] & 0xFF);
                }
                result.set(lut);
                Timber.i("pseudo-color LUT learned for %s (first=%08x, mid=%08x)",
                        fMode, lut[0], lut[128]);
            } catch (Throwable t) {
                error.set(t);
            } finally {
                latch.countDown();
            }
        });
        try {
            latch.await(3, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        Throwable t = error.get();
        if (t != null) {
            lutFailed = true;
            throw new IllegalStateException("LUT native call failed", t);
        }
        int[] lut = result.get();
        if (lut == null) {
            lutFailed = true;
            throw new IllegalStateException("LUT learn timeout");
        }
        pseudoLut = lut;
        lutMode = fMode;
        return pseudoLut;
    }

    /** 当前状态：OFF / ON / NO-MODEL / INIT-ERR:<原因> / RENDER-ERR:<环节>:<异常>（回落原生） */
    private String getState() {
        if (!MainActivity.srEnabled) {
            return "OFF";
        }
        if (srEngine.isFailed()) {
            return "INIT-ERR:" + srEngine.getFailReason();
        }
        if (!srEngine.isReady()) {
            return "WAIT";
        }
        if (renderFailCount > 0) {
            return "RENDER-ERR:" + lastRenderError;
        }
        return "ON";
    }

    private void updateStats() {
        frameCount++;
        long now = System.currentTimeMillis();
        if (statsWindowStart == 0) {
            statsWindowStart = now;
            return;
        }
        long elapsed = now - statsWindowStart;
        if (elapsed >= 1000 && statsCallback != null) {
            float fps = frameCount * 1000f / elapsed;
            final float infer = lastInferenceMs;
            lastState = getState();
            CommonUtils.mainExecute(() -> statsCallback.onStats(fps, infer, lastState));
            frameCount = 0;
            statsWindowStart = now;
        }
    }
}
