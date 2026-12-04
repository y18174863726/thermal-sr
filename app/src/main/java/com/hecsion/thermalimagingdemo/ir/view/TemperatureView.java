package com.hecsion.thermalimagingdemo.ir.view;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.Point;
import android.graphics.PorterDuff;
import android.graphics.Rect;
import android.media.Image;
import android.media.ImageReader;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.hecsion.thermalimagingdemo.ir.module.TempPoint;
import com.hecsion.thermalimagingdemo.util.CommonUtils;
import com.infisense.iruvc.sdkisp.LibIRTemp;
import com.infisense.iruvc.utils.Line;

import java.text.DecimalFormat;
import java.text.DecimalFormatSymbols;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;

import timber.log.Timber;

/**
 * 温度展示控件
 */
public class TemperatureView extends SurfaceView implements SurfaceHolder.Callback, View.OnTouchListener, ImageReader.OnImageAvailableListener {
    private LibIRTemp irTemp;
    private float xScale = 0;
    private float yScale = 0;
    private int viewWidth = 0;
    private int viewHeight = 0;
    private @Nullable Bitmap regionBitmap;
    private Bitmap regionAndValueBitmap;
    private final Paint greenPaint = new Paint();
    private final Paint bluePaint = new Paint();
    private final Paint redPaint = new Paint();
    public static int REGION_MODE_POINT = 0;
    public static int REGION_MODE_LINE = 1;
    public static int REGION_MODE_RECTANGLE = 2;
    public static int REGION_MODE_CENTER = 3;
    public static int REGION_MODE_CLEAN = 4;
    private final CopyOnWriteArrayList<Point> points = new CopyOnWriteArrayList<>();
    private final CopyOnWriteArrayList<Line> lines = new CopyOnWriteArrayList<>();
    private final CopyOnWriteArrayList<Rect> rectangles = new CopyOnWriteArrayList<>();
    private int imageWidth;
    private int imageHeight;
    private static final DecimalFormat floatFormater = new DecimalFormat("0.0", new DecimalFormatSymbols(Locale.US));
    public static final Object mLock = new Object();

    public boolean getInitState() {
        return regionBitmap != null;
    }

    public void setImageSize(int imageWidth, int imageHeight) {
        this.imageWidth = imageWidth;
        this.imageHeight = imageHeight;
        irTemp = new LibIRTemp(imageWidth, imageHeight);
    }

    public TemperatureView(final Context context) {
        this(context, null, 0);
    }

    public TemperatureView(final Context context, final AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public TemperatureView(final Context context, final AttributeSet attrs, final int defStyle) {
        super(context, attrs, defStyle);
        getHolder().addCallback(this);
        setOnTouchListener(this);
        greenPaint.setStrokeWidth(6);
        greenPaint.setColor(Color.GREEN);

        bluePaint.setStrokeWidth(6);
        bluePaint.setTextSize(40);
        bluePaint.setColor(Color.BLUE);

        redPaint.setStrokeWidth(6);
        redPaint.setTextSize(40);
        redPaint.setColor(Color.RED);
    }

    @SuppressLint("DrawAllocation")
    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        int initialWidth = MeasureSpec.getSize(widthMeasureSpec);
        int initialHeight = MeasureSpec.getSize(heightMeasureSpec);
        int paddingLeft = getPaddingLeft();
        int paddingRight = getPaddingRight();
        int paddingTop = getPaddingTop();
        int paddingBottom = getPaddingBottom();
        initialWidth -= paddingLeft + paddingRight;
        initialHeight -= paddingTop + paddingBottom;
        xScale = (float) initialWidth / (float) imageWidth;
        yScale = (float) initialHeight / (float) imageHeight;
        viewWidth = initialWidth;
        viewHeight = initialHeight;
        if (regionBitmap == null) {
            regionBitmap = Bitmap.createBitmap(viewWidth, viewHeight, Bitmap.Config.ARGB_8888);
        }
        regionAndValueBitmap = Bitmap.createBitmap(viewWidth, viewHeight, Bitmap.Config.ARGB_8888);
        super.onMeasure(widthMeasureSpec, heightMeasureSpec);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        Timber.w("surfaceCreated");
        setZOrderOnTop(true);
        holder.setFormat(PixelFormat.TRANSLUCENT);
    }

    @Override
    public void surfaceChanged(@NonNull SurfaceHolder holder, int format, int width, int height) {
    }

    @Override
    public void surfaceDestroyed(@NonNull SurfaceHolder holder) {
        Timber.w("surfaceDestroyed");
    }

    private static float limit(float num, float min, float max) {
        if (min > max) {
            float t = max;
            max = min;
            min = t;
        }
        if (num < min) num = min;
        if (num > max) num = max;
        return num;
    }

    @Override
    public boolean onTouch(View v, MotionEvent event) {
        return true;
    }

    private void drawDot(Canvas canvas, Paint paint, float x1, float y1) {
        int DOT_RADIUS = 12;
        canvas.drawCircle(x1, y1, DOT_RADIUS, paint);
    }

    public void clear() {
        points.clear();
        lines.clear();
        rectangles.clear();
        regionBitmap.eraseColor(0);
        Canvas surfaceViewCanvas = getHolder().lockCanvas();
        if (surfaceViewCanvas != null) {
            surfaceViewCanvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR);
            surfaceViewCanvas.drawBitmap(regionBitmap, new Rect(0, 0, viewWidth, viewHeight), new Rect(0, 0, viewWidth, viewHeight), null);
            getHolder().unlockCanvasAndPost(surfaceViewCanvas);
        }
    }

    public void setImageReader(ImageReader reader) {
        reader.setOnImageAvailableListener(this, CommonUtils.getImageHandler());
    }

    @Override
    public void onImageAvailable(ImageReader reader) {
        try (Image image = reader.acquireNextImage()) {
            if (image == null) {
                return;
            }
            byte[] temperature = new byte[256 * 192 * 2];
            image.getPlanes()[0].getBuffer().get(temperature);
            irTemp.setTempData(temperature);
            LibIRTemp.TemperatureSampleResult temperatureSampleResult;
            synchronized (mLock) {
                if (regionBitmap == null) return;
                Canvas canvas = new Canvas(regionAndValueBitmap);
                canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR);
                canvas.drawBitmap(regionBitmap, new Rect(0, 0, viewWidth, viewHeight), new Rect(0, 0, viewWidth, viewHeight), null);
                // 绘制中心点温度
                temperatureSampleResult = irTemp.getTemperatureOfPoint(new Point(imageWidth / 2, imageHeight / 2));
                String max = floatFormater.format(temperatureSampleResult.maxTemperature);
                drawDot(canvas, redPaint, temperatureSampleResult.maxTemperaturePixel.x * xScale, temperatureSampleResult.maxTemperaturePixel.y * yScale);
                canvas.drawText(max, 0, max.length(), temperatureSampleResult.maxTemperaturePixel.x * xScale + 10,
                        temperatureSampleResult.maxTemperaturePixel.y * yScale - 10, redPaint);
                // 绘制最高温和最低温
                temperatureSampleResult = irTemp.getTemperatureOfRect(new Rect(0, 0, 192, 256));
                TempPoint maxPoint = new TempPoint(temperatureSampleResult.maxTemperature, temperatureSampleResult.maxTemperaturePixel);
                float textLeft = 5;
                float textRight = 192 * xScale - 85;
                float textTop = 30;
                float textBottom = 256 * yScale - 18;
                {
                    float x = maxPoint.x * xScale;
                    float y = maxPoint.y * yScale;
                    canvas.drawCircle(x, y, 12, redPaint);
                    canvas.drawText(floatFormater.format(maxPoint.temp), limit(x, textLeft, textRight), limit(y, textTop, textBottom), redPaint);
                }
                TempPoint minPoint = new TempPoint(temperatureSampleResult.minTemperature, temperatureSampleResult.minTemperaturePixel);
                {
                    float x = minPoint.x * xScale;
                    float y = minPoint.y * yScale;
                    canvas.drawCircle(x, y, 12, bluePaint);
                    canvas.drawText(floatFormater.format(minPoint.temp), limit(x, textLeft, textRight), limit(y, textTop, textBottom), bluePaint);
                }
                // 提交绘制
                Canvas surfaceViewCanvas = getHolder().lockCanvas();
                if (surfaceViewCanvas == null) {
                    return;
                }
                surfaceViewCanvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR);
                surfaceViewCanvas.drawBitmap(regionAndValueBitmap, new Rect(0, 0, viewWidth, viewHeight), new Rect(0, 0, viewWidth, viewHeight), null);
                getHolder().unlockCanvasAndPost(surfaceViewCanvas);
            }
        }
    }
}
