package com.hecsion.thermalimagingdemo.ir.view;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.SurfaceTexture;
import android.util.AttributeSet;
import android.view.TextureView;

import androidx.annotation.NonNull;

public class CrossView extends TextureView implements TextureView.SurfaceTextureListener {
    private final Paint paint = new Paint();
    private boolean isSurfaceAvailable = false;

    public CrossView(@NonNull Context context) {
        this(context, null, 0);
    }

    public CrossView(Context context, AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public CrossView(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        init();
    }

    private void init() {
        // 设置SurfaceTextureListener以监听SurfaceTexture的变化
        setSurfaceTextureListener(this);
        // 将TextureView设置为透明
        this.setOpaque(false);
    }

    @Override
    public void onSurfaceTextureAvailable(@NonNull SurfaceTexture surface, int width, int height) {
        isSurfaceAvailable = true;
        // 当SurfaceTexture可用时,可以开始绘制
        drawCross();
    }

    @Override
    public void onSurfaceTextureSizeChanged(@NonNull SurfaceTexture surface, int width, int height) {

    }

    @Override
    public boolean onSurfaceTextureDestroyed(@NonNull SurfaceTexture surface) {
        isSurfaceAvailable = false;
        return true;
    }

    @Override
    public void onSurfaceTextureUpdated(@NonNull SurfaceTexture surface) {
        // 当SurfaceTexture更新时,进行绘制
        drawCross();
    }

    private void drawCross() {
        if (!isSurfaceAvailable) {
            return;
        }
        // 锁定Canvas进行绘制
        Canvas canvas = lockCanvas();
        if (canvas != null) {
            // 抗锯齿
            paint.setAntiAlias(true);
            // 防抖动
            paint.setDither(true);
            // 画笔颜色
            paint.setColor(Color.WHITE);
            float cross_len = 20;
            float len_width = 2;
            int halfWidth = getWidth() / 2;
            int halfHeight = getHeight() / 2;
            // 设置线宽,单位为像素
            paint.setStrokeWidth(len_width);
            canvas.drawLine(halfWidth - cross_len, halfHeight,
                    halfWidth + cross_len, halfHeight, paint);
            canvas.drawLine(halfWidth, halfHeight - cross_len,
                    halfWidth, halfHeight + cross_len, paint);
            // 解锁Canvas并提交绘制的内容
            unlockCanvasAndPost(canvas);
        }
    }
}
