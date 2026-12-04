package com.hecsion.thermalimagingdemo.util;

import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;

public final class CommonUtils {
    private static final Handler mainHandler = new Handler();
    private static final HandlerThread imageHandleThread;
    private static final Handler imageHandler;

    static {
        imageHandleThread = new HandlerThread("image_handler_thread", -10);
        imageHandleThread.start();
        imageHandler = new Handler(imageHandleThread.getLooper());
    }

    public static Handler getImageHandler() {
        return imageHandler;
    }

    public static void mainExecute(Runnable runnable) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            runnable.run();
        } else {
            mainHandler.post(runnable);
        }
    }
}
