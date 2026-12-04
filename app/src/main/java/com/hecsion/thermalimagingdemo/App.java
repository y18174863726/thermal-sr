package com.hecsion.thermalimagingdemo;

import android.app.Application;
import android.content.Context;

import com.tencent.mmkv.MMKV;

public class App extends Application {
    private static Context context;

    public static Context getContext() {
        return context;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        context = this;
        MMKV.initialize(this);
        registerActivityLifecycleCallbacks(AppLifecycle.getInstance());
    }
}
