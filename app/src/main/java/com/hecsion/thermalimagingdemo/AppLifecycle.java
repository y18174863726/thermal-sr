package com.hecsion.thermalimagingdemo;

import android.app.Activity;
import android.app.Application;
import android.os.Bundle;

import androidx.annotation.MainThread;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.lang.ref.WeakReference;
import java.util.Stack;

import timber.log.Timber;

public class AppLifecycle implements Application.ActivityLifecycleCallbacks {
    private static final String TAG = AppLifecycle.class.getSimpleName();
    private final Stack<WeakReference<Activity>> mActivityStack = new Stack<>();
    private final Stack<WeakReference<Activity>> mNewActivityStack = new Stack<>();
    private static final AppLifecycle INSTANCE = new AppLifecycle();

    public static AppLifecycle getInstance() {
        return INSTANCE;
    }

    @Override
    public void onActivityCreated(@NonNull Activity activity, @Nullable Bundle savedInstanceState) {
        mActivityStack.push(new WeakReference<>(activity));
        Timber.tag(TAG).d("%s create", activity.getClass().getName());
    }

    @Override
    public void onActivityStarted(@NonNull Activity activity) {
        Timber.tag(TAG).d("%s started", activity.getClass().getName());
    }

    @Override
    public void onActivityResumed(@NonNull Activity activity) {
        Timber.tag(TAG).d("%s resumed", activity.getClass().getName());
        mNewActivityStack.push(new WeakReference<>(activity));
    }

    @Override
    public void onActivityPaused(@NonNull Activity activity) {
        Timber.tag(TAG).d("%s paused", activity.getClass().getName());
        mNewActivityStack.removeIf(it -> {
            Activity ref = it.get();
            if (ref == null) {
                return true;
            }
            return ref.equals(activity);
        });
    }

    @Override
    public void onActivityStopped(@NonNull Activity activity) {
        Timber.tag(TAG).d("%s stopped", activity.getClass().getName());
    }

    @Override
    public void onActivitySaveInstanceState(@NonNull Activity activity, @NonNull Bundle outState) {
    }

    @Override
    public void onActivityDestroyed(@NonNull Activity activity) {
        Timber.tag(TAG).d("%s destroyed", activity.getClass().getName());
        mActivityStack.removeIf(it -> {
            Activity ref = it.get();
            if (ref == null) {
                return true;
            }
            return ref.equals(activity);
        });
    }

    @MainThread
    public void recreateAll() {
        for (WeakReference<Activity> reference : mActivityStack) {
            Activity activity = reference.get();
            if (activity != null) {
                activity.recreate();
            }
        }
    }

    @Nullable
    @MainThread
    public Activity getCurrentActivity() {
        if (mActivityStack.empty()) {
            return null;
        } else {
            return mActivityStack.peek().get();
        }
    }

    @Nullable
    @MainThread
    public Activity getCurrentActivityNew() {
        if (mNewActivityStack.empty()) {
            return null;
        } else {
            return mNewActivityStack.peek().get();
        }
    }
}
