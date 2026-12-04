package com.hecsion.thermalimagingdemo.ir;

import android.app.Activity;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Message;
import android.os.PowerManager;
import android.view.Surface;

import androidx.annotation.AnyThread;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.WorkerThread;
import androidx.fragment.app.FragmentActivity;

import com.hecsion.thermalimagingdemo.App;
import com.hecsion.thermalimagingdemo.AppLifecycle;
import com.hecsion.thermalimagingdemo.R;
import com.hecsion.thermalimagingdemo.ir.util.GPIOUtils;
import com.hecsion.thermalimagingdemo.util.CommonUtils;
import com.hecsion.thermalimagingdemo.util.DialogUtils;
import com.infisense.iruvc.ircmd.IRCMD;
import com.infisense.iruvc.utils.CommonParams;
import com.infisense.iruvc.uvc.ConnectCallback;
import com.infisense.iruvc.uvc.UVCCamera;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.LongAdder;

public class IrManager {
    private static final int POWER_UP_TASK = 0;
    private static final int POWER_DOWN_TASK = 1;
    private static final int SWITCH_GAIN_MODE_TASK = 2;
    private static final int ON_OBSERVER_CHANGED = 3;
    private static final int POWER_DOWN_DELAY = 5 * 60 * 1000;
    private static final IrManager INSTANCE = new IrManager();

    private final @NonNull PowerManager.WakeLock mWakeLock;
    private final @NonNull List<IRDataObserver> mObservers = new ArrayList<>();
    private final HandlerThread mThread = new HandlerThread("IR");
    private final Handler mHandler;
    private final LongAdder mCount = new LongAdder();

    private @Nullable IRSPICamera mIRSPICamera;
    private @Nullable IRCMD mIRCMD;
    private boolean isTasking;

    @AnyThread
    public static IrManager getInstance() {
        return INSTANCE;
    }

    @AnyThread
    private IrManager() {
        PowerManager PM = App.getContext().getSystemService(PowerManager.class);
        mWakeLock = PM.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "tag");
        mThread.start();
        mHandler = new Handler(mThread.getLooper()) {
            @Override
            public void handleMessage(@NonNull Message msg) {
                super.handleMessage(msg);
                switch (msg.what) {
                    case POWER_UP_TASK:
                        open();
                        break;
                    case POWER_DOWN_TASK:
                        close();
                        break;
                    case ON_OBSERVER_CHANGED:
                        synchronized (mObservers) {
                            if (mObservers.isEmpty()) {
                                if (mIRSPICamera != null) {
                                    // 下电
                                    sendEmptyMessageDelayed(POWER_DOWN_TASK, POWER_DOWN_DELAY);
                                }
                            } else {
                                if (mIRSPICamera == null) {
                                    // 上电
                                    sendEmptyMessage(0);
                                } else {
                                    refreshObserverWithOpen();
                                }
                            }
                        }
                        break;
                }
            }
        };
    }

    // 添加监听(与移除监听不能并发)
    @AnyThread
    public void addObserver(IRDataObserver observer) {
        synchronized (mObservers) {
            // 移除下电任务
            mHandler.removeMessages(POWER_DOWN_TASK);
            // 不能添加重复监听
            if (mObservers.contains(observer)) {
                return;
            }
            mObservers.add(observer);
            mHandler.sendEmptyMessage(ON_OBSERVER_CHANGED);
        }
    }

    // 移除监听(与添加监听不能并发)
    public void removeObserver(IRDataObserver observer) {
        synchronized (mObservers) {
            mObservers.removeIf(observer::equals);
            mHandler.sendEmptyMessage(ON_OBSERVER_CHANGED);
        }
    }

    @WorkerThread
    private void open() {
        isTasking = true;
        if (mIRSPICamera != null) {
            isTasking = false;
            return;
        }
        // 展示弹窗
        CommonUtils.mainExecute(() -> {
            Activity current = AppLifecycle.getInstance().getCurrentActivityNew();
            if (current != null) {
                DialogUtils.showProgressDialog((FragmentActivity) current, R.string.ir_camera_power_on);
            }
        });
        GPIOUtils.powerUpControl(); // 上电
        openIrCamera(); // 打开热成像摄像头
        refreshObserverWithOpen();
        DialogUtils.dismissProgressDialog();
        if (mCount.intValue() == 0) {
            mHandler.sendEmptyMessage(SWITCH_GAIN_MODE_TASK);
        }
        isTasking = false;
    }

    @WorkerThread
    private void openIrCamera() {
        mWakeLock.acquire(); // 保持唤醒
        mIRSPICamera = new IRSPICamera(256, 384, false);
        mIRSPICamera.setConnectCallback(new ConnectCallback() {
            @Override
            public void onCameraOpened(UVCCamera uvcCamera) {
            }

            @Override
            public void onIRCMDCreate(IRCMD ircmd) {
                // 机芯默认不出图,需要发cmd的出图命令
                mIRSPICamera.setIsFrameReady(false);
                ircmd.startPreview(
                        CommonParams.PreviewPathChannel.PREVIEW_PATH0,
                        CommonParams.StartPreviewSource.SOURCE_SENSOR,
                        25,
                        CommonParams.StartPreviewMode.VOSPI_MODE,
                        CommonParams.DataFlowMode.IMAGE_AND_TEMP_OUTPUT
                );
                ircmd.setPropImageParams(
                        CommonParams.PropImageParams.IMAGE_PROP_SEL_MIRROR_FLIP,
                        CommonParams.PropImageParamsValue.MirrorFlipType.MIRROR_FLIP
                );
                mIRSPICamera.startPreview();
                mIRCMD = ircmd;
            }
        });
        mIRSPICamera.openCamera();
    }

    @WorkerThread
    private void close() {
        isTasking = true;
        if (mIRSPICamera == null) {
            isTasking = false;
            return;
        }
        // 需要先关闭摄像头再下电
        closeIrCamera();
        GPIOUtils.powerDownControl();
        refreshObserverWithClose();
        isTasking = false;
    }

    @WorkerThread
    private void refreshObserverWithOpen() {
        for (IRDataObserver observer : mObservers) {
            observer.onOpen();
            Surface cameraSurface = observer.getCameraSurface();
            Surface tempSurface = observer.getTempSurface();
            if (mIRSPICamera != null && cameraSurface != null && tempSurface != null) {
                mIRSPICamera.setCameraImageWriter(cameraSurface);
                mIRSPICamera.setTempImageWriter(tempSurface);
            }
        }
    }

    @WorkerThread
    private void refreshObserverWithClose() {
        for (IRDataObserver mObserver : mObservers) {
            mObserver.onClose();
        }
    }

    @WorkerThread
    private void closeIrCamera() {
        if (mWakeLock.isHeld()) {
            mWakeLock.release();
        }
        if (mIRSPICamera != null) {
            mIRSPICamera.setCameraImageWriter(null);
            mIRSPICamera.setTempImageWriter(null);
            mIRSPICamera.stopPreview();
            mIRSPICamera.onDestroy();
            mIRSPICamera = null;
        }
        mIRCMD = null;
    }

    public void switchGainMode() {
        if (mCount.intValue() == 0 || isTasking) {
            return;
        }
        mHandler.sendEmptyMessage(SWITCH_GAIN_MODE_TASK);
    }

    public interface IRDataObserver {
        Surface getCameraSurface();

        Surface getTempSurface();

        void onOpen();

        void onClose();
    }
}
