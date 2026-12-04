package com.hecsion.thermalimagingdemo.ir;

import android.media.Image;
import android.media.ImageWriter;
import android.os.SystemClock;
import android.view.Surface;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.hecsion.thermalimagingdemo.MainActivity;
import com.hecsion.thermalimagingdemo.ir.util.Configure;
import com.hecsion.thermalimagingdemo.util.FileUtils;
import com.infisense.iruvc.ircmd.ConcreteIRCMDBuilder;
import com.infisense.iruvc.ircmd.IRCMD;
import com.infisense.iruvc.ircmd.IRCMDType;
import com.infisense.iruvc.sdkisp.LibIRProcess;
import com.infisense.iruvc.utils.CommonParams;
import com.infisense.iruvc.utils.IFrameCallback;
import com.infisense.iruvc.uvc.ConcreateUVCBuilder;
import com.infisense.iruvc.uvc.ConnectCallback;
import com.infisense.iruvc.uvc.UVCCamera;
import com.infisense.iruvc.uvc.UVCType;

import java.nio.ByteBuffer;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;

public final class IRSPICamera {
    private final int cameraWidth;
    private final int cameraHeight;
    private final IFrameCallback mIFrameCallback; // 摄像头数据回调
    private final byte[] tempData = new byte[256 * 192 * 2];
    private final boolean isUseIrISP; // 是否使用IrISP算法集成
    private final int[] curTemp = new int[1]; // 机芯温度

    private UVCCamera mCamera;
    private IRCMD mIrCmd;
    private final AtomicBoolean isFrameReady = new AtomicBoolean(false); // 判断数据是否准备完毕,在准备完毕之前,画面可能会出现不正常
    private ConnectCallback mConnectCallback; // 连接状态回调
    private @Nullable ImageWriter mCameraImageWriter;
    private @Nullable ImageWriter mTempImageWriter;
    private @Nullable Surface mCameraSurface;
    private @Nullable Surface mTempSurface;
    private final Object mLock = new Object();

    public void setCameraImageWriter(@Nullable Surface surface) {
        synchronized (mLock) {
            if (surface == null) {
                mCameraSurface = null;
                Optional.ofNullable(mCameraImageWriter).ifPresent(ImageWriter::close);
                mCameraImageWriter = null;
            } else {
                if (!Objects.equals(surface, mCameraSurface)) {
                    mCameraSurface = surface;
                    mCameraImageWriter = ImageWriter.newInstance(mCameraSurface, 2);
                }
            }
        }
    }

    public void setTempImageWriter(@Nullable Surface surface) {
        synchronized (mLock) {
            if (surface == null) {
                mTempSurface = null;
                Optional.ofNullable(mTempImageWriter).ifPresent(ImageWriter::close);
                mTempImageWriter = null;
            } else {
                if (!Objects.equals(surface, mTempSurface)) {
                    mTempSurface = surface;
                    mTempImageWriter = ImageWriter.newInstance(mTempSurface, 2);
                }
            }
        }
    }

    public void setIsFrameReady(boolean isFrameReady) {
        this.isFrameReady.set(isFrameReady);
    }

    public IRSPICamera(int cameraWidth, int cameraHeight, boolean isUseIrISP) {
        this.cameraWidth = cameraWidth;
        this.cameraHeight = cameraHeight;
        this.isUseIrISP = isUseIrISP;
        mIFrameCallback = frame -> {
            /*
             * 图像+温度
             * copy红外数据到image数组中
             * 出图的frame数组中前半部分是红外数据,后半部分是温度数据
             * 例如256*384分辨率的设备,前面的256*192是红外数据,后面的256*192是温度数据
             * 其中的数据是旋转90度的,需要旋转回来
             * TNR出图,温度是y14数据
             */
            if (!isFrameReady.get()) return;
            int halfLen = frame.length / 2;
            synchronized (mLock) {
                if (mCameraImageWriter != null && MainActivity.isRunning) {
                    inputImageWriterImage(mCameraImageWriter, frame, halfLen);
                }
                setTempData(frame);
                if (mTempImageWriter != null && MainActivity.isRunning) {
                    inputImageWriterImage(mTempImageWriter, tempData, halfLen);
                }
            }
        };
    }

    private void inputImageWriterImage(@NonNull ImageWriter imageWriter, byte[] data, int length) {
        Image image = imageWriter.dequeueInputImage();
        ByteBuffer buffer = image.getPlanes()[0].getBuffer();
        buffer.put(data, 0, length);
        imageWriter.queueInputImage(image);
    }

    private void setTempData(byte[] frame) {
        int halfLen = frame.length / 2;
        byte[] bytes = new byte[halfLen];
        LibIRProcess.ImageRes_t imageRes = new LibIRProcess.ImageRes_t();
        imageRes.width = (char) cameraWidth;
        imageRes.height = (char) (cameraHeight / 2);
        System.arraycopy(frame, halfLen, bytes, 0, halfLen);
        LibIRProcess.rotateRight90(bytes, imageRes, CommonParams.IRPROCSRCFMTType.IRPROC_SRC_FMT_Y14, tempData);
    }

    public void setConnectCallback(ConnectCallback connectCallback) {
        mConnectCallback = connectCallback;
    }

    public void openCamera() {
        if (mCamera == null) {
            initCamera();
        }
        int fps = 25;
        mCamera.openUVCCamera(CommonParams.PreviewPathChannel.PREVIEW_PATH0,
                Configure.getI2cSpiPathByPlatform(), Configure.getI2cSpeedByPlatform(), fps,
                CommonParams.SpiMode.SPI_MODE3, -1, CommonParams.ProtocolInterface.SPI_INTERFACE,
                CommonParams.PreviewMode.Y16);
        initIrCMD();
        setPreviewSize(cameraWidth, cameraHeight);
        if (mConnectCallback != null) {
            mConnectCallback.onIRCMDCreate(mIrCmd);
        }
    }

    private void initCamera() {
        ConcreateUVCBuilder concreateUVCBuilder = new ConcreateUVCBuilder();
        mCamera = concreateUVCBuilder
                .setUVCType(UVCType.SPI_UVC)
                .build();
        if (mConnectCallback != null && mCamera != null) {
            mConnectCallback.onCameraOpened(mCamera);
        }
    }

    private void initIrCMD() {
        ConcreteIRCMDBuilder concreteIRCMDBuilder = new ConcreteIRCMDBuilder();
        mIrCmd = concreteIRCMDBuilder
                .setIrcmdType(IRCMDType.SPI_IR_256_384)
                .setI2cPath(Configure.getI2cPathByPlatform())
                .setSlaveAddress(Configure.SLAVE_ADDRESS)
                .build();
    }

    private void setPreviewSize(int cameraWidth, int cameraHeight) {
        if (mCamera != null) {
            mCamera.setSPIPreviewSize(cameraWidth, cameraHeight);
        }
    }

    public void startPreview() {
        mCamera.setFrameCallback(mIFrameCallback);
        if (isUseIrISP) {
            initIRISP();
        } else {
            mCamera.onStartPreview();
            setIsFrameReady(true);
        }
    }

    private void initIRISP() {
        mIrCmd.getCurrentVTemperature(curTemp);
        mCamera.setCurVTemp(curTemp[0]);
        FileUtils.copyAssetsFile("isp/isp_H.json", "isp_H.json");
        FileUtils.copyAssetsFile("isp/isp_L.json", "isp_L.json");
        int[] value = new int[1];
        mIrCmd.getPropTPDParams(CommonParams.PropTPDParams.TPD_PROP_GAIN_SEL, value);
    }

    public void stopPreview() {
        if (mIrCmd != null) {
            mIrCmd.stopPreview(CommonParams.PreviewPathChannel.PREVIEW_PATH0);
        }
        if (mCamera != null) {
            mCamera.onStopPreview();
            final UVCCamera camera;
            camera = mCamera;
            mCamera = null;
            SystemClock.sleep(200);
            camera.onDestroyPreview();
        }
    }

    public void onDestroy() {
        if (isUseIrISP) {
            if (mIrCmd != null) {
                // 是否读取nuc信息,首次读取nuc信息,后续存储到文件中下次直接传入不用重新读取
                boolean isReadNuc = true;
                mIrCmd.releaseTemperatureCorrection(0, isReadNuc);
            }
        }
    }
}
