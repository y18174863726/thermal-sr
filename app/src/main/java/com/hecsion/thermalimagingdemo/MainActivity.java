package com.hecsion.thermalimagingdemo;

import android.graphics.ImageFormat;
import android.media.ImageReader;
import android.os.Bundle;
import android.view.Surface;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import com.hecsion.thermalimagingdemo.constant.KVConstant;
import com.hecsion.thermalimagingdemo.databinding.ActivityMainBinding;
import com.hecsion.thermalimagingdemo.ir.IrManager;
import com.hecsion.thermalimagingdemo.ir.support.PseudoColorBean;
import com.hecsion.thermalimagingdemo.util.MMKVUtils;
import com.infisense.iruvc.utils.CommonParams;

public class MainActivity extends AppCompatActivity implements IrManager.IRDataObserver {
    private static final int IMAGE_WIDTH = 192;
    private static final int IMAGE_HEIGHT = 256;
    private static final PseudoColorBean[] pseudoBeans = {
            new PseudoColorBean(R.drawable.add4, CommonParams.PseudoColorType.IRONBOW_MODE, App.getContext().getString(R.string.iron_red)),
            new PseudoColorBean(R.drawable.add1, CommonParams.PseudoColorType.WHITE_HOT_MODE, App.getContext().getString(R.string.white_hot)),
            new PseudoColorBean(R.drawable.add2, CommonParams.PseudoColorType.BLACK_HOT_MODE, App.getContext().getString(R.string.black_hot))
    };
    public static boolean isRunning;
    /** 超分开关：持久化到 MMKV，CameraView 每帧读取 */
    public static volatile boolean srEnabled;
    private static int colorTypeIndex = 0;
    private ActivityMainBinding binding;
    private ImageReader mCameraViewImageReader;
    private ImageReader mTempViewImageReader;

    @NonNull
    public static CommonParams.PseudoColorType getColorType() {
        return pseudoBeans[colorTypeIndex].getPcColor();
    }

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());
        initView();
        initData();
    }

    @Override
    protected void onResume() {
        super.onResume();
        isRunning = true;
    }

    @Override
    protected void onPause() {
        super.onPause();
        isRunning = false;
    }

    private void initView() {
        binding.irTempView.setImageSize(IMAGE_WIDTH, IMAGE_HEIGHT);
        binding.irTempView.setZOrderOnTop(true);
        srEnabled = MMKVUtils.getBool(KVConstant.SR_ENABLED, false);
        updateSrButtonText();
        binding.srToggle.setOnClickListener(v -> {
            srEnabled = !srEnabled;
            MMKVUtils.putBool(KVConstant.SR_ENABLED, srEnabled);
            updateSrButtonText();
        });
        binding.irCameraView.setStatsCallback((fps, inferenceMs, state) ->
                binding.srFpsText.setText(getString(R.string.sr_fps_text,
                        fps, "ON".equals(state) ? inferenceMs : 0f, state)));
    }

    private void updateSrButtonText() {
        binding.srToggle.setText(srEnabled ? R.string.sr_toggle_on : R.string.sr_toggle_off);
    }

    private void initData() {
        mCameraViewImageReader = ImageReader.newInstance(4 * IMAGE_WIDTH, IMAGE_HEIGHT,
                ImageFormat.YV12, 2);
        binding.irCameraView.setImageReader(mCameraViewImageReader);
        mTempViewImageReader = ImageReader.newInstance(4 * IMAGE_WIDTH, IMAGE_HEIGHT,
                ImageFormat.YV12, 2);
        binding.irTempView.setImageReader(mTempViewImageReader);
        IrManager.getInstance().addObserver(this);
    }

    @Override
    public Surface getCameraSurface() {
        return mCameraViewImageReader.getSurface();
    }

    @Override
    public Surface getTempSurface() {
        return mTempViewImageReader.getSurface();
    }

    @Override
    public void onOpen() {
    }

    @Override
    public void onClose() {
    }
}
