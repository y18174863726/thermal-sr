package com.hecsion.thermalimagingdemo.ir.util;

import android.os.SystemClock;

import androidx.annotation.WorkerThread;

import com.google.common.io.Files;
import com.hecsion.thermalimagingdemo.constant.KVConstant;
import com.hecsion.thermalimagingdemo.util.MMKVUtils;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;

import timber.log.Timber;

public class GPIOUtils {
    private static final String TAG = "GPIOUtils";
    private static final String ROOT_PATH = "/sys/devices/platform/11010000.spi1/spi_master/spi1/spi1.0/";
    private static final AtomicBoolean mIsPowerUp = new AtomicBoolean(false);
    private static final String PROTOCOL_TYPE = "SPI_MTK";

    private synchronized static void powerControl(String fileName, int command) {
        String path = ROOT_PATH + fileName;
        try (FileWriter writer = new FileWriter(path)) {
            Timber.tag("powerControl").i("power_control: " + path + " : " + command);
            writer.write(Integer.toString(command));
            writer.write("\n");
        } catch (IOException ignored) {
        }
    }

    /**
     * 上电
     */
    public synchronized static void powerUpControl() {
        powerControl("tiny1c_power_onoff", 1);
        Timber.tag(TAG).d("powerUpControl begin->%s", PROTOCOL_TYPE);
        SystemClock.sleep(1000);
        mIsPowerUp.set(true);
        MMKVUtils.putBool(KVConstant.IR_POWER_ON, true);
        Timber.tag(TAG).d("powerUpControl end->%s", PROTOCOL_TYPE);
    }

    /**
     * 下电
     */
    @WorkerThread
    public synchronized static void powerDownControl() {
        Timber.tag(TAG).d("powerDownControl begin->%s", PROTOCOL_TYPE);
        powerControl("tiny1c_power_onoff", 0);
        mIsPowerUp.set(false);
        MMKVUtils.putBool(KVConstant.IR_POWER_ON, false);
        Timber.tag(TAG).d("powerDownControl end->%s", PROTOCOL_TYPE);
    }

    public static boolean isPowerUp() {
        return mIsPowerUp.get();
    }

    public synchronized static boolean isRealPowerUp() {
        Timber.tag(TAG).d("isRealPowerUp begin->%s", PROTOCOL_TYPE);
        if ("SPI_COOSEA".equals(PROTOCOL_TYPE)) {
            int value1 = readValueFromFile("ttm_enable1");
            int value6 = readValueFromFile("ttm_rst");
            if (value1 == 1 && value6 == 1) {
                Timber.tag(TAG).d("isRealPowerUp end true->%s", PROTOCOL_TYPE);
                return true;
            }
        }
        Timber.tag(TAG).d("isRealPowerUp end false->%s", PROTOCOL_TYPE);
        return false;
    }


    private synchronized static int readValueFromFile(String fileName) {
        File dstFile = new File(ROOT_PATH, fileName);
        if (!dstFile.exists()) {
            return -1;
        }
        StringBuilder sb = new StringBuilder();
        int value = -1;

        try {
            for (String line : Files.readLines(dstFile, StandardCharsets.UTF_8)) {
                sb.append(line);
            }
            int length = sb.length();
            if (length > 0) {
                char code = sb.charAt(length - 1);
                if (code == '1') {
                    value = 1;
                } else if (code == '0') {
                    value = 0;
                }
            }
        } catch (IOException ignored) {
        }

        return value;
    }
}
