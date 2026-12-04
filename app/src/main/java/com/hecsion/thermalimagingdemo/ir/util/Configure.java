package com.hecsion.thermalimagingdemo.ir.util;

import timber.log.Timber;

/**
 * 需要根据不同的平台区分不同的设备节点
 */
public final class Configure {

    private static final String TAG = "Configure";
    public final static int SLAVE_ADDRESS = 0x3C;
    private static final String protocolType = "SPI_MTK";

    /**
     * 根据不同的平台获取不同的配置
     */
    public static String getI2cPathByPlatform() {
        String value = "";
        if ("SPI_MTK".equals(protocolType)) {
            /* change dev address:(i2c-1 -> i2c-2)*/
            value = "/dev/i2c-2";
        } else if ("SPI_RTK3399".equals(protocolType)) {
            value = "/dev/i2c-5";
        } else if ("SPI_AOYOU".equals(protocolType)) {
            value = "/dev/i2c-7";
        } else if ("SPI_COOSEA".equals(protocolType)) {
            value = "/dev/i2c-9";
        }
        Timber.tag(TAG).d("getI2cPathByPlatform->protocolType=" + protocolType + " value=" + value);
        return value;
    }

    /**
     * 根据不同的平台获取不同的配置
     */
    public static int getI2cSpeedByPlatform() {
        int value = 0;
        if ("SPI_MTK".equals(protocolType)) {
            value = 20000000;
        } else if ("SPI_RTK3399".equals(protocolType)) {
            value = 48000000;
        } else if ("SPI_AOYOU".equals(protocolType)) {
            value = 27000000;
        } else if ("SPI_COOSEA".equals(protocolType)) {
            value = 18000000;
        }
        Timber.tag(TAG).d("getI2cSpeedByPlatform->protocolType=" + protocolType + " value=" + value);
        return value;
    }

    /**
     * 根据不同的平台获取不同的配置
     */
    public static String getI2cSpiPathByPlatform() {
        String value = "";
        if ("SPI_MTK".equals(protocolType)) {
            // spidev1.0
            value = "/dev/spidev1.0";
        } else if ("SPI_RTK3399".equals(protocolType)) {
            value = "/dev/spidev32766.0";
        } else if ("SPI_AOYOU".equals(protocolType)) {
            value = "/dev/spidev32766";
        } else if ("SPI_COOSEA".equals(protocolType)) {
            value = "/dev/spidev3.0";
        }
        Timber.tag(TAG).d("getI2cSpiPathByPlatform->protocolType=" + protocolType + " value=" + value);
        return value;
    }

}
