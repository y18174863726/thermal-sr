package com.hecsion.thermalimagingdemo.util;

import com.google.common.base.Strings;
import com.tencent.mmkv.MMKV;

public final class MMKVUtils {
    private final MMKV mmkv = MMKV.mmkvWithID("ID", MMKV.MULTI_PROCESS_MODE);

    public static MMKVUtils getInstance() {
        return Holder.INSTANCE;
    }

    private static class Holder {
        private static final MMKVUtils INSTANCE = new MMKVUtils();
    }

    public static int getInt(String key, int defaultValue) {
        if (Strings.isNullOrEmpty(key)) {
            throw new IllegalArgumentException();
        }
        return getInstance().mmkv.decodeInt(key, defaultValue);
    }

    public static int getInt(String key) {
        return getInt(key, 0);
    }

    public static void putInt(String key, int val) {
        if (Strings.isNullOrEmpty(key)) {
            throw new IllegalArgumentException();
        }
        getInstance().mmkv.encode(key, val);
    }

    public static boolean getBool(String key, boolean defaultValue) {
        if (Strings.isNullOrEmpty(key)) {
            throw new IllegalArgumentException();
        }
        return getInstance().mmkv.decodeBool(key, defaultValue);
    }

    public static boolean getBool(String key) {
        return getBool(key, false);
    }

    public static void putBool(String key, boolean val) {
        getInstance().mmkv.encode(key, val);
    }
}
