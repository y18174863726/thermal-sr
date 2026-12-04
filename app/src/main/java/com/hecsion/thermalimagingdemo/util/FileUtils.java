package com.hecsion.thermalimagingdemo.util;

import com.google.common.io.FileWriteMode;
import com.google.common.io.Files;
import com.hecsion.thermalimagingdemo.App;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;

import timber.log.Timber;

public final class FileUtils {

    public static void copyAssetsFile(String srcFileName, String dstFileName) {
        File dstFile = new File(App.getContext().getFilesDir(), dstFileName);
        if (dstFile.exists()) return;
        try {
            Files.touch(dstFile);
            InputStream inputStream = App.getContext().getAssets().open(srcFileName);
            Files.asByteSink(dstFile, FileWriteMode.APPEND).writeFrom(inputStream);
            inputStream.close();
        } catch (IOException ignored) {
            if (dstFile.exists()) {
                if (dstFile.delete()) {
                    Timber.d("Unable to delete %s", dstFile);
                }
            }
        }
    }
}
