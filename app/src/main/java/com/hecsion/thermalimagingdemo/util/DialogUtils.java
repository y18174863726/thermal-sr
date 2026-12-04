package com.hecsion.thermalimagingdemo.util;

import android.app.Dialog;
import android.view.LayoutInflater;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.StringRes;
import androidx.appcompat.app.AlertDialog;
import androidx.fragment.app.FragmentActivity;
import androidx.lifecycle.DefaultLifecycleObserver;
import androidx.lifecycle.LifecycleOwner;

import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.hecsion.thermalimagingdemo.databinding.ProgressDialogBinding;

import java.lang.ref.WeakReference;
import java.util.Optional;

public final class DialogUtils {
    private static @Nullable ProgressDialogBinding binding;
    private static AlertDialog progressDlg;

    public static void showProgressDialog(@NonNull FragmentActivity mActivity, @StringRes int redId) {
        final MaterialAlertDialogBuilder builder = new MaterialAlertDialogBuilder(mActivity);
        binding = ProgressDialogBinding.inflate(LayoutInflater.from(mActivity));
        binding.hintTv.setText(redId);
        builder.setView(binding.getRoot());
        builder.setCancelable(false);
        progressDlg = builder.create();
        mActivity.getLifecycle().addObserver(new DialogObserver(progressDlg));
        progressDlg.show();
    }

    public static void dismissProgressDialog() {
        if (progressDlg != null) {
            progressDlg.dismiss();
            progressDlg = null;
        }
    }

    private static class DialogObserver implements DefaultLifecycleObserver {
        private final WeakReference<Dialog> ref;

        public DialogObserver(Dialog dialog) {
            this.ref = new WeakReference<>(dialog);
        }

        @Override
        public void onDestroy(@NonNull LifecycleOwner owner) {
            Optional.ofNullable(ref.get()).ifPresent(Dialog::dismiss);
            owner.getLifecycle().removeObserver(this);
        }
    }
}
