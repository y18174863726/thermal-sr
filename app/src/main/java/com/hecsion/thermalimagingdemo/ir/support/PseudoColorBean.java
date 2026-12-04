package com.hecsion.thermalimagingdemo.ir.support;

import android.graphics.Bitmap;

import androidx.annotation.DrawableRes;

import com.infisense.iruvc.utils.CommonParams;

public class PseudoColorBean {
    private CommonParams.PseudoColorType pcColor;
    private @DrawableRes int img;

    public Bitmap getBitmap() {
        return bitmap;
    }

    public void setBitmap(Bitmap bitmap) {
        this.bitmap = bitmap;
    }

    private Bitmap bitmap;

    public PseudoColorBean(CommonParams.PseudoColorType pcColor, String titleName) {
        this.pcColor = pcColor;
        this.titleName = titleName;
    }

    public PseudoColorBean(@DrawableRes int img, CommonParams.PseudoColorType pcColor, String titleName) {
        this.img = img;
        this.pcColor = pcColor;
        this.titleName = titleName;
    }

    public CommonParams.PseudoColorType getPcColor() {
        return pcColor;
    }

    public void setPcColor(CommonParams.PseudoColorType pcColor) {
        this.pcColor = pcColor;
    }

    public String getTitleName() {
        return titleName;
    }

    public void setTitleName(String titleName) {
        this.titleName = titleName;
    }

    private String titleName;

    @DrawableRes
    public int getImg() {
        return img;
    }

    public void setImg(int img) {
        this.img = img;
    }
}
