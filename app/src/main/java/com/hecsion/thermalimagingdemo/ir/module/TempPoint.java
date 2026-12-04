package com.hecsion.thermalimagingdemo.ir.module;

import android.graphics.Point;
import android.os.Parcel;
import android.os.Parcelable;

import androidx.annotation.NonNull;

public class TempPoint implements Parcelable {
    public final float temp;
    public final int x;
    public final int y;

    public TempPoint(float temp, int x, int y) {
        this.temp = temp;
        this.x = x;
        this.y = y;
    }

    public TempPoint(float temp, @NonNull Point point) {
        this.temp = temp;
        this.x = point.x;
        this.y = point.y;
    }

    public TempPoint(@NonNull Parcel in) {
        this.temp = in.readFloat();
        this.x = in.readInt();
        this.y = in.readInt();
    }

    public static final Creator<TempPoint> CREATOR = new Creator<TempPoint>() {
        @Override
        public TempPoint createFromParcel(Parcel in) {
            return new TempPoint(in);
        }

        @Override
        public TempPoint[] newArray(int size) {
            return new TempPoint[size];
        }
    };

    @Override
    public int describeContents() {
        return 0;
    }

    @Override
    public void writeToParcel(@NonNull Parcel dest, int flags) {
        dest.writeFloat(this.temp);
        dest.writeInt(this.x);
        dest.writeInt(this.y);
    }
}
