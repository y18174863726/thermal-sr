package com.hecsion.thermalimagingdemo.ir.entity;

import android.content.Context;
import android.os.Parcel;
import android.os.Parcelable;

import androidx.annotation.Keep;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.fasterxml.jackson.annotation.JsonIgnore;

import org.jetbrains.annotations.Contract;

import java.util.Objects;
import java.util.concurrent.TimeUnit;

/** 一个包含了时间{@link TimeSlot#time} 与 单位{@link TimeSlot#unit} 的工具实体类 */
@Keep @SuppressWarnings("unused")
public class TimeSlot implements Parcelable {
    private long time;
    private TimeUnit unit;

    // region Getters Setters and Constructors
    public TimeSlot() {
        this.time = 0L;
        unit = TimeUnit.MILLISECONDS;
    }

    public TimeSlot(long time, TimeUnit unit) {
        this.time = time;
        this.unit = unit;
    }

    public long getTime() {
        return time;
    }

    public TimeUnit getUnit() {
        return unit;
    }

    public void setTime(long time) {
        this.time = time;
    }

    public void setUnit(TimeUnit unit) {
        this.unit = unit;
    }
    // endregion

    @Override
    public boolean equals(@Nullable Object obj) {
        if (obj == null) return false;
        if (obj == this) return true;
        if (!(obj instanceof TimeSlot)) return false;
        return time == ((TimeSlot) obj).time && unit == ((TimeSlot) obj).unit;
    }

    @Override
    public int hashCode() {
        return Objects.hash(time, unit);
    }

    // region other interface
    /** @see TimeUnit#toMillis(long)  */
    @JsonIgnore
    public long toMillisecond() {
        return unit.toMillis(time);
    }

    /** @see TimeUnit#toSeconds(long)  */
    @JsonIgnore
    public long toSecond() {
        return unit.toSeconds(time);
    }

    /** @see TimeUnit#toMinutes(long)  */
    @JsonIgnore
    public long toMinutes() {
        return unit.toMinutes(time);
    }

    /** @see TimeUnit#toHours(long)  */
    @JsonIgnore
    public long toHour() {
        return unit.toHours(time);
    }

    /** @see TimeUnit#toDays(long)  */
    @JsonIgnore
    public long toDay() {
        return unit.toDays(time);
    }

    /** @see TimeUnit#toMicros(long)  */
    @JsonIgnore
    public long toMicros() {
        return unit.toMicros(time);
    }

    @NonNull
    @Override
    public String toString() {
        return "TimeSlot {\n\ttime: " + time + ",\n\tunit: " + unit + "\n}";
    }

    /**
     * 将当前对象转为显示文本（目前仅支持 秒，分，时，天）。如：
     * <code>
     * <pre>
     *     new TimeSlot(50L, TimeUnit.SECONDS)  ->  50 秒 / 50 seconds
     *     new TimeSlot(10000L, TimeUnit.MINUTES)  ->  100000 分 / 100000 minutes
     * </pre>
     * </code>
     */
    @NonNull
    public String toDisplayString(@NonNull Context context) {
        StringBuilder sb = new StringBuilder();
        sb.append(time).append(' ');
        switch (unit) {
            case SECONDS:
                sb.append("s");
                break;
            case MINUTES:
                sb.append("m");
                break;
            case HOURS:
                sb.append("h");
                break;
            case DAYS:
                sb.append("d");
                break;
            default:
                sb.append(unit);
        }
        return sb.toString();
    }

    // endregion

    // region Parcelable implements
    protected TimeSlot(@NonNull Parcel in) {
        time = in.readLong();
        int index = in.readInt();
        unit = TimeUnit.values()[index];
    }

    public static final Creator<TimeSlot> CREATOR = new Creator<>() {
        @NonNull
        @Contract("_ -> new")
        @Override
        public TimeSlot createFromParcel(Parcel in) {
            return new TimeSlot(in);
        }

        @NonNull
        @Contract(value = "_ -> new", pure = true)
        @Override
        public TimeSlot[] newArray(int size) {
            return new TimeSlot[size];
        }
    };

    @Override @JsonIgnore
    public int describeContents() {
        return 0;
    }

    @Override
    public void writeToParcel(@NonNull Parcel dest, int flags) {
        dest.writeLong(time);
        dest.writeInt(unit.ordinal());
    }
    // endregion
}
