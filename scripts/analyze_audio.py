"""录制音频体检：定位「提示音过大/爆破、人声过小」的量化证据。

用法：python analyze_audio.py <ME02W000001.aac 或 .mp4>
输出：
  1. 整体响度（RMS/LUFS 近似）、真峰值、削波（clipping）占比
  2. 按响度自动分段：找出响亮段（提示音）与安静段（人声）的各自电平
  3. 响亮段的削波/饱和证据（连续满幅样本 run-length）
  4. 人声频段（300-3400Hz）能量占比，判断人声是否被压低
"""
import sys

import numpy as np


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "ME02W000001.aac"
    try:
        import soundfile as sf
        data, sr = sf.read(path, always_2d=True)
    except Exception:
        import subprocess, tempfile, os
        # 无 soundfile/ffmpeg-python 时用 ffmpeg 转 wav 再读
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", "16000", tmp],
                       check=True, capture_output=True)
        import wave
        with wave.open(tmp, "rb") as w:
            sr = w.getframerate()
            data = np.frombuffer(w.readframes(w.getnframes()),
                                 dtype=np.int16).astype(np.float32) / 32768
            data = data.reshape(-1, 1)
        os.unlink(tmp)

    x = data.mean(axis=1)
    n = len(x)
    dur = n / sr
    print(f"时长 {dur:.1f}s  采样率 {sr}")

    # ---- 1. 整体电平与削波 ----
    win = int(sr * 0.05)  # 50ms 窗
    rms = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, "valid"))
    dbfs = 20 * np.log10(np.maximum(rms, 1e-9))
    peak = np.abs(x).max()
    clip = np.mean(np.abs(x) >= 0.999)
    print(f"峰值 {peak:.3f} ({20*np.log10(peak+1e-9):+.1f} dBFS) | "
          f"RMS中位 {np.median(dbfs):+.1f} dBFS | ≥0.999 满幅样本占比 {clip*100:.3f}%")

    # 连续满幅 run（爆破音的直接证据）
    saturated = np.abs(x) >= 0.99
    runs = []
    cur = 0
    for s in saturated:
        cur = cur + 1 if s else 0
        if s and cur > 1 and (cur - 1) in ():
            pass
        runs.append(cur) if False else None
    # 重算：收集每段连续 True 的长度
    runs, cur = [], 0
    for s in np.append(saturated, False):
        if s:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    long_runs = [r for r in runs if r > sr * 0.002]
    print(f"连续满幅>2ms 的片段数 {len(long_runs)}，最长 {max(long_runs)/sr*1000:.1f}ms"
          if long_runs else "无明显连续满幅段（爆破音可能来自编码后失真或啸叫）")

    # ---- 2. 响亮段 vs 安静段 ----
    loud = dbfs > np.percentile(dbfs, 85)
    quiet = dbfs < np.percentile(dbfs, 40)
    print(f"响亮段(提示音?) 中位电平 {np.median(dbfs[loud]):+.1f} dBFS，"
          f"累计 {loud.sum()*0.05:.1f}s")
    print(f"安静段(人声底?) 中位电平 {np.median(dbfs[quiet]):+.1f} dBFS，"
          f"累计 {quiet.sum()*0.05:.1f}s")
    print(f"响亮/安静电平差 {np.median(dbfs[loud])-np.median(dbfs[quiet]):.1f} dB"
          "（>25dB 说明混音失衡：内部提示音直灌满幅、麦克风电平不足）")

    # ---- 3. 人声频段能量 ----
    seg = x[:sr * min(30, int(dur))]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1 / sr)
    band = (freqs >= 300) & (freqs <= 3400)
    voice_ratio = spec[band].sum() / (spec.sum() + 1e-12)
    print(f"前{min(30,int(dur))}s 语音频段(300-3400Hz)能量占比 {voice_ratio*100:.1f}%")

    # ---- 4. 逐 10 秒响度曲线（人工核对提示音位置）----
    step = sr * 10
    levels = [20 * np.log10(np.sqrt(np.mean(x[i:i+step] ** 2)) + 1e-9)
              for i in range(0, n, step)]
    print("每10s RMS(dBFS):", " ".join(f"{v:.0f}" for v in levels))


if __name__ == "__main__":
    main()
