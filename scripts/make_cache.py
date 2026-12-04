"""把 LLVIP 原图统一成 480x640 灰度 PNG 缓存（保留 <场景>/ 结构）。

训练时直接读缓存：跳过 1280x1024 JPEG 解码与缩放，单 epoch 快数倍。
用法：python make_cache.py <raw根目录> <cache根目录> [limit_per_scene]
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dataset import build_index, load_hr, HR_W, HR_H  # noqa: E402


def main():
    src_root = sys.argv[1] if len(sys.argv) > 1 else "../data/raw"
    dst_root = sys.argv[2] if len(sys.argv) > 2 else "../data/cache"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    entries = build_index(src_root)
    print(f"source images: {len(entries)}")
    n = 0
    for entry in entries:
        rel_scene = os.path.relpath(os.path.dirname(entry.path), src_root)
        dst = os.path.join(dst_root, rel_scene,
                           os.path.splitext(os.path.basename(entry.path))[0] + ".png")
        if os.path.exists(dst):
            n += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        hr = load_hr(entry.path)
        cv2.imwrite(dst, hr)
        n += 1
        if n % 1000 == 0:
            print(f"  {n} done", flush=True)
    print(f"cache ready: {n} pngs -> {dst_root}")


if __name__ == "__main__":
    main()
