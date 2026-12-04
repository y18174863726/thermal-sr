"""从 LLVIP.zip 抽取红外图片并按场景号重组到 data/raw/LLVIP/<场景>/。

LLVIP 文件名形如 190001.jpg：前两位是场景号（视频序列），同一场景的帧
在时间上强相关，按场景目录存放供 split_by_sequence 做防泄漏划分。

用法（任意 Python3，无第三方依赖）：
    python prep_llvip.py <LLVIP.zip路径> <输出根目录>
"""
import os
import sys
import zipfile


def main():
    zip_path = sys.argv[1] if len(sys.argv) > 1 else "LLVIP/LLVIP.zip"
    out_root = sys.argv[2] if len(sys.argv) > 2 else "raw/LLVIP"
    os.makedirs(out_root, exist_ok=True)

    n = 0
    scenes = set()
    with zipfile.ZipFile(zip_path) as zf:
        names = [x for x in zf.namelist()
                 if x.startswith("LLVIP/infrared/") and x.lower().endswith(".jpg")]
        print(f"infrared entries: {len(names)}")
        for name in names:
            fname = os.path.basename(name)
            scene = fname[:2]
            if not scene.isdigit():
                continue
            dst_dir = os.path.join(out_root, scene)
            os.makedirs(dst_dir, exist_ok=True)
            with zf.open(name) as src, \
                    open(os.path.join(dst_dir, fname), "wb") as dst:
                dst.write(src.read())
            scenes.add(scene)
            n += 1
            if n % 2000 == 0:
                print(f"  {n} done", flush=True)
    print(f"extracted {n} images into {len(scenes)} scenes: {sorted(scenes)}")


if __name__ == "__main__":
    main()
