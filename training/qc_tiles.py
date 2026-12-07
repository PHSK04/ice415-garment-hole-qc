"""
ตัดภาพ 1280 px เป็นชิ้น 640×640 ซ้อนกัน 20 % (stride 512) สำหรับการทดลอง E7 (tiling แบบ SAHI)

    .venv/bin/python training/qc_tiles.py

- กรอบที่อยู่ในชิ้นอย่างน้อย 50 % ของพื้นที่ → ตัดให้อยู่ในชิ้นแล้วเก็บไว้, น้อยกว่านั้นทิ้ง
- ทำทั้ง train และ val (val ใช้ดูตอนเทรนเท่านั้น; ผลจริงวัดบนภาพเต็มของ test ด้วยการทำนายแบบเลื่อนหน้าต่าง ใน qc_eval.py)

ผล: training/work/qc/dataset_tiles/{images,labels}/{train,val}, data.yaml
"""
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "training" / "work" / "qc" / "dataset"
DST = ROOT / "training" / "work" / "qc" / "dataset_tiles"
T, STRIDE, KEEP = 640, 512, 0.5


def starts(n):
    if n <= T:
        return [0]
    s = list(range(0, n - T, STRIDE))
    return s + [n - T]


def windows(W, H):
    return [(x, y) for y in starts(H) for x in starts(W)]


def main():
    if DST.exists():
        shutil.rmtree(DST)
    stats = {}
    for split in ["train", "val"]:
        (DST / "images" / split).mkdir(parents=True); (DST / "labels" / split).mkdir(parents=True)
        n_img = n_tile = n_box = 0
        for p in sorted((SRC / "images" / split).glob("*.jpg")):
            img = cv2.imread(str(p)); H, W = img.shape[:2]; n_img += 1
            rows = [list(map(float, l.split())) for l in (SRC / "labels" / split / f"{p.stem}.txt").read_text().splitlines() if l.strip()]
            boxes = [(int(c), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H) for c, cx, cy, w, h in rows]
            for x, y in windows(W, H):
                tile = img[y:y + T, x:x + T]
                lines = []
                for c, x0, y0, x1, y1 in boxes:
                    a0 = (x1 - x0) * (y1 - y0)
                    ix0, iy0, ix1, iy1 = max(x0, x), max(y0, y), min(x1, x + T), min(y1, y + T)
                    if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < KEEP * a0:
                        continue
                    lines.append(f"{c} {((ix0 + ix1) / 2 - x) / T:.6f} {((iy0 + iy1) / 2 - y) / T:.6f} {(ix1 - ix0) / T:.6f} {(iy1 - iy0) / T:.6f}")
                name = f"{p.stem}_x{x}_y{y}"
                cv2.imwrite(str(DST / "images" / split / f"{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (DST / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                n_tile += 1; n_box += len(lines)
        stats[split] = (n_img, n_tile, n_box)
    (DST / "data.yaml").write_text(f"path: {DST}\ntrain: images/train\nval: images/val\nnames:\n  0: hole\n  1: stain\n")
    for s, (a, b, c) in stats.items():
        print(f"{s}: ภาพ {a} → ชิ้น {b} (เฉลี่ย {b / a:.1f} ชิ้น/ภาพ), กรอบ {c}")


if __name__ == "__main__":
    main()
