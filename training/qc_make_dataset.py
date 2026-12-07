"""
ขั้นที่ 2 ของชุดข้อมูล QC เสื้อเต็มตัว: แบ่ง train / val / test ตามตัวเสื้อ แล้ว export เป็น YOLO

    .venv/bin/python training/qc_group.py         # ก่อน (ได้ groups.json)
    .venv/bin/python training/qc_make_dataset.py

- ต้นทาง: stain-hole-garment-bbox v3 (Roboflow, CC BY 4.0) ภาพเต็ม 5184×3456 / 4032×3024, ป้ายเป็น polygon → แปลงเป็นกรอบ
- คลาส: 0 hole, 1 stain
- แบ่งตามกลุ่มเสื้อ (ไม่มีเสื้อตัวไหนอยู่ 2 ชุด) เป้า 65 / 15 / 20 % ของภาพ
  โดยคุมสัดส่วน 4 กลุ่มย่อยให้ใกล้กันทุกชุด: (มีรู / ไม่มีรู) × (ฉากเขียว / หุ่น)
- ภาพย่อเหลือด้านยาว 1280 px (พอสำหรับเทรนที่ 640 และ 1280) ภาพเต็มยังอยู่ที่ต้นทาง

ผล: training/work/qc/dataset/{images,labels}/{train,val,test}, data.yaml, split.json, split.md
"""
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "training" / "work" / "datasets" / "stain-hole-garment-bbox-v3"
QC = ROOT / "training" / "work" / "qc"
DST = QC / "dataset"
LONG = 1280
TARGET = {"train": 0.65, "val": 0.15, "test": 0.20}
SEED = 0


def find_src(name):
    for split in ["train", "valid", "test"]:
        p = SRC / split / "images" / name
        if p.exists():
            return p, SRC / split / "labels" / (p.stem + ".txt")
    raise FileNotFoundError(name)


def read_boxes(lab):
    """polygon / box (ค่า 0–1) → [(cls, x0, y0, x1, y1)] ค่า 0–1"""
    out = []
    if not lab.exists():
        return out
    for line in lab.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        c, xy = int(v[0]), np.array(v[1:], float)
        if len(xy) == 4:
            cx, cy, w, h = xy; x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            x0, x1, y0, y1 = xy[0::2].min(), xy[0::2].max(), xy[1::2].min(), xy[1::2].max()
        out.append((c, *np.clip([x0, y0, x1, y1], 0, 1)))
    return out


def is_green(img):
    hsv = cv2.cvtColor(cv2.resize(img, (160, 120)), cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)).mean()) > 0.25


def main():
    G = json.load(open(QC / "groups.json"))["groups"]
    info = {}
    for g, names in G.items():
        for nm in names:
            p, lab = find_src(nm)
            img = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_8)
            bx = read_boxes(lab)
            info[nm] = dict(group=g, src=str(p), lab=str(lab), boxes=bx, green=is_green(img),
                            holes=sum(b[0] == 0 for b in bx), stains=sum(b[0] == 1 for b in bx))

    # แบ่งกลุ่มเสื้อ: กลุ่มใหญ่ก่อน, ใส่ชุดที่ "ขาด" มากที่สุดเทียบกับเป้า (คิดแยก 4 กลุ่มย่อย)
    def strata(nm):
        d = info[nm]; return (d["holes"] > 0) * 2 + d["green"]
    total = np.zeros(4)
    for nm in info:
        total[strata(nm)] += 1
    have = {s: np.zeros(4) for s in TARGET}
    rng = random.Random(SEED)
    order = list(G.items()); rng.shuffle(order); order.sort(key=lambda kv: -len(kv[1]))
    assign = {}
    for g, names in order:
        v = np.zeros(4)
        for nm in names:
            v[strata(nm)] += 1
        best = min(TARGET, key=lambda s: (((have[s] + v) / np.maximum(1, total * TARGET[s])) - 1).clip(0).sum() * 10
                   + ((have[s] + v).sum() / (total.sum() * TARGET[s])))
        have[best] += v; assign[g] = best

    if DST.exists():
        shutil.rmtree(DST)
    for s in TARGET:
        (DST / "images" / s).mkdir(parents=True); (DST / "labels" / s).mkdir(parents=True)
    rows = []
    for nm, d in sorted(info.items()):
        s = assign[d["group"]]
        img = cv2.imread(d["src"]); H, W = img.shape[:2]; k = LONG / max(H, W)
        img = cv2.resize(img, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
        stem = Path(nm).stem.split(".rf.")[0]
        cv2.imwrite(str(DST / "images" / s / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(DST / "labels" / s / f"{stem}.txt", "w") as f:
            for c, x0, y0, x1, y1 in d["boxes"]:
                f.write(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
        sz = [float(np.sqrt((b[3] - b[1]) * W * (b[4] - b[2]) * H)) for b in d["boxes"] if b[0] == 0]
        rows.append(dict(file=stem, split=s, group=d["group"], green=d["green"], holes=d["holes"], stains=d["stains"],
                         orig_w=W, orig_h=H, hole_px_full=sz, src=str(Path(d["src"]).relative_to(ROOT))))
    (DST / "data.yaml").write_text(f"path: {DST}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: hole\n  1: stain\n")
    json.dump(rows, open(QC / "split.json", "w"), ensure_ascii=False, indent=0)

    L = ["| ชุด | เสื้อ (ตัว) | ภาพ | ภาพมีรู | ภาพไม่มีรู | ฉากเขียว / หุ่น | กรอบรู | กรอบคราบ | รู 1 / 2 / 3+ ต่อภาพ |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in TARGET:
        R = [r for r in rows if r["split"] == s]
        h = [r["holes"] for r in R]
        L.append(f"| {s} | {len({r['group'] for r in R})} | {len(R)} | {sum(x > 0 for x in h)} | {sum(x == 0 for x in h)} | "
                 f"{sum(r['green'] for r in R)} / {sum(not r['green'] for r in R)} | {sum(h)} | {sum(r['stains'] for r in R)} | "
                 f"{sum(x == 1 for x in h)} / {sum(x == 2 for x in h)} / {sum(x >= 3 for x in h)} |")
    allsz = np.array([v for r in rows for v in r["hole_px_full"]])
    L += ["", f"ขนาดรู √(w·h) ที่ภาพเต็ม: p10 {np.percentile(allsz, 10):.0f} · p50 {np.percentile(allsz, 50):.0f} · p90 {np.percentile(allsz, 90):.0f} px",
          f"แบ่งตามตัวเสื้อ: เสื้อแต่ละตัวอยู่ชุดเดียว (ตรวจ: {len({r['group'] for r in rows})} กลุ่ม, ไม่มีกลุ่มไหนอยู่เกิน 1 ชุด = "
          f"{all(len({r['split'] for r in rows if r['group'] == g}) == 1 for g in {r['group'] for r in rows})})"]
    (QC / "split.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
