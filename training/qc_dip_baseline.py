"""
Baseline แบบ DIP ล้วน (ไม่มีการเรียนรู้) สำหรับ QC เสื้อเต็มตัว · ใช้ภาพ 1280 px เหมือนโมเดล

    .venv/bin/python training/qc_dip_baseline.py

1. แยกตัวเสื้อ M:  ฉากเขียว → ไม่ใช่สีเขียวใน HSV (35 < H < 90, S > 60) แล้วเติมรูใน silhouette + กัดขอบ (erode)
                   หุ่น → ใช้กรอบกลางภาพ (ลำตัว) เพราะพื้นหลังไม่ใช่สีเดียว
2. ความต่างเฉพาะที่:  D = |G_σ * L − median_k(L)|   (L = ช่อง L ของ Lab)
3. threshold:        B = D > μ_D + k·σ_D   (μ, σ คิดเฉพาะใน M)
4. morphology:       opening 3×3 → closing 5×5
5. connected components (8 ทิศ) พื้นที่ ≥ A_MIN → กรอบ, คะแนน = 1 − exp(−(mean D − T)/T)
ค่า k, ขนาด median เลือกจาก val (F1 ของกรอบรูสูงสุด) แล้ววัด test ครั้งเดียว

ผล: training/work/qc/eval/preds_DIP_{val,test}.pkl (รูปแบบเดียวกับโมเดล) → qc_eval.py วัดต่อ
"""
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402

A_MIN = 40
GRID_K = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
GRID_MED = [31, 51, 75, 101]


def garment_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    H, W = green.shape
    if green.mean() > 0.25:
        m = (~green).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 1:
            m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        ff = m.copy(); cv2.floodFill(ff, None, (0, 0), 1); m = m | (1 - ff)        # เติมรูใน silhouette
    else:
        m = np.zeros((H, W), np.uint8); m[int(.25 * H):int(.80 * H), int(.28 * W):int(.72 * W)] = 1
    return cv2.erode(m, np.ones((15, 15), np.uint8)).astype(bool)


def detect(img, k, med):
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    M = garment_mask(img)
    D = np.abs(cv2.GaussianBlur(L, (0, 0), 1.0).astype(np.float32) - cv2.medianBlur(L, med).astype(np.float32))
    v = D[M]; T = float(v.mean() + k * v.std())
    B = ((D > T) & M).astype(np.uint8)
    B = cv2.morphologyEx(B, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    B = cv2.morphologyEx(B, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(B, 8)
    bx, sc = [], []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < A_MIN:
            continue
        md = float(D[lab == i].mean())
        bx.append([x, y, x + w, y + h]); sc.append(1 - np.exp(-(md - T) / max(T, 1e-6)))
    b = np.array(bx, float).reshape(-1, 4); s = np.clip(np.array(sc, float), 0.001, 1)
    o = np.argsort(-s)[:300]
    return b[o], s[o], np.zeros(len(o), int)


def run(split, k, med):
    out, times = {}, []
    for p in sorted((Q.DS / "images" / split).glob("*.jpg")):
        img = cv2.imread(str(p)); t0 = time.perf_counter()
        b, s, c = detect(img, k, med); times.append(time.perf_counter() - t0)
        out[p.stem] = (img.shape[:2], b, s, c)
    return {"preds": out, "ms": float(np.median(times) * 1000)}


def main():
    best = None
    for med in GRID_MED:
        for k in GRID_K:
            pv = run("val", k, med)
            th, f1 = Q.pick_threshold(Q.per_image(pv["preds"], "val"))
            print(f"median {med} · k {k}: val F1 {f1:.3f} (τ {th:.2f})", flush=True)
            if best is None or f1 > best[0]:
                best = (f1, k, med, pv)
    f1, k, med, pv = best
    Q.EV.mkdir(parents=True, exist_ok=True)
    print(f"เลือก median {med}, k {k} (val F1 {f1:.3f})")
    pv["params"] = dict(k=k, median=med, a_min=A_MIN)
    pt = run("test", k, med); pt["params"] = pv["params"]
    (Q.EV / "preds_DIP_val.pkl").write_bytes(pickle.dumps(pv)); (Q.EV / "preds_DIP_test.pkl").write_bytes(pickle.dumps(pt))


if __name__ == "__main__":
    main()
