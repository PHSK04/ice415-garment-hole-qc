"""
ขั้นที่ 1 ของชุดข้อมูล QC เสื้อเต็มตัว: หาว่าภาพไหนเป็นเสื้อตัวเดียวกัน (เพื่อแบ่ง train/val/test ตามตัวเสื้อ)

    .venv/bin/python training/qc_group.py

- ภาพซ้ำเป๊ะ (เช่น IMG_0401 กับ IMG_0401-2) → เก็บไว้ภาพเดียว
- จับคู่ทุกคู่ภาพด้วย ORB + RANSAC (homography) นับ inlier; คู่ที่ inlier ≥ MIN_INL = เสื้อตัวเดียวกัน
  (56,503 จาก 60,378 คู่มี inlier < 5, 259 คู่ ≥ 100 → แยกกันชัด)
- เลขไฟล์ใช้ไม่ได้: เสื้อ Mickey คือ IMG_4104 กับ 4626–4631 (ถ่ายคนละรอบ)
- ด้านหน้า/ด้านหลังของเสื้อตัวเดียวกัน ORB จับไม่ได้ → ตรวจด้วยตาจากคู่ที่สี Lab ใกล้กัน (training/work/qc/eye_check.json)
  คู่ที่ไม่แน่ใจ = รวมไว้ก่อน (รวมเกินปลอดภัยกว่า: ไม่มีเสื้อตัวไหนอยู่ทั้ง train และ test)
- รอบ 2 (eye_check2.json): เสื้อตัวเดียวกันถูกถ่ายซ้ำคนละรอบ (เพิ่มรู/คราบ หรือถ่ายด้านหลัง) เลขไฟล์ห่างกันได้ถึง ~900
  → ตรวจทุกกลุ่มกับ 6 กลุ่มที่สีใกล้ที่สุด ไม่จำกัดเลขไฟล์; รวม 26 ชุดที่ข้าม split + 5 ชุดที่ไม่แน่ใจ

ผล: training/work/qc/groups.json
"""
import itertools
import json
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "training" / "work" / "datasets" / "stain-hole-garment-bbox-v3"
OUT = ROOT / "training" / "work" / "qc"
MIN_INL = 25          # inlier ขั้นต่ำ (ช่วง 25–60 มีแค่ 68 คู่ จาก 60,378 คู่)
EYE = OUT / "eye_check.json"
EYE2 = OUT / "eye_check2.json"


def images():
    out = []
    for split in ["train", "valid", "test"]:
        for p in sorted((SRC / split / "images").glob("*")):
            out.append(p)
    return out


def stem_key(p):
    return p.name.split(".rf.")[0].replace("_JPG", "").replace("_jpg", "")


def small(p, side=640):
    a = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4)
    s = side / max(a.shape[:2])
    return cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def garment_hist(a):
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    m = (~green).astype(np.uint8)
    h = cv2.calcHist([hsv], [0, 1], m, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(h, None).flatten()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ps = images()
    print(f"ไฟล์ทั้งหมด {len(ps)}", flush=True)
    cache = OUT / "orb_cache.pkl"
    if cache.exists():
        C = pickle.loads(cache.read_bytes())
    else:
        orb = cv2.ORB_create(1200)
        C = {"names": [p.name for p in ps], "kp": [], "des": [], "hist": [], "thumb": []}
        for i, p in enumerate(ps):
            a = small(p)
            k, d = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
            C["kp"].append(np.float32([x.pt for x in k])); C["des"].append(d)
            C["hist"].append(garment_hist(a)); C["thumb"].append(cv2.resize(a, None, fx=0.25, fy=0.25))
            if (i + 1) % 50 == 0:
                print(f"  ORB {i + 1}/{len(ps)}", flush=True)
        n = len(ps); inl = np.zeros((n, n), np.int32)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        for i, j in itertools.combinations(range(n), 2):
            d1, d2 = C["des"][i], C["des"][j]
            if d1 is None or d2 is None or len(d1) < 10 or len(d2) < 10:
                continue
            m = [x for x, y in (q for q in bf.knnMatch(d1, d2, k=2) if len(q) == 2) if x.distance < 0.75 * y.distance]
            if len(m) < 10:
                continue
            A = C["kp"][i][[x.queryIdx for x in m]]; B = C["kp"][j][[x.trainIdx for x in m]]
            H, mask = cv2.findHomography(A, B, cv2.RANSAC, 5.0)
            inl[i, j] = inl[j, i] = int(mask.sum()) if mask is not None else 0
            if j == n - 1 and (i + 1) % 25 == 0:
                print(f"  จับคู่ {i + 1}/{n}", flush=True)
        C["inl"] = inl
        cache.write_bytes(pickle.dumps(C))

    names = C["names"]; n = len(names); inl = C["inl"]

    # 1) ภาพซ้ำเป๊ะ: "IMG_0401-2" กับ "IMG_0401" ที่ภาพเหมือนกัน (ต่างกันเฉลี่ย < 3 ระดับเทา ที่ 64×64) → ทิ้งตัว -2
    th = [cv2.resize(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), (64, 64)).astype(float) for t in C["thumb"]]
    key = [re.search(r"IMG_(\d+)", nm).group(1) for nm in names]
    dup_of = {}
    for i, j in itertools.combinations(range(n), 2):
        if key[i] == key[j] and np.abs(th[i] - th[j]).mean() < 3:
            drop, kept = (i, j) if "-2" in names[i] else (j, i)
            dup_of[drop] = kept
    keep = [i for i in range(n) if i not in dup_of]
    print(f"ภาพซ้ำเป๊ะ {len(dup_of)} → เหลือ {len(keep)} ภาพ")

    # 2) รวมกลุ่มเสื้อ (union-find)
    par = {i: i for i in keep}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    for i, j in itertools.combinations(keep, 2):
        if inl[i, j] >= MIN_INL:
            par[find(i)] = find(j)
    idx = {nm: i for i, nm in enumerate(names)}
    eye = json.load(open(EYE))["pairs"] if EYE.exists() else []
    for p in eye:
        a, b = idx[p["a"]], idx[p["b"]]
        if p["same"] and a in par and b in par:
            par[find(a)] = find(b)
    base = {nm.split(".rf.")[0].lower(): i for i, nm in enumerate(names)}       # ชื่อไฟล์มีทั้ง _JPG และ _jpg
    n2 = 0
    if EYE2.exists():
        for lists in json.load(open(EYE2))["merges"].values():
            for grp in lists:
                ids = [base[f.lower()] for f in grp if f.lower() in base and base[f.lower()] in par]
                miss = [f for f in grp if f.lower() not in base]
                assert not miss, miss
                for a, b in zip(ids, ids[1:]):
                    par[find(a)] = find(b)
                n2 += 1
    print(f"รวมจากการตรวจด้วยตารอบ 2: {n2} ชุด")
    roots = sorted({find(i) for i in keep})
    gid = {r: g for g, r in enumerate(roots)}
    groups = {}
    for i in keep:
        groups.setdefault(gid[find(i)], []).append(i)
    sizes = np.bincount([len(v) for v in groups.values()])
    print(f"เสื้อ (กลุ่ม) {len(groups)} ตัว · ภาพต่อตัว:", {k: int(v) for k, v in enumerate(sizes) if v})

    json.dump({"min_inliers": MIN_INL, "eye_pairs_same": sum(p["same"] for p in eye),
               "duplicates": {names[j]: names[i] for j, i in dup_of.items()},
               "groups": {str(g): [names[i] for i in v] for g, v in groups.items()}},
              open(OUT / "groups.json", "w"), ensure_ascii=False, indent=1)

    # 3) sheet สำหรับตรวจด้วยตา: 1 แถว = 1 ตัวเสื้อ, เรียงตามสีให้ตัวที่คล้ายกันอยู่ติดกัน
    order = sorted(groups, key=lambda g: tuple(np.round(cv2.mean(cv2.cvtColor(C["thumb"][groups[g][0]], cv2.COLOR_BGR2HSV))[:3], -1)))
    rows, TW, TH = [], 110, 110
    for g in order:
        r = np.full((TH + 16, TW * 8 + 60, 3), 255, np.uint8)
        cv2.putText(r, f"g{g}", (2, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        for k, i in enumerate(groups[g][:8]):
            t = C["thumb"][i]; s = min(TW / t.shape[1], TH / t.shape[0]); t = cv2.resize(t, None, fx=s, fy=s)
            r[:t.shape[0], 60 + k * TW:60 + k * TW + t.shape[1]] = t
            num = re.search(r"IMG_(\d+)", names[i]); cv2.putText(r, num.group(1) if num else "?", (62 + k * TW, TH + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        rows.append(r)
    per = 30
    for p in range(0, len(rows), per):
        cv2.imwrite(str(OUT / f"group_sheet_{p // per}.jpg"), np.vstack(rows[p:p + per]))
    print("sheets:", (len(rows) + per - 1) // per)


if __name__ == "__main__":
    sys.exit(main())
