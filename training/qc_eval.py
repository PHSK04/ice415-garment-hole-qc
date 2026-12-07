"""
วัดผลทุกโมเดลในการทดลอง QC เสื้อเต็มตัว บนชุด TEST (เสื้อที่ไม่เคยใช้เทรน / เลือกโมเดล / ตั้งค่า · จำนวนดู training/work/qc/split.md)

    .venv/bin/python training/qc_eval.py

ขั้นตอน (เหมือนกันทุกโมเดล):
1. ทำนายบน val และ test (conf ≥ 0.001, NMS IoU 0.45) เก็บ cache
2. เลือกค่าความมั่นใจ τ จาก val: τ ที่ F1 ของกรอบ "รู" สูงสุด (ไม่ดู test)
3. บน test:
   - ระดับกรอบ: P, R, F1 ที่ τ; AP50 รู / คราบ (กรอบทาย = ถูก ถ้า IoU ≥ 0.5 กับกรอบเฉลยชนิดเดียวกัน)
   - ระดับตัวเสื้อ (QC): คะแนนภาพ s = max ความมั่นใจของกรอบรู; ไม่ผ่าน ⇔ s ≥ τ
     → อัตราจับเสื้อมีรูได้ (TPR), อัตราตีตกเสื้อไม่มีรู (FRR), ROC, AUROC
   - ช่วงความเชื่อมั่น 95 %: bootstrap สุ่มตัวเสื้อซ้ำ 2,000 รอบ (ภาพของเสื้อตัวเดียวกันไปด้วยกัน)
   - recall แยกตามขนาดรู (√(w·h) px ที่ภาพเต็ม)
   - เวลา/ภาพ (MPS, batch 1)

ผล: training/work/qc/eval/results.json, results.md, preds_<ชื่อ>.pkl
"""
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "training" / "work" / "qc"
DS = QC / "dataset"
EV = QC / "eval"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_train import EXPERIMENTS, TILED  # noqa: E402
import qc_tiles  # noqa: E402

NAMES = ["hole", "stain"]
SIZE_BINS = [0, 150, 250, 400, 1e9]
SIZE_LAB = ["<150", "150–250", "250–400", ">400"]
NBOOT = 2000


def split_rows():
    return {r["file"]: r for r in json.load(open(QC / "split.json"))}


def gt(split, stem, W, H):
    p = DS / "labels" / split / f"{stem}.txt"
    b, c = [], []
    for line in p.read_text().splitlines():
        v = line.split()
        if v:
            k, cx, cy, w, h = int(v[0]), *map(float, v[1:])
            b.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]); c.append(k)
    return np.array(b, float).reshape(-1, 4), np.array(c, int)


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(1e-9, ar(a)[:, None] + ar(b)[None] - inter)


def match(b, s, c, gb, gc):
    """กรอบทายแต่ละกรอบ ถูก/ผิด (เรียงจากความมั่นใจสูงไปต่ำ, กรอบเฉลยใช้ได้ครั้งเดียว) + กรอบเฉลยที่ถูกจับได้"""
    hit = np.zeros(len(b), bool); found = np.zeros(len(gb), bool)
    if len(b) and len(gb):
        M = iou(b, gb)
        for i in np.argsort(-s):
            ok = [(M[i, j], j) for j in range(len(gb)) if not found[j] and gc[j] == c[i] and M[i, j] >= 0.5]
            if ok:
                j = max(ok)[1]; found[j] = True; hit[i] = True
    return hit, found


# ---------- ทำนาย ----------
def predict_model(name, imgs):
    from ultralytics import YOLO
    w, imgsz, _, _ = EXPERIMENTS[name]
    m = YOLO(str(QC / "runs" / name / "weights" / "best.pt"))
    out, times = {}, []
    for k, p in enumerate(imgs):
        im = cv2.imread(str(p))
        t0 = time.perf_counter()
        if name in TILED:
            b, s, c = predict_tiled(m, im, imgsz)
        else:
            r = m.predict(im, imgsz=imgsz, conf=0.001, iou=0.45, device="mps", verbose=False, max_det=300)[0]
            b, s, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        dt = time.perf_counter() - t0
        if k >= 3:
            times.append(dt)          # 3 ภาพแรกเป็น warm-up
        out[p] = (im.shape[:2], b, s, c)
    return out, float(np.median(times) * 1000)


def nms_per_class(b, s, c, thr=0.45):
    keep = []
    for k in np.unique(c):
        idx = np.where(c == k)[0]; idx = idx[np.argsort(-s[idx])]
        while len(idx):
            i = idx[0]; keep.append(i)
            if len(idx) == 1:
                break
            idx = idx[1:][iou(b[i:i + 1], b[idx[1:]])[0] < thr]
    keep = np.array(sorted(keep, key=lambda i: -s[i]), int)
    return b[keep], s[keep], c[keep]


def predict_tiled(m, im, imgsz):
    """ทำนายทั้งภาพ (ย่อเหลือ 640) + ทุกชิ้น 640×640 (stride 512) ที่ความละเอียด 1280 → รวม → NMS ต่อคลาส IoU 0.45"""
    H, W = im.shape[:2]
    crops = [(0, 0, im)] + [(x, y, im[y:y + qc_tiles.T, x:x + qc_tiles.T]) for x, y in qc_tiles.windows(W, H)]
    B, S, C = [], [], []
    for (x, y, crop), r in zip(crops, m.predict([c for _, _, c in crops], imgsz=imgsz, conf=0.001, iou=0.45,
                                                device="mps", verbose=False, max_det=300)):
        b = r.boxes.xyxy.cpu().numpy(); b[:, [0, 2]] += x; b[:, [1, 3]] += y
        B.append(b); S.append(r.boxes.conf.cpu().numpy()); C.append(r.boxes.cls.cpu().numpy().astype(int))
    b, s, c = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    b, s, c = nms_per_class(b, s, c)
    return b[:300], s[:300], c[:300]


def cached_preds(name, split, imgs):
    EV.mkdir(parents=True, exist_ok=True)
    f = EV / f"preds_{name}_{split}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    pr, ms = predict_model(name, imgs)
    d = {"preds": {p.stem: v for p, v in pr.items()}, "ms": ms}
    f.write_bytes(pickle.dumps(d))
    return d


# ---------- นับผล ----------
def per_image(preds, split, th=None):
    """คืนรายการต่อภาพ: dict(stem, hit, found, score_img, gt sizes ...) ที่ th (None = ทุกกรอบ ≥ 0.001)"""
    rows = []
    for stem, (shape, b, s, c) in preds.items():
        H, W = shape
        gb, gc = gt(split, stem, W, H)
        if th is not None:
            k = s >= th; b, s, c = b[k], s[k], c[k]
        hit, found = match(b, s, c, gb, gc)
        hs = s[c == 0]
        rows.append(dict(stem=stem, b=b, s=s, c=c, hit=hit, found=found, gb=gb, gc=gc, W=W, H=H,
                         score=float(hs.max()) if len(hs) else 0.0, has_hole=bool((gc == 0).any())))
    return rows


def prf(rows, cls=0):
    tp = sum(int(r["hit"][r["c"] == cls].sum()) for r in rows)
    fp = sum(int((~r["hit"][r["c"] == cls]).sum()) for r in rows)
    fn = sum(int((~r["found"][r["gc"] == cls]).sum()) for r in rows)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return dict(P=P, R=R, F1=2 * P * R / max(1e-9, P + R), TP=tp, FP=fp, FN=fn)


def ap50(rows):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([r["hit"] for r in rows])[:, None]
    conf = np.concatenate([r["s"] for r in rows]); pc = np.concatenate([r["c"] for r in rows]); tc = np.concatenate([r["gc"] for r in rows])
    res = ap_per_class(tp, conf, pc, tc, names=dict(enumerate(NAMES)))
    per = {NAMES[int(k)]: float(v) for k, v in zip(res[6], res[5][:, 0])}
    return per


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def roc(pos, neg):
    ths = np.r_[np.inf, np.sort(np.unique(np.r_[pos, neg]))[::-1], -np.inf]
    return [float((np.asarray(neg) >= t).mean()) for t in ths], [float((np.asarray(pos) >= t).mean()) for t in ths]


def qc(rows_th, rows_all):
    pos = [r["score"] for r in rows_all if r["has_hole"]]; neg = [r["score"] for r in rows_all if not r["has_hole"]]
    flag = lambda r: bool((r["c"] == 0).any())
    tpr = np.mean([flag(r) for r in rows_th if r["has_hole"]]); frr = np.mean([flag(r) for r in rows_th if not r["has_hole"]])
    return dict(TPR=float(tpr), FRR=float(frr), AUROC=auroc(pos, neg), pos=pos, neg=neg)


def pick_threshold(rows_all):
    best = (0, 0.25)
    for t in np.round(np.arange(0.01, 0.91, 0.01), 2):
        f = prf([dict(r, hit=r["hit"][r["s"] >= t], c=r["c"][r["s"] >= t], found=match(r["b"][r["s"] >= t], r["s"][r["s"] >= t], r["c"][r["s"] >= t], r["gb"], r["gc"])[1]) for r in rows_all])["F1"]
        if f > best[0] + 1e-9:
            best = (f, float(t))
    return best[1], best[0]


def recall_by_size(rows):
    out = []
    for lo, hi in zip(SIZE_BINS, SIZE_BINS[1:]):
        n = f = 0
        for r in rows:
            rr = SR[r["stem"]]; sx, sy = rr["orig_w"] / r["W"], rr["orig_h"] / r["H"]
            for g, k, fd in zip(r["gb"], r["gc"], r["found"]):
                if k != 0:
                    continue
                sz = np.sqrt((g[2] - g[0]) * sx * (g[3] - g[1]) * sy)
                if lo <= sz < hi:
                    n += 1; f += int(fd)
        out.append(dict(n=n, found=f))
    return out


def bootstrap(rows_th, rows_all, seed=0):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(rows_all):
        groups.setdefault(SR[r["stem"]]["group"], []).append(i)
    keys = list(groups)
    stats = {"AUROC": [], "TPR": [], "FRR": [], "F1": []}
    for _ in range(NBOOT):
        idx = [i for g in rng.choice(keys, len(keys)) for i in groups[g]]
        A = [rows_all[i] for i in idx]; T = [rows_th[i] for i in idx]
        q = qc(T, A); stats["AUROC"].append(q["AUROC"]); stats["TPR"].append(q["TPR"]); stats["FRR"].append(q["FRR"])
        stats["F1"].append(prf(T)["F1"])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in stats.items()}


SR = split_rows()


def evaluate(name, preds_val, preds_test):
    va = per_image(preds_val["preds"], "val")
    th, f1v = pick_threshold(va)
    ta = per_image(preds_test["preds"], "test"); tt = per_image(preds_test["preds"], "test", th)
    ap = ap50(ta); q = qc(tt, ta)
    fpr, tpr = roc(q["pos"], q["neg"])
    desc = EXPERIMENTS[name][3] if name in EXPERIMENTS else "DIP: median diff → μ+kσ → morphology → CC"
    return dict(name=name, desc=desc, th=th, f1_val=f1v, params=preds_val.get("params"),
                hole=prf(tt, 0), stain=prf(tt, 1), ap50=ap, mAP50=float(np.mean(list(ap.values()))),
                qc=dict(TPR=q["TPR"], FRR=q["FRR"], AUROC=q["AUROC"]), roc=dict(fpr=fpr, tpr=tpr),
                scores=dict(pos=q["pos"], neg=q["neg"]), size=recall_by_size(tt), ci=bootstrap(tt, ta),
                ms=preds_test["ms"])


def main(names):
    EV.mkdir(parents=True, exist_ok=True)
    imgs = {s: sorted((DS / "images" / s).glob("*.jpg")) for s in ["val", "test"]}
    out_p = EV / "results.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for n in names:
        cached = (EV / f"preds_{n}_val.pkl").exists() and (EV / f"preds_{n}_test.pkl").exists()
        if not cached and not (QC / "runs" / n / "weights" / "best.pt").exists():
            print(f"{n}: ยังไม่ได้เทรน ข้าม"); continue
        pv = cached_preds(n, "val", imgs["val"]); pt = cached_preds(n, "test", imgs["test"])
        res[n] = evaluate(n, pv, pt)
        r = res[n]
        print(f"{n} {r['desc']}: τ={r['th']:.2f} | hole P {r['hole']['P']:.3f} R {r['hole']['R']:.3f} F1 {r['hole']['F1']:.3f} | "
              f"AP50 hole {r['ap50'].get('hole', 0):.3f} stain {r['ap50'].get('stain', 0):.3f} | QC TPR {r['qc']['TPR']:.3f} "
              f"FRR {r['qc']['FRR']:.3f} AUROC {r['qc']['AUROC']:.3f} | {r['ms']:.0f} ms", flush=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:] or list(EXPERIMENTS) + ["DIP"])
