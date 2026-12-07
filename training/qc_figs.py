"""
รูปภาพประกอบโปสเตอร์/สไลด์ ของการทดลอง QC เสื้อเต็มตัว (ใช้ภาพต้นฉบับความละเอียดเต็ม)

    .venv/bin/python training/qc_figs.py            # รูปที่ไม่ขึ้นกับโมเดล
    .venv/bin/python training/qc_figs.py preds      # + ผลทำนายของโมเดลที่ดีที่สุดบน test (หลังเทรน)

เขียน: poster/figs_qc/img_*.jpg
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_dip_baseline as DIPB  # noqa: E402
import qc_eval as Q  # noqa: E402
import qc_tiles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "figs_qc"
ROWS = {r["file"]: r for r in json.load(open(ROOT / "training" / "work" / "qc" / "split.json"))}
HOLE, STAIN, PRED = (53, 59, 194), (30, 161, 224), (214, 120, 42)     # BGR: แดง = รู (เฉลย), เหลืองอำพัน = คราบ, ฟ้า = โมเดล


def full(stem):
    return cv2.imread(ROWS[stem]["src"])


def gt_full(stem):
    r = ROWS[stem]; W, H = r["orig_w"], r["orig_h"]
    gb, gc = Q.gt(r["split"], stem, W, H)
    return gb, gc


def draw_box(img, b, color, t, dash=False, label=None, scale=1.0):
    x0, y0, x1, y1 = [int(v) for v in b]
    if dash:
        for (p, q) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
            n = max(2, int(np.hypot(q[0] - p[0], q[1] - p[1]) / (6 * t)))
            for k in range(0, n, 2):
                a = (int(p[0] + (q[0] - p[0]) * k / n), int(p[1] + (q[1] - p[1]) * k / n))
                c = (int(p[0] + (q[0] - p[0]) * (k + 1) / n), int(p[1] + (q[1] - p[1]) * (k + 1) / n))
                cv2.line(img, a, c, color, t, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, t, cv2.LINE_AA)
    if label:
        fs = 0.9 * scale; th = max(1, int(2 * scale))
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(img, (x0, y0 - h - 10), (x0 + w + 8, y0), color, -1)
        cv2.putText(img, label, (x0 + 4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def crop_garment(img, pad=0.04):
    m = DIPB.garment_mask(cv2.resize(img, None, fx=0.25, fy=0.25)).astype(np.uint8)
    ys, xs = np.where(m)
    if not len(xs):
        return img, (0, 0)
    H, W = img.shape[:2]
    x0, x1, y0, y1 = xs.min() * 4, xs.max() * 4, ys.min() * 4, ys.max() * 4
    px, py = int(pad * W), int(pad * H)
    x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
    return img[y0:y1, x0:x1], (x0, y0)


def save(img, name, width=1400):
    s = width / img.shape[1]
    cv2.imwrite(str(OUT / name), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


def examples():
    """ตัวอย่างภาพเสื้อเต็มตัว 1 รู (เฉลยกรอบแดงประ) + ภาพซูมรู"""
    for stem in ["IMG_4189_JPG", "IMG_4239_JPG", "IMG_4502_JPG", "IMG_4147_JPG", "IMG_4505_JPG", "IMG_4157_JPG"]:
        img = full(stem); gb, gc = gt_full(stem); t = max(6, img.shape[1] // 450)
        zoom = None
        for b, c in zip(gb, gc):
            draw_box(img, b, HOLE if c == 0 else STAIN, t, dash=True)
            if c == 0 and zoom is None:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; s = max(b[2] - b[0], b[3] - b[1]) * 1.6
                zoom = full(stem)[int(max(0, cy - s / 2)):int(cy + s / 2), int(max(0, cx - s / 2)):int(cx + s / 2)]
        g, _ = crop_garment(img)
        save(g, f"img_ex_{stem}.jpg", 900)
        if zoom is not None and zoom.size:
            save(zoom, f"img_zoom_{stem}.jpg", 400)


def dip_steps(stem="IMG_4189_JPG"):
    """ขั้นตอน DIP baseline ทีละขั้น บนภาพ 1280 px"""
    r = ROWS[stem]; img = cv2.imread(str(Q.DS / "images" / r["split"] / f"{stem}.jpg"))
    k, med = 1.5, 31
    p = Q.EV / "preds_DIP_val.pkl"
    if p.exists():
        prm = pickle.loads(p.read_bytes()).get("params", {}); k, med = prm.get("k", k), prm.get("median", med)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)).astype(np.uint8) * 255
    M = DIPB.garment_mask(img)
    D = np.abs(cv2.GaussianBlur(L, (0, 0), 1.0).astype(np.float32) - cv2.medianBlur(L, med).astype(np.float32))
    v = D[M]; T = v.mean() + k * v.std()
    B = ((D > T) & M).astype(np.uint8)
    B2 = cv2.morphologyEx(cv2.morphologyEx(B, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    b, s, _ = DIPB.detect(img, k, med)
    res = img.copy()
    for bb in b[:8]:
        draw_box(res, bb, PRED, 3)
    gb, gc = Q.gt(r["split"], stem, img.shape[1], img.shape[0])
    for bb in gb[gc == 0]:
        draw_box(res, bb, HOLE, 3, dash=True)
    Dn = np.clip(D / max(1e-6, np.percentile(D[M], 99.5)) * 255, 0, 255).astype(np.uint8)
    steps = [img, cv2.cvtColor(green, cv2.COLOR_GRAY2BGR), cv2.cvtColor(M.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR),
             cv2.applyColorMap(Dn, cv2.COLORMAP_BONE), cv2.cvtColor(B2 * 255, cv2.COLOR_GRAY2BGR), res]
    g, (ox, oy) = crop_garment(img); h, w = g.shape[:2]
    for i, st in enumerate(steps):
        save(st[oy:oy + h, ox:ox + w], f"img_dip_{i}.jpg", 520)
    return dict(stem=stem, k=k, median=med, T=float(T))


def tiling(stem="IMG_4189_JPG"):
    r = ROWS[stem]; img = cv2.imread(str(Q.DS / "images" / r["split"] / f"{stem}.jpg")); H, W = img.shape[:2]
    over = img.copy()
    cols = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232), (0, 131, 0)]
    for i, (x, y) in enumerate(qc_tiles.windows(W, H)):
        cv2.rectangle(over, (x + 4 + 3 * i, y + 4 + 3 * i), (x + qc_tiles.T - 4 - 3 * i, y + qc_tiles.T - 4 - 3 * i), cols[i % 6], 5, cv2.LINE_AA)
    save(over, "img_tiles.jpg", 900)


def leakage():
    """เสื้อ Mickey ตัวเดียวกัน: ด้านหน้า (IMG_4104, 4628) และด้านหลัง (IMG_4751-2, 4755-2) ถ่ายคนละรอบ"""
    src = ROOT / "training" / "work" / "datasets" / "stain-hole-garment-bbox-v3"
    tiles = []
    for n in ["4104", "4628", "4751-2", "4755-2"]:
        p = sorted(src.glob(f"*/images/IMG_{n}_*"))[0]
        a = cv2.imread(str(p)); g, _ = crop_garment(a); s = 420 / g.shape[0]; g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(g, f"IMG_{n}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(g, f"IMG_{n}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
        tiles.append(g)
    h = min(t.shape[0] for t in tiles)
    row = np.hstack([np.pad(t[:h], ((0, 0), (0, 10), (0, 0)), constant_values=255) for t in tiles])
    save(row, "img_leak_mickey.jpg", 1400)


def preds(name, th):
    """ผลของโมเดลบนภาพ test: เฉลย = กรอบแดงประ, โมเดล = กรอบฟ้า + ความมั่นใจ"""
    d = pickle.loads((Q.EV / f"preds_{name}_test.pkl").read_bytes())["preds"]
    rows = Q.per_image(d, "test", th)
    info = []
    for r in rows:
        stem = r["stem"]; R = ROWS[stem]; sx = R["orig_w"] / r["W"]
        img = full(stem); t = max(6, img.shape[1] // 450); sc = img.shape[1] / 1400
        for b, c in zip(r["gb"], r["gc"]):
            draw_box(img, b * sx, HOLE if c == 0 else STAIN, t, dash=True)
        for b, s, c, h in zip(r["b"], r["s"], r["c"], r["hit"]):
            draw_box(img, b * sx, PRED if c == 0 else (120, 120, 120), t, label=f"{'hole' if c == 0 else 'stain'} {s:.2f}", scale=sc * 1.6)
        g, _ = crop_garment(img)
        save(g, f"img_pred_{stem}.jpg", 900)
        holes = int((r["gc"] == 0).sum()); found = int(r["found"][r["gc"] == 0].sum())
        fp = int((~r["hit"][r["c"] == 0]).sum())
        info.append(dict(stem=stem, holes=holes, found=found, fp_hole=fp, flagged=bool((r["c"] == 0).any()), green=R["green"], group=R["group"]))
    (OUT / "pred_index.json").write_text(json.dumps(dict(model=name, th=th, photos=info), indent=1))
    return info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "preds":
        R = json.loads((Q.EV / "results.json").read_text())
        best = json.loads((OUT / "summary.json").read_text())["best"]
        info = preds(best, R[best]["th"])
        print(best, "เขียนผลทำนาย", len(info), "ภาพ")
        return
    examples(); print(dip_steps()); tiling(); leakage()


if __name__ == "__main__":
    main()
