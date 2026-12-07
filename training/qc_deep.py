"""
การวิเคราะห์เชิงลึกสำหรับโปสเตอร์ฉบับใหม่ (poster/poster_v2.html) · อ่านผลที่วัดแล้วเท่านั้น ไม่เทรน / ไม่ทำนายใหม่

    .venv/bin/python training/qc_deep.py            # bootstrap 2,000 รอบ
    NBOOT=200 .venv/bin/python training/qc_deep.py  # ทดลองเร็ว

ต้องมีก่อน: training/qc_eval.py (preds_<ชื่อ>_{val,test}.pkl + results.json), training/qc_dip_grid.py (ถ้าต้องการ heatmap ของ DIP)

สิ่งที่คำนวณ (ทุกอย่างบนชุด TEST ยกเว้นที่เขียนว่า val):
1. โมเดลหลัก = F1 ของกรอบรูบน VAL สูงสุด (เลือกก่อนดู test; τ ก็เลือกจาก val)
2. ทุกตัวชี้วัด + ช่วงความเชื่อมั่น 95 % แบบ cluster bootstrap (สุ่มตัวเสื้อซ้ำ, ภาพของเสื้อตัวเดียวกันไปด้วยกัน)
3. ผลต่างแบบจับคู่ (paired) เทียบโมเดลหลัก: Δ = โมเดลหลัก − โมเดลอื่น บนเสื้อชุดสุ่มเดียวกัน → CI ของ Δ และ p (two-sided, bootstrap)
4. AP50-95 (IoU 0.50:0.05:0.95) นอกจาก AP50
5. ความไวต่อ τ: P/R/F1 (กรอบ) และ TPR/FRR (เสื้อ) ทุก τ บน test + F1 บน val
6. แยกความผิดพลาด: กรอบรูที่ผิด (FP) อยู่บนคราบ / ใกล้รูแต่ IoU < 0.5 / ไม่มีเฉลยใกล้ ; recall ตามขนาดรู ; ผลแยกฉากเขียว vs หุ่น
7. สถิติข้อมูล: ขนาดรูในพิกเซลที่โมเดลเห็นจริง (640), จำนวนรูต่อภาพ
8. ต้นทุนการเทรน: พารามิเตอร์, GFLOPs, epoch ที่ใช้/ดีที่สุด, เวลา/epoch (มัธยฐาน)

เขียน: poster/figs_v2/*.svg + poster/figs_v2/deep.json
"""
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402
from qc_train import EXPERIMENTS, TILED, TILE_EPOCHS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "figs_v2"
NBOOT = int(os.environ.get("NBOOT", 2000))
IOUS = np.round(np.arange(0.5, 0.96, 0.05), 2)

FAMILY = {"E1": "YOLOv8n", "E2": "YOLO11n", "E3": "YOLO26n", "E4": "YOLOv8s", "E5": "YOLO11s", "E6": "YOLO26s",
          "E7": "YOLO11n-tiles", "E9": "YOLO11n←R4", "DIP": "DIP baseline"}

# สี: ชุด categorical อ้างอิงของ dataviz skill (ผ่าน validate_palette.js, 3 สีแรกผ่านแบบ all-pairs)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GRAY, LGRAY = "#8f8f8f", "#cfcfcf"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 14, "axes.titlesize": 15.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelsize": 14, "axes.labelcolor": INK2, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 13, "figure.facecolor": "white",
    "axes.facecolor": "white", "svg.fonttype": "path", "savefig.facecolor": "white",
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlepad": 8, "axes.titlelocation": "left",
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    fig.savefig((OUT / name).with_suffix(".png"), dpi=260, bbox_inches="tight", pad_inches=0.02)   # ใช้ในสไลด์
    plt.close(fig)


def name(n):
    return FAMILY.get(n, n)


# ---------- ข้อมูลต่อโมเดล ----------
def load_rows(n, split, th=None):
    d = pickle.loads((Q.EV / f"preds_{n}_{split}.pkl").read_bytes())
    return Q.per_image(d["preds"], split, th)


def match_multi(b, s, c, gb, gc):
    """tp[n_pred, 10]: กรอบทายถูกที่ IoU 0.50 … 0.95 (จับคู่แบบโลภตามความมั่นใจ, เฉลยใช้ได้ครั้งเดียว)"""
    tp = np.zeros((len(b), len(IOUS)), bool)
    if not len(b) or not len(gb):
        return tp
    M = Q.iou(b, gb); order = np.argsort(-s)
    for k, t in enumerate(IOUS):
        used = np.zeros(len(gb), bool)
        for i in order:
            ok = [(M[i, j], j) for j in range(len(gb)) if not used[j] and gc[j] == c[i] and M[i, j] >= t]
            if ok:
                j = max(ok)[1]; used[j] = True; tp[i, k] = True
    return tp


def ap_all(rows):
    """AP50 และ AP50-95 ต่อคลาส (101 จุดแบบ Ultralytics/COCO)"""
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([r["tpm"] for r in rows]); conf = np.concatenate([r["s"] for r in rows])
    pc = np.concatenate([r["c"] for r in rows]); tc = np.concatenate([r["gc"] for r in rows])
    if not len(tc):
        return {}
    res = ap_per_class(tp, conf, pc, tc, names=dict(enumerate(Q.NAMES)))
    out = {}
    for k, ap in zip(res[6], res[5]):
        out[Q.NAMES[int(k)]] = dict(ap50=float(ap[0]), ap5095=float(ap.mean()))
    return out


def metrics(T, A):
    """T = แถวที่ τ, A = แถวทุกกรอบ (≥ 0.001) ของภาพชุดเดียวกัน"""
    h = Q.prf(T, 0); q = Q.qc(T, A); ap = ap_all(A)
    return dict(P=h["P"], R=h["R"], F1=h["F1"], TPR=q["TPR"], FRR=q["FRR"], AUROC=q["AUROC"],
                AP50=ap.get("hole", {}).get("ap50", 0.0), AP5095=ap.get("hole", {}).get("ap5095", 0.0),
                AP50_stain=ap.get("stain", {}).get("ap50", 0.0),
                mAP50=float(np.mean([v["ap50"] for v in ap.values()])) if ap else 0.0,
                mAP5095=float(np.mean([v["ap5095"] for v in ap.values()])) if ap else 0.0)


KEYS = ["P", "R", "F1", "TPR", "FRR", "AUROC", "AP50", "AP5095"]


def bootstrap_all(data, models, primary):
    """cluster bootstrap แบบจับคู่: ทุกโมเดลใช้ชุดเสื้อที่สุ่มเดียวกันในแต่ละรอบ"""
    rng = np.random.default_rng(0)
    stems = [r["stem"] for r in data[models[0]]["A"]]
    groups = {}
    for i, s in enumerate(stems):
        groups.setdefault(Q.SR[s]["group"], []).append(i)
    keys = sorted(groups)
    B = {n: {k: [] for k in KEYS} for n in models}
    for _ in range(NBOOT):
        idx = [i for g in rng.choice(keys, len(keys)) for i in groups[g]]
        for n in models:
            A = [data[n]["A"][i] for i in idx]; T = [data[n]["T"][i] for i in idx]
            m = metrics(T, A)
            for k in KEYS:
                B[n][k].append(m[k])
    ci, delta = {}, {}
    for n in models:
        ci[n] = {k: [float(np.nanpercentile(B[n][k], 2.5)), float(np.nanpercentile(B[n][k], 97.5))] for k in KEYS}
        if n != primary:
            delta[n] = {}
            for k in KEYS:
                d = np.array(B[primary][k]) - np.array(B[n][k]); d = d[~np.isnan(d)]
                p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                delta[n][k] = dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=float(min(1.0, p)))
    return ci, delta


# ---------- การวิเคราะห์ความผิดพลาด ----------
def errors(T):
    fp = dict(stain=0, near_hole=0, no_label=0)
    for r in T:
        hb = r["gb"][r["gc"] == 0]; sb = r["gb"][r["gc"] == 1]
        for b, c, h in zip(r["b"], r["c"], r["hit"]):
            if c != 0 or h:
                continue
            if len(sb) and Q.iou(b[None], sb).max() >= 0.1:
                fp["stain"] += 1
            elif len(hb) and Q.iou(b[None], hb).max() > 0:
                fp["near_hole"] += 1
            else:
                fp["no_label"] += 1
    return fp


def per_garment(T):
    g = {}
    for r in T:
        k = Q.SR[r["stem"]]["group"]; x = g.setdefault(k, dict(photos=0, holed_photos=0, holes=0, found=0, fp=0, flagged=0, flagged_good=0))
        x["photos"] += 1; h = int((r["gc"] == 0).sum()); x["holes"] += h; x["holed_photos"] += int(h > 0)
        x["found"] += int(r["found"][r["gc"] == 0].sum()); x["fp"] += int((~r["hit"][r["c"] == 0]).sum())
        f = bool((r["c"] == 0).any()); x["flagged"] += int(f and h > 0); x["flagged_good"] += int(f and h == 0)
    return g


def by_background(T, A):
    out = {}
    for key, green in [("green", True), ("mannequin", False)]:
        t = [r for r in T if Q.SR[r["stem"]]["green"] == green]; a = [r for r in A if Q.SR[r["stem"]]["green"] == green]
        q = Q.qc(t, a); h = Q.prf(t, 0)
        out[key] = dict(n=len(t), holed=sum(r["has_hole"] for r in t), F1=h["F1"], R=h["R"], TPR=q["TPR"], FRR=q["FRR"], AUROC=q["AUROC"])
    return out


def sweep(A, Av):
    out = dict(th=[], P=[], R=[], F1=[], TPR=[], FRR=[], F1_val=[])
    for t in np.round(np.arange(0.01, 0.91, 0.01), 2):
        def at(rows):
            res = []
            for r in rows:
                k = r["s"] >= t; b, s, c = r["b"][k], r["s"][k], r["c"][k]
                hit, found = Q.match(b, s, c, r["gb"], r["gc"])
                res.append(dict(r, b=b, s=s, c=c, hit=hit, found=found))
            return res
        T, Tv = at(A), at(Av)
        h = Q.prf(T, 0); q = Q.qc(T, A)
        out["th"].append(float(t)); out["P"].append(h["P"] if h["TP"] + h["FP"] else None); out["R"].append(h["R"]); out["F1"].append(h["F1"])
        out["TPR"].append(q["TPR"]); out["FRR"].append(q["FRR"]); out["F1_val"].append(Q.prf(Tv, 0)["F1"])
    return out


# ---------- ต้นทุนการเทรน ----------
def train_cost(n, T):
    p = Q.QC / "runs" / n / "results.csv"
    if not p.exists() or n not in T:
        return None
    rows = list(csv.DictReader(open(p)))
    t = np.array([float(r["time"]) for r in rows]); d = np.diff(np.r_[0, t])
    m50 = np.array([float(r["metrics/mAP50(B)"]) for r in rows]); m95 = np.array([float(r["metrics/mAP50-95(B)"]) for r in rows])
    best = int(np.argmax(0.1 * m50 + 0.9 * m95)) + 1
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    m = YOLO(str(Q.QC / "runs" / n / "weights" / "best.pt"))
    return dict(epochs=len(rows), epochs_set=TILE_EPOCHS if n in TILED else 100, best=best,
                s_epoch=float(np.median(d)), min_total=float(np.median(d) * len(rows) / 60),
                params=int(sum(p.numel() for p in m.model.parameters())), gflops=float(get_flops(m.model, 640)),
                val_map50=float(m50[best - 1]), val_map5095=float(m95[best - 1]),
                init="R4 (ours)" if n == "E9" else "COCO", input="640 tiles of 1280" if n in TILED else "640")


# ---------- สถิติข้อมูล ----------
def data_stats():
    rows = json.load(open(Q.QC / "split.json"))
    px640 = [v * 640 / max(r["orig_w"], r["orig_h"]) for r in rows for v in r["hole_px_full"]]
    per = {}
    for s in ["train", "val", "test"]:
        rr = [r for r in rows if r["split"] == s]
        per[s] = [sum(r["holes"] == k for r in rr) for k in range(3)] + [sum(r["holes"] >= 3 for r in rr)]
    return dict(px640=px640, p=[float(np.percentile(px640, q)) for q in (10, 50, 90)],
                full_p=[float(np.percentile([v for r in rows for v in r["hole_px_full"]], q)) for q in (10, 50, 90)],
                holes_per=per, n_holes=len(px640))


# =================== กราฟ ===================
def fig_data(D):
    fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 68 * MM), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.34))
    a = ax[0]; v = np.array(D["px640"])
    a.hist(v, bins=np.arange(0, 96, 4), color=BLUE, rwidth=0.86)
    a.axvspan(0, 8, color=LGRAY, alpha=0.45, lw=0)
    top = a.get_ylim()[1]
    for q, lab, ha, dx, fy in zip(D["p"], ["p10", "p50", "p90"], ["right", "left", "left"], [-4, 4, 4], [1.0, 1.0, 0.8]):
        a.axvline(q, color=INK, lw=1)
        a.annotate(f"{lab} {q:.0f}", (q, top * fy), xytext=(dx, -2), textcoords="offset points", fontsize=12, color=INK, ha=ha, va="top",
                   bbox=dict(fc="white", ec="none", pad=0.6))
    a.set_xlabel("hole size √(w·h), px in the 640 input"); a.set_ylabel("holes"); a.set_xlim(0, 96)
    a.set_title("Hole size at the 640-px input")
    a = ax[1]; x = np.arange(4); w = 0.27
    for i, (s, c) in enumerate([("train", BLUE), ("val", ORANGE), ("test", AQUA)]):
        a.bar(x + (i - 1) * w, D["holes_per"][s], w - 0.04, color=c, label=s)
    a.set_xticks(x); a.set_xticklabels(["0", "1", "2", "3+"]); a.set_xlabel("holes in the photo"); a.set_ylabel("photos")
    a.set_title("Holes per photo"); a.legend(loc="upper right", handlelength=1, borderaxespad=0)
    a.grid(axis="x", visible=False)
    save(fig, "data.svg")


def fig_train(models):
    n = len(models)
    fig, ax = plt.subplots(2, n, figsize=((180 if n <= 3 else 385) * MM, 100 * MM), sharey="row", sharex=False)
    ax = np.array(ax).reshape(2, n)
    data = {}
    for m in models:
        rows = list(csv.DictReader(open(Q.QC / "runs" / m / "results.csv")))
        data[m] = {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0]}
    for j, m in enumerate(models):
        d = data[m]; ep = d["epoch"]
        best = int(ep[np.argmax(0.1 * d["metrics/mAP50(B)"] + 0.9 * d["metrics/mAP50-95(B)"])])
        a = ax[0, j]
        for o in models:
            if o != m:
                a.plot(data[o]["epoch"], data[o]["metrics/mAP50(B)"], color=LGRAY, lw=1)
        a.plot(ep, d["metrics/mAP50(B)"], color=BLUE, lw=1.8)
        a.axvline(best, color=INK, lw=0.9)
        a.set_title(name(m), fontsize=13.5)
        a = ax[1, j]
        a.plot(ep, d["train/box_loss"], color=BLUE, lw=1.6, label="train")
        a.plot(ep, d["val/box_loss"], color=ORANGE, lw=1.6, label="val")
        a.axvline(best, color=INK, lw=0.9)
        a.set_xlabel("epoch", fontsize=12.5)
        for r in (0, 1):
            ax[r, j].tick_params(labelsize=11.5)
    ax[0, 0].set_ylabel("val mAP50"); ax[1, 0].set_ylabel("box loss")
    ax[1, 0].legend(loc="upper right", fontsize=11.5, handlelength=1.2)
    fig.subplots_adjust(wspace=0.12, hspace=0.32)
    save(fig, "train.svg")


def fig_forest(order, res, ci, primary):
    k_list = [("F1", "Hole F1 (boxes)"), ("AP50", "Hole AP50"), ("AUROC", "Garment AUROC"), ("TPR", "Holed flagged (TPR)"), ("FRR", "Good rejected (FRR)")]
    fig, ax = plt.subplots(1, len(k_list), figsize=(385 * MM, (22 + 10.5 * len(order)) * MM), sharey=True)
    y = np.arange(len(order))[::-1]
    for a, (k, t) in zip(ax, k_list):
        for yi, n in zip(y, order):
            v = res[n][k]; lo, hi = ci[n][k]; c = GRAY if n == "DIP" else BLUE
            a.plot([lo, hi], [yi, yi], color=c, lw=3, alpha=0.35, solid_capstyle="round")
            a.plot(v, yi, "o", color=c, ms=9, mec="white", mew=2)
            a.annotate(f"{v:.2f}", (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=11.5, color=INK)
        a.set_title(t, fontsize=14); a.set_xlim(-0.02, 1.02); a.set_xticks([0, 0.5, 1]); a.grid(axis="y", visible=False)
        if k == "AUROC":
            a.axvline(0.5, color=AXIS, lw=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels([name(n) for n in order], fontsize=13)
    for lab in ax[0].get_yticklabels():
        if lab.get_text() == name(primary):
            lab.set_fontweight("bold"); lab.set_color(INK)
    ax[0].set_ylim(-0.7, len(order) - 0.35)
    fig.subplots_adjust(wspace=0.1)
    save(fig, "forest.svg")


def fig_delta(primary, delta, res):
    others = [n for n in delta]
    if not others:
        return
    fig, ax = plt.subplots(1, 2, figsize=(180 * MM, (22 + 10 * len(others)) * MM), sharey=True, gridspec_kw=dict(wspace=0.12))
    y = np.arange(len(others))[::-1]
    for a, (k, t) in zip(ax, [("F1", "Δ hole F1"), ("AUROC", "Δ garment AUROC")]):
        for yi, n in zip(y, others):
            d = delta[n][k]; obs = res[primary][k] - res[n][k]
            sig = d["lo"] > 0 or d["hi"] < 0
            c = BLUE if sig else GRAY
            a.plot([d["lo"], d["hi"]], [yi, yi], color=c, lw=3.5, alpha=0.35, solid_capstyle="round")
            a.plot(obs, yi, "o", color=c, ms=9, mec="white", mew=2)
            a.annotate(f"{obs:+.2f}", (obs, yi), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=11.5, color=INK,
                       bbox=dict(fc="white", ec="none", pad=0.5))
            a.annotate(f"p={d['p']:.2f}" if d["p"] >= 0.01 else "p<0.01", (d["hi"], yi), xytext=(6, 0), textcoords="offset points",
                       va="center", fontsize=11.5, color=INK2)
        a.axvline(0, color=INK, lw=1); a.set_title(t, fontsize=14); a.grid(axis="y", visible=False)
        lo = min(delta[n][k]["lo"] for n in others); hi = max(delta[n][k]["hi"] for n in others)
        a.set_xlim(min(lo, -0.05) - 0.04, max(hi, 0.05) + 0.22)
    ax[0].set_yticks(y); ax[0].set_yticklabels([name(n) for n in others], fontsize=12.5)
    ax[0].set_ylim(-0.6, len(others) - 0.3)
    save(fig, "delta.svg")


def gauss(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def fig_bell(r, n):
    from matplotlib.patches import Patch
    pos, neg = np.array(r["scores"]["pos"]), np.array(r["scores"]["neg"])
    fig, a = plt.subplots(figsize=(180 * MM, 74 * MM))
    bw = 0.05; bins = np.arange(0, 1 + bw / 2, bw); x = np.linspace(0, 1, 400); st = {}; hd = []
    for v, c, lab, off in [(neg, BLUE, "good", -1), (pos, ORANGE, "holed", 1)]:
        h, _ = np.histogram(np.clip(v, 0, 0.9999), bins)
        a.bar(bins[:-1] + bw / 2 + off * bw * 0.22, h, bw * 0.42, color=c, alpha=0.55)
        m, s = float(v.mean()), float(max(v.std(ddof=1), 0.02)); st[lab] = (m, s)
        a.plot(x, gauss(x, m, s) * len(v) * bw, color=c, lw=2.4)
        hd.append(Patch(color=c, label=f"{lab} garments, n={len(v)}: μ={m:.2f}, σ={s:.2f}"))
    a.axvline(r["th"], color=INK, lw=1.3)
    a.annotate(f"τ = {r['th']:.2f} (from val)", (r["th"], a.get_ylim()[1]), xytext=(6, -2), textcoords="offset points",
               fontsize=12, color=INK, va="top")
    a.legend(handles=hd, loc="upper right", fontsize=12, handlelength=1.2, borderaxespad=0.2)
    a.set_xlim(0, 1); a.set_ylabel("photos"); a.set_xlabel("garment score s = highest hole confidence in the photo")
    a.set_title(f"{name(n)} · test, {len(pos) + len(neg)} photos · bars = counts, curves = fitted N(μ, σ²)")
    a.grid(axis="x", visible=False)
    save(fig, "bell.svg")
    (mp, sp), (mn, sn) = st["holed"], st["good"]
    return float((mp - mn) / np.sqrt(0.5 * (sp ** 2 + sn ** 2)))


def pr_curve(rows):
    s = np.concatenate([r["s"][r["c"] == 0] for r in rows]); h = np.concatenate([r["hit"][r["c"] == 0] for r in rows])
    npos = sum(int((r["gc"] == 0).sum()) for r in rows)
    o = np.argsort(-s); tp = np.cumsum(h[o]); fp = np.cumsum(~h[o])
    return tp / np.maximum(1, tp + fp), tp / max(1, npos)


def fig_roc_pr(order, R, data, top):
    fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 82 * MM), gridspec_kw=dict(wspace=0.3))
    col = dict(zip(top, [BLUE, ORANGE, AQUA]))
    draw = [n for n in order if n not in top] + top[::-1]
    for n in draw:
        c = col.get(n, LGRAY if n != "DIP" else GRAY); lw = 2.2 if n in col else 1.2
        lab = name(n) if (n in col or n == "DIP") else None
        ax[0].plot(R[n]["roc"]["fpr"], R[n]["roc"]["tpr"], color=c, lw=lw, label=lab, drawstyle="steps-post")
        P, Rc = pr_curve(data[n]["A"])
        ax[1].plot(Rc, P, color=c, lw=lw, label=lab)
    ax[0].plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax[0].set_xlabel("false reject rate (good flagged)"); ax[0].set_ylabel("detection rate (holed flagged)")
    ax[0].set_title("ROC · garment level")
    ax[1].set_xlabel("recall (holes)"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision–recall · hole boxes")
    for a in ax:
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_aspect("equal")
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h[::-1], l[::-1], loc="lower right", fontsize=11.5, handlelength=1.2)
    save(fig, "roc_pr.svg")


def fig_sweep(S, th, n):
    fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 78 * MM), sharex=True, gridspec_kw=dict(wspace=0.22))
    t = S["th"]; P = np.array([np.nan if v is None else v for v in S["P"]], float)
    a = ax[0]
    a.plot(t, S["F1_val"], color=LGRAY, lw=2.2, label="F1 val")
    a.plot(t, P, color=ORANGE, lw=1.8, label="precision")
    a.plot(t, S["R"], color=AQUA, lw=1.8, label="recall")
    a.plot(t, S["F1"], color=BLUE, lw=2.4, label="F1 test")
    a.set_title("Hole boxes vs τ")
    a = ax[1]
    a.plot(t, S["TPR"], color=ORANGE, lw=2.2, label="holed flagged (TPR)")
    a.plot(t, S["FRR"], color=BLUE, lw=2.2, label="good rejected (FRR)")
    a.set_title("Garment decision vs τ")
    for a in ax:
        a.axvline(th, color=INK, lw=1.1); a.set_ylim(0, 1.02); a.set_xlim(0, 0.9); a.set_xlabel("confidence threshold τ")
        a.annotate(f"τ={th:.2f}", (th, 0.45), xytext=(4, 0), textcoords="offset points", fontsize=11.5, va="center")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=11.5, handlelength=1.1, columnspacing=1)
    save(fig, "sweep.svg")


def fig_size(order, R):
    M = np.array([[b["found"] / max(1, b["n"]) for b in R[n]["size"]] for n in order])
    fig, a = plt.subplots(figsize=(180 * MM, (20 + 9.5 * len(order)) * MM))
    a.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, n in enumerate(order):
        for j, b in enumerate(R[n]["size"]):
            v = M[i, j]
            a.text(j, i, f"{b['found']}/{b['n']}", ha="center", va="center", fontsize=12.5, color="white" if v > 0.6 else INK)
    a.set_xticks(range(len(Q.SIZE_LAB))); a.set_xticklabels([f"{s} px" for s in Q.SIZE_LAB])
    a.set_yticks(range(len(order))); a.set_yticklabels([name(n) for n in order]); a.grid(False)
    a.xaxis.tick_top(); a.set_xlabel("hole size √(w·h) in the full-resolution photo · cell = found / labelled at τ")
    for s in a.spines.values():
        s.set_visible(False)
    save(fig, "size.svg")


def fig_errors(order, E):
    cats = [("stain", "on a stain label", ORANGE), ("near_hole", "on a hole, IoU < 0.5", AQUA), ("no_label", "no label nearby", BLUE)]
    fig, a = plt.subplots(figsize=(180 * MM, (24 + 8.5 * len(order)) * MM))
    y = np.arange(len(order))[::-1]
    mx = max(sum(E[n].values()) for n in order)
    for yi, n in zip(y, order):
        left = 0
        for k, lab, c in cats:
            v = E[n][k]
            if v:
                a.barh(yi, v - mx * 0.004, left=left, color=c, height=0.62, label=lab if yi == y[0] else None)
            left += v
        a.annotate(f"{left}", (left, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=12, color=INK)
    a.set_yticks(y); a.set_yticklabels([name(n) for n in order]); a.grid(axis="y", visible=False)
    a.set_xlabel("false hole boxes at τ on the test photos"); a.set_xlim(0, mx * 1.12)
    h, l = a.get_legend_handles_labels()
    a.legend(h, l, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=11.5, handlelength=1, columnspacing=1, borderaxespad=0.3)
    save(fig, "errors.svg")


def fig_speed(order, R, ci, cost):
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    fig, a = plt.subplots(figsize=(180 * MM, 68 * MM))
    pts = []
    for n in order:
        r = R[n]; c = GRAY if n == "DIP" else BLUE
        lo, hi = ci[n]["F1"]
        a.plot([r["ms"], r["ms"]], [lo, hi], color=c, lw=3, alpha=0.3, solid_capstyle="round")
        a.plot(r["ms"], r["hole"]["F1"], "o", color=c, ms=9, mec="white", mew=2)
        pts.append([r["hole"]["F1"], r["ms"], n])
    pts.sort(); ys = [p[0] for p in pts]
    for _ in range(50):                                    # ดันป้ายชื่อให้ห่างกันอย่างน้อย 0.07 ในแนวตั้ง
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < 0.07:
                mid = (ys[i] + ys[i - 1]) / 2; ys[i - 1], ys[i] = mid - 0.035, mid + 0.035
    xs = [p[1] for p in pts]
    for (f1, ms, n), yl in zip(pts, ys):
        a.annotate(name(n), (ms, f1), xytext=(ms * 1.07, yl), textcoords="data", fontsize=12, color=INK, va="center",
                   arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=5) if abs(yl - f1) > 0.02 else None)
    a.set_xscale("log"); lo, hi = min(xs) / 1.25, max(xs) * 1.9; a.set_xlim(lo, hi)
    tk = [v for v in [10, 20, 30, 40, 50, 75, 100, 200, 300, 500, 1000, 2000] if lo <= v <= hi]
    a.xaxis.set_major_locator(FixedLocator(tk)); a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("time per photo, ms (log scale) · M1 Pro, batch 1"); a.set_ylabel("hole F1 (test)")
    a.set_ylim(0, 1); a.set_title("Accuracy vs speed · bar = 95 % CI of F1")
    save(fig, "speed.svg")


def fig_dip_grid():
    p = Q.EV / "dip_grid.json"
    if not p.exists():
        return None
    G = json.loads(p.read_text())
    ks, meds = G["k"], G["median"]; M = np.array(G["f1"])          # [median, k]
    fig, a = plt.subplots(figsize=(180 * MM, 52 * MM))
    a.imshow(M, cmap=SEQ, vmin=0, vmax=M.max() * 1.15, aspect="auto")
    bi = np.unravel_index(np.argmax(M), M.shape)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=12, color="white" if M[i, j] > 0.8 * M.max() else INK,
                   fontweight="bold" if (i, j) == bi else "normal")
    a.add_patch(plt.Rectangle((bi[1] - 0.5, bi[0] - 0.5), 1, 1, fill=False, ec=INK, lw=2))
    a.set_xticks(range(len(ks))); a.set_xticklabels([f"k={k}" for k in ks]); a.set_yticks(range(len(meds)))
    a.set_yticklabels([f"median {m}" for m in meds]); a.grid(False); a.set_title("DIP: hole F1 on val for each setting")
    for s in a.spines.values():
        s.set_visible(False)
    save(fig, "dip_grid.svg")
    return dict(best_k=ks[bi[1]], best_median=meds[bi[0]], best=float(M.max()), worst=float(M.min()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = json.loads((Q.EV / "results.json").read_text())
    T = json.loads((Q.QC / "train_log.json").read_text())
    have = [n for n in R if (Q.EV / f"preds_{n}_test.pkl").exists()]
    models = [n for n in have if n != "DIP"]
    primary = max(models, key=lambda n: R[n]["f1_val"])             # เลือกจาก val
    data = {n: dict(A=load_rows(n, "test"), T=load_rows(n, "test", R[n]["th"]), Av=load_rows(n, "val")) for n in have}
    for n in have:
        for r in data[n]["A"]:
            r["tpm"] = match_multi(r["b"], r["s"], r["c"], r["gb"], r["gc"])
    res = {n: metrics(data[n]["T"], data[n]["A"]) for n in have}
    order = sorted(models, key=lambda n: -res[n]["F1"]) + (["DIP"] if "DIP" in have else [])
    print("โมเดลหลัก (val F1 สูงสุด):", primary, {n: round(R[n]["f1_val"], 3) for n in models}, flush=True)
    ci, delta = bootstrap_all(data, order, primary)
    E = {n: errors(data[n]["T"]) for n in order}
    BG = {n: by_background(data[n]["T"], data[n]["A"]) for n in order}
    PG = {n: per_garment(data[n]["T"]) for n in order}
    S = sweep(data[primary]["A"], data[primary]["Av"])
    cost = {n: train_cost(n, T) for n in models}
    D = data_stats()
    # ตารางสับสนระดับเสื้อ (ต่อภาพ) ของโมเดลหลัก
    tt = data[primary]["T"]
    flag = lambda r: bool((r["c"] == 0).any())
    cm = dict(TP=sum(flag(r) and r["has_hole"] for r in tt), FN=sum((not flag(r)) and r["has_hole"] for r in tt),
              FP=sum(flag(r) and not r["has_hole"] for r in tt), TN=sum((not flag(r)) and not r["has_hole"] for r in tt))
    fig_data(D); fig_train(sorted([n for n in models if cost.get(n)], key=lambda n: n != primary))
    fig_forest(order, res, ci, primary); fig_delta(primary, delta, res)
    dprime = fig_bell(R[primary], primary)
    top = [primary] + [n for n in sorted(models, key=lambda n: -R[n]["qc"]["AUROC"]) if n != primary][:2]
    fig_roc_pr(order, R, data, top); fig_sweep(S, R[primary]["th"], primary)
    fig_size(order, R); fig_errors(order, E); fig_speed(order, R, ci, cost)
    dip = fig_dip_grid()
    leaky = json.loads((Q.QC / "leaky" / "eval" / "results.json").read_text())
    out = dict(primary=primary, order=order, res=res, ci=ci, delta=delta, errors=E, background=BG, garments=PG, sweep=S, cost=cost,
               data=dict(p640=D["p"], pfull=D["full_p"], holes_per=D["holes_per"], n_holes=D["n_holes"]),
               confusion=cm, dprime=dprime, top=top, dip_grid=dip, nboot=NBOOT,
               val_f1={n: R[n]["f1_val"] for n in have}, th={n: R[n]["th"] for n in have}, ms={n: R[n]["ms"] for n in have},
               leaky={k: dict(F1=v["hole"]["F1"], AUROC=v["qc"]["AUROC"], TPR=v["qc"]["TPR"], FRR=v["qc"]["FRR"]) for k, v in leaky.items()})
    (OUT / "deep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for n in order:
        r = res[n]
        print(f"{n:4s} {name(n):14s} F1 {r['F1']:.3f} [{ci[n]['F1'][0]:.2f},{ci[n]['F1'][1]:.2f}] AP50 {r['AP50']:.3f} AP50-95 {r['AP5095']:.3f} "
              f"AUROC {r['AUROC']:.3f} [{ci[n]['AUROC'][0]:.2f},{ci[n]['AUROC'][1]:.2f}] TPR {r['TPR']:.2f} FRR {r['FRR']:.2f} | FP {E[n]}")
    for n, d in delta.items():
        print(f"Δ {primary}−{n}: F1 [{d['F1']['lo']:+.3f},{d['F1']['hi']:+.3f}] p={d['F1']['p']:.3f} · AUROC [{d['AUROC']['lo']:+.3f},{d['AUROC']['hi']:+.3f}] p={d['AUROC']['p']:.3f}")
    print("confusion", cm, "d'", round(dprime, 2), "cost", cost)


if __name__ == "__main__":
    main()
