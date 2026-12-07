"""
โปสเตอร์ฉบับใหม่ ขนาด A1 (poster/poster_v2.html → .pdf / _preview.png) · ข้อมูลเชิงลึก + ตาราง + กราฟ + สมการ
จัดหน้าที่ความกว้างออกแบบ 841 มม. แล้วย่อทั้งหน้าด้วย CSS zoom ให้พอดีกระดาษ (A1 = ×594/841) · ใช้ --size A0 ถ้าอยากได้ A0

    .venv/bin/python training/qc_deep.py          # ก่อน: คำนวณสถิติ + กราฟ (poster/figs_v2)
    .venv/bin/python training/qc_poster_v2.py     # สร้าง HTML + PDF + PNG ด้วย Chrome headless
    .venv/bin/python training/qc_poster_v2.py --html
    .venv/bin/python training/qc_poster_v2.py --size A0

ทุกตัวเลขอ่านจาก poster/figs_v2/deep.json, training/work/qc/{eval/results.json, eval/dip_grid.json, split.json, leaky/}
ข้อสรุป (เช่น "ต่างกันอย่างมีนัยสำคัญหรือไม่") คำนวณจากตัวเลข ไม่ได้พิมพ์เอง · ถ้ายังมีช่องว่าง ⟦…⟧ จะหยุดพร้อมบอกชื่อ
"""
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402
import qc_figs as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "poster"
V2 = P / "figs_v2"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAGES = {"A0": (841, 1189), "A1": (594, 841)}                      # มม. (กว้าง, สูง)
SIZE = sys.argv[sys.argv.index("--size") + 1] if "--size" in sys.argv else "A1"
DESIGN_W = 841                                                      # ความกว้างที่ใช้จัดหน้า (มม.) ก่อนย่อ
FAMILY = {"E1": "YOLOv8n", "E2": "YOLO11n", "E3": "YOLO26n", "E4": "YOLOv8s", "E5": "YOLO11s", "E6": "YOLO26s",
          "E7": "YOLO11n-tiles", "E9": "YOLO11n←R4", "DIP": "DIP baseline"}
ARCH = {"E1": ("C2f + SPPF", "anchor-free, DFL"),
        "E2": ("C3k2 + SPPF + C2PSA", "anchor-free, DFL, DW-conv cls")}
# ความเร็วการเทรนบนเครื่องที่ว่าง: รอบแรก (แบ่งแบบรั่ว) ใช้ภาพเทรน 215 ภาพ ค่าตั้งเดียวกัน · อ่านจาก leaky/runs/*/results.csv
EXAMPLES = [("IMG_4770-2_jpg", "PASS", "good", "no hole; two stains boxed as stains, not holes"),
            ("IMG_4965-2_JPG", "PASS", "good", "printed fabric, no hole: nothing flagged"),
            ("IMG_4068_JPG", "FOUND", "good", "2 small holes, both found (0.74, 0.65)"),
            ("IMG_4209_JPG", "FAIL ✓ · 1 OF 2", "good", "seam hole missed, other found: still FAIL"),
            ("IMG_4384_JPG", "MISSED", "bad", "small hole called a stain (0.48) → PASS"),
            ("IMG_4841-2_JPG", "FALSE REJECT", "bad", "no hole; plain fabric boxed (0.19)")]
HERO = "IMG_4140_JPG"


def esc(s):
    return html.escape(str(s))


def pct(x):
    return f"{x * 100:.0f}%"


def ci_pct(c):
    return f"{c[0] * 100:.0f}–{c[1] * 100:.0f}%"


def ci2(c):
    return f"{c[0]:.2f}–{c[1]:.2f}"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


# ---------------- ภาพ: ผลทำนายพร้อมภาพขยายจุดรู ----------------
def draw_pred(stem, rows, labels=True):
    r = rows[stem]; R = F.ROWS[stem]; sx = R["orig_w"] / r["W"]
    img = F.full(stem); t = max(6, img.shape[1] // 450); sc = img.shape[1] / 1400
    for b, c in zip(r["gb"], r["gc"]):
        F.draw_box(img, b * sx, F.HOLE if c == 0 else F.STAIN, t, dash=True)
    for b, s, c in zip(r["b"], r["s"], r["c"]):
        F.draw_box(img, b * sx, F.PRED if c == 0 else (120, 120, 120), t,
                   label=f"{'hole' if c == 0 else 'stain'} {s:.2f}" if labels else None, scale=sc * 1.6)
    return img, r, sx


def put_label(img, box, text, color, fs, th):
    """ป้ายชื่อกล่องที่ไม่ล้นขอบภาพ: วางเหนือกล่องถ้ามีที่ ไม่งั้นวางใต้กล่อง และเลื่อนซ้ายให้อยู่ในภาพ"""
    H, W = img.shape[:2]
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x0, y0, x1, y1 = [int(v) for v in box]
    lx = int(min(max(0, x0), W - w - 8))
    ly = y0 if y0 - h - 10 >= 0 else min(H, y1 + h + 10)
    cv2.rectangle(img, (lx, ly - h - 10), (lx + w + 8, ly), color, -1)
    cv2.putText(img, text, (lx + 4, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def with_inset(stem, rows, width=1000, inset=True):
    img, r, sx = draw_pred(stem, rows)
    g, (ox, oy) = F.crop_garment(img)
    H, W = g.shape[:2]
    tgt = None
    if inset:
        hb = r["gb"][r["gc"] == 0]; hf = r["found"][r["gc"] == 0]
        if len(hb):
            tgt = (hb[~hf][0] if (~hf).any() else hb[0]) * sx          # รูที่พลาดก่อน ถ้ามี
        else:
            fp = [b for b, c, h in zip(r["b"], r["c"], r["hit"]) if c == 0 and not h]
            tgt = fp[0] * sx if fp else None
    if tgt is not None:
        cx, cy = (tgt[0] + tgt[2]) / 2 - ox, (tgt[1] + tgt[3]) / 2 - oy
        if max(tgt[2] - tgt[0], tgt[3] - tgt[1]) > 0.12 * W:
            tgt = None
    if tgt is not None:
        side = max(tgt[2] - tgt[0], tgt[3] - tgt[1]) * 2.8
        side = max(side, 0.11 * W)
        x0, y0 = int(max(0, cx - 0.40 * side)), int(max(0, cy - 0.62 * side)); x1, y1 = int(min(W, x0 + side)), int(min(H, y0 + side))
        clean, _, _ = draw_pred(stem, rows, labels=False)                  # ภาพขยายวาดจากภาพที่ไม่มีป้าย แล้วติดป้ายใหม่ให้พอดีกรอบ
        crop = clean[oy + y0:oy + y1, ox + x0:ox + x1].copy()
        isz = int(0.40 * W); k = isz / max(1, crop.shape[1])
        crop = cv2.resize(crop, (isz, int(crop.shape[0] * k)), interpolation=cv2.INTER_AREA)
        fs = 0.9 * 1.6 * (g.shape[1] / 1400) * 0.8; th = max(1, int(2 * 1.6 * g.shape[1] / 1400))
        for b, s_, c in zip(r["b"], r["s"], r["c"]):
            bb = b * sx - np.array([ox + x0, oy + y0, ox + x0, oy + y0])
            if bb[2] < 0 or bb[3] < 0 or bb[0] > x1 - x0 or bb[1] > y1 - y0:
                continue
            put_label(crop, bb * k, f"{'hole' if c == 0 else 'stain'} {s_:.2f}", F.PRED if c == 0 else (120, 120, 120), fs, th)
        bw = max(4, W // 200)
        crop = cv2.copyMakeBorder(crop, bw, bw, bw, bw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        crop = cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        ih, iw = crop.shape[:2]
        px = W - iw - bw if cx < W / 2 else bw
        py = H - ih - bw if cy < H / 2 else bw
        cv2.rectangle(g, (x0, y0), (x1, y1), (40, 40, 40), max(3, W // 300), cv2.LINE_AA)
        if py + ih <= H and px + iw <= W:
            g[py:py + ih, px:px + iw] = crop
    s = width / g.shape[1]
    out = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(V2 / f"ex_{stem}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])


def hole_strip(n=5, win=640):
    """รูจริงจากชุด test ขนาดตั้งแต่ p10 ถึง p70 ตัดหน้าต่างเท่ากัน (win px ที่ภาพเต็ม) ให้เห็นขนาดจริงเทียบกัน"""
    rows = [r for r in json.load(open(Q.QC / "split.json")) if r["split"] == "test" and r["holes"] > 0]
    holes = []
    for r in rows:
        gb, gc = F.gt_full(r["file"])
        for b in gb[gc == 0]:
            holes.append((float(np.sqrt((b[2] - b[0]) * (b[3] - b[1]))), r["file"], r["group"], b))
    sizes = np.array([h[0] for h in holes]); out, used = [], set()
    for q in np.linspace(10, 70, n):
        t = np.percentile(sizes, q)
        for h in sorted(holes, key=lambda h: abs(h[0] - t)):
            if h[2] not in used:
                used.add(h[2]); out.append((q, h)); break
    meta = []
    for k, (q, (sz, stem, g, b)) in enumerate(sorted(out, key=lambda x: x[1][0])):
        img = F.full(stem); H, W = img.shape[:2]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0, y0 = int(np.clip(cx - win / 2, 0, W - win)), int(np.clip(cy - win / 2, 0, H - win))
        F.draw_box(img, b, F.HOLE, 4, dash=True)
        cv2.imwrite(str(V2 / f"hole_{k}.jpg"), cv2.resize(img[y0:y0 + win, x0:x0 + win], (480, 480), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta.append(dict(stem=stem, px=sz, px640=sz * 640 / max(W, H)))
    (V2 / "holes.json").write_text(json.dumps(dict(win=win, holes=meta), indent=1))


def make_images(primary, th):
    hole_strip()
    d = __import__("pickle").loads((Q.EV / f"preds_{primary}_test.pkl").read_bytes())["preds"]
    rows = {r["stem"]: r for r in Q.per_image(d, "test", th)}
    for stem, *_ in EXAMPLES:
        with_inset(stem, rows, 1000, inset=True)
    with_inset(HERO, rows, 1800, inset=True)


# ---------------- ตาราง ----------------
def split_table(rows):
    out = []
    for s in ["train", "val", "test"]:
        r = [x for x in rows if x["split"] == s]
        gh = {x["group"] for x in r if x["holes"] > 0}
        out.append(f"<tr><td>{s}</td><td class=n>{len({x['group'] for x in r})}</td><td class=n>{len(gh)}</td><td class=n>{len(r)}</td>"
                   f"<td class=n>{sum(x['holes'] > 0 for x in r)}</td><td class=n>{sum(x['holes'] == 0 for x in r)}</td>"
                   f"<td class=n>{sum(x['holes'] for x in r)}</td><td class=n>{sum(x['stains'] for x in r)}</td>"
                   f"<td class=n>{sum(x['green'] for x in r)} / {sum(not x['green'] for x in r)}</td></tr>")
    return "\n".join(out)


def model_table(D, R, leaky_speed):
    ms = [n for n in D["order"] if n != "DIP"]
    ms = [D["primary"]] + [n for n in ms if n != D["primary"]]
    c = D["cost"]
    head = "<tr><th></th>" + "".join(f"<th class=n>{esc(FAMILY[n])}</th>" for n in ms) + "<th class=n>DIP baseline</th></tr>"
    gp = Q.EV / "dip_grid.json"
    n_grid = (lambda G: len(G["k"]) * len(G["median"]))(json.loads(gp.read_text())) if gp.exists() else "–"

    def row(label, vals, dip):
        return f"<tr><td>{label}</td>" + "".join(f"<td class=n>{v}</td>" for v in vals) + f"<td class=n>{dip}</td></tr>"
    rows = [
        row("Backbone blocks", [ARCH.get(n, ("–", "–"))[0] for n in ms], "Lab · median · μ+kσ"),
        row("Head", [ARCH.get(n, ("–", "–"))[1] for n in ms], "morphology + CC"),
        row("Parameters", [f"{c[n]['params'] / 1e6:.2f} M" for n in ms], "2 tuned (k, median)"),
        row("GFLOPs at 640²", [f"{c[n]['gflops']:.2f}" for n in ms], "–"),
        row("Initial weights", [c[n]["init"] for n in ms], "–"),
        row("Epochs run / kept", [f"{c[n]['epochs']} / {c[n]['best']}" + (" (early stop)" if c[n]["epochs"] < c[n]["epochs_set"] else "") for n in ms],
            f"{n_grid} settings tried"),
        row("Val mAP50 · 50-95 (kept)", [f"{c[n]['val_map50']:.3f} · {c[n]['val_map5095']:.3f}" for n in ms], "–"),
        row("Val hole F1 at τ*", [f"{D['val_f1'][n]:.3f}" for n in ms], f"{D['val_f1']['DIP']:.3f}"),
        row("τ* (from val)", [f"{D['th'][n]:.2f}" for n in ms], f"{D['th']['DIP']:.2f}"),
        row("s / epoch, free machine", [f"{leaky_speed[n]:.1f}" if n in leaky_speed else "–" for n in ms], "–"),
    ]
    return head + "\n".join(rows)


def results_table(D, R):
    out = []
    for n in D["order"]:
        r = D["res"][n]; c = D["ci"][n]; cls = ' class="ours"' if n == D["primary"] else (' class="base"' if n == "DIP" else "")
        out.append(f"<tr{cls}><td>{esc(FAMILY[n])}</td><td class=n>{D['th'][n]:.2f}</td>"
                   f"<td class=n>{r['P']:.3f}</td><td class=n>{r['R']:.3f}</td>"
                   f"<td class=n>{r['F1']:.3f}<small>{ci2(c['F1'])}</small></td>"
                   f"<td class=n>{r['AP50']:.3f}</td><td class=n>{r['AP5095']:.3f}</td><td class=n>{r['AP50_stain']:.3f}</td>"
                   f"<td class=n>{pct(r['TPR'])}<small>{ci_pct(c['TPR'])}</small></td>"
                   f"<td class=n>{pct(r['FRR'])}<small>{ci_pct(c['FRR'])}</small></td>"
                   f"<td class=n>{r['AUROC']:.3f}<small>{ci2(c['AUROC'])}</small></td>"
                   f"<td class=n>{D['ms'][n]:.0f}</td></tr>")
    return "\n".join(out)


def garment_table(D):
    order = D["order"]; G = {n: D["garments"][n] for n in order}; p = D["primary"]
    holed = sorted([g for g, v in G[p].items() if v["holes"] > 0], key=lambda g: -G[p][g]["holes"])
    good = [g for g, v in G[p].items() if v["holes"] == 0]
    tot = sum(G[p][g]["holes"] for g in holed)
    head = "<tr><th>Garment</th><th class=n>Photos</th><th class=n>Holes</th>" + "".join(f"<th class=n>{esc(FAMILY[n])}</th>" for n in order) + "</tr>"
    rows = []
    for g in holed:
        v = G[p][g]
        rows.append(f"<tr><td>#{g}</td><td class=n>{v['photos']}</td><td class=n>{v['holes']}</td>"
                    + "".join(f"<td class=n>{G[n][g]['found']}</td>" for n in order) + "</tr>")
    nph = sum(G[p][g]["photos"] for g in good)
    rows.append(f"<tr class=sum><td>{len(good)} garments, no hole</td><td class=n>{nph}</td><td class=n>0</td>"
                + "".join(f"<td class=n>{sum(G[n][g]['flagged_good'] for g in good)} rej.</td>" for n in order) + "</tr>")
    top2 = sum(sorted((G[p][g]["holes"] for g in holed), reverse=True)[:2])
    return head + "\n".join(rows), len(holed), tot, top2


def bg_table(D):
    out = []
    for key, lab in [("green", "green screen"), ("mannequin", "mannequin")]:
        cells = []
        for n in D["order"]:
            b = D["background"][n][key]
            cells.append(f"<td class=n>{pct(b['TPR'])} / {pct(b['FRR'])}</td>")
        b0 = D["background"][D["primary"]][key]
        out.append(f"<tr><td>{lab}</td><td class=n>{b0['n']} ({b0['holed']})</td>" + "".join(cells) + "</tr>")
    head = "<tr><th>Background</th><th class=n>Photos (holed)</th>" + "".join(f"<th class=n>{esc(FAMILY[n])}<br><small>TPR / FRR</small></th>" for n in D["order"]) + "</tr>"
    return head + "\n".join(out)


def leak_table(D, R):
    L = D["leaky"]; p = D["primary"]
    rows = []
    for n, lab in [("E2", "YOLO11n"), ("DIP", "DIP baseline")]:
        if n in L and n in D["res"]:
            rows.append(f"<tr><td>{lab} · hole F1</td><td class=n>{L[n]['F1']:.3f}</td><td class=n>{D['res'][n]['F1']:.3f}</td></tr>")
            rows.append(f"<tr><td>{lab} · AUROC</td><td class=n>{L[n]['AUROC']:.3f}</td><td class=n>{D['res'][n]['AUROC']:.3f}</td></tr>")
    return "\n".join(rows)


def examples_html():
    cells = []
    for stem, tag, cls, cap in EXAMPLES:
        cells.append(f'<figure><div class="exw"><img src="figs_v2/ex_{stem}.jpg"><span class="tag {cls}">{tag}</span></div>'
                     f'<figcaption><b>{esc(stem.replace("_JPG", "").replace("_jpg", ""))}</b> · {esc(cap)}</figcaption></figure>')
    return "\n".join(cells)


def hole_cells():
    H = json.loads((V2 / "holes.json").read_text())["holes"]
    return "".join(f'<figure><img src="figs_v2/hole_{k}.jpg"><figcaption>{h["px"]:.0f} / {h["px640"]:.0f} px</figcaption></figure>'
                   for k, h in enumerate(H))


def hero_conf(p, th):
    d = __import__("pickle").loads((Q.EV / f"preds_{p}_test.pkl").read_bytes())["preds"]
    r = [x for x in Q.per_image(d, "test", th) if x["stem"] == HERO][0]
    hits = r["s"][(r["c"] == 0) & r["hit"]]
    return f"{hits.max():.2f}" if len(hits) else "–"


# ---------------- ประกอบหน้า ----------------
def build():
    D = json.loads((V2 / "deep.json").read_text())
    R = json.loads((Q.EV / "results.json").read_text())
    rows = json.load(open(Q.QC / "split.json"))
    leaky_rows = json.load(open(Q.QC / "leaky" / "split.json"))
    import csv
    leaky_speed = {}
    for n in ["E1", "E2"]:
        f = Q.QC / "leaky" / "runs" / n / "results.csv"
        if f.exists():
            t = np.array([float(r["time"]) for r in csv.DictReader(open(f))]); leaky_speed[n] = float(np.median(np.diff(np.r_[0, t])))
    p = D["primary"]; r = D["res"][p]; c = D["ci"][p]
    others = [n for n in D["order"] if n not in (p, "DIP")]
    o = others[0] if others else None
    dip = D["res"].get("DIP")
    dl = D["delta"]
    test = [x for x in rows if x["split"] == "test"]
    gtab, n_holed_g, n_test_holes, top2 = garment_table(D)
    cm = D["confusion"]
    S = D["sweep"]; f1 = np.array(S["F1"]); th = np.array(S["th"])
    ok = th[f1 >= f1.max() - 0.05]
    E = D["errors"]
    hp = {k: sum(x["holes"] == k for x in rows) for k in range(5)}
    dg = D.get("dip_grid") or {}
    sig = lambda d: d["lo"] > 0 or d["hi"] < 0
    v = dict(
        prim=FAMILY[p], other=FAMILY[o] if o else "–", n_models=len(D["order"]) - (1 if "DIP" in D["order"] else 0),
        auc=f"{r['AUROC']:.2f}", auc_ci=ci2(c["AUROC"]), tpr=pct(r["TPR"]), tpr_ci=ci_pct(c["TPR"]), frr=pct(r["FRR"]), frr_ci=ci_pct(c["FRR"]),
        f1=f"{r['F1']:.2f}", f1_ci=ci2(c["F1"]), f1_3=f"{r['F1']:.3f}", ap=f"{r['AP50']:.3f}", ap95=f"{r['AP5095']:.3f}",
        dip_f1=f"{dip['F1']:.2f}" if dip else "–", dip_f1_3=f"{dip['F1']:.3f}" if dip else "–", dip_auc=f"{dip['AUROC']:.2f}" if dip else "–",
        dip_tpr=pct(dip["TPR"]) if dip else "–", dip_frr=pct(dip["FRR"]) if dip else "–",
        ms=f"{D['ms'][p]:.0f}", dip_ms=f"{D['ms']['DIP']:.0f}" if "DIP" in D["ms"] else "–", th=f"{D['th'][p]:.2f}",
        n_photos=len(rows), n_garm=len({x["group"] for x in rows}), n_test=len(test), n_test_g=len({x["group"] for x in test}),
        n_test_hole=sum(x["holes"] > 0 for x in test), n_test_good=sum(x["holes"] == 0 for x in test),
        n_holed_g=n_holed_g, n_test_holes=n_test_holes, top2=top2, top2_pct=f"{top2 / max(1, n_test_holes) * 100:.0f}",
        hp1=hp[1], hp2=hp[2], hp3=hp[3] + hp[4], hp0=hp[0], n_holed_photos=sum(x["holes"] > 0 for x in rows),
        p640=" · ".join(f"{q:.0f}" for q in D["data"]["p640"]), p50_640=f"{D['data']['p640'][1]:.0f}",
        pfull=" · ".join(f"{q:.0f}" for q in D["data"]["pfull"]), n_holes=D["data"]["n_holes"],
        leaky_groups=len({x["group"] for x in leaky_rows}), leaky_test_g=len({x["group"] for x in leaky_rows if x["split"] == "test"}),
        leaky_f1=f"{D['leaky']['E2']['F1']:.3f}", clean_f1=f"{D['res']['E2']['F1']:.3f}" if "E2" in D["res"] else "–",
        d_f1_o=f"{r['F1'] - D['res'][o]['F1']:+.2f}" if o else "–", d_f1_o_ci=f"{dl[o]['F1']['lo']:+.2f} … {dl[o]['F1']['hi']:+.2f}" if o else "–",
        d_f1_o_p=pval(dl[o]["F1"]["p"]) if o else "–", d_auc_o_p=pval(dl[o]["AUROC"]["p"]) if o else "–",
        d_auc_o=f"{r['AUROC'] - D['res'][o]['AUROC']:+.2f}" if o else "–",
        d_f1_dip=f"{r['F1'] - dip['F1']:+.2f}" if dip else "–", d_f1_dip_ci=f"{dl['DIP']['F1']['lo']:+.2f} … {dl['DIP']['F1']['hi']:+.2f}" if dip else "–",
        d_f1_dip_p=pval(dl["DIP"]["F1"]["p"]) if dip else "–",
        d_auc_dip=f"{r['AUROC'] - dip['AUROC']:+.2f}" if dip else "–", d_auc_dip_ci=f"{dl['DIP']['AUROC']['lo']:+.2f} … {dl['DIP']['AUROC']['hi']:+.2f}" if dip else "–",
        d_auc_dip_p=pval(dl["DIP"]["AUROC"]["p"]) if dip else "–",
        auc_dip_verdict="is significant" if dip and sig(dl["DIP"]["AUROC"]) else "is <b>not</b> significant",
        f1_o_verdict="cannot be told apart" if o and not sig(dl[o]["F1"]) else "differ",
        o_tpr=pct(D["res"][o]["TPR"]) if o else "–", o_frr=pct(D["res"][o]["FRR"]) if o else "–", o_auc=f"{D['res'][o]['AUROC']:.2f}" if o else "–",
        o_f1=f"{D['res'][o]['F1']:.2f}" if o else "–",
        cm_tp=cm["TP"], cm_fn=cm["FN"], cm_fp=cm["FP"], cm_tn=cm["TN"], dprime=f"{D['dprime']:.2f}",
        tau_lo=f"{ok.min():.2f}", tau_hi=f"{ok.max():.2f}", f1_max=f"{f1.max():.3f}", tau_best=f"{th[int(np.argmax(f1))]:.2f}",
        fp_p=sum(E[p].values()), fp_p_near=E[p]["near_hole"], fp_p_stain=E[p]["stain"], fp_p_none=E[p]["no_label"],
        fp_dip=sum(E["DIP"].values()) if "DIP" in E else "–", fp_dip_none=E["DIP"]["no_label"] if "DIP" in E else "–",
        size_p=" · ".join(f"{b['found']}/{b['n']}" for b in R[p]["size"]),
        dip_k=dg.get("best_k", "–"), dip_med=dg.get("best_median", "–"), dip_best=f"{dg.get('best', 0):.3f}", dip_worst=f"{dg.get('worst', 0):.3f}",
        nboot=f"{D['nboot']:,}", sp_o=f"{leaky_speed.get(o, float('nan')):.1f}" if o else "–", sp_p=f"{leaky_speed.get(p, float('nan')):.1f}",
        slow_p=f"{D['cost'][p]['s_epoch']:.1f}", slow_o=f"{D['cost'][o]['s_epoch']:.1f}" if o else "–",
        split_rows=split_table(rows), model_rows=model_table(D, R, leaky_speed), result_rows=results_table(D, R),
        garment_rows=gtab, bg_rows=bg_table(D), leak_rows=leak_table(D, R), examples=examples_html(),
        params_p=f"{D['cost'][p]['params'] / 1e6:.1f}", gflops_p=f"{D['cost'][p]['gflops']:.1f}",
        hole_cells=hole_cells(), hwin=json.loads((V2 / "holes.json").read_text())["win"],
        hero=HERO, hero_name=HERO.replace("_JPG", ""), hero_px=f"{max(F.ROWS[HERO]['hole_px_full']):.0f}",
        hero_w=max(F.ROWS[HERO]["orig_w"], F.ROWS[HERO]["orig_h"]), hero_conf=hero_conf(p, D["th"][p]),
    )
    pw, ph = PAGES[SIZE]; z = pw / DESIGN_W
    css = (CSS.replace("__PW__", str(pw)).replace("__PH__", str(ph)).replace("__ZOOM__", f"{z:.6f}")
              .replace("__DW__", str(DESIGN_W)).replace("__DH__", f"{ph / z:.2f}"))
    page = TEMPLATE.replace("__CSS__", css)
    for k, val in v.items():
        page = page.replace("⟦" + k + "⟧", str(val))
    left = re.findall(r"⟦(\w+)⟧", page)
    if left:
        raise SystemExit(f"ยังไม่ได้เติม: {left}")
    return page, D


CSS = r"""
  @page { size: __PW__mm __PH__mm; margin: 0; }
  html { zoom: __ZOOM__; background:#f2f1ed; }
  :root { --paper:#f2f1ed; --panel:#ffffff; --ink:#191919; --ink2:#5b5b5b; --rule:#e2e0da; --navy:#14284b; --navy2:#22406f;
    --blue:#257de0; --orange:#f47230; --aqua:#00b894; --hole:#c8352f; --stain:#e0a11e; --good:#0a8a1f; --crit:#dc3c3d;
    --sans:"Helvetica Neue","Sarabun",Arial,sans-serif; }
  * { box-sizing:border-box; }
  html,body { margin:0; }
  body { width:__DW__mm; height:__DH__mm; overflow:hidden; position:relative; font-family:var(--sans); font-size:18pt; line-height:1.3;
    color:var(--ink); background:var(--paper); -webkit-print-color-adjust:exact; print-color-adjust:exact; }
  .th { font-family:"Sarabun",var(--sans); font-size:16pt; color:var(--ink2); font-weight:400; }
  header { position:absolute; left:0; right:0; top:0; height:146mm; background:var(--navy); color:#fff; padding:12mm 18mm 0 18mm;
    display:grid; grid-template-columns:1fr 286mm; gap:14mm; }
  header::after { content:""; position:absolute; left:0; right:0; bottom:0; height:3mm; background:linear-gradient(90deg,var(--blue) 0 72%, var(--orange) 72% 100%); }
  .kicker { font-size:17pt; letter-spacing:.18em; color:#9fb7dc; font-weight:600; text-transform:uppercase; }
  h1 { font-size:72pt; line-height:1.02; margin:4mm 0 4mm; font-weight:700; letter-spacing:-.015em; }
  .sub { font-size:24pt; line-height:1.25; color:#dfe7f4; max-width:500mm; }
  .thai { font-family:"Sarabun",var(--sans); font-size:23pt; color:#b9c8e2; margin-top:2.5mm; }
  .team { font-size:18pt; color:#b9c8e2; margin-top:5mm; }
  .fill { color:#fff; border-bottom:.6mm dashed #9fb7dc; padding:0 1mm; }
  .kpis { align-self:start; margin-top:2mm; background:rgba(255,255,255,.06); border:.5mm solid rgba(255,255,255,.18); border-radius:3mm; padding:5mm 6mm 6mm; }
  .kpis .lab { font-size:14.5pt; color:#9fb7dc; letter-spacing:.08em; text-transform:uppercase; font-weight:600; margin-bottom:3mm; }
  .kgrid { display:grid; grid-template-columns:1fr 1fr; gap:4mm; }
  .kpi { background:#fff; color:var(--ink); border-radius:2mm; padding:3mm 4mm 3.2mm; }
  .kpi b { display:block; font-size:40pt; line-height:1; font-weight:700; color:var(--navy); }
  .kpi span { display:block; font-size:14.5pt; line-height:1.2; color:var(--ink2); margin-top:1.4mm; }
  .kpi.wide { grid-column:1 / -1; display:flex; align-items:baseline; gap:4mm; }
  .kpi.wide b { font-size:30pt; } .kpi.wide span { margin:0; }
  main { position:absolute; top:156mm; left:16mm; right:16mm; bottom:49mm; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:9mm; }
  .col { display:flex; flex-direction:column; gap:8mm; min-height:0; }
  .right { grid-column:span 2; display:flex; flex-direction:column; gap:8mm; min-height:0; }
  .twin { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:9mm; flex:1; min-height:0; }
  body.measure .grow { flex:none; }
  .panel { background:var(--panel); border-radius:2.5mm; padding:6.5mm 7.5mm 6mm; box-shadow:0 .4mm 0 rgba(0,0,0,.06); border-top:1.6mm solid var(--navy); }
  .grow { flex:1; }
  .sh { display:flex; align-items:baseline; gap:3.5mm; margin-bottom:3.5mm; padding-bottom:2.5mm; border-bottom:.4mm solid var(--rule); flex-wrap:wrap; }
  .sh .n { flex:none; align-self:center; width:12mm; height:12mm; border-radius:50%; background:var(--navy); color:#fff; font-weight:700; font-size:20pt; display:grid; place-items:center; }
  .sh h2 { font-size:27pt; line-height:1.05; margin:0; font-weight:700; color:var(--navy); }
  .sh .th { margin-left:auto; }
  p { margin:0 0 2.6mm; } b { font-weight:700; }
  .lead { font-size:18.5pt; line-height:1.34; }
  figure { margin:0; } img { display:block; width:100%; }
  figcaption, .cap { font-size:14.5pt; line-height:1.24; color:var(--ink2); margin-top:1.5mm; }
  .chart { margin:2mm 0 1mm; }
  table { width:100%; border-collapse:collapse; font-size:15pt; line-height:1.15; margin:1mm 0 2mm; }
  th { background:var(--navy); color:#fff; text-align:left; font-weight:600; padding:1.5mm 1.8mm; }
  td { padding:1.3mm 1.8mm; border-bottom:.35mm solid var(--rule); vertical-align:top; }
  td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  td small, th small { display:block; font-size:12pt; color:var(--ink2); font-weight:400; }
  th small { color:#c9d6ea; }
  tr.ours td { background:#eaf3fd; font-weight:700; } tr.ours td small { font-weight:400; }
  tr.base td { color:#555; } tr.sum td { border-top:.5mm solid var(--ink2); color:var(--ink2); }
  table.kv td:first-child { color:var(--ink2); white-space:nowrap; }
  table.kv td.n { white-space:normal; } table.kv { font-size:14.5pt; }
  table.res { font-size:16pt; } table.res td { padding:1.6mm 2mm; }
  .eq { background:#f5f6f8; border-left:1.2mm solid var(--navy2); border-radius:0 2mm 2mm 0; padding:2.2mm 3.5mm; margin:1.6mm 0 2.6mm; font-size:15.5pt; line-height:1.42; }
  .eq .katex { font-size:1.05em; }
  .eq .lab { font-weight:700; color:var(--navy2); font-size:13pt; letter-spacing:.06em; text-transform:uppercase; margin-right:1.5mm; }
  .flow { display:flex; flex-wrap:nowrap; justify-content:space-between; align-items:center; margin:0 0 3mm; font-size:14pt; }
  .flow span { border:.5mm solid var(--navy2); background:#eef2f8; border-radius:1.6mm; padding:1mm 1.8mm; white-space:nowrap; line-height:1.15; text-align:center; }
  .flow span b { display:block; color:var(--navy); }
  .flow i { font-style:normal; color:var(--navy2); font-weight:700; padding:0 .6mm; }
  .flow span.out { background:var(--navy); color:#fff; } .flow span.out b { color:#fff; }
  .strip { display:grid; gap:1.6mm; } .strip figcaption { text-align:center; font-size:13pt; margin-top:.6mm; }
  .s3x { grid-template-columns:repeat(3,1fr); margin:2mm 0 0; } .s3x img { aspect-ratio:4/3; object-fit:cover; border-radius:1mm; }
  .s6 { grid-template-columns:repeat(6,1fr); }
  .hstrip { display:grid; grid-template-columns:repeat(5,1fr); gap:1.6mm; margin-top:3mm; }
  .hstrip figure img { border-radius:1mm; } .hstrip figcaption { text-align:center; font-size:12.5pt; margin-top:.5mm; } .s6 img { aspect-ratio:3/4; object-fit:cover; border-radius:1mm; }
  .hero { position:relative; } .hero img { border-radius:1.5mm; }
  .stamp { position:absolute; right:4mm; top:4mm; font-weight:700; font-size:24pt; color:#fff; background:var(--crit); padding:1mm 4mm; border-radius:1.5mm; transform:rotate(-3deg); }
  .io { display:grid; grid-template-columns:24mm 1fr; gap:1mm 3mm; margin:0 0 2.6mm; }
  .io dt { font-weight:700; color:var(--navy2); } .io dd { margin:0; }
  .ex { display:grid; grid-template-columns:1fr 1fr; gap:3mm 4mm; }
  .exw { position:relative; aspect-ratio:4/3; background:#eceae4; border-radius:1.5mm; overflow:hidden; display:grid; place-items:center; }
  .exw img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
  .tag { position:absolute; left:1.5mm; top:1.5mm; color:#fff; font-weight:700; font-size:13pt; padding:.3mm 1.8mm; border-radius:1mm; letter-spacing:.03em; }
  .tag.good { background:var(--good); } .tag.bad { background:var(--crit); }
  .ex figcaption { font-size:14pt; margin-top:1mm; }
  .warn { border-left:1.6mm solid var(--crit); background:#fbeeec; padding:2mm 3.5mm; border-radius:0 2mm 2mm 0; font-size:15.5pt; margin:2mm 0; }
  .note { border-left:1.6mm solid var(--blue); background:#eef5fd; padding:2mm 3.5mm; border-radius:0 2mm 2mm 0; font-size:15.5pt; margin:2mm 0; }
  ul.tight { margin:0; padding-left:6mm; } ul.tight li { margin-bottom:1.6mm; } .big ul.tight { font-size:18.5pt; }
  .cm { display:grid; grid-template-columns:auto 1fr 1fr; gap:1mm; font-size:15pt; text-align:center; margin:1mm 0 2mm; }
  .cm div { padding:1.6mm 1mm; border-radius:1mm; } .cm .h { color:var(--ink2); font-weight:700; background:none; }
  .cm .ok { background:#e3f0fd; } .cm .er { background:#fde8e1; } .cm b { font-size:22pt; display:block; line-height:1.05; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:5mm; }
  footer { position:absolute; left:16mm; right:16mm; bottom:8mm; height:36mm; background:#fff; border-radius:2.5mm; padding:4mm 7mm;
    display:grid; grid-template-columns:1.45fr 1fr 27mm; gap:8mm; font-size:12.6pt; line-height:1.27; color:var(--ink2); }
  footer b { color:var(--ink); }
  footer .qr { display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; font-size:9.5pt; line-height:1.1; }
  footer .qr img { width:23mm; height:23mm; display:block; margin-bottom:0.8mm; }
"""

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Garment QC · hole detection poster</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'\\(',right:'\\)',display:false}]});check()"></script>
<style>__CSS__</style>
<script>
function check(){ // วัดว่าช่องไหนล้น: เขียนผลไว้ที่ body[data-overflow] (หน่วย mm)
  const out=[], mm=v=>Math.round(v*25.4/96);
  document.querySelectorAll('.col, .right, .twin > .col').forEach((c,i)=>{const o=c.scrollHeight-c.clientHeight; if(o>1) out.push('col'+i+':+'+mm(o));});
  document.querySelectorAll('.panel').forEach((p,i)=>{const o=p.scrollHeight-p.clientHeight; if(o>1) out.push('panel'+i+':+'+mm(o));});
  document.body.classList.add('measure');
  const free=[]; document.querySelectorAll('main > .col, .twin > .col').forEach((c,i)=>{const kids=[...c.children]; const last=kids[kids.length-1].getBoundingClientRect(); free.push(mm(c.getBoundingClientRect().bottom-last.bottom));});
  document.body.classList.remove('measure');
  document.body.dataset.overflow=out.join(' ')||'none'; document.body.dataset.free=free.join(',');
}
</script>
</head><body>
<header>
  <div>
    <div class="kicker">ICE 415 · Introduction to Image Processing · Term project 2026</div>
    <h1>Catching Holes Before a Garment Leaves the Factory</h1>
    <div class="sub">Whole-garment hole detection for final QC: a garment-level, leak-free benchmark of YOLO detectors against a classical DIP pipeline</div>
    <div class="thai">ตรวจหารูบนเสื้อทั้งตัวเพื่อคัดเสื้อก่อนออกจากโรงงาน · ทดสอบบนเสื้อ ⟦n_test_g⟧ ตัวที่โมเดลไม่เคยเห็น</div>
    <div class="team">Team <span class="fill">__</span> · Phongsagon Sartkeaw (66080502229) · Sheewarat Phayakkhanet (66080502255) · Department of <span class="fill">…</span>, King Mongkut’s University of Technology Thonburi · Advisor <span class="fill">…</span></div>
  </div>
  <div class="kpis">
    <div class="lab">Headline result · ⟦prim⟧ on ⟦n_test⟧ held-out photos of ⟦n_test_g⟧ garments</div>
    <div class="kgrid">
      <div class="kpi"><b>⟦tpr⟧</b><span>holed garments flagged<br>95% CI ⟦tpr_ci⟧</span></div>
      <div class="kpi"><b>⟦frr⟧</b><span>good garments rejected<br>95% CI ⟦frr_ci⟧</span></div>
      <div class="kpi"><b>⟦auc⟧</b><span>AUROC, PASS/FAIL score<br>95% CI ⟦auc_ci⟧</span></div>
      <div class="kpi"><b>⟦f1⟧</b><span>hole-box F1 (DIP baseline ⟦dip_f1⟧)<br>95% CI ⟦f1_ci⟧</span></div>
      <div class="kpi wide"><b>⟦ms⟧ ms</b><span>per photo on a laptop GPU (Apple M1 Pro) · ⟦params_p⟧ M parameters · ⟦gflops_p⟧ GFLOPs</span></div>
    </div>
  </div>
</header>

<main>
<!-- ============ คอลัมน์ 1 ============ -->
<div class="col">
  <section class="panel">
    <div class="sh"><span class="n">1</span><h2>Abstract</h2><span class="th">บทคัดย่อ</span></div>
    <p class="lead">Final inspection decides, garment by garment, whether a piece can ship. We cast hole detection as <b>whole-garment QC</b>: one photo in, PASS/FAIL out, with a box on every hole. From ⟦n_photos⟧ public photos of ⟦n_garm⟧ garments we built a split in which <b>no garment appears in two sets</b>, after finding that re-shoots of the same garment had leaked into a naive test set. On ⟦n_test_g⟧ unseen garments, ⟦prim⟧ flags ⟦tpr⟧ of holed-garment photos and rejects ⟦frr⟧ of good ones (AUROC ⟦auc⟧), at ⟦ms⟧ ms per photo. A tuned classical pipeline reaches hole F1 ⟦dip_f1⟧ against ⟦f1⟧. Misses come from holes hidden by prints, holes called stains, and small holes on seams. The test set holds only ⟦n_holed_g⟧ holed garments, so every number carries its 95% confidence interval.</p>
    <p style="margin:2.5mm 0 1mm"><b>Contributions</b></p>
    <ul class="tight">
      <li>A <b>garment-level split</b> of a public whole-garment set, audited for re-shoots with ORB + RANSAC and by eye.</li>
      <li>A <b>QC protocol</b>: model and τ chosen on val only; box metrics and PASS/FAIL metrics with garment-level bootstrap CIs and paired tests.</li>
      <li>An <b>error analysis</b> by hole size, background and garment, against a tuned DIP baseline from the course.</li>
    </ul>
  </section>

  <section class="panel">
    <div class="sh"><span class="n">2</span><h2>QC Setting</h2><span class="th">โจทย์: เสื้อหลุด QC</span></div>
    <dl class="io">
      <dt>Input</dt><dd>One photo of the <b>whole garment</b> (flat on a green screen or on a mannequin), 12–18 MP.</dd>
      <dt>Output</dt><dd><b>FAIL</b> if any hole box scores ≥ τ, else <b>PASS</b>; plus the boxes.</dd>
    </dl>
    <div class="hero"><img src="figs_v2/ex_⟦hero⟧.jpg"><div class="stamp">FAIL · 1 hole</div></div>
    <figcaption>Test photo ⟦hero_name⟧, never seen in training: one small hole (⟦hero_px⟧ px wide in a ⟦hero_w⟧-px photo), found at ⟦hero_conf⟧. Dashed red = label, blue = ⟦prim⟧; the inset enlarges the hole.</figcaption>
    <div class="hstrip">⟦hole_cells⟧</div>
    <figcaption>Typical test holes from five garments (p10 to p70 of all test hole sizes), each in the same ⟦hwin⟧ × ⟦hwin⟧-px window of the full photo. Number = √(w·h) at full resolution / at the 640 input.</figcaption>
    <p style="margin-top:2.5mm">A rejected piece usually has <b>one or two small holes</b>: of the ⟦n_holed_photos⟧ photos with holes, ⟦hp1⟧ show one, ⟦hp2⟧ two and ⟦hp3⟧ three or more. The median hole is only <b>⟦p50_640⟧ px</b> wide once the photo is shrunk to the 640-px network input.</p>
  </section>

  <section class="panel grow">
    <div class="sh"><span class="n">3</span><h2>Data · Split by Garment</h2><span class="th">ข้อมูลและการแบ่งชุด</span></div>
    <p>⟦n_photos⟧ photos (5184×3456 or 3024×4032) of ⟦n_garm⟧ garments, stain-hole-garment-bbox v3 [10], CC BY 4.0. Polygon labels → boxes, 2 classes: <b>hole</b>, <b>stain</b>.</p>
    <table><tr><th>Split</th><th class=n>Garm.</th><th class=n>with hole</th><th class=n>Photos</th><th class=n>Holed</th><th class=n>Good</th><th class=n>Holes</th><th class=n>Stains</th><th class=n>Green / mann.</th></tr>
    ⟦split_rows⟧</table>
    <figure class="chart"><img src="figs_v2/data.svg"><figcaption>Left: hole size at the network input (p10 · p50 · p90 = ⟦p640⟧ px; ⟦pfull⟧ px at full resolution). The finest YOLO feature map has a stride of 8 px, so the median hole spans about 4 cells. Right: holes per photo in each split.</figcaption></figure>
    <p style="margin-top:2mm"><b>Why split by garment.</b> The photographer re-shot many garments in later sessions (more holes, added stains, the back side), with file numbers up to ~900 apart. We matched all 60,378 pairs of the 348 files with ORB features + RANSAC [7, 8]: inlier counts split cleanly (56,503 pairs &lt; 5, 259 pairs ≥ 100), and ≥ 25 means same garment. 12 exact duplicates were dropped, then checked every garment by eye against its 6 nearest neighbours in Lab colour: ⟦n_photos⟧ photos → ⟦n_garm⟧ garments (unsure pairs merged).</p>
    <figure><img src="figs_qc/img_leak_mickey.jpg" style="border-radius:1mm"><figcaption>One garment: front (IMG_4104, 4628) and back (IMG_4751-2, 4755-2), shot ~650 file numbers apart.</figcaption></figure>
    <table style="margin-top:2.5mm"><tr><th>Test result</th><th class=n>first split<br><small>⟦leaky_groups⟧ groups, leaky</small></th><th class=n>garment split<br><small>⟦n_garm⟧ garments</small></th></tr>
    ⟦leak_rows⟧</table>
    <p class="cap">Both test sets have 69 photos but different garments, so the drop is an upper bound on the leak effect, not an exact measure.</p>
  </section>
</div>

<!-- ============ คอลัมน์ 2 ============ -->
<div class="col">
  <section class="panel">
    <div class="sh"><span class="n">4</span><h2>Method</h2><span class="th">ขั้นตอนและสมการ</span></div>
    <div class="flow"><span><b>photo</b>W×H</span><i>→</i><span><b>resize</b>640²</span><i>→</i><span><b>YOLO</b>8,400 cells</span><i>→</i><span><b>NMS</b>IoU .45</span><i>→</i><span><b>score</b>s<sub>g</sub>=max</span><i>→</i><span class="out"><b>s<sub>g</sub>≥τ?</b>FAIL</span></div>
    <div class="eq"><span class="lab">Input</span> \( r=\dfrac{640}{\max(W,H)},\quad (x',y')=r\,(x,y)+(p_x,p_y) \) (\(p\): padding)<br>
    <span class="lab">Head</span> class \( \hat p_k=\sigma(z_k) \); box side \( \hat d=\textstyle\sum_{i=0}^{15} i\cdot\mathrm{softmax}(\mathbf z)_i \times\) stride, strides 8 · 16 · 32</div>
    <div class="eq"><span class="lab">IoU · NMS</span> \( \mathrm{IoU}(A,B)=\dfrac{|A\cap B|}{|A\cup B|} \); drop box \(i\) if a kept box \(j\) of the same class has \(c_j&gt;c_i\) and \(\mathrm{IoU}\ge0.45\)</div>
    <div class="eq"><span class="lab">Assign</span> task-aligned [5]: \( t=\hat p^{\,0.5}\cdot\mathrm{IoU}^{6} \), top-10 anchors per label<br>
    <span class="lab">Loss [3, 4]</span> \( \mathcal L=7.5\,\mathcal L_{\mathrm{CIoU}}+0.5\,\mathcal L_{\mathrm{BCE}}+1.5\,\mathcal L_{\mathrm{DFL}} \)<br>
    \( \mathcal L_{\mathrm{CIoU}}=1-\mathrm{IoU}+\dfrac{\rho^2(\mathbf b,\mathbf b^{gt})}{c^2}+\alpha v,\ \ v=\tfrac{4}{\pi^2}\!\left(\arctan\tfrac{w^{gt}}{h^{gt}}-\arctan\tfrac{w}{h}\right)^{\!2} \)<br>
    \( \mathcal L_{\mathrm{DFL}}=-\big[(y_{i+1}-y)\log S_i+(y-y_i)\log S_{i+1}\big] \)</div>
    <div class="eq"><span class="lab">Optimiser</span> AdamW [6], \( \mathrm{lr}_0=\dfrac{0.002\cdot5}{4+n_c}=0.001667 \) (\(n_c=2\)), \( \mathrm{lr}(e)=\mathrm{lr}_0\big[(1-\tfrac{e}{E})\,0.99+0.01\big] \), weight decay \(5\cdot10^{-4}\), 3 warm-up epochs<br>
    <span class="lab">Kept epoch</span> \( e^*=\arg\max_e\,(0.1\,\mathrm{mAP}_{50}+0.9\,\mathrm{mAP}_{50:95})_{\text{val}} \)</div>
    <div class="eq"><span class="lab">QC rule</span> \( s_g=\max_{i:\,\text{class}=\text{hole}} c_i \), &nbsp;FAIL \( \iff s_g\ge\tau^* \), &nbsp;\( \tau^*=\arg\max_{\tau\in\{0.01,\dots,0.90\}} F_1^{\text{val}}(\tau) \), then frozen for test</div>
  </section>

  <section class="panel">
    <div class="sh"><span class="n">5</span><h2>Course Method: DIP Baseline</h2><span class="th">วิธีจากวิชา DIP</span></div>
    <div class="strip s6">
      <figure><img src="figs_qc/img_dip_0.jpg"><figcaption>photo</figcaption></figure><figure><img src="figs_qc/img_dip_1.jpg"><figcaption>HSV green</figcaption></figure>
      <figure><img src="figs_qc/img_dip_2.jpg"><figcaption>mask M</figcaption></figure><figure><img src="figs_qc/img_dip_3.jpg"><figcaption>contrast D</figcaption></figure>
      <figure><img src="figs_qc/img_dip_4.jpg"><figcaption>D &gt; T, morph.</figcaption></figure><figure><img src="figs_qc/img_dip_5.jpg"><figcaption>boxes</figcaption></figure>
    </div>
    <div class="eq"><span class="lab">Mask</span> \( G=[35&lt;H&lt;90]\wedge[S&gt;60] \), \( M=\mathrm{fill}(\neg G)\ominus B_{15} \) (mannequin: fixed torso window)<br>
    <span class="lab">Contrast</span> \( D=\big|\,G_{\sigma=1}*L-\operatorname{med}_m(L)\,\big| \) on Lab lightness \(L\), &nbsp;\( T=\mu_D+k\,\sigma_D \) inside \(M\)<br>
    <span class="lab">Blobs</span> \( B=\big((D&gt;T)\wedge M\big)\circ K_3\bullet K_5 \) → 8-connected components ≥ 40 px, score \( c=1-e^{-(\bar D-T)/T} \)</div>
    <figure class="chart"><img src="figs_v2/dip_grid.svg"><figcaption>All 24 settings scored on val; the best (k = ⟦dip_k⟧, median ⟦dip_med⟧, F1 ⟦dip_best⟧) was frozen before test. The whole grid stays below 0.09, so tuning is not what limits this method.</figcaption></figure>
    <p class="cap">On test: hole F1 <b>⟦dip_f1_3⟧</b>; it flags ⟦dip_tpr⟧ of holed photos but also ⟦dip_frr⟧ of good ones. Seams, prints and folds pass the threshold too: ⟦fp_dip_none⟧ of its ⟦fp_dip⟧ false boxes lie where nothing is labelled.</p>
  </section>

  <section class="panel">
    <div class="sh"><span class="n">6</span><h2>Models &amp; Training</h2><span class="th">รายละเอียดทุกโมเดล</span></div>
    <table class="kv">⟦model_rows⟧</table>
    <p class="cap">Same for both detectors: COCO-pretrained, 640 px, batch 16, max 100 epochs, early stop after 30 without gain, seed 0, deterministic. Augmentation: mosaic (off in the last 10 epochs), scale ±50%, translate ±10%, rotate ±10°, flip left-right and up-down 0.5, HSV jitter (0.015, 0.7, 0.4). Speed was measured on a free machine with 215 training photos; the final runs shared RAM with other apps (median ⟦other⟧ ⟦slow_o⟧ s, ⟦prim⟧ ⟦slow_p⟧ s per epoch), so their wall times are not compared.</p>
    <figure class="chart"><img src="figs_v2/train.svg"><figcaption>Top: val mAP50 per epoch (blue; the other model in gray). Bottom: box loss, train (blue) vs val (orange). Black line = kept epoch.</figcaption></figure>
  </section>
  <section class="panel grow">
    <div class="sh"><span class="n">7</span><h2>Before: a Close-Up Model</h2><span class="th">รอบก่อน: ภาพผ้าระยะใกล้</span></div>
    <table><tr><th>Held-out test</th><th class=n>Close-up (round 4)</th><th class=n>Whole garment (⟦prim⟧)</th></tr>
      <tr><td>Photos (defect / normal)</td><td class=n>171 (121 / 50)</td><td class=n>⟦n_test⟧ (⟦n_test_hole⟧ / ⟦n_test_good⟧)</td></tr>
      <tr><td>Hole F1</td><td class=n>0.293</td><td class=n>⟦f1_3⟧</td></tr>
      <tr><td>Defect photos flagged</td><td class=n>77%</td><td class=n>⟦tpr⟧</td></tr>
      <tr><td>Normal photos flagged</td><td class=n>48%</td><td class=n>⟦frr⟧</td></tr></table>
    <p class="cap">Round 4: YOLO11n on 8 public close-up fabric sets (hole, tear, loose thread), conf 0.14 from val, flip TTA + one box per defect. Different photos and classes: context, not a head-to-head test. Its "normal" close-ups also showed unlabelled stains and wear, one reason we moved to whole garments with stains labelled.</p>
  </section>

</div>

<!-- ============ คอลัมน์ 3–4 ============ -->
<div class="right">
  <section class="panel">
    <div class="sh"><span class="n">8</span><h2>Results on the Held-Out Test Set</h2><span class="th">ผลบนชุดทดสอบ: ⟦n_test⟧ ภาพ · เสื้อ ⟦n_test_g⟧ ตัว · τ และโมเดลเลือกจาก val ก่อนดู test</span></div>
    <table class="res"><tr><th>Method</th><th class=n>τ*</th><th class=n>P</th><th class=n>R</th><th class=n>F1<br><small>95% CI</small></th><th class=n>AP50</th><th class=n>AP50:95</th><th class=n>AP50<br><small>stain</small></th><th class=n>TPR<br><small>holed flagged</small></th><th class=n>FRR<br><small>good rejected</small></th><th class=n>AUROC<br><small>95% CI</small></th><th class=n>ms</th></tr>
    ⟦result_rows⟧</table>
    <p class="cap">P, R, F1, AP: hole boxes; a box is correct if IoU ≥ 0.5 with a label of the same class. TPR, FRR, AUROC: per photo, using the QC rule; "good" = no labelled hole (all ⟦n_test_good⟧ such test photos carry stains). ms: median time per photo after 3 warm-up photos (M1 Pro GPU via MPS, batch 1; DIP on CPU). Main model = best val F1, chosen before the test set was opened. CIs from a cluster bootstrap over garments, ⟦nboot⟧ resamples.</p>
    <figure class="chart"><img src="figs_v2/forest.svg"><figcaption>Point = test value, bar = 95% CI.</figcaption></figure>
  </section>

  <div class="twin">
    <div class="col">
      <section class="panel">
        <div class="sh"><span class="n">9</span><h2>Is the Difference Real?</h2><span class="th">ทดสอบความต่างแบบจับคู่</span></div>
        <figure class="chart"><img src="figs_v2/delta.svg"></figure>
        <div class="eq"><span class="lab">Paired cluster bootstrap</span> draw ⟦n_test_g⟧ garments with replacement (all their photos together), score both methods on the <b>same</b> draw: \( \Delta^{*}_b=m_{A}^{*b}-m_{B}^{*b} \), \(b=1..B\), \(B\)=⟦nboot⟧ [9]<br>
        CI \( =[\Delta^*_{(2.5\%)},\,\Delta^*_{(97.5\%)}] \), &nbsp;\( p=2\min\{P(\Delta^*\le0),\,P(\Delta^*\ge0)\} \)</div>
        <ul class="tight">
          <li><b>⟦prim⟧ vs ⟦other⟧</b>: ΔF1 ⟦d_f1_o⟧ (CI ⟦d_f1_o_ci⟧, ⟦d_f1_o_p⟧), ΔAUROC ⟦d_auc_o⟧ (⟦d_auc_o_p⟧). On ⟦n_test_g⟧ garments the two detectors ⟦f1_o_verdict⟧.</li>
          <li><b>⟦prim⟧ vs DIP</b>: ΔF1 ⟦d_f1_dip⟧ (CI ⟦d_f1_dip_ci⟧, ⟦d_f1_dip_p⟧). The garment-level gap ΔAUROC ⟦d_auc_dip⟧ (CI ⟦d_auc_dip_ci⟧, ⟦d_auc_dip_p⟧) ⟦auc_dip_verdict⟧ with this few garments.</li>
        </ul>
      </section>

      <section class="panel">
        <div class="sh"><span class="n">10</span><h2>The QC Bell Curve</h2><span class="th">กราฟระฆัง: คะแนนเสื้อดี vs เสื้อมีรู</span></div>
        <figure class="chart"><img src="figs_v2/bell.svg"></figure>
        <div class="eq"><span class="lab">Fit</span> \( \mathcal N(s;\mu,\sigma^2)=\dfrac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(s-\mu)^2}{2\sigma^2}} \), &nbsp;
          \( d'=\dfrac{\mu_+-\mu_-}{\sqrt{(\sigma_+^2+\sigma_-^2)/2}}= \) <b>⟦dprime⟧</b><br>
          <span class="lab">QC</span> \( \mathrm{TPR}=\tfrac{TP}{TP+FN},\quad \mathrm{FRR}=\tfrac{FP}{FP+TN} \)</div>
        <div class="two" style="grid-template-columns:78mm 1fr; align-items:center">
          <div><div class="cm"><div class="h"></div><div class="h">holed</div><div class="h">good</div>
            <div class="h">FAIL</div><div class="ok"><b>⟦cm_tp⟧</b>TP</div><div class="er"><b>⟦cm_fp⟧</b>FP</div>
            <div class="h">PASS</div><div class="er"><b>⟦cm_fn⟧</b>FN</div><div class="ok"><b>⟦cm_tn⟧</b>TN</div></div>
            </div>
          <p class="cap">Photos at τ* = ⟦th⟧ (rows: decision, columns: truth). Scores are bounded and skewed (most good photos score 0), so the normal fit is only a summary; AUROC is the distribution-free measure.</p>
        </div>
      </section>

      <section class="panel">
        <div class="sh"><span class="n">11</span><h2>ROC &amp; Precision–Recall</h2><span class="th">กราฟ ROC และ PR</span></div>
        <figure class="chart"><img src="figs_v2/roc_pr.svg"></figure>
        <div class="eq"><span class="lab">AUROC</span> \( =P(s^+&gt;s^-)+\tfrac12P(s^+=s^-) \) (Mann–Whitney) [12]<br>
        <span class="lab">AP</span> \( =\tfrac{1}{101}\sum_{r\in\{0,.01,..,1\}}\hat p(r),\ \hat p(r)=\max_{\tilde r\ge r}p(\tilde r) \) [11]; &nbsp;AP50:95 = mean over IoU 0.50, 0.55 … 0.95<br>
        \( P=\tfrac{TP}{TP+FP},\ R=\tfrac{TP}{TP+FN},\ F_1=\tfrac{2PR}{P+R} \)</div>
      </section>
      <section class="panel grow">
        <div class="sh"><span class="n">12</span><h2>Threshold Sensitivity</h2><span class="th">ผลเมื่อเปลี่ยน τ</span></div>
        <figure class="chart"><img src="figs_v2/sweep.svg"></figure>
        <p class="cap">⟦prim⟧ on test. Test F1 stays within 0.05 of its peak (⟦f1_max⟧ at τ = ⟦tau_best⟧) for τ from ⟦tau_lo⟧ to ⟦tau_hi⟧, so τ* = ⟦th⟧ chosen on val sits on a wide plateau. A plant can trade TPR for FRR along the right panel.</p>
      </section>
    </div>

    <div class="col">

      <section class="panel">
        <div class="sh"><span class="n">13</span><h2>Where It Fails</h2><span class="th">วิเคราะห์ความผิดพลาด</span></div>
        <figure class="chart"><img src="figs_v2/size.svg"><figcaption>Recall by hole size at τ* (found / labelled).</figcaption></figure>
        <figure class="chart"><img src="figs_v2/errors.svg"><figcaption>False hole boxes at τ*. ⟦prim⟧: ⟦fp_p_near⟧ of ⟦fp_p⟧ sit on a real hole but with IoU &lt; 0.5 (box too large or split), ⟦fp_p_stain⟧ on a stain, ⟦fp_p_none⟧ on unlabelled fabric.</figcaption></figure>
        <table><caption class="cap" style="caption-side:top;text-align:left;margin-bottom:1mm">Holes found per test garment at τ*: <b>⟦top2⟧ of ⟦n_test_holes⟧ holes (⟦top2_pct⟧%) sit on 2 garments</b>, so box F1 hinges on few garments.</caption>
        ⟦garment_rows⟧</table>
        <table>⟦bg_rows⟧</table>
      </section>

      <section class="panel">
        <div class="sh"><span class="n">14</span><h2>Test Photos: Hits and Misses</h2><span class="th">ภาพจริงจากชุดทดสอบ</span></div>
        <div class="ex">⟦examples⟧</div>
        <p class="cap" style="margin-top:2mm">⟦prim⟧ at τ* = ⟦th⟧ flags ⟦cm_tp⟧ of ⟦n_test_hole⟧ holed photos and passes ⟦cm_tn⟧ of ⟦n_test_good⟧ hole-free ones. Every garment shown has 0–2 small holes, as in factory QC. Insets enlarge the hole (or the false box); dashed = label, blue = model.</p>
      </section>

      <section class="panel grow big">
        <div class="sh"><span class="n">15</span><h2>Conclusion &amp; Limits</h2><span class="th">สรุปและข้อจำกัด</span></div>
        <ul class="tight">
          <li><b>Works for QC:</b> ⟦prim⟧ flags ⟦tpr⟧ of holed photos and rejects ⟦frr⟧ of good ones (AUROC ⟦auc⟧) in ⟦ms⟧ ms, from a 640-px view of a 12–18 MP photo.</li>
          <li><b>Learning beats hand-tuned DIP</b> on hole boxes (F1 ⟦f1⟧ vs ⟦dip_f1⟧, ⟦d_f1_dip_p⟧), whereas ⟦prim⟧ and ⟦other⟧ cannot be told apart here (⟦d_f1_o_p⟧).</li>
          <li><b>Limits:</b> ⟦n_holed_g⟧ holed test garments, one studio and one photographer; ⟦other⟧ trades TPR ⟦o_tpr⟧ for FRR ⟦o_frr⟧; 1280-px training did not fit in 16 GB.</li>
          <li><b>Next:</b> grouped k-fold over all ⟦n_garm⟧ garments for tighter CIs; 1280-px tiles for small holes; our own fixed QC station with back-lighting.</li>
        </ul>
      </section>
    </div>
  </div>
</div>
</main>

<footer>
  <div><b>References</b> &nbsp;[1] G. Jocher, J. Qiu. Ultralytics YOLO11, 2024. [2] G. Jocher, A. Chaurasia, J. Qiu. Ultralytics YOLOv8, 2023. [3] Z. Zheng et al. Distance-IoU loss, AAAI 2020. [4] X. Li et al. Generalized focal loss, NeurIPS 2020. [5] C. Feng et al. TOOD: task-aligned one-stage object detection, ICCV 2021. [6] I. Loshchilov, F. Hutter. Decoupled weight decay regularization, ICLR 2019. [7] E. Rublee et al. ORB, ICCV 2011. [8] M. Fischler, R. Bolles. RANSAC, CACM 1981. [9] B. Efron, R. Tibshirani. An Introduction to the Bootstrap, 1993. [11] T.-Y. Lin et al. Microsoft COCO, ECCV 2014. [12] J. Hanley, B. McNeil. The meaning of the area under a ROC curve, Radiology 1982.</div>
  <div><b>Data &amp; images</b> &nbsp;[10] leandro-pinto, stain-hole-garment-bbox v3, Roboflow Universe, CC BY 4.0. All garment photos on this poster come from this set; none were taken or edited by the team.
  <b>Setup</b> MacBook Pro, Apple M1 Pro (8P+2E CPU, 16-core GPU), 16 GB; training and timing on the GPU via PyTorch MPS · Python 3.14 · PyTorch 2.15 · Ultralytics 8.4.212 · OpenCV 5.0 · NumPy 2.5 · Matplotlib 3.11 · seed 0, deterministic mode; bootstrap seed 0.
  <b>Pipeline</b> qc_group → qc_make_dataset → qc_train → qc_dip_baseline → qc_eval → qc_deep → qc_poster_v2. <b>Code</b> github.com/PHSK04/ice415-garment-hole-qc · <b>Website + live demo</b> phsk04.github.io/ice415-garment-hole-qc · every number is from the held-out test split unless marked val.</div>
  <div class="qr"><img src="ice415/figs/qr_site.svg" alt="QR code to the project website"><b>website · demo</b></div>
</footer>
</body></html>
"""


def render(htmlp):
    pdf = htmlp.with_suffix(".pdf"); png = htmlp.with_name(htmlp.stem + "_preview.png")
    url = htmlp.resolve().as_uri()
    base = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=25000", "--run-all-compositor-stages-before-draw"]
    dom = subprocess.run(base + ["--dump-dom", url], capture_output=True, text=True, timeout=240).stdout
    m = re.search(r'data-overflow="([^"]*)"', dom); f = re.search(r'data-free="([^"]*)"', dom)
    print("overflow:", m.group(1) if m else "(check ไม่ได้รัน: KaTeX โหลดไม่สำเร็จ?)", "| free mm per column:", f.group(1) if f else "?")
    subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", url], capture_output=True, timeout=240)
    pw, ph = PAGES[SIZE]; wpx, hpx = round(pw / 25.4 * 96), round(ph / 25.4 * 96)   # หน้าที่ 96 dpi
    subprocess.run(base + [f"--window-size={wpx},{hpx}", f"--force-device-scale-factor={3179 / wpx:.4f}", f"--screenshot={png}", url],
                   capture_output=True, timeout=240)
    print("เขียน", pdf.name, png.name)


def main():
    D = json.loads((V2 / "deep.json").read_text())
    if "--html" not in sys.argv or not (V2 / f"ex_{HERO}.jpg").exists():
        make_images(D["primary"], D["th"][D["primary"]])
    page, D = build()
    out = P / "poster_v2.html"; out.write_text(page)
    print("เขียน", out)
    if "--html" not in sys.argv:
        render(out)


if __name__ == "__main__":
    main()
