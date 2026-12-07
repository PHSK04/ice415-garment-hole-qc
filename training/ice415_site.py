"""
Project website (static, no external files or CDNs) for the ICE 415 term project -> docs/ (served by GitHub Pages).

    .venv/bin/python training/ice415_site.py

Every number comes from poster/ice415/results.json and extra.json, the same files as the poster and report.
"""
import json
import pickle
import re
import shutil
import sys
from html import escape
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PO = ROOT / "poster" / "ice415"
FIG = PO / "figs"
REPO = "https://github.com/PHSK04/ice415-garment-hole-qc"
DATA_ZIP = f"{REPO}/releases/latest"
TEAM = [("Phongsagon Sartkeaw", "66080502229"), ("Sheewarat Phayakkhanet", "66080502255")]

R = json.loads((PO / "results.json").read_text())
X = json.loads((PO / "extra.json").read_text())


def pct(v):
    return f"{100 * v:.0f}%"


def f2(v):
    return f"{v:.2f}"


def copy_assets():
    for d in ["files", "img", "img/test"]:
        (DOCS / d).mkdir(parents=True, exist_ok=True)
    # the team's final poster is poster_v2 (training/qc_poster_v2.py, rendered at A1 and at A0)
    for src, dst in [(ROOT / "poster" / "poster_v2_A0.pdf", "files/ICE415_poster_A0.pdf"),
                     (ROOT / "poster" / "poster_v2_A1.pdf", "files/ICE415_poster_A1.pdf"),
                     (ROOT / "report" / "ICE415_report.pdf", "files/ICE415_report.pdf"),
                     (ROOT / "presentation" / "ICE415_Team9_presentation.pdf", "files/ICE415_presentation.pdf"),
                     (ROOT / "presentation" / "ICE415_Team9_presentation.pptx", "files/ICE415_presentation.pptx"),
                     (ROOT / "notebooks" / "dip_pipeline_demo.ipynb", "files/dip_pipeline_demo.ipynb")]:
        shutil.copy(src, DOCS / dst)
    im = cv2.imread(str(ROOT / "poster" / "poster_v2_A1_preview.png"))
    cv2.imwrite(str(DOCS / "img" / "poster.jpg"), cv2.resize(im, (1400, round(im.shape[0] * 1400 / im.shape[1])), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 86])
    names = ["compare.svg", "roc_pr.svg", "sweep.svg", "param.svg", "trace.svg", "data_hist.svg", "hero.jpg"]
    names += [f"step_{k}" for k in ["0_input.jpg", "1_mask.jpg", "2_bandpass.jpg", "3_tophat.jpg", "4_binary.jpg", "5_regions.jpg"]]
    names += [f"step_z_{k}.jpg" for k in ["input", "bandpass", "tophat", "binary", "result"]]
    names += [f"sample_{k}.jpg" for k in range(6)] + [f"close_{k}.jpg" for k in range(4)]
    names += [f"fail_{k}.jpg" for k in range(6)]
    for n in names:
        shutil.copy(FIG / n, DOCS / "img" / n)
    # live demo: the in-browser detector from web/ (ONNX Runtime Web; loads best.onnx + model.json from its own folder)
    (DOCS / "demo").mkdir(exist_ok=True)
    for n in ["index.html", "best.onnx", "model.json"]:
        shutil.copy(ROOT / "web" / n, DOCS / "demo" / n)


def gallery():
    """Every test photo: labels, our FAIL boxes, YOLO11n boxes, and both decisions."""
    po = pickle.loads((Q.EV / "preds_OURS_test.pkl").read_bytes())["preds"]
    py = pickle.loads((Q.EV / "preds_E2_test.pkl").read_bytes())["preds"]
    to, ty = R["tau"], R["th"]["E2"]
    rows = []
    for path in sorted((Q.DS / "images" / "test").glob("*.jpg")):
        stem = path.stem; img = cv2.imread(str(path)); H, W = img.shape[:2]
        gb, gc = Q.gt("test", stem, W, H)
        for b, c in zip(gb, gc):
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (61, 85, 200) if c == 0 else (170, 170, 170), 3 if c == 0 else 2)
        _, bo, so, co = po[stem]; _, by, sy, cy = py[stem]
        for b, s, c in zip(by, sy, cy):
            if c == 0 and s >= ty:
                x0, y0, x1, y1 = map(int, b)
                cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (168, 110, 59), 2)
        for b, s in zip(bo, so):
            if s >= to:
                cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (46, 150, 232), 3)
        sc = 760 / max(H, W)
        cv2.imwrite(str(DOCS / "img" / "test" / f"{stem}.jpg"), cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        S_o = float(so.max()) if len(so) else 0.0
        hy = sy[cy == 0]; S_y = float(hy.max()) if len(hy) else 0.0
        rows.append(dict(stem=stem, holes=int((gc == 0).sum()), stains=int((gc == 1).sum()), green=bool(Q.SR[stem].get("green", True)),
                         so=round(S_o, 2), sy=round(S_y, 2), fo=S_o >= to, fy=S_y >= ty))
    return rows


CSS = """
:root { --ink:#1F2430; --muted:#5B6270; --line:#D5D8DE; --panel:#F3F4F6; --amber:#E8962E; --amberd:#B66A0C; --teal:#2F8F89;
        --red:#C8553D; --purple:#6C5B9E; --head:#161A22; }
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
body { margin:0; color:var(--ink); background:#fff; font:16px/1.55 "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial,
       "Noto Sans Thai", "Leelawadee UI", Tahoma, sans-serif; }
a { color:var(--teal); }
header { background:var(--head); color:#fff; padding:44px 24px 36px; }
.wrap { max-width:1100px; margin:0 auto; padding:0 24px; }
header .wrap { padding:0; }
.eyebrow { color:var(--amber); font-weight:700; letter-spacing:.22em; font-size:13px; text-transform:uppercase; }
h1 { font-size:clamp(28px, 4.4vw, 46px); line-height:1.12; margin:10px 0 10px; letter-spacing:-.01em; }
.th { color:#AEB4C0; font-size:18px; margin:0 0 14px; }
.team { color:#C9CDD4; font-size:15px; }
.team b { color:#fff; font-weight:600; }
.btns { display:flex; flex-wrap:wrap; gap:10px; margin-top:22px; }
.btn { display:inline-block; padding:10px 16px; border-radius:8px; background:#262C38; color:#fff; text-decoration:none; font-weight:600;
       font-size:15px; border:1px solid #3A4150; }
.btn.primary { background:var(--amber); border-color:var(--amber); color:#1F2430; }
.btn:hover { filter:brightness(1.12); }
nav { position:sticky; top:0; z-index:5; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line); backdrop-filter:blur(6px); }
nav .wrap { display:flex; gap:18px; overflow-x:auto; white-space:nowrap; padding:10px 24px; font-size:14px; }
nav a { color:var(--muted); text-decoration:none; font-weight:600; }
nav a:hover { color:var(--ink); }
section { padding:40px 0 8px; }
h2 { font-size:26px; margin:0 0 6px; }
h2 small { font-size:15px; color:var(--muted); font-weight:400; margin-left:8px; }
h3 { font-size:18px; margin:22px 0 6px; }
p { margin:8px 0 12px; max-width:78ch; }
.cap { font-size:14px; color:var(--muted); margin:6px 0 18px; max-width:none; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:12px; margin:16px 0; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
.kpi .v { font-size:32px; font-weight:700; color:var(--amberd); line-height:1.1; }
.kpi .l { font-size:14px; color:var(--muted); }
.kpi .c { font-size:13px; color:var(--muted); margin-top:4px; }
.note { background:#F3F1F8; border-left:4px solid var(--purple); padding:12px 16px; border-radius:4px; margin:14px 0; }
.note.teal { background:#EEF6F5; border-color:var(--teal); }
.note.amber { background:#FDF4E7; border-color:var(--amber); }
table { border-collapse:collapse; width:100%; font-size:15px; margin:10px 0 4px; }
th { background:#232834; color:#fff; text-align:left; padding:7px 10px; font-weight:600; }
td { padding:6px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
tr:nth-child(even) td { background:#F7F8F9; }
tr.ours td { background:#FDF1E1; font-weight:700; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.ci { color:var(--muted); font-weight:400; font-size:13px; }
.scroll { overflow-x:auto; }
img { max-width:100%; display:block; }
.row { display:grid; gap:8px; }
.r6 { grid-template-columns:repeat(6, 1fr); } .r5 { grid-template-columns:repeat(5, 1fr); } .r4 { grid-template-columns:repeat(4, 1fr); }
.r3 { grid-template-columns:repeat(3, 1fr); } .r2 { grid-template-columns:repeat(2, 1fr); }
@media (max-width:760px) { .r6, .r5 { grid-template-columns:repeat(3, 1fr); } .r4, .r3, .r2 { grid-template-columns:1fr 1fr; } }
.tile { position:relative; } .tile img { width:100%; border-radius:6px; }
.tag { position:absolute; left:6px; top:6px; background:rgba(22,26,34,.85); color:#fff; font-size:12px; font-weight:700; padding:2px 7px; border-radius:4px; }
.flow { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }
.st { border:2px solid var(--teal); border-radius:8px; padding:6px 10px; font-size:14px; background:#fff; }
.st b { color:var(--teal); display:block; font-size:13px; }
.st.out { border-color:var(--amber); } .st.out b { color:var(--amberd); }
.eq { font-family:Cambria, "Cambria Math", "Times New Roman", serif; }
.fx { display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:8px 24px; background:var(--panel); border-left:4px solid var(--teal);
      padding:14px 18px; border-radius:4px; font-size:15px; }
.fx b { color:var(--teal); font-size:12px; letter-spacing:.06em; margin-right:4px; }
.fails { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:18px; }
.fails img { width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:6px; }
.fails .tag { background:var(--red); }
.fails p { font-size:14.5px; margin:6px 0 0; }
.filters { display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 14px; }
.filters button { border:1px solid var(--line); background:#fff; border-radius:20px; padding:6px 14px; font:inherit; font-size:14px; cursor:pointer; }
.filters button.on { background:var(--ink); color:#fff; border-color:var(--ink); }
.gal { display:grid; grid-template-columns:repeat(auto-fill, minmax(240px, 1fr)); gap:14px; }
.card { border:1px solid var(--line); border-radius:8px; overflow:hidden; background:#fff; }
.card img { width:100%; aspect-ratio:3/2; object-fit:contain; background:#EEF0F2; cursor:zoom-in; }
.card .m { padding:8px 10px; font-size:13.5px; line-height:1.45; }
.pill { display:inline-block; padding:0 7px; border-radius:10px; font-size:12px; font-weight:700; }
.pill.fail { background:#FBE3DD; color:#9B3A27; } .pill.pass { background:#E2F2EF; color:#1F6B66; }
.pill.ok { background:#E2F2EF; color:#1F6B66; } .pill.bad { background:#FBE3DD; color:#9B3A27; }
.legend { font-size:14px; color:var(--muted); }
.legend span { display:inline-block; width:22px; height:0; border-top:3px solid; vertical-align:middle; margin:0 6px 0 12px; }
dialog { border:none; padding:0; border-radius:8px; max-width:min(96vw, 1100px); }
dialog img { max-height:86vh; }
dialog::backdrop { background:rgba(0,0,0,.72); }
pre { background:#161A22; color:#E6E8EC; padding:14px 16px; border-radius:8px; overflow-x:auto; font-size:14px; line-height:1.5; }
code { font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:.92em; }
.check td:first-child { font-weight:700; white-space:nowrap; }
footer { margin-top:48px; padding:26px 0 40px; border-top:1px solid var(--line); color:var(--muted); font-size:14px; }
"""


def build(rows):
    res, ci, tau, P_ = R["res"], R["ci"], R["tau"], R["params"]
    o, y = res["OURS"], res["E2"]
    tc = R["trace_counts"]; n_holes = len(R["trace"]); found = tc["found (correct)"]
    ab = R["ablation"]
    team = " · ".join(f"<b>{escape(n)}</b> ({i})" for n, i in TEAM)
    order = [("OURS", "Ours · classical pipeline"), ("DIP", "First DIP try"), ("E1", "YOLOv8n (DL baseline)"), ("E2", "YOLO11n (DL baseline)")]
    ci_ = lambda n, k, f: f'<span class="ci">[{f(ci[n][k][0])}–{f(ci[n][k][1])}]</span>'
    trs = "".join(f'<tr{" class=ours" if n == "OURS" else ""}><td>{lab}</td><td class="n">{pct(res[n]["TPR"])} {ci_(n, "TPR", pct)}</td>'
                  f'<td class="n">{pct(res[n]["FRR"])} {ci_(n, "FRR", pct)}</td><td class="n">{f2(res[n]["AUROC"])} {ci_(n, "AUROC", f2)}</td>'
                  f'<td class="n">{f2(res[n]["F1"])} {ci_(n, "F1", f2)}</td><td class="n">{f2(R["f1_val"][n])}</td></tr>' for n, lab in order)
    abr = "".join(f'<tr{" class=ours" if k == "full pipeline" else ""}><td>{k}</td><td class="n">{v["f1_val"]:.2f}</td><td class="n">{v["F1"]:.2f}</td>'
                  f'<td class="n">{pct(v["TPR"])}</td><td class="n">{pct(v["FRR"])}</td><td class="n">{v["AUROC"]:.2f}</td></tr>' for k, v in ab.items())
    steps = [("step_0_input.jpg", "input"), ("step_1_mask.jpg", "S1 mask"), ("step_2_bandpass.jpg", "S2 band-pass"),
             ("step_3_tophat.jpg", "S3 top-hat"), ("step_4_binary.jpg", "S4–S5 regions"), ("step_5_regions.jpg", "S6–S7 result")]
    fails = [("S6 colour gate", "IMG_4143 · hole missed", f"Light bouncing inside the magenta shirt makes the torn edge more saturated: colour shift 0.10 &gt; 0.05, so S6 calls it a stain ({tc['S6 · colour-shift gate']} test holes lost this way). Fix: compare hue only."),
             ("S3 polarity → S6 area", "IMG_4099 · hole missed", "The backing shows through, so the hole is brighter than the cloth; the black top-hat keeps only thin dark rims (&lt; 300 px). Fix: add a white top-hat."),
             ("S1 mask → S6", "IMG_0427 · good garment rejected", "The gap between sleeve and body stays in the mask and is a dark, hole-sized slit (1,493 px, elongation 5.2): it passes every gate. Fix: remove the arms in S1."),
             ("S5 fragments → S7 IoU", "IMG_4072 · right decision, wrong box", "A lighter flap splits the tear into three slivers; the best box overlaps the label by IoU 0.42 &lt; 0.5. Fix: merge parallel fragments."),
             ("S3 + S6: print", "IMG_4780-2 · good garment rejected", "Printed black stripes are narrower than the 21-px element, slit-shaped and colourless: score 0.87. Fix: reject repeated parallel regions."),
             ("S6 colour gate: grey stain", "IMG_4848 · good garment rejected", "A thin grey stain on grey cloth has no colour shift (0.004), so the stain gate lets it through. Fix: back-light shows whether light passes.")]
    fl = "".join(f'<div><div class="tile"><img loading="lazy" src="img/fail_{k}.jpg" alt="{escape(t)}"><span class="tag">{tag}</span></div>'
                 f'<p><b>{t}.</b> {c}</p></div>' for k, (tag, t, c) in enumerate(fails))
    n_ok = sum(r["fo"] == (r["holes"] > 0) for r in rows)
    data = json.dumps(rows)
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finding Small Holes in New Garments with Classical DIP · ICE 415</title>
<meta name="description" content="ICE 415 term project: whole-garment hole QC with a classical image-processing pipeline; poster, report, code, data and every test result.">
<style>{CSS}</style></head><body>
<header><div class="wrap">
<div class="eyebrow">ICE 415 Introduction to Image Processing · Term project · KMUTT</div>
<h1>Finding Small Holes in New Garments with Classical DIP</h1>
<p class="th">ตรวจหารูเล็กบนเสื้อผ้าใหม่ ด้วยการประมวลผลภาพแบบดั้งเดิม (deep learning เป็นแค่ baseline)</p>
<div class="team">{team}</div>
<div class="btns">
<a class="btn primary" href="files/ICE415_report.pdf">Report (6 pages, PDF)</a>
<a class="btn primary" href="demo/">Live demo (runs in your browser)</a>
<a class="btn" href="files/ICE415_poster_A1.pdf">Poster A1 (PDF)</a>
<a class="btn" href="files/ICE415_poster_A0.pdf">Poster A0 (PDF)</a>
<a class="btn" href="files/ICE415_presentation.pdf">Slides, 6-minute talk (PDF)</a>
<a class="btn" href="files/ICE415_presentation.pptx">Slides (PowerPoint)</a>
<a class="btn" href="{REPO}">Code (GitHub)</a>
<a class="btn" href="{REPO}/blob/main/notebooks/dip_pipeline_demo.ipynb">Notebook</a>
<a class="btn" href="{DATA_ZIP}">Dataset + ground truth</a>
</div></div></header>
<nav><div class="wrap"><a href="#summary">Summary</a><a href="#poster">Poster</a><a href="#demo">Live demo</a><a href="#data">Data</a><a href="#method">Method</a>
<a href="#results">Results</a><a href="#failures">Failures</a><a href="#browse">All test photos</a><a href="#run">Run it</a><a href="#checklist">Handbook checklist</a></div></nav>
<main class="wrap">

<section id="summary">
<h2>Summary <small>สรุป</small></h2>
<p>From one photo of a whole, new garment our pipeline decides <b>PASS</b> or <b>FAIL</b> and boxes each hole. It uses <b>no learning</b>:
a garment mask, a log-domain band-pass done in the Fourier domain, a black top-hat, a threshold, connected components and four shape and
colour gates. All parameters and the threshold τ were chosen on 13 validation garments; the 17 test garments were scored once.
YOLO11n and YOLOv8n are deep-learning <b>baselines only</b>, trained and scored on the same split.</p>
<p class="cap" style="font-size:15px;color:var(--ink)">ระบบรับภาพเสื้อทั้งตัว 1 ภาพ แล้วตัดสินว่า ผ่าน / ไม่ผ่าน พร้อมกรอบที่รู โดยไม่ใช้การเรียนรู้ของเครื่อง
ค่าพารามิเตอร์ทั้งหมดเลือกจากชุด validation แล้ววัดผลบนชุดทดสอบ (เสื้อที่ไม่เคยเห็น) เพียงครั้งเดียว</p>
<div class="kpis">
<div class="kpi"><div class="v">{pct(o["TPR"])}</div><div class="l">holed photos flagged (TPR)</div><div class="c">YOLO11n {pct(y["TPR"])}</div></div>
<div class="kpi"><div class="v">{pct(o["FRR"])}</div><div class="l">good photos rejected (FRR)</div><div class="c">YOLO11n {pct(y["FRR"])} · first DIP try {pct(res["DIP"]["FRR"])}</div></div>
<div class="kpi"><div class="v">{f2(o["AUROC"])}</div><div class="l">garment AUROC</div><div class="c">95% CI {f2(ci["OURS"]["AUROC"][0])}–{f2(ci["OURS"]["AUROC"][1])} · YOLO11n {f2(y["AUROC"])}</div></div>
<div class="kpi"><div class="v">{found}/{n_holes}</div><div class="l">test holes boxed (IoU ≥ 0.5)</div><div class="c">hole F1 {f2(o["F1"])} · YOLO11n {f2(y["F1"])}</div></div>
</div>
<div class="note amber"><b>Honest result.</b> The classical pipeline is far below the deep-learning baseline, and its validation F1 ({f2(R["f1_val"]["OURS"])})
did not hold on test ({f2(o["F1"])}). We report this drop instead of re-tuning on test, and Section&nbsp;5 of the report traces every missed
hole to the stage that lost it: the gates lost {tc["S6 · colour-shift gate"] + tc["S6 · area gate"] + tc["S6 · clutter gate"]} of {n_holes}.</div>
</section>

<section id="poster">
<h2>Poster <small>A1 portrait</small></h2>
<a href="files/ICE415_poster_A1.pdf"><img loading="lazy" src="img/poster.jpg" alt="ICE 415 poster" style="border:1px solid var(--line);border-radius:6px"></a>
<p class="cap">Click for the A1 PDF. The same poster is also available at <a href="files/ICE415_poster_A0.pdf">A0</a>.</p>
</section>

<section id="demo">
<h2>Live demo <small>runs in your browser</small></h2>
<p><a class="btn primary" href="demo/">Open the detector</a></p>
<p>Drop in a photo of fabric and the page draws a box on each hole, tear or loose thread. The model (YOLO11n exported to ONNX, 11 MB)
runs on your own computer with ONNX Runtime Web: the photo is not uploaded anywhere. This is the detector from our close-up round
(poster panel 7), trained on close-up fabric photos, so it works best on close-ups of the cloth.</p>
</section>

<section id="data">
<h2>Dataset and ground truth</h2>
<p><i>stain-hole-garment-bbox</i> v3 by leandro-pinto, Roboflow Universe, <b>CC BY 4.0</b>. None of the photos were taken by us.
336 unique photos (12 exact duplicates removed) of <b>79 garments</b>; labels are boxes of class <i>hole</i> and <i>stain</i> by the dataset author.
We grouped photos of the same garment (ORB + RANSAC, ≥ 25 inliers, plus two eye checks) and split <b>by garment</b>:
49 / 13 / 17 garments = 216 / 51 / 69 photos (train / val / test). No garment is in two sets.</p>
<div class="row r6">{"".join(f'<div class="tile"><img loading="lazy" src="img/sample_{k}.jpg"></div>' for k in range(6))}</div>
<div class="row r4" style="margin-top:8px">{"".join(f'<img loading="lazy" src="img/close_{k}.jpg" style="border-radius:6px">' for k in range(4))}</div>
<p class="cap">Six training photos and four holes up close. Red = hole label, grey = stain label.</p>
<img loading="lazy" src="img/data_hist.svg" style="width:min(100%,720px)" alt="hole size and holes per photo">
<p class="cap">Hole size √(w·h) at full resolution (median 250 px; the median hole covers 0.35 % of the photo) and holes per photo.</p>
</section>

<section id="method">
<h2>Method <small>S1–S7, no learning</small></h2>
<div class="flow">
<div class="st"><b>S1 mask</b>HSV hue / Lab + Otsu</div><div class="st"><b>S2 band-pass</b>log L, FFT, DoG σ 1.5 / {P_["sigma"]}</div>
<div class="st"><b>S3 top-hat</b>black, {P_["se"]}×{P_["se"]}</div><div class="st"><b>S4 threshold</b>T &gt; {P_["t"]:.2f}</div>
<div class="st"><b>S5 regions</b>opening, components</div><div class="st"><b>S6 gates</b>area, elongation, colour, edges</div>
<div class="st out"><b>S7 decide</b>FAIL if max s ≥ {tau:.2f}</div></div>
<div class="row r6">{"".join(f'<div class="tile"><img loading="lazy" src="img/{f}"><span class="tag">{t}</span></div>' for f, t in steps)}</div>
<div class="row r5" style="margin-top:8px">{"".join(f'<img loading="lazy" src="img/step_z_{k}.jpg" style="border-radius:6px">' for k in ["input", "bandpass", "tophat", "binary", "result"])}</div>
<p class="cap">Test photo IMG_4068 after each stage; bottom row: the upper hole up close. Red = hole label, amber = our FAIL box.</p>
<div class="fx">
<div><b>S2</b> <span class="eq"><i>R</i> = <i>G</i><sub>1.5</sub> ∗ ln <i>L</i> − <i>G</i><sub>σ</sub> ∗ (<i>M</i> ln <i>L</i>) / (<i>G</i><sub>σ</sub> ∗ <i>M</i>)</span>, Gaussians applied as
<span class="eq">ℱ<sup>−1</sup>[ℱ · e<sup>−2π²σ²(<i>u</i>²+<i>v</i>²)</sup>]</span></div>
<div><b>S3</b> <span class="eq"><i>T</i> = (<i>R</i> • <i>B</i>) − <i>R</i></span>, closing with a square <i>B</i></div>
<div><b>S1 OTSU</b> <span class="eq"><i>t</i>* = argmax ω<sub>0</sub>ω<sub>1</sub>(μ<sub>0</sub> − μ<sub>1</sub>)²</span></div>
<div><b>S6</b> <span class="eq"><i>e</i> = √(λ<sub>1</sub>/λ<sub>2</sub>)</span>; colour shift <span class="eq">Σ<sub><i>k</i></sub>|med<sub>in</sub>ρ<sub><i>k</i></sub> − med<sub>ring</sub>ρ<sub><i>k</i></sub>|</span>, ρ<sub><i>k</i></sub> = <i>I<sub>k</sub></i>/Σ<i>I</i></div>
<div><b>S7</b> <span class="eq"><i>s</i> = 1 − e<sup>−<i>d</i></sup></span>, <i>d</i> = 90th pct of <i>T</i>; FAIL ⇔ max <i>s</i> ≥ τ</div>
<div><b>CHOICE</b> θ*, τ* = argmax F1<sub>val</sub> over {R["n_settings"]:,} settings; test scored once</div>
</div>
</section>

<section id="results">
<h2>Results on the 17 unseen test garments <small>69 photos</small></h2>
<div class="scroll"><table>
<tr><th>Method</th><th class="n">TPR</th><th class="n">FRR</th><th class="n">AUROC</th><th class="n">Hole F1</th><th class="n">val F1</th></tr>
{trs}</table></div>
<p class="cap">[ ] = 95 % CI, cluster bootstrap over garments (2,000 resamples). τ chosen on val for every method.
TPR = TP/(TP+FN), FRR = FP/(FP+TN), AUROC = P(S<sub>+</sub> &gt; S<sub>−</sub>), F1 = 2PR/(P+R) with IoU ≥ 0.5.</p>
<div class="row r2"><img loading="lazy" src="img/compare.svg" alt="comparison"><img loading="lazy" src="img/param.svg" alt="parameter study"></div>
<p class="cap">Left: the same numbers with intervals. Right: parameter study (top-hat size): val chose 21 px; hollow marks are test, computed afterwards.</p>
<img loading="lazy" src="img/roc_pr.svg" alt="ROC and PR curves">
<p class="cap">ROC of the garment score, precision–recall of hole boxes, and our test scores with fitted normals (d′ = {X["d_ours"]:.2f}; YOLO11n {X["d_yolo"]:.2f}).</p>
<img loading="lazy" src="img/sweep.svg" alt="threshold sweep">
<p class="cap">Our method as the threshold τ moves; the best test τ would only give F1 {X["f1_test_max"]:.2f}, so the val→test drop is not a threshold problem.</p>
<h3>Ablation</h3>
<div class="scroll"><table><tr><th>Stage removed</th><th class="n">val F1</th><th class="n">test F1</th><th class="n">TPR</th><th class="n">FRR</th><th class="n">AUROC</th></tr>{abr}</table></div>
</section>

<section id="failures">
<h2>Failure cases <small>which stage failed, and why</small></h2>
<div class="fails">{fl}</div>
<img loading="lazy" src="img/trace.svg" alt="stage trace" style="width:min(100%,760px);margin-top:18px">
<p class="cap">Where each of the {n_holes} labelled test holes was lost.</p>
</section>

<section id="browse">
<h2>Every test photo <small>69 photos, scored once</small></h2>
<p class="legend">Box colours: <span style="border-color:#C8553D"></span>hole label <span style="border-color:#AAAAAA"></span>stain label
<span style="border-color:#E8962E"></span>our FAIL box <span style="border-color:#3B6EA8"></span>YOLO11n box (baseline)</p>
<p class="cap" style="margin-top:0">Our decision is right on {n_ok} of {len(rows)} photos. Click a photo to enlarge.</p>
<div class="filters" id="flt">
<button data-f="all" class="on">All ({len(rows)})</button><button data-f="holed">Holed</button><button data-f="good">Good</button>
<button data-f="right">Ours right</button><button data-f="miss">Ours: holed but PASS</button><button data-f="fr">Ours: good but FAIL</button>
</div>
<div class="gal" id="gal"></div>
<dialog id="dlg"><img id="big" alt=""></dialog>
</section>

<section id="run">
<h2>Run it</h2>
<pre><code>git clone {REPO}.git && cd ice415-garment-hole-qc
python3 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt
# dataset: unzip the release file in the repository root (or download v3 from Roboflow, then qc_group.py + qc_make_dataset.py)
python training/dip_qc.py search      # parameter study on VAL
python training/dip_qc.py final       # run once on VAL and TEST
python training/ice415_results.py     # all numbers and figures
jupyter notebook notebooks/dip_pipeline_demo.ipynb</code></pre>
<p>The notebook runs every stage on test photos and re-computes the test numbers above (TPR {pct(o["TPR"])}, FRR {pct(o["FRR"])}, AUROC {f2(o["AUROC"])}).
Details: <a href="{REPO}#readme">README</a>.</p>
</section>

<section id="checklist">
<h2>Handbook checklist</h2>
<div class="scroll"><table class="check">
<tr><th>Requirement</th><th>Where</th></tr>
<tr><td>Deliverables</td><td>code + README + dataset link (GitHub), 6-page report (PDF), slides for the 6-minute talk (PDF, PowerPoint), poster A1/A0</td></tr>
<tr><td>1 · measurable answer</td><td>hole boxes by the dataset author; PASS/FAIL per photo (report §2)</td></tr>
<tr><td>2 · ≥ 40 images, cited</td><td>336 photos, 79 garments, CC BY 4.0, cited [8] (report §2)</td></tr>
<tr><td>3 · ≥ 3 course techniques</td><td>colour spaces, Otsu, Fourier filtering, morphology, connected components and moments, Canny (report §3)</td></tr>
<tr><td>4 · no off-the-shelf DL core</td><td>pipeline has no learned part; YOLO11n/YOLOv8n declared baselines</td></tr>
<tr><td>5 · ≥ 3 failure cases</td><td>6 cases with stage and measured values + stage trace (report §5)</td></tr>
<tr><td>6 · numbers</td><td>TPR, FRR, AUROC, P/R/F1 with 95 % CIs, paired tests, ablation, parameter study (report §4)</td></tr>
<tr><td>Own angle (1.4)</td><td>B: unseen garments only, stains on every good test garment · C: two methods compared on the same split</td></tr>
<tr><td>Bonus claimed</td><td>F1, F3, F4 (F2 not claimed), evidence in report §6</td></tr>
<tr><td>Tuning vs testing</td><td>all tuning on val; test scored once; stated in report §3</td></tr>
</table></div>
</section>
</main>
<footer><div class="wrap">ICE 415 term project · {team} · King Mongkut’s University of Technology Thonburi.<br>
Photos: <i>stain-hole-garment-bbox</i> v3 by leandro-pinto, Roboflow Universe, CC BY 4.0 (boxes by the author; none of the photos were taken by us).
Charts, diagrams and code: ours.</div></footer>
<script>
const ROWS = {data};
const gal = document.getElementById("gal"), dlg = document.getElementById("dlg"), big = document.getElementById("big");
const test = {{ all: r => true, holed: r => r.holes > 0, good: r => r.holes === 0, right: r => r.fo === (r.holes > 0),
  miss: r => r.holes > 0 && !r.fo, fr: r => r.holes === 0 && r.fo }};
function pill(f, truth) {{ return `<span class="pill ${{f ? "fail" : "pass"}}">${{f ? "FAIL" : "PASS"}}</span> <span class="pill ${{f === truth ? "ok" : "bad"}}">${{f === truth ? "right" : "wrong"}}</span>`; }}
function draw(k) {{
  gal.innerHTML = ROWS.filter(test[k]).map(r => `<div class="card"><img loading="lazy" src="img/test/${{r.stem}}.jpg" alt="${{r.stem}}" data-s="${{r.stem}}">
  <div class="m"><b>${{r.stem}}</b> · ${{r.green ? "green screen" : "mannequin"}}<br>truth: ${{r.holes ? r.holes + " hole" + (r.holes > 1 ? "s" : "") : "good"}}${{r.stains ? ", " + r.stains + " stain" + (r.stains > 1 ? "s" : "") : ""}}<br>
  ours: S = ${{r.so.toFixed(2)}} ${{pill(r.fo, r.holes > 0)}}<br>YOLO11n: S = ${{r.sy.toFixed(2)}} ${{pill(r.fy, r.holes > 0)}}</div></div>`).join("");
}}
document.getElementById("flt").addEventListener("click", e => {{
  if (!e.target.dataset.f) return;
  document.querySelectorAll("#flt button").forEach(b => b.classList.toggle("on", b === e.target)); draw(e.target.dataset.f);
}});
gal.addEventListener("click", e => {{ if (e.target.dataset.s) {{ big.src = e.target.src; dlg.showModal(); }} }});
dlg.addEventListener("click", () => dlg.close());
draw("all");
</script>
</body></html>'''


def new_tabs(page):
    """every link that leaves the page (PDFs, demo, GitHub) opens in a new tab; #section links stay in this tab"""
    return re.sub(r'<a (?![^>]*\btarget=)([^>]*\bhref="(?!#)[^"]*")', r'<a target="_blank" rel="noopener" \1', page)


def main():
    DOCS.mkdir(exist_ok=True)
    copy_assets()
    rows = gallery()
    (DOCS / "index.html").write_text(new_tabs(build(rows)))
    (DOCS / ".nojekyll").write_text("")
    size = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file())
    print(f"docs/ written: {len(rows)} test photos, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
