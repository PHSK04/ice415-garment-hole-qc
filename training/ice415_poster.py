"""
ICE 415 poster on the course template (ICE415_Project_Poster_Template: A0 portrait, 8 panels in the template's places,
course colours, template fonts).  Reads poster/ice415/results.json (training/ice415_results.py); every number comes from it.

    .venv/bin/python training/ice415_poster.py            # images + HTML + PDFs (A0 and A1) + preview PNG
    .venv/bin/python training/ice415_poster.py --html     # HTML only (images already made)

Minimum text at A0 (template page 3): title 60 pt, panel header 32, body 21, Thai body 19, caption 18, references 16.
A1 version = the same page shrunk to 70.7 % (the handbook allows printing A1 at ~70 %).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ice415_results as IR  # noqa: E402
import dip_qc as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "poster" / "ice415"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONTS = "file:///Applications/Microsoft%20PowerPoint.app/Contents/Resources/DFonts"

# template geometry, mm (read from ICE415_Project_Poster_Template.pdf)
PANELS = {
    1: (30.5, 147.3, 246.4, 228.6), 2: (30.5, 396.2, 246.4, 665.5),
    3: (297.2, 147.3, 246.6, 585.0), 4: (297.2, 752.6, 246.6, 309.1),
    5: (564.1, 147.3, 246.4, 385.0), 6: (564.1, 552.6, 246.4, 310.0), 7: (564.1, 882.9, 246.4, 178.8),
    8: (30.5, 1071.8, 780.0, 86.4),
}
INK, MUTED, AMBER, TEAL, RED, PURPLE = "#1F2430", "#6B7280", "#E8962E", "#2F8F89", "#C8553D", "#6C5B9E"
BADGE = {1: INK, 2: INK, 3: TEAL, 4: PURPLE, 5: AMBER, 6: RED, 7: INK, 8: INK}
HEAD = {1: ("Problem &amp; Motivation", "ปัญหาและเหตุผล"), 2: ("Dataset &amp; Ground Truth", "ชุดข้อมูลและเฉลยอ้างอิง"),
        3: ("Method", "วิธีการ"), 4: ("Our Own Twist", "มุมของเราเอง"), 5: ("Quantitative Results", "ผลเชิงตัวเลข"),
        6: ("Failure Cases", "กรณีที่พัง"), 7: ("Conclusion &amp; Limits", "สรุปและข้อจำกัด"),
        8: ("References &amp; Image Credits", "เอกสารอ้างอิงและเครดิตภาพ")}

CSS = """
@font-face { font-family:'CalibriP'; src:url('__F__/Calibri.ttf'); font-weight:400; font-style:normal; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibrib.ttf'); font-weight:700; font-style:normal; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibrii.ttf'); font-weight:400; font-style:italic; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibriz.ttf'); font-weight:700; font-style:italic; }
@page { size: __PW__mm __PH__mm; margin:0; }
* { box-sizing:border-box; margin:0; padding:0; }
html { zoom:__Z__; }
body { width:841mm; height:1189mm; position:relative; overflow:hidden; background:#fff; color:#1F2430;
       font-family:'CalibriP', Calibri, Tahoma, sans-serif; font-size:22pt; line-height:1.22;
       -webkit-print-color-adjust:exact; print-color-adjust:exact; }
.th, .thai { font-family:Tahoma, sans-serif; }
.hdr { position:absolute; left:0; top:0; width:841mm; height:137.2mm; background:#161A22; }
.logo { position:absolute; left:30.6mm; top:15.9mm; display:grid; grid-template-columns:repeat(3,7.6mm); gap:2.1mm; }
.logo i { width:7.6mm; height:7.6mm; background:#3A4150; display:block; }
.logo i.a { background:#E8962E; }
.eyebrow { position:absolute; left:78.8mm; top:16.6mm; font-family:Arial, sans-serif; font-weight:700; font-size:23.8pt;
           letter-spacing:0.42em; color:#E8962E; }
.title { position:absolute; left:30.5mm; top:41.5mm; font-family:Arial, sans-serif; font-weight:700; font-size:66pt; color:#fff;
         letter-spacing:-0.005em; white-space:nowrap; }
.ttl-th { position:absolute; left:30.5mm; top:79mm; font-family:Tahoma, sans-serif; font-size:30.2pt; color:#9AA1AE; }
.team { position:absolute; left:30.5mm; top:106.5mm; font-style:italic; font-size:25pt; color:#C9CDD4; }
.team b { font-style:normal; color:#E8962E; font-weight:700; }
.panel { position:absolute; background:#F3F4F6; border:0.44mm solid #D5D8DE; }
.badge { position:absolute; left:10.8mm; top:10.8mm; width:26.7mm; height:26.7mm; border-radius:50%; color:#fff;
         font-family:Arial, sans-serif; font-weight:700; font-size:33.8pt; display:grid; place-items:center; }
.ph { position:absolute; left:43.7mm; top:11.2mm; font-family:Arial, sans-serif; font-weight:700; font-size:34pt; line-height:1.1; }
.phs { position:absolute; left:43.7mm; top:25.4mm; font-family:Tahoma, sans-serif; font-size:23pt; color:#6B7280; }
.body { position:absolute; left:12.7mm; right:12.7mm; top:45mm; bottom:9mm; display:flex; flex-direction:column; gap:5mm; }
p { font-size:22pt; }
.q { font-weight:700; }
.th19 { font-family:Tahoma, sans-serif; font-size:19.5pt; line-height:1.3; color:#374151; }
.cap { font-size:18.5pt; line-height:1.2; color:#374151; }
.capm { font-size:18.5pt; line-height:1.2; color:#6B7280; }
.red { color:#C8553D; } .amber { color:#B66A0C; } .teal { color:#2F8F89; } .purple { color:#6C5B9E; }
b.amb { color:#B66A0C; }
table { border-collapse:collapse; width:100%; font-size:21pt; }
th { background:#232834; color:#fff; font-weight:700; text-align:left; padding:1.6mm 2.2mm; font-size:20.5pt; line-height:1.15; }
td { padding:1.5mm 2.2mm; border-bottom:0.3mm solid #D5D8DE; background:#fff; line-height:1.15; }
tr:nth-child(odd) td { background:#F3F4F6; }
tr.ours td { background:#FDF1E1; font-weight:700; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
td .ci { font-weight:400; font-size:18pt; color:#6B7280; display:block; }
img { display:block; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:3mm; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:3mm; }
.tile { position:relative; }
.tile img { width:100%; border-radius:1.2mm; }
.tag { position:absolute; left:2mm; top:2mm; background:rgba(22,26,34,.84); color:#fff; font-size:18pt; font-weight:700;
       padding:0.6mm 2.2mm; border-radius:1mm; }
.flow { display:grid; grid-template-columns:repeat(4, 1fr); column-gap:7mm; row-gap:9mm; position:relative; }
.st { background:#fff; border:0.5mm solid #2F8F89; border-radius:2mm; padding:2mm 2.4mm; min-height:30mm; position:relative; }
.st .sn { font-family:Arial, sans-serif; font-weight:700; color:#2F8F89; font-size:18.5pt; line-height:1.1; }
.st .op { font-size:18.5pt; line-height:1.15; margin-top:0.8mm; }
.st.io { border-color:#9AA1AE; } .st.io .sn { color:#4B5260; }
.st.out { border-color:#E8962E; border-width:0.8mm; } .st.out .sn { color:#B66A0C; }
.st:not(:last-child)::after { content:''; position:absolute; top:50%; right:-6.6mm; width:5.4mm; height:0.9mm; background:#2F8F89; }
.st:not(:last-child)::before { content:''; position:absolute; top:calc(50% - 1.6mm); right:-7.2mm; border-left:2.4mm solid #2F8F89;
       border-top:2.05mm solid transparent; border-bottom:2.05mm solid transparent; }
.st.wrap::after, .st.wrap::before { display:none; }
.why { display:grid; grid-template-columns:16mm 1fr; column-gap:2mm; row-gap:1.4mm; font-size:20.5pt; line-height:1.18; }
.why .k { font-family:Arial, sans-serif; font-weight:700; color:#2F8F89; font-size:18.5pt; padding-top:0.6mm; }
.claims td { font-size:20.5pt; padding:1.4mm 2.2mm; }
.claims td.tick { text-align:center; font-family:'Apple Symbols', 'Segoe UI Symbol', sans-serif; font-size:24pt; }
.claims tr.on td { background:#EEEAF6; }
.fig { width:100%; }
.fl { display:grid; grid-template-columns:repeat(3, 1fr); gap:4mm; }
.fl .tile img { aspect-ratio:1/1; object-fit:cover; }
.ref { font-size:16.5pt; line-height:1.22; }
.qr { position:absolute; right:30mm; top:8mm; width:70mm; text-align:center; font-family:Arial, sans-serif; font-size:13.5pt;
      line-height:1.15; color:#1F2430; }
.qr img { width:62mm; height:62mm; display:block; margin:0 auto 1mm; background:#fff; }
.eqs { background:#fff; border-left:1.6mm solid #2F8F89; padding:1.6mm 3mm; font-size:20pt; line-height:1.35; }
.eqs i { font-family:Cambria, 'Times New Roman', serif; }
.ph-hl { background:#FFF3D6; color:#9A5B00; padding:0 1mm; }
#p2 .body, #p4 .body { justify-content:space-between; }
.bars { display:grid; grid-template-columns:76mm 1fr 16mm; align-items:center; column-gap:3mm; row-gap:2mm; font-size:20.5pt; }
.bars .bar { height:7mm; border-radius:1mm; }
.bars .v { font-weight:700; text-align:right; }
.zoom4 { display:grid; grid-template-columns:repeat(4,1fr); gap:3mm; }
.zoom4 img { width:100%; aspect-ratio:16/9; object-fit:cover; border-radius:1.2mm; }
"""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;")


def panel(n, inner, extra=""):
    x, y, w, h = PANELS[n]
    t, ts = HEAD[n]
    col = BADGE[n] if n in (3, 4, 5, 6) else INK
    return (f'<section class="panel" id="p{n}" style="left:{x}mm;top:{y}mm;width:{w}mm;height:{h}mm">'
            f'<div class="badge" style="background:{BADGE[n]}">{n}</div><div class="ph" style="color:{col}">{t}</div>'
            f'<div class="phs">{ts}</div>{extra}<div class="body">{inner}</div></section>')


CHECK = """
<script>
function check(){
  const out=[]; const zoom=parseFloat(getComputedStyle(document.documentElement).zoom)||1;
  const mm=v=>v/zoom/96*25.4;
  document.querySelectorAll('.body').forEach(b=>{
    const pr=b.getBoundingClientRect(); let maxB=pr.top, maxR=pr.left;
    b.querySelectorAll('*').forEach(e=>{const r=e.getBoundingClientRect(); if(r.width&&r.height){maxB=Math.max(maxB,r.bottom); maxR=Math.max(maxR,r.right);}});
    const id=b.parentElement.id; const over=mm(maxB-pr.bottom), overR=mm(maxR-pr.right);
    out.push(id+':'+(over>0.3?'OVER '+over.toFixed(1):'free '+(-over).toFixed(1))+(overR>0.3?' RIGHT '+overR.toFixed(1):''));
  });
  document.body.dataset.overflow=out.join(' | ');
}
document.fonts.ready.then(()=>setTimeout(check,300));
</script>
"""


def page(body, pw, ph, zoom):
    css = CSS.replace("__F__", FONTS).replace("__PW__", f"{pw}").replace("__PH__", f"{ph}").replace("__Z__", f"{zoom:.5f}")
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ICE 415 poster</title><style>{css}</style></head><body>{body}{CHECK}</body></html>'


def render(html_path, pw, ph, out_pdf, png=None):
    url = html_path.resolve().as_uri()
    base = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
            "--virtual-time-budget=20000", "--run-all-compositor-stages-before-draw"]
    dom = subprocess.run(base + ["--dump-dom", url], capture_output=True, text=True, timeout=240).stdout
    m = re.search(r'data-overflow="([^"]*)"', dom)
    print("fit:", m.group(1) if m else "(check did not run)")
    subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", url], capture_output=True, timeout=240)
    if png:
        wpx, hpx = round(pw / 25.4 * 96), round(ph / 25.4 * 96)
        subprocess.run(base + [f"--window-size={wpx},{hpx}", f"--force-device-scale-factor={3179 / wpx:.4f}", f"--screenshot={png}", url],
                       capture_output=True, timeout=240)
    return m.group(1) if m else ""


# ---------------- images ----------------
HERO = ("IMG_4068_JPG", "test")
FAIL = [("IMG_4143_JPG", "miss"), ("IMG_4099_JPG", "miss"), ("IMG_0427_JPG", "false")]
# holed samples: small holes only (largest hole 3.4-6.2 % of the long side; median over all hole boxes 7.0 %)
SAMPLES = [("IMG_4014_JPG", "train", "plain white · 1 hole"), ("IMG_4497_JPG", "train", "dark navy · 2 holes"),
           ("IMG_4445_JPG", "train", "busy print · 1 hole"), ("IMG_3994_JPG", "train", "pale blue · 2 slits"),
           ("IMG_0298_JPG", "train", "mannequin · stains only"), ("IMG_0314_JPG", "train", "knit · stains only")]


def make_images(R):
    import cv2
    import qc_eval as Q
    p, tau = R["params"], R["tau"]
    IR.steps_figure(HERO[0], HERO[1], p, tau)
    cases = []
    for stem, kind in FAIL:
        box = ([t for t in R["trace"] if t["stem"] == stem][0]["box"] if kind == "miss"
               else [f for f in R["false_rejects"] if f["stem"] == stem][0]["box"])
        cases.append(dict(stem=stem, box=[int(v) for v in box], pad={"IMG_4143_JPG": 3.4, "IMG_4099_JPG": 2.6}.get(stem, 3.6)))
    IR.failure_tiles(cases, p, tau)
    IR.samples([(s, sp) for s, sp, _ in SAMPLES])
    k = 0
    for stem, split, _ in SAMPLES[:4]:
        im = cv2.imread(str(next((Q.DS / "images" / split).glob(stem + "*.jpg")))); H, W = im.shape[:2]
        bx, cl = Q.gt(split, stem, W, H); gb = bx[cl == 0]          # class 0 = hole, 1 = stain
        x1, y1, x2, y2 = gb[0]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; hw = max(1.5 * (x2 - x1), 1.5 * (y2 - y1) * 16 / 9, 100); hh = hw * 9 / 16
        a, b = int(max(0, min(W - 2 * hw, cx - hw))), int(max(0, min(H - 2 * hh, cy - hh)))
        crop = im[b:b + int(2 * hh), a:a + int(2 * hw)].copy()
        for q in gb:
            cv2.rectangle(crop, (int(q[0]) - a - 3, int(q[1]) - b - 3), (int(q[2]) - a + 3, int(q[3]) - b + 3), (61, 85, 200), 2)
        cv2.imwrite(str(IR.FIG / f"close_{k}.jpg"), cv2.resize(crop, (640, 360), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 92])
        k += 1
    img = cv2.imread(str(next((Q.DS / "images" / HERO[1]).glob(HERO[0] + "*.jpg"))))
    b, s, c = D.detect(img, p); H, W = img.shape[:2]; gb, gc = Q.gt(HERO[1], HERO[0], W, H)
    o = IR.draw_boxes(img, gb, gc, b, s, tau, 4)
    cv2.imwrite(str(IR.FIG / "hero.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ---------------- content ----------------
def pct(v):
    return f"{100 * v:.0f}%"


def ci(R, n, k, f=pct):
    lo, hi = R["ci"][n][k]
    return f"[{f(lo)}–{f(hi)}]" if f is pct else f"[{lo:.2f}–{hi:.2f}]"


def build(R):
    res, P_, tau = R["res"], R["params"], R["tau"]
    o = res["OURS"]; y11 = res["E2"]; v8 = res["E1"]; d1 = res["DIP"]
    dl = R["delta"]; ab = R["ablation"]; tc = R["trace_counts"]; cm = R["confusion"]
    n_holes = len(R["trace"]); found = tc["found (correct)"]
    gate_lost = tc["S6 · colour-shift gate"] + tc["S6 · area gate"] + tc["S6 · clutter gate"]
    fr = R["false_rejects"]; fr_man = sum(not f["green"] for f in fr)
    f2 = lambda v: f"{v:.2f}"
    fig = lambda n: (IR.FIG / n).resolve().as_uri()

    hdr = ('<div class="hdr"><div class="logo">' + "".join('<i class="a"></i>' if i == 4 else "<i></i>" for i in range(9)) + '</div>'
           '<div class="eyebrow">ICE 415 · INTRODUCTION TO IMAGE PROCESSING · TERM PROJECT</div>'
           '<div class="title">Finding Small Holes in New Garments with Classical DIP</div>'
           '<div class="ttl-th">ตรวจหารูเล็กบนเสื้อผ้าใหม่ ด้วยการประมวลผลภาพแบบดั้งเดิม (deep learning เป็นแค่ baseline)</div>'
           '<div class="team"><b>Team 9</b>  ·  Phongsagon Sartkeaw (66080502229)  ·  '
           'Sheewarat Phayakkhanet (66080502255)  ·  Department of Electronic and Telecommunication Engineering, '
           'King Mongkut’s University of Technology Thonburi</div></div>')

    p1 = panel(1, f'''
<div style="display:grid;grid-template-columns:1fr 104mm;gap:5mm;align-items:start">
 <div style="display:flex;flex-direction:column;gap:3mm">
  <p><b>Input:</b> one photo of a whole new garment. <b>Output:</b> PASS, or FAIL with a box on each hole.</p>
  <p class="th19">อินพุต: ภาพเสื้อทั้งตัว 1 ภาพ · เอาต์พุต: ผ่าน หรือ ไม่ผ่านพร้อมกรอบที่รู</p>
  <p><b>Who:</b> final inspection in a garment factory. Every piece is checked by eye; the median hole covers only 0.35 % of the photo, and a missed one ships to the customer.</p>
  <p class="th19">ผู้ใช้: ฝ่าย QC ปลายสายการผลิต ที่ต้องตรวจด้วยตาทุกตัว รูเล็กจึงหลุดได้ง่าย</p>
 </div>
 <div class="tile"><img src="{fig('hero.jpg')}" style="width:104mm;border-radius:1.5mm"><span class="tag" style="background:#B66A0C">FAIL · 2 holes found</span></div>
</div>
<p><b>Why classical DIP:</b> nothing is learned (9 numbers are tuned), every stage can be shown and checked,
and it takes 0.15 s per photo on a laptop CPU (median of the 69 test photos).</p>''')

    tiles = "".join(f'<div class="tile"><img src="{fig(f"sample_{k}.jpg")}"><span class="tag">{t}</span></div>'
                    for k, (_, _, t) in enumerate(SAMPLES))
    p2 = panel(2, f'''
<div class="grid2">{tiles}</div>
<div class="zoom4">{"".join(f'<img src="{fig(f"close_{k}.jpg")}">' for k in range(4))}</div>
<p class="capm" style="margin-top:-2mm">Six training photos; bottom row: their holes up close. Red box = <b>hole</b> label, grey = <b>stain</b> label (from the dataset).</p>
<table>
<tr><th style="width:36%">Property</th><th>Value</th></tr>
<tr><td>Images</td><td><b>336</b> unique photos of <b>79</b> garments (12 exact duplicates removed)</td></tr>
<tr><td>Capture device</td><td>Not recorded (no EXIF). 233 photos at 5184×3456, 103 at 3024×4032: two cameras</td></tr>
<tr><td>Lighting / background</td><td>Studio light; 222 laid flat on a green screen, 114 on a mannequin before a wall</td></tr>
<tr><td>Ground truth by</td><td>Dataset author (boxes: hole, stain); audited and grouped by us</td></tr>
<tr><td>Train / val / test</td><td>49 / 13 / 17 garments = 216 / 51 / 69 photos</td></tr>
</table>
<p class="q">How we made the ground truth</p>
<p>We matched photos of the same garment (ORB + RANSAC inliers, then colour and an eye check), because the photographer
re-shot garments; then split <b>by garment</b>, so no garment is in two sets. A photo is “holed” if it has ≥ 1 hole box.
Test: 40 holed, 29 good, and all 29 good ones carry stains. Audit time: <span class="ph-hl">[__ h]</span>.</p>
<p class="th19">เฉลยมาจากผู้ทำชุดข้อมูล เราจับคู่ภาพเสื้อตัวเดียวกันแล้วแบ่งชุดตามตัวเสื้อ ไม่ให้เสื้อตัวเดียวอยู่ทั้ง train และ test</p>
<p class="red"><b>Not taken by us:</b> every photo is from <i>stain-hole-garment-bbox</i> v3 by leandro-pinto, Roboflow Universe, CC BY 4.0 [8].</p>
''')

    flow = [("io", "Photo", "1280 px, RGB"), ("", "S1 · Garment mask", "HSV key / Lab + Otsu, fill, erode"),
            ("", "S2 · Band-pass", f"log L, FFT, DoG σ 1.5 / {P_['sigma']} px"),
            ("wrap", "S3 · Black top-hat", f"closing − image, {P_['se']}×{P_['se']}"),
            ("", "S4 · Threshold", f"top-hat > {P_['t']:.2f}"), ("", "S5 · Regions", "opening 3×3, connected comp."),
            ("", "S6 · Gates", "area, elongation, colour, edges"), ("out", "S7 · Decide", f"FAIL if max score ≥ {tau:.2f}")]
    flow_html = "".join(f'<div class="st {c}"><div class="sn">{a}</div><div class="op">{b}</div></div>' for c, a, b in flow)
    steps = [("step_0_input.jpg", "input"), ("step_1_mask.jpg", "S1 mask"), ("step_2_bandpass.jpg", "S2 band-pass"),
             ("step_3_tophat.jpg", "S3 top-hat"), ("step_4_binary.jpg", "S4–S5 regions"), ("step_5_regions.jpg", "S6–S7 kept = FAIL")]
    st_html = "".join(f'<div class="tile"><img src="{fig(f)}"><span class="tag">{t}</span></div>' for f, t in steps)
    zoom = "".join(f'<div class="tile"><img src="{fig(f"step_z_{f}.jpg")}"></div>' for f in ["input", "bandpass", "tophat", "binary", "result"])
    noS3 = ab["without S3 top-hat"]["f1_val"]; full = ab["full pipeline"]["f1_val"]
    ab_rows = "".join(f'<tr{" class=ours" if k == "full pipeline" else ""}><td>{k}</td><td class="n">{v["f1_val"]:.2f}</td>'
                      f'<td class="n">{v["F1"]:.2f}</td><td class="n">{v["AUROC"]:.2f}</td><td class="n">{pct(v["TPR"])} / {pct(v["FRR"])}</td></tr>'
                      for k, v in ab.items())
    p3 = panel(3, f'''
<div class="flow">{flow_html}</div>
<div class="grid3">{st_html}</div>
<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:2mm">{zoom}</div>
<p class="capm" style="margin-top:-2mm">The same test photo after each stage; bottom row = close-up of the two holes. Grey = removed by the gates.</p>
<div class="why">
<span class="k">S1</span><span>Green screen: one hue threshold. The wall darkens to the corners, so Otsu picks the cut per photo. Small enclosed gaps (a hole) are filled; the big sleeve–body gap is not.</span>
<span class="k">S2</span><span>A hole is a shadow, which <i>multiplies</i> brightness: log makes it the same step on any colour. Low-pass removes knit texture, high-pass the lighting. Done by FFT because the wide Gaussian is cheap there.</span>
<span class="k">S3</span><span>Keeps dark details narrower than the element (slits), drops wide dark prints and folds. Without it val F1 falls from {full:.2f} to {noS3:.2f}.</span>
<span class="k">S4–5</span><span>After S2–S3 one threshold suits every fabric; opening removes 1-px texture, components make candidate holes.</span>
<span class="k">S6</span><span>Tears are elongated and mid-sized; a stain should change colour (normalised rgb), a shadow should not; prints are ringed by Canny edges.</span>
<span class="k">S7</span><span>QC decides per garment: the garment score is the highest region score.</span>
</div>
<p><b>Parameters</b> (9 chosen together on val, 13 garments, {R['n_settings']:,} settings, best hole F1): σ {P_['sigma']}, top-hat {P_['se']},
t {P_['t']:.2f}, area {P_['amin']}–{P_['amax']:.0f} px, elong. ≥ {P_['elong']}, colour ≤ {P_['chroma']}, edges ≤ {P_['clutter']}, τ {tau:.2f}. Test run once.</p>
<table>
<tr><th>What each stage adds</th><th class="n">val F1</th><th class="n">test F1</th><th class="n">AUROC</th><th class="n">TPR / FRR</th></tr>
{ab_rows}
</table>
<p class="capm" style="margin-top:-2mm">Remove one stage, re-pick τ on val, score test once. AUROC, TPR, FRR: test.</p>
<div class="eqs"><b class="teal">Equations</b> &nbsp;<i>R</i> = <i>G</i><sub>1.5</sub>∗ln <i>L</i> − <i>G</i><sub>σ</sub>∗(<i>M</i> ln <i>L</i>) / <i>G</i><sub>σ</sub>∗<i>M</i> &nbsp;·&nbsp; <i>T</i> = (<i>R</i> • <i>B</i>) − <i>R</i> &nbsp;·&nbsp;
<i>e</i> = √(λ<sub>1</sub>/λ<sub>2</sub>) &nbsp;·&nbsp; <i>s</i> = 1 − e<sup>−<i>d</i></sup>, FAIL ⇔ max <i>s</i> ≥ τ</div>
''')

    p4 = panel(4, f'''
<p><b class="purple">Our angle (handbook 1.4):</b> <b>B</b> harder on purpose (unseen garments only, stains on every good one)
and <b>C</b> two methods compared on the same split.</p>
<table class="claims">
<tr><th>Claim</th><th style="width:18mm;text-align:center">Tick</th><th style="width:20mm">Bonus</th></tr>
<tr class="on"><td>F1  unusual but genuinely useful problem</td><td class="tick">☑</td><td>+4</td></tr>
<tr><td>F2  a trick that makes the hard part easy</td><td class="tick">☐</td><td>+4</td></tr>
<tr class="on"><td>F3  a deliberately hard dataset</td><td class="tick">☑</td><td>+3</td></tr>
<tr class="on"><td>F4  a rigorous comparison of two methods</td><td class="tick">☑</td><td>+3</td></tr>
</table>
<p><b class="purple">F1</b> Most fabric-defect work uses close-up texture patches; we judge the <b>whole garment</b>, the view a final-QC station has.
The user is that station: a miss ships a holed garment, a false reject costs a re-check.</p>
<p><b class="purple">F3</b> Split by garment, not by file. The photographer re-shot garments, so a by-file split puts the same garment
in train and test. Every good test photo has stains, which look like holes. YOLO11n hole F1:</p>
<div class="bars">
<span>by-file split (leaks)</span><div class="bar" style="width:{0.855 / 0.9 * 100:.0f}%;background:#B9B0D3"></div><span class="v">0.86</span>
<span><b>by-garment split (ours)</b></span><div class="bar" style="width:{y11['F1'] / 0.9 * 100:.0f}%;background:#6C5B9E"></div><span class="v">{y11['F1']:.2f}</span>
</div>
<p><b class="purple">F4</b> Our pipeline vs two deep-learning baselines on the same 69 photos, paired bootstrap over garments.
Not obvious beforehand: gates tuned on 13 garments lifted val F1 to {R['f1_val']['OURS']:.2f}, but they removed {gate_lost} of {n_holes} test holes.</p>
<p class="capm">F2 not claimed: the log-domain “shadow” idea helped on val (F1 {ab['without S2 band-pass']['f1_val']:.2f} → {full:.2f}) but not on test.</p>
''')

    rows = [("DIP", "First DIP try (median diff.)"), ("E1", "YOLOv8n · DL baseline"), ("E2", "YOLO11n · DL baseline"), ("OURS", "Ours · DIP pipeline")]
    trs = ""
    for n, lab in rows:
        r = res[n]; cl = ' class="ours"' if n == "OURS" else ""
        sub = (lambda k, f=pct: f'<span class="ci">{ci(R, n, k, f)}</span>') if n == "OURS" else (lambda k, f=pct: "")
        trs += (f'<tr{cl}><td>{lab}</td><td class="n">{pct(r["TPR"])}{sub("TPR")}</td><td class="n">{pct(r["FRR"])}{sub("FRR")}</td>'
                f'<td class="n">{r["AUROC"]:.2f}{sub("AUROC", None)}</td><td class="n">{r["F1"]:.2f}{sub("F1", None)}</td></tr>')
    trs = trs.replace("[None", "[")
    p5 = panel(5, f'''
<table>
<tr><th>Method</th><th class="n">Holed<br>flagged</th><th class="n">Good<br>rejected</th><th class="n">AUROC</th><th class="n">Hole<br>F1</th></tr>
{trs}
</table>
<p class="capm">69 test photos of 17 unseen garments. [ ] = 95% CI, bootstrap over garments. τ from val for every method.</p>
<p><b>Metric</b> (per garment photo): <b>TPR</b> = TP/(TP+FN), <b>FRR</b> = FP/(FP+TN) at τ; <b>AUROC</b> = P(<i>S</i><sub>+</sub> &gt; <i>S</i><sub>−</sub>);
hole boxes: F1 = 2PR/(P+R), IoU ≥ 0.5. Ours vs YOLO11n: AUROC p = {dl['E2']['AUROC']['p']:.2f};
vs first try: FRR {pct(o['FRR'])} vs {pct(d1['FRR'])}, p = {dl['DIP']['FRR']['p']:.3f}.</p>
<img class="fig" src="{fig('param.svg')}">
<p class="capm" style="margin-top:-2mm"><b>Parameter study</b> (others fixed): val F1 chose a 21-px top-hat; on test all three sizes give F1 ≈ 0.17.</p>
''')

    fails = [("fail_0.jpg", "S6 colour gate", f"<b>Missed hole.</b> Light bouncing inside the shirt makes the tear <i>more</i> saturated, not just darker (shift 0.10 &gt; 0.05). {tc['S6 · colour-shift gate']} holes lost so. Fix: test hue only."),
             ("fail_1.jpg", "S3 polarity → S6 area", "<b>Missed hole.</b> Backing shows through: the hole is <i>brighter</i> than the cloth, so the black top-hat keeps only thin edges (&lt; 300 px). Fix: add a white top-hat."),
             ("fail_2.jpg", "S1 mask → S6", f"<b>Good garment rejected.</b> The sleeve–body gap is a dark, hole-sized slit and passes every gate; {fr_man} of {len(fr)} false rejects are mannequin photos. Fix: cut sleeves out in S1.")]
    fl = "".join(f'<div style="display:flex;flex-direction:column;gap:1.5mm"><div class="tile"><img src="{fig(f)}"><span class="tag" style="background:#C8553D">{t}</span></div>'
                 f'<p class="cap">{c}</p></div>' for f, t, c in fails)
    p6 = panel(6, f'''
<div class="fl">{fl}</div>
<img class="fig" src="{fig('trace.svg')}">
<p class="capm" style="margin-top:-2mm">Where each labelled test hole was lost (stage trace). Red box = hole label, amber = our FAIL box, grey = removed by a gate.</p>
''')

    p7 = panel(7, f'''
<p><b>Works:</b> slit-shaped dark tears on flat garments are found and boxed ({found} of {n_holes} test holes), and far fewer good garments are rejected than in our first try ({pct(o['FRR'])} vs {pct(d1['FRR'])}).</p>
<p><b>Does not:</b> per garment it is near chance (AUROC {o['AUROC']:.2f}, CI {R['ci']['OURS']['AUROC'][0]:.2f}–{R['ci']['OURS']['AUROC'][1]:.2f}) and far below YOLO11n ({y11['AUROC']:.2f}).</p>
<p><b>With one more month, we would</b> tune on all 62 train + val garments by cross-validation, test hue instead of rgb, add a white top-hat, and shoot our own garments on a back-lit table.</p>
<p class="th19">ถ้ามีเวลาอีกหนึ่งเดือน: ปรับค่าด้วยเสื้อ 62 ตัวแบบ cross-validation และถ่ายเสื้อเองบนโต๊ะไฟส่องหลัง</p>
''')

    p8 = panel(8, '''
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;column-gap:8mm;padding-right:80mm" class="ref">
<p class="ref">[1] R. C. Gonzalez, R. E. Woods. <i>Digital Image Processing</i>, 4th ed., 2018 (homomorphic filter, morphology).<br>
[2] N. Otsu. A threshold selection method from gray-level histograms. IEEE TSMC, 1979.<br>
[3] J. Canny. A computational approach to edge detection. IEEE TPAMI, 1986.</p>
<p class="ref">[4] E. Rublee et al. ORB: an efficient alternative to SIFT or SURF. ICCV 2011.<br>
[5] M. Fischler, R. Bolles. Random sample consensus. CACM, 1981.<br>
[6] B. Efron, R. Tibshirani. <i>An Introduction to the Bootstrap</i>, 1993.</p>
<p class="ref">[7] G. Jocher et al. Ultralytics YOLOv8 (2023), YOLO11 (2024): baselines only.<br>
[8] leandro-pinto. stain-hole-garment-bbox v3, Roboflow Universe, CC BY 4.0.<br>
<b>Image credits:</b> every photo here is from [8]; none taken by the team. Charts: ours. <b>Code:</b> github.com/PHSK04/ice415-garment-hole-qc</p>
</div>''', extra=f'<div class="qr"><img src="{fig("qr_site.svg")}" alt="QR code to the project website"><b>Scan:</b> website, report, code,<br>every test photo</div>')
    return hdr + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8


def main():
    R = json.loads((P / "results.json").read_text())
    if "--html" not in sys.argv:
        make_images(R)
    body = build(R)
    for size, (pw, ph) in {"A0": (841, 1189), "A1": (594, 841)}.items():
        h = P / f"poster_{size}.html"
        h.write_text(page(body, pw, ph, pw / 841))
        fit = render(h, pw, ph, P / f"poster_{size}.pdf", P / "poster_preview.png" if size == "A0" else None)
        print(size, "written")


if __name__ == "__main__":
    main()
