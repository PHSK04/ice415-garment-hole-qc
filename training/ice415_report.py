"""
ICE 415 six-page report (A4, PDF).  Same numbers as the poster: everything comes from poster/ice415/results.json
(training/ice415_results.py) or from the files named next to each constant below.

    .venv/bin/python training/ice415_report.py            # extra failure tiles + HTML + PDF
    .venv/bin/python training/ice415_report.py --html     # HTML + PDF only (images already made)

Output: report/ICE415_report.pdf, report/report.html
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ice415_results as IR  # noqa: E402
import ice415_poster as PO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
FIG = IR.FIG
CHROME = PO.CHROME
FONTS = PO.FONTS

# measured elsewhere (source in the comment)
SPLIT = [("train", 49, 216, 120, 96, "142 / 74", 201, 275), ("val", 13, 51, 29, 22, "34 / 17", 45, 60),
         ("test", 17, 69, 40, 29, "46 / 23", 71, 76)]            # training/work/qc/split.md
HOLE_SIZE = (157, 250, 401)                                      # split.md: sqrt(w*h) at full size, p10 / p50 / p90
RUNTIME_S = 0.147                                                # dip_qc.detect, median of the 69 test photos, M1 Pro CPU
EXTRA = json.loads((ROOT / "poster/ice415/extra.json").read_text())   # training/ice415_extra_figs.py
LEAKY_F1 = json.loads((ROOT / "training/work/qc/leaky/eval/results.json").read_text())["E2"]["hole"]["F1"]

# failure cases: the poster's three + three more (all from the test set; values measured with dip_qc.describe)
CASES = [("IMG_4143_JPG", [491, 222, 539, 277], 3.4), ("IMG_4099_JPG", [531, 455, 591, 647], 2.6),
         ("IMG_0427_JPG", [811, 212, 839, 318], 3.6), ("IMG_4072_JPG", [578, 331, 643, 510], 2.6),
         ("IMG_4780-2_jpg", [831, 134, 873, 194], 3.6), ("IMG_4848_JPG", [669, 332, 682, 404], 3.6)]

CSS = """
@font-face { font-family:'CalibriP'; src:url('__F__/Calibri.ttf'); font-weight:400; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibrib.ttf'); font-weight:700; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibrii.ttf'); font-weight:400; font-style:italic; }
@font-face { font-family:'CalibriP'; src:url('__F__/Calibriz.ttf'); font-weight:700; font-style:italic; }
@page { size:A4; margin:13mm 15mm 14mm 15mm;
        @bottom-center { content: "ICE 415 term project · Finding small holes in new garments · page " counter(page) " of 6";
                         font-family: Calibri, sans-serif; font-size:7.5pt; color:#6B7280; } }
* { box-sizing:border-box; }
html { font-family:'CalibriP', Calibri, sans-serif; font-size:9.2pt; line-height:1.25; color:#1F2430;
       -webkit-print-color-adjust:exact; print-color-adjust:exact; }
body { margin:0; }
h1 { font-family:Arial, sans-serif; font-size:16pt; margin:0 0 1mm; letter-spacing:-0.01em; }
h2 { font-family:Arial, sans-serif; font-size:11.5pt; margin:3.2mm 0 1.2mm; padding-bottom:0.6mm; border-bottom:0.35mm solid #1F2430;
     break-after:avoid; }
h2 .len { font-family:'CalibriP', Calibri; font-weight:400; font-size:8.5pt; color:#6B7280; float:right; margin-top:1.4mm; }
h3 { font-family:Arial, sans-serif; font-size:9.6pt; margin:2mm 0 0.6mm; break-after:avoid; }
p { margin:0 0 1.5mm; text-align:justify; hyphens:auto; }
.meta { color:#4B5260; font-size:9pt; margin-bottom:2mm; }
.meta a { color:#2F8F89; text-decoration:none; }
.tophead { display:grid; grid-template-columns:1fr auto; column-gap:4mm; align-items:start; }
.qrs { display:flex; gap:2.4mm; margin-top:0.5mm; }
.qrs a { display:block; width:19mm; text-align:center; font-size:6.4pt; line-height:1.1; color:#4B5260; text-decoration:none; }
.qrs img { width:19mm; height:19mm; margin-bottom:0.5mm; image-rendering:pixelated; }
.ph { background:#FFF3D6; color:#9A5B00; padding:0 0.6mm; }
.abs { background:#F3F4F6; border-left:1mm solid #E8962E; padding:1.8mm 2.6mm; margin:1mm 0 1mm; font-size:9.3pt; }
.abs p { margin:0; }
.box { background:#F3F1F8; border-left:1mm solid #6C5B9E; padding:1.4mm 2.6mm; margin:1.2mm 0 1.5mm; font-size:9.2pt; }
.box p { margin:0 0 0.8mm; } .box p:last-child { margin:0; }
table { border-collapse:collapse; width:100%; font-size:8.6pt; margin:0.6mm 0 0.6mm; break-inside:avoid; }
th { background:#232834; color:#fff; text-align:left; padding:0.7mm 1.4mm; font-weight:700; line-height:1.15; }
td { padding:0.55mm 1.4mm; border-bottom:0.2mm solid #D5D8DE; line-height:1.2; vertical-align:top; }
tr:nth-child(even) td { background:#F6F7F8; }
tr.ours td { background:#FDF1E1; font-weight:700; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.ci { color:#6B7280; font-weight:400; font-size:7.8pt; }
td.h { border:0.25mm solid #fff; }
td.h .ci { color:#1F2430; }
td.sel { box-shadow:inset 0 0 0 0.35mm #1F2430; font-weight:700; }
tr.ours td:first-child { box-shadow:inset 0.9mm 0 0 #E8962E; }
.lg { display:inline-block; width:12mm; height:2.1mm; margin:0 0.8mm; vertical-align:-0.25mm; border-radius:0.4mm; }
table.pst td.h { font-size:8pt; padding:0.55mm 1mm; }
table.pst td:first-child, table.pst th { white-space:nowrap; }
.lgw { white-space:nowrap; }
.cap { font-size:8.4pt; color:#4B5260; line-height:1.22; margin:0.8mm 0 2mm; text-align:left; }
.cap b { color:#1F2430; }
figure { margin:1mm 0 0; break-inside:avoid; }
img { display:block; max-width:100%; }
.row { display:flex; gap:1.2mm; }
.row > div, .row > img { flex:1; min-width:0; }
.row img { width:100%; border-radius:0.6mm; }
.tile { position:relative; }
.tag { position:absolute; left:0.8mm; top:0.8mm; background:rgba(22,26,34,.85); color:#fff; font-size:6.8pt; font-weight:700;
       padding:0.15mm 1mm; border-radius:0.5mm; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:4mm; align-items:start; }
.flow { display:grid; grid-template-columns:repeat(8, 1fr); gap:2.2mm; margin:1mm 0 1.6mm; }
.st { border:0.35mm solid #2F8F89; border-radius:1mm; padding:0.8mm 1.1mm; font-size:7.6pt; line-height:1.15; position:relative; background:#fff; }
.st b { color:#2F8F89; display:block; font-family:Arial, sans-serif; font-size:7.6pt; }
.st.io { border-color:#9AA1AE; } .st.io b { color:#4B5260; }
.st.out { border-color:#E8962E; border-width:0.55mm; } .st.out b { color:#B66A0C; }
.st:not(:last-child)::after { content:'▸'; position:absolute; right:-2.3mm; top:40%; color:#2F8F89; font-size:8pt; }
.eq { font-family:'Cambria Math', 'STIX Two Math', Cambria, serif; white-space:nowrap; }
.why td:first-child { font-weight:700; color:#2F8F89; white-space:nowrap; }
.fails { display:grid; grid-template-columns:repeat(3, 1fr); gap:2.6mm 3mm; }
.fails .tile img { aspect-ratio:3/2; object-fit:cover; width:100%; border-radius:0.6mm; }
.fails > div { break-inside:avoid; }
.fails .tile img.whole { position:absolute; right:0.8mm; bottom:0.8mm; width:36%; aspect-ratio:auto; object-fit:contain; border:0.4mm solid #fff; border-radius:0.5mm; }
.fails p { font-size:8.3pt; line-height:1.2; margin:0.8mm 0 0; text-align:left; }
.fails .tag { background:#C8553D; }
.ref p { font-size:8pt; line-height:1.2; margin:0 0 0.4mm; text-align:left; padding-left:5mm; text-indent:-5mm; }
.tick { font-family:'Apple Symbols', 'Segoe UI Symbol', sans-serif; }
.pb { break-before:page; }
.fx { display:grid; grid-template-columns:1fr 1fr; gap:0.9mm 5mm; background:#F3F4F6; border-left:1mm solid #2F8F89;
      padding:1.6mm 2.6mm; margin:1mm 0 1.5mm; font-size:8.6pt; line-height:1.25; break-inside:avoid; }
.fx b { color:#2F8F89; font-family:Arial, sans-serif; font-size:7.8pt; margin-right:1mm; }
.fx i { font-family:Cambria, 'Times New Roman', serif; }
"""


def f2(v):
    return f"{v:.2f}"


# ---------- shaded table cells (heat-map tables) ----------
# One hue per job, light -> darker = more: teal = good (rates, F1, AUROC, d'), red = errors (FN, FP).  Mixed in OKLab so equal
# steps look equal.  The dark ends stop at mid-tone so the normal dark text keeps >= 5.9:1 contrast on every shade (checked).
SHADE = {"good": ("#EFF9F8", "#5FAFA8"), "bad": ("#FFF3EF", "#ED826A")}
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _oklab(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return _M2 @ np.cbrt(_M1 @ c)


def _hex(lab):
    c = np.linalg.inv(_M1) @ (np.linalg.inv(_M2) @ lab) ** 3
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in np.clip(c, 0, 1))


def shade(v, lo=0.0, hi=1.0, ramp="good"):
    """background of a table cell: v on [lo, hi] -> light .. dark of the ramp (clipped)."""
    a, b = (_oklab(c) for c in SHADE[ramp])
    x = min(1.0, max(0.0, (v - lo) / (hi - lo)))
    return f"background:{_hex(a + (b - a) * x)}"


def hc(v, lo=0.0, hi=1.0, ramp="good", text=None, extra=""):
    """a shaded numeric <td>"""
    return f'<td class="n h{extra}" style="{shade(v, lo, hi, ramp)}">{text}</td>'


def legend(ramp="good", lo="", hi=""):
    a, b = SHADE[ramp]
    return f'<span class="lgw">{lo}<span class="lg" style="background:linear-gradient(90deg in oklab, {a}, {b})"></span>{hi}</span>'


def pct(v):
    return f"{100 * v:.0f}%"


def make_images(R):
    IR.failure_tiles([dict(stem=s, box=b, pad=p) for s, b, p in CASES], R["params"], R["tau"])


def build(R):
    res, P_, tau, ci, dl = R["res"], R["params"], R["tau"], R["ci"], R["delta"]
    o, y11, v8, d1 = res["OURS"], res["E2"], res["E1"], res["DIP"]
    ab, tc, cm, bg, sr = R["ablation"], R["trace_counts"], R["confusion"], R["background"], R["size_recall"]
    n_holes = len(R["trace"]); found = tc["found (correct)"]
    fr = R["false_rejects"]; fr_man = sum(not f["green"] for f in fr); fr_stain = sum(f["on_stain"] for f in fr)
    gate_lost = tc["S6 · colour-shift gate"] + tc["S6 · area gate"] + tc["S6 · clutter gate"]
    fig = lambda n: (FIG / n).resolve().as_uri()
    cis = lambda n, k, f=pct: (f"<span class=ci>[{f(ci[n][k][0])}–{f(ci[n][k][1])}]</span>")
    full = ab["full pipeline"]

    # ---------------- title + abstract ----------------
    h = f'''
<div class="tophead"><div>
<h1>Finding Small Holes in New Garments with Classical Image Processing</h1>
<div class="meta">ICE 415 Introduction to Image Processing · term project report · Team 9 ·
Phongsagon Sartkeaw (66080502229), Sheewarat Phayakkhanet (66080502255) · Department of Electronic and Telecommunication Engineering, KMUTT · advisor: Somchai Arunrungrusmi ·
code and website: <a href="https://phsk04.github.io/ice415-garment-hole-qc/">phsk04.github.io/ice415-garment-hole-qc</a>
· live demo: <a href="https://phsk04.github.io/ice415-garment-hole-qc/demo/">…/demo</a></div>
</div><div class="qrs">
<a href="https://phsk04.github.io/ice415-garment-hole-qc/"><img src="{fig('qr_site.svg')}" alt="QR code to the project website">website</a>
<a href="https://get-qr.com/O0G4y5"><img src="{fig('qr_getqr.png')}" alt="QR code get-qr.com/O0G4y5">get-qr.com/O0G4y5</a>
</div></div>
<div class="abs"><p><b>Summary.</b> From one photo of a whole new garment, our pipeline decides PASS or FAIL and boxes each hole. It uses
no learning: a garment mask, a log-domain band-pass done in the Fourier domain, a black top-hat, a threshold, connected
components and four shape and colour gates. All nine parameters and the decision threshold were chosen on 13 validation
garments; the 17 test garments were scored once. On test it flags {pct(o["TPR"])} of holed photos, rejects
{pct(o["FRR"])} of good ones (AUROC {f2(o["AUROC"])}) and finds {found} of {n_holes} holes (box F1 {f2(o["F1"])}).
That is far below the deep-learning baseline YOLO11n (TPR {pct(y11["TPR"])}, FRR {pct(y11["FRR"])}, AUROC {f2(y11["AUROC"])}),
but it rejects far fewer good garments than our first classical try ({pct(d1["FRR"])}). Section 5 traces every missed
test hole to the stage that lost it.</p></div>
'''

    # ---------------- 1 problem ----------------
    h += f'''
<h2>1 · Problem and motivation <span class="len">handbook: 0.5 page</span></h2>
<p><b>Task.</b> Input: one colour photo of one whole, new garment, laid flat on a green screen or worn by a mannequin in
front of a wall. Output: PASS or FAIL for the garment, and a box on every suspected hole. The answer can be checked: each
photo has hole boxes drawn by the dataset author (Section 2).</p>
<p><b>Who benefits.</b> The final quality-control (QC) station of a garment factory, where every piece is still checked by
eye. A missed hole ships a faulty garment to a customer; a false reject costs a second look by a person. So we score the
decision per garment: the share of holed garments flagged (TPR) and the share of good garments rejected (FRR).</p>
<p><b>Why it is hard.</b> (i) Holes are small: the median hole box covers 0.35 % of the photo. (ii) Many other things are
dark too: stains, prints, folds, seams and the gap between sleeve and body; every good test photo carries at least one
stain. (iii) Fabrics run from white to navy and from plain to busy prints. (iv) Two set-ups and two cameras.</p>
<div class="box">
<p><b>Our own angle (handbook 1.4).</b> <b>B, harder on purpose:</b> we test only on garments never used for tuning
(split by garment, not by photo), and every good test garment has stains. <b>C, comparison:</b> our pipeline against two
deep-learning detectors trained on the same split, with paired confidence intervals.
Deep learning is a declared baseline only (acceptance criterion 4); the proposed method has no learned part.</p>
<p><b>Bonus claimed (handbook 1.8 F):</b> <span class="tick">☑</span> F1 useful, unusual problem (§1) ·
<span class="tick">☐</span> F2 not claimed (§4) · <span class="tick">☑</span> F3 hard, well-designed test set (§2) ·
<span class="tick">☑</span> F4 rigorous comparison with a non-obvious result (§4, §5). Evidence in §6.</p>
</div>
'''

    # ---------------- 2 dataset ----------------
    srows = "".join(f'<tr><td>{a}</td>' + "".join(f'<td class="n">{x}</td>' for x in r) + '</tr>' for a, *r in SPLIT)
    samples = "".join(f'<div class="tile"><img src="{fig(f"sample_{k}.jpg")}"><span class="tag">{t}</span></div>'
                      for k, (_, _, t) in enumerate(PO.SAMPLES))
    close = "".join(f'<img src="{fig(f"close_{k}.jpg")}">' for k in range(4))
    h += f'''
<h2>2 · Dataset and ground truth <span class="len">1 page</span></h2>
<p><b>Source and licence.</b> <i>stain-hole-garment-bbox</i> v3 by leandro-pinto, Roboflow Universe, CC BY 4.0 [8]. <b>None of the photos
were taken by us.</b> Of 348 files, 12 are exact copies of another file (same pixels, new name) and were removed: <b>336 photos of 79 garments</b>.</p>
<p><b>How the photos were taken.</b> No EXIF data survives, so camera and settings are unknown; the two image sizes (233 photos at
5184 × 3456, 103 at 3024 × 4032) point to two cameras. Light is even studio light. 222 photos show a garment laid flat on a
green screen, 114 a garment on a mannequin before a plain wall. Most garments were shot several times: front, back, and again
after more defects were added.</p>
<figure>
<div class="row">{samples}</div>
<div class="row" style="margin-top:1.2mm">{close}</div>
<p class="cap"><b>Figure 1.</b> Six training photos (top) and the four holes of the first four, up close (bottom). Red box = <i>hole</i>
label, grey box = <i>stain</i> label, both drawn by the dataset author. The two mannequin photos are good garments with stains only.</p>
</figure>
<p><b>Ground truth.</b> Boxes of two classes, <i>hole</i> and <i>stain</i>, drawn by the dataset author. A photo is <b>holed</b> if it has at
least one hole box; that is the QC answer we score against. Hole size, √(w·h) at full resolution: 10th / 50th / 90th percentile
{HOLE_SIZE[0]} / {HOLE_SIZE[1]} / {HOLE_SIZE[2]} px. We did not redraw boxes; we audited the hole and stain labels of the test
garments (<span class="ph">[__ h]</span>) and built the garment groups below.</p>
<p><b>Which photos show the same garment?</b> File numbers do not tell (one Mickey Mouse shirt is IMG_4104 and IMG_4626–4631).
We matched all 60,378 photo pairs with ORB features [4] and a RANSAC homography [5]: 56,503 pairs have fewer than 5 inliers, and
pairs with ≥ 25 inliers were called the same garment. ORB cannot match the front and the back of a shirt, so pairs with close
Lab colour were checked by eye (42 judged the same). A second eye pass over the whole set merged 26 more groups that sat in
different sets, and merged 5 unsure cases to be safe. Result: 79 garments.</p>
<p><b>Split.</b> Whole garments were assigned to train / val / test (target 65 / 15 / 20 %, seed 0), balancing holed vs good and green
vs mannequin. No garment is in two sets. Train is used only by the deep-learning baselines; our pipeline is tuned on val.</p>
<table>
<tr><th>Set</th><th class="n">Garments</th><th class="n">Photos</th><th class="n">Holed</th><th class="n">Good</th>
<th class="n">Green / mannequin</th><th class="n">Hole boxes</th><th class="n">Stain boxes</th></tr>
{srows}
</table>
<p class="cap"><b>Table 1.</b> The split. Photos are resized to 1280 px on the long side for every method.</p>
<div style="display:grid;grid-template-columns:118mm 1fr;gap:4mm;align-items:end;break-inside:avoid">
<img src="{fig('data_hist.svg')}" style="width:118mm">
<p class="cap"><b>Figure 2.</b> Left: size of all {EXTRA["data"]["n"]} hole boxes, √(w·h) at full resolution, with the 10th, 50th and 90th
percentiles. Right: holes per photo in each set. Most holed photos have one or two holes, as in factory QC; the test set has 4 photos with 3 or more.</p>
</div>
<p><b>Why the split matters.</b> On an earlier split by file, the same garment could sit in train and test; YOLO11n reached hole
F1 {f2(LEAKY_F1)} there, against {f2(y11["F1"])} on our garment split. The two test sets differ, so this is an indication, not a paired test.</p>
'''

    # ---------------- 3 method ----------------
    flow = [("io", "Photo", "1280 px RGB"), ("", "S1 mask", "HSV / Lab + Otsu"), ("", "S2 band-pass", "log, FFT, DoG"),
            ("", "S3 top-hat", "black, square"), ("", "S4 threshold", f"T &gt; {P_['t']:.2f}"),
            ("", "S5 regions", "opening, CC"), ("", "S6 gates", "area, shape, colour, edges"),
            ("out", "S7 decide", f"FAIL if max ≥ {tau:.2f}")]
    flow_html = "".join(f'<div class="st {c}"><b>{a}</b>{b}</div>' for c, a, b in flow)
    steps = [("step_0_input.jpg", "input"), ("step_1_mask.jpg", "S1 mask"), ("step_2_bandpass.jpg", "S2 band-pass R"),
             ("step_3_tophat.jpg", "S3 top-hat T"), ("step_4_binary.jpg", "S4–S5 regions"), ("step_5_regions.jpg", "S6–S7 result")]
    st_html = "".join(f'<div class="tile"><img src="{fig(f)}"><span class="tag">{t}</span></div>' for f, t in steps)
    zoom = "".join(f'<img src="{fig(f"step_z_{f}.jpg")}">' for f in ["input", "bandpass", "tophat", "binary", "result"])
    h += f'''
<h2>3 · Method <span class="len">1.5 pages</span></h2>
<p>The pipeline has seven stages (Figure 3). Each uses a technique from the course: colour spaces (S1, S6), thresholding and
Otsu's method [2] (S1, S4), filtering in the Fourier domain (S2), morphology (S1, S3, S5), connected components and region
moments (S5, S6), and Canny edges [3] (S6). Nothing is learned; nine numbers are tuned (Table 3).</p>
<figure>
<div class="flow">{flow_html}</div>
<div class="row">{st_html}</div>
<div class="row" style="margin-top:1.2mm">{zoom}</div>
<p class="cap"><b>Figure 3.</b> The pipeline on test photo IMG_4068 (two holes). Middle row: the output of each stage. Bottom row: the
upper hole up close after S0, S2, S3, S4–S5 and S7. In the result, red = hole label, amber = our FAIL box; both holes are found and
nothing else is flagged.</p>
</figure>
<table class="why">
<tr><th style="width:9%">Stage</th><th style="width:41%">What it computes</th><th>Why this, and not something else</th></tr>
<tr><td>S1 mask</td><td>Green screen (if &gt; 25 % of pixels have 35 &lt; H &lt; 90, S &gt; 60): garment = not green.
Mannequin: Lab distance to the wall colour (median of the side strips), median 9 + Gaussian σ 3, Otsu cut (≥ 15).
Then the largest component, fill enclosed gaps &lt; 1 % of the photo, erode 15 px.</td>
<td>Green is a hue, so a hue threshold separates even a white shirt from the screen. The wall darkens to the corners, so the
cut is chosen per photo by Otsu. The silhouette edge and the big sleeve–body gap are dark and look like holes; erosion and
the 1 % fill limit (largest val hole box: 0.86 %) keep them out.</td></tr>
<tr><td>S2 band-pass</td><td><span class="eq"><i>f</i> = ln(1 + <i>L</i>)</span>;
<span class="eq"><i>R</i> = <i>G</i><sub>1.5</sub> ∗ <i>f</i> − (<i>G</i><sub>σ</sub> ∗ (<i>f M</i>)) / (<i>G</i><sub>σ</sub> ∗ <i>M</i>)</span>,
with each Gaussian applied as <span class="eq">ℱ<sup>−1</sup>{{ℱ{{<i>x</i>}} · e<sup>−2π²σ²(<i>u</i>²+<i>v</i>²)</sup>}}</span>.</td>
<td>A hole is a shadow, which <i>multiplies</i> the light: after the log it is the same step on white and on navy cloth (the
homomorphic idea [1]). <i>G</i><sub>1.5</sub> removes knit texture; the wide average removes uneven light. Averaging over garment
pixels only (<i>M</i>) avoids the dark halo a plain blur leaves at the silhouette. In the Fourier domain the cost does not grow with σ.</td></tr>
<tr><td>S3 top-hat</td><td><span class="eq"><i>T</i> = (<i>R</i> • <i>B</i>) − <i>R</i></span>, closing with a square <i>B</i> of side {P_['se']} px.</td>
<td>Keeps dark details narrower than <i>B</i> (slits) and drops wide dark areas (prints, folds). Canny edges or an adaptive
threshold fire on every print edge and knit row: our first try, a local median difference, rejected {pct(d1["FRR"])} of good garments.</td></tr>
<tr><td>S4–S5</td><td><span class="eq"><i>T</i> &gt; <i>t</i></span>; opening 3×3; 8-connected components; drop &lt; 30 px.</td>
<td>After S2–S3 a single global <i>t</i> suits every fabric colour. The opening removes one-pixel texture.</td></tr>
<tr><td>S6 gates</td><td>Keep a region if area ∈ [{P_['amin']}, {P_['amax']:.0f}] px; elongation
<span class="eq">√(λ<sub>1</sub>/λ<sub>2</sub>)</span> of its second central moments ≥ {P_['elong']}; colour shift (L1 distance of median
normalised rgb, inside vs a ring of one box-width) ≤ {P_['chroma']}; Canny edge density in the ring ≤ {P_['clutter']}.</td>
<td>Tears are slits of a few hundred pixels. A shadow keeps the colour (normalised rgb does not change when light dims) but a
stain changes it. Prints are ringed by sharp edges.</td></tr>
<tr><td>S7 decide</td><td>depth <i>d</i> = 90th percentile of <i>T</i> in the region; <span class="eq"><i>s</i> = 1 − e<sup>−<i>d</i></sup></span>;
garment score = max <i>s</i>; FAIL iff ≥ τ = {tau:.2f}.</td>
<td>QC decides per garment, and one hole is enough to fail it. The 90th percentile ignores a few noisy pixels.</td></tr>
</table>
<p class="cap"><b>Table 2.</b> Each stage and the reason for it. <i>L</i> = Lab lightness, <i>M</i> = garment mask, ∗ = convolution, • = closing.</p>
'''
    grid = [("σ, background Gaussian (px)", "12, 24, 48", P_["sigma"]), ("top-hat side (px)", "21, 31, 45", P_["se"]),
            ("threshold <i>t</i>", "0.15, 0.20, 0.30, 0.40", f'{P_["t"]:.2f}'), ("min area (px)", "30, 100, 300", P_["amin"]),
            ("max area (px)", "3000, 6000, none", f'{P_["amax"]:.0f}'), ("min elongation", "1, 1.5, 2.5", P_["elong"]),
            ("max colour shift", "0.05, none", P_["chroma"]), ("max edge density", "0.05, 0.10, none", P_["clutter"]),
            ("box growth", "1.0, 1.3, 1.6", P_["grow"])]
    grows = "".join(f'<tr><td>{a}</td><td>{b}</td><td class="n"><b>{c}</b></td></tr>' for a, b, c in grid)
    h += f'''
<div class="two">
<div>
<h3>Choosing the parameters</h3>
<p>All nine were searched together: {R["n_settings"]:,} settings (Table 3), each run on the 51 val photos (13 garments).
The rule: highest val hole F1 (box IoU ≥ 0.5), ties broken by val AUROC. τ was then chosen on val by the same F1 rule that
chose τ for every baseline. The test photos were not looked at until the end and were scored once; nothing was changed after.</p>
<h3>Baselines</h3>
<p><b>First DIP try:</b> local median difference, mean + <i>k</i>·sd threshold, opening and closing; <i>k</i> and the median size tuned
on val. <b>YOLOv8n, YOLO11n</b> [7] (deep learning, baselines only): COCO weights, fine-tuned 100 epochs at 640 px on the 216
train photos (seed 0), τ from val. All four methods see the same 1280-px photos and the same scoring code.</p>
</div>
<div>
<table>
<tr><th>Parameter</th><th>Values tried</th><th class="n">Chosen</th></tr>
{grows}
</table>
<p class="cap"><b>Table 3.</b> The search grid (4 × 3⁵ × 2 × 3 × 3 = {R["n_settings"]:,} settings) and the setting chosen on val.</p>
</div>
</div>
'''

    # ---------------- 4 results ----------------
    rows = [("OURS", "Ours · classical pipeline"), ("DIP", "First DIP try"), ("E1", "YOLOv8n (DL baseline)"), ("E2", "YOLO11n (DL baseline)")]
    trs = ""
    for n, lab in rows:
        r = res[n]; cl = ' class="ours"' if n == "OURS" else ""
        trs += (f'<tr{cl}><td>{lab}</td>' + hc(r["TPR"], text=f'{pct(r["TPR"])} {cis(n, "TPR")}')
                + hc(1 - r["FRR"], text=f'{pct(r["FRR"])} {cis(n, "FRR")}') + hc(r["AUROC"], 0.5, 1, text=f'{f2(r["AUROC"])} {cis(n, "AUROC", f2)}')
                + hc(r["P"], text=f2(r["P"])) + hc(r["R"], text=f2(r["R"])) + hc(r["F1"], text=f'{f2(r["F1"])} {cis(n, "F1", f2)}')
                + hc(R["f1_val"][n], text=f2(R["f1_val"][n])) + '</tr>')
    curves = R["param_curves"]
    names = dict(sigma="σ (px)", se="top-hat (px)", t="threshold <i>t</i>", amin="min area", amax="max area", elong="min elong.",
                 chroma="max colour", clutter="max edges", grow="box growth")
    fmt = lambda k, x: ("none" if x >= 1e8 else f"{x:g}") if k == "amax" else ("none" if k in ("chroma", "clutter") and x >= 1 else f"{x:g}")
    prow = ""
    for k in ["sigma", "se", "t", "amin", "amax", "elong", "chroma", "clutter", "grow"]:
        c = curves[k]
        chosen = lambda x, f: abs(f - full["f1_val"]) < 1e-9 and str(x) in (str(P_[k]), str(float(P_[k])))
        cells = "".join(hc(f, 0, 0.4, text=f"{fmt(k, x)}: {f:.2f}", extra=" sel" if chosen(x, f) else "") for x, f in zip(c["x"], c["f1"]))
        cells += "<td></td>" * (4 - len(c["x"]))
        prow += f'<tr><td>{names[k]}</td>{cells}<td class="n">{R["param_spread"][k]:.2f}</td></tr>'
    pt = R["param_test"]
    abrows = "".join(f'<tr{" class=ours" if k == "full pipeline" else ""}><td>{k}</td>' + hc(v["f1_val"], text=f2(v["f1_val"])) + hc(v["F1"], text=f2(v["F1"]))
                     + hc(v["TPR"], text=pct(v["TPR"])) + hc(1 - v["FRR"], text=pct(v["FRR"])) + hc(v["AUROC"], 0.5, 1, text=f2(v["AUROC"])) + '</tr>'
                     for k, v in ab.items())
    short = dict(OURS="Ours", E2="YOLO11n", E1="YOLOv8n", DIP="First DIP")
    cf = EXTRA["confusion"]
    cmx = lambda n, k: cf[n][k] / (cf[n]["TP"] + cf[n]["FN"] if k in ("TP", "FN") else cf[n]["FP"] + cf[n]["TN"])   # share of its class
    bgrows = "".join(f'<tr{" class=ours" if n == "OURS" else ""}><td>{short[n]}</td>'
                     + "".join(hc(bg[n][s]["F1"], text=f2(bg[n][s]["F1"])) + hc(1 - bg[n][s]["FRR"], text=pct(bg[n][s]["FRR"])) for s in ["green", "mannequin"])
                     + "".join(hc(b["found"] / b["n"], text=f'{b["found"]}/{b["n"]}') for b in sr[n]) + '</tr>' for n in ["OURS", "E2", "E1", "DIP"])
    h += f'''
<h2>4 · Results <span class="len">1.5 pages</span></h2>
<p><b>Metrics.</b> The QC decision is per garment photo: <b>TPR</b> = holed photos flagged, <b>FRR</b> = good photos rejected, both at the τ chosen
on val, and the threshold-free <b>AUROC</b> of the garment score. To check that the box is on the hole we also report hole-box precision,
recall and F1 (a box counts when IoU ≥ 0.5 with a hole label). 95 % intervals come from a cluster bootstrap over the 17 test garments
(all photos of a garment are drawn together, {R["nboot"]:,} resamples) [6]; differences between methods use paired resamples.
Box 1 gives every formula.</p>
<div class="fx">
<div><b>BOX MATCH</b> IoU(<i>A</i>,<i>B</i>) = |<i>A</i>∩<i>B</i>| / |<i>A</i>∪<i>B</i>|. Predicted boxes, highest score first, each take the free hole label
with the largest IoU ≥ 0.5 (TP); the rest are FP; labels left over are FN.</div>
<div><b>BOXES</b> <i>P</i> = TP / (TP + FP), <i>R</i> = TP / (TP + FN), F1 = 2<i>PR</i> / (<i>P</i> + <i>R</i>)<br>
<b>DECISION</b> <i>S</i> = max<sub><i>i</i></sub> <i>s<sub>i</sub></i> over the kept regions of a photo; FAIL ⇔ <i>S</i> ≥ τ</div>
<div><b>GARMENTS</b> TPR = TP<sub>g</sub> / (TP<sub>g</sub> + FN<sub>g</sub>), FRR = FP<sub>g</sub> / (FP<sub>g</sub> + TN<sub>g</sub>), counted per photo (Table 5)</div>
<div><b>AUROC</b> = (1 / <i>n</i><sub>+</sub><i>n</i><sub>−</sub>) Σ<sub><i>i</i></sub> Σ<sub><i>j</i></sub> [ 1(<i>S</i><sup>+</sup><sub><i>i</i></sub> &gt; <i>S</i><sup>−</sup><sub><i>j</i></sub>) + ½·1(<i>S</i><sup>+</sup><sub><i>i</i></sub> = <i>S</i><sup>−</sup><sub><i>j</i></sub>) ]
(Mann–Whitney; + holed, − good)</div>
<div><b>CHOICE ON VAL</b> θ* = argmax<sub>θ ∈ grid</sub> F1<sub>val</sub>(θ), then τ* = argmax<sub>τ ∈ {{0.01, …, 0.90}}</sub> F1<sub>val</sub>(τ); test is scored once with (θ*, τ*)</div>
<div><b>BOOTSTRAP</b> for <i>b</i> = 1…{R["nboot"]:,}: draw 17 test garments with replacement (all their photos), compute the metric <i>m</i>*<sub><i>b</i></sub>;
95 % CI = [<i>m</i>*<sub>(2.5 %)</sub>, <i>m</i>*<sub>(97.5 %)</sub>]</div>
<div><b>PAIRED TEST</b> Δ*<sub><i>b</i></sub> = <i>m</i>*<sub>ours,<i>b</i></sub> − <i>m</i>*<sub>other,<i>b</i></sub> on the same draw;
<i>p</i> = 2 min{{ P(Δ* ≤ 0), P(Δ* ≥ 0) }}</div>
<div><b>SCORE FIT</b> 𝒩(μ, σ²) per class, μ = mean, σ = sample SD of <i>S</i>;
<i>d</i>′ = (μ<sub>+</sub> − μ<sub>−</sub>) / √((σ<sub>+</sub>² + σ<sub>−</sub>²) / 2)</div>
<div><b>OTSU (S1)</b> <i>t</i>* = argmax<sub><i>t</i></sub> ω<sub>0</sub>(<i>t</i>) ω<sub>1</sub>(<i>t</i>) [μ<sub>0</sub>(<i>t</i>) − μ<sub>1</sub>(<i>t</i>)]², on the smoothed Lab distance to the wall</div>
<div><b>ELONGATION (S6)</b> λ<sub>1,2</sub> = (μ<sub>20</sub> + μ<sub>02</sub>)/2 ± √(((μ<sub>20</sub> − μ<sub>02</sub>)/2)² + μ<sub>11</sub>²),
<i>e</i> = √(λ<sub>1</sub>/λ<sub>2</sub>), μ<sub><i>pq</i></sub> = central moments</div>
<div><b>COLOUR SHIFT (S6)</b> <i>c</i> = Σ<sub><i>k</i>∈{{r,g,b}}</sub> | med<sub>in</sub> ρ<sub><i>k</i></sub> − med<sub>ring</sub> ρ<sub><i>k</i></sub> |,
ρ<sub><i>k</i></sub> = <i>I<sub>k</sub></i> / (<i>I</i><sub>R</sub> + <i>I</i><sub>G</sub> + <i>I</i><sub>B</sub>)</div>
<div><b>EDGE DENSITY (S6)</b> <i>k</i> = (1/|ring|) Σ<sub><i>x</i> ∈ ring</sub> Canny<sub>40/100</sub>(<i>x</i>), after a 5×5 Gaussian (σ 1.2)</div>
</div>
<p class="cap" style="margin-top:-0.6mm"><b>Box 1.</b> How each number is computed (as implemented in qc_eval.py, qc_deep.py and dip_qc.py).</p>
<table>
<tr><th>Method (test: 69 photos, 17 garments)</th><th class="n">TPR</th><th class="n">FRR</th><th class="n">AUROC</th><th class="n">P</th><th class="n">R</th>
<th class="n">Hole F1</th><th class="n">val F1</th></tr>
{trs}
</table>
<p class="cap"><b>Table 4.</b> Test results, 95 % CI in brackets. P, R, F1: hole boxes. The last column is the val F1 each method was tuned on.
<b>Shading (Tables 4–8):</b> {legend("good", "worse", "better")}, fixed scale: rates, F1 0 → 1; FRR reversed; AUROC 0.5 → 1; <i>d</i>′ 0 → 3.</p>
<div class="two">
<div>
<p><b>Against the deep-learning baselines</b> our pipeline is worse on every measure. Paired differences, ours − YOLO11n: AUROC
[{dl["E2"]["AUROC"]["lo"]:+.2f}, {dl["E2"]["AUROC"]["hi"]:+.2f}], p = {dl["E2"]["AUROC"]["p"]:.2f}; hole F1 [{dl["E2"]["F1"]["lo"]:+.2f},
{dl["E2"]["F1"]["hi"]:+.2f}], p = {dl["E2"]["F1"]["p"]:.3f}. TPR is not significantly different (p = {dl["E2"]["TPR"]["p"]:.2f}): both
flag most holed garments, but ours also rejects {pct(o["FRR"])} of good ones.</p>
<p><b>Against the first DIP try</b> it rejects far fewer good garments (FRR {pct(o["FRR"])} vs {pct(d1["FRR"])},
p = {dl["DIP"]["FRR"]["p"]:.3f}) at the cost of TPR ({pct(o["TPR"])} vs {pct(d1["TPR"])}); hole F1 and AUROC do not differ
significantly (p = {dl["DIP"]["F1"]["p"]:.2f} and {dl["DIP"]["AUROC"]["p"]:.2f}).</p>
<p><b>Val vs test.</b> Val hole F1 was {f2(full["f1_val"])}, test {f2(o["F1"])}. The gates were tuned on 13 garments and did not carry
over (Section 5). We report the drop rather than re-tune: re-tuning after seeing test would turn test into a second val set.</p>
<p><b>Speed.</b> {RUNTIME_S:.2f} s per photo (median, laptop CPU, Apple M1 Pro).</p>
</div>
<div>
<table>
<tr><th>Method (test photos at τ)</th><th class="n">TP</th><th class="n">FN</th><th class="n">FP</th><th class="n">TN</th><th class="n"><i>d</i>′</th></tr>
{"".join(f'<tr{" class=ours" if n == "OURS" else ""}><td>{R["names"][n]}</td>' + "".join(hc(cmx(n, k), ramp=rp, text=EXTRA["confusion"][n][k]) for k, rp in [("TP", "good"), ("FN", "bad"), ("FP", "bad"), ("TN", "good")]) + hc(EXTRA["dprime_detail"][n]["d"], 0, 3, text=f'{EXTRA["dprime_detail"][n]["d"]:.2f}') + '</tr>' for n in ["OURS", "E2", "E1", "DIP"])}
</table>
<p class="cap"><b>Table 5.</b> Confusion counts per photo (40 holed, 29 good) and the separation <i>d</i>′ of the garment scores (Box 1).
Shade = share of the class: {legend("good", "correct ")}, {legend("bad", "wrong ")}.
Ours: μ<sub>+</sub> = {EXTRA["dprime_detail"]["OURS"]["mu_pos"]:.2f}, μ<sub>−</sub> = {EXTRA["dprime_detail"]["OURS"]["mu_neg"]:.2f}, σ ≈ {EXTRA["dprime_detail"]["OURS"]["sd_pos"]:.2f}:
the two classes overlap almost completely.</p>
</div>
</div>
<figure><img src="{fig('roc_pr.svg')}" style="width:100%">
<p class="cap"><b>Figure 4.</b> Left: ROC of the garment score on test (each step is one photo). Middle: precision–recall of the hole boxes over all
scores. Right: our garment scores; bars = counts, curves = fitted normals (Box 1). Holed and good overlap (<i>d</i>′ = {EXTRA["d_ours"]:.2f}), hence AUROC {f2(o["AUROC"])}.</p></figure>
<figure><img src="{fig('sweep.svg')}" style="width:92%;margin:0 auto">
<p class="cap"><b>Figure 5.</b> Left, middle: our method as τ moves; the line is τ = {tau:.2f}, chosen on val. The best τ on test ({EXTRA["tau_test_best"]:.2f})
would give F1 {EXTRA["f1_test_max"]:.2f}, about the same as {f2(o["F1"])}: the drop from val is not a threshold problem. Right: YOLO11n's scores for contrast
(<i>d</i>′ = {EXTRA["d_yolo"]:.2f}).</p></figure>
<h3>Parameter study</h3>
<div class="two">
<div>
<table class="pst">
<tr><th>Parameter</th><th colspan="4">value: val hole F1 (rest at chosen)</th><th class="n">spread</th></tr>
{prow}
</table>
<p class="cap"><b>Table 6.</b> One parameter at a time (val); shade = val F1 {legend("good", "0 ", " 0.4")}; outlined = chosen.</p>
</div>
<figure><img src="{fig('param.svg')}" style="width:100%">
<p class="cap"><b>Figure 6.</b> Top-hat size: val chose 21 px; hollow = test, computed afterwards (F1 {pt["f1"][0]:.2f} / {pt["f1"][1]:.2f} / {pt["f1"][2]:.2f}).</p></figure>
</div>
<div class="two">
<div>
<table>
<tr><th>Ablation</th><th class="n">val F1</th><th class="n">test F1</th><th class="n">TPR</th><th class="n">FRR</th><th class="n">AUROC</th></tr>
{abrows}
</table>
<p class="cap"><b>Table 7.</b> Ablation: one stage removed, τ re-chosen on val. On test S3 and S6 help, S2 does not.</p>
</div>
<div>
<table>
<tr><th rowspan="2">Method</th><th class="n" colspan="2">green (46)</th><th class="n" colspan="2">mannequin (23)</th><th class="n" colspan="4">holes found, by √area (px)</th></tr>
<tr><th class="n">F1</th><th class="n">FRR</th><th class="n">F1</th><th class="n">FRR</th><th class="n">&lt;150</th><th class="n">–250</th><th class="n">–400</th><th class="n">&gt;400</th></tr>
{bgrows}
</table>
<p class="cap"><b>Table 8.</b> Test results by set-up and by hole size (holes found / labelled).</p>
</div>
</div>
'''

    # ---------------- 5 failures ----------------
    fl = [
        ("S6 colour gate", "IMG_4143: hole missed",
         f"Light bouncing inside the magenta shirt makes the torn edge <i>more</i> saturated, not just darker: colour shift 0.10 &gt; 0.05, so "
         f"S6 calls it a stain. {tc['S6 · colour-shift gate']} test holes were lost this way. Even without the gate its score (0.43) is below τ. "
         f"<b>Fix:</b> compare hue only, and a lower τ for slit-shaped regions."),
        ("S3 polarity → S6 area", "IMG_4099: hole missed",
         "The backing shows through, so the hole is <i>brighter</i> than the cloth. The black top-hat only finds dark things, so only "
         f"thin dark rims survive (31–206 px, all under the 300 px area gate). {tc['S6 · area gate']} holes were lost at the area gate. "
         "<b>Fix:</b> add a white top-hat branch."),
        ("S1 mask → S6", "IMG_0427: good garment rejected",
         f"The gap between hanging sleeve and body is wider than the 15 px erosion and larger than the fill limit, so it stays in the "
         f"mask: a dark slit of 1,493 px, elongation 5.2, colour shift 0.04. It passes every gate (score 0.53). {fr_man} of the {len(fr)} "
         "false rejects are mannequin photos. <b>Fix:</b> remove the arm regions by the mannequin's shape in S1."),
        ("S5 fragments → S7 IoU", "IMG_4072: right decision, wrong box",
         "A lighter flap splits the dark inside of the tear into three thin slivers. Each passes the gates, so the garment is correctly "
         "FAILed, but the best sliver box overlaps the label by IoU 0.42 &lt; 0.5, so the hole counts as missed. "
         f"{tc['S7 · box IoU < 0.5']} holes. <b>Fix:</b> merge parallel regions closer than their width before boxing."),
        ("S3 + S6: print", "IMG_4780-2: good garment rejected",
         "Black printed stripes on the sleeve are narrower than the 21-px element, so the top-hat keeps them. They are slit-shaped "
         "(elongation 3.2), black on white (colour shift 0.00) and have clean edges (edge density 0.025): score 0.87. "
         "<b>Fix:</b> reject groups of parallel regions with the same width (a print repeats, a tear does not)."),
        ("S6 colour gate: grey stain", "IMG_4848: good garment rejected",
         f"A thin dark-grey stain on a grey shirt has almost no colour shift (0.004), so the gate meant for stains lets it through "
         f"(score 0.57). Only {fr_stain} of the {len(fr)} false rejects sit on a stain label: coloured stains are rejected well, grey ones are not. "
         "<b>Fix:</b> none from one photo; back-light would show whether light passes through."),
    ]
    tiles = "".join(f'<div><div class="tile"><img src="{fig(f"fail_{k}.jpg")}"><img class="whole" src="{fig(f"fail_{k}_whole.jpg")}">'
                    f'<span class="tag">{tag}</span></div><p><b>{ttl}.</b> {txt}</p></div>' for k, (tag, ttl, txt) in enumerate(fl))
    h += f'''
<h2>5 · Failure cases <span class="len">1 page</span></h2>
<p><b>Figure 7</b>: six test photos, scored once. Red = hole label, amber = our FAIL box, light grey = removed by a gate; inset = whole photo.</p>
<div class="fails">{tiles}</div>
<div class="two" style="margin-top:2.4mm">
<figure><img src="{fig('trace.svg')}" style="width:100%"></figure>
<div>
<p class="cap" style="margin-top:0"><b>Figure 8.</b> Stage trace: where each of the {n_holes} labelled test holes was lost. For each hole we
follow its pixels through S1–S7 and record the first stage that drops it.</p>
<p>The gates lost {gate_lost} of {n_holes} holes; S4 lost none and S1 one. So the band-pass and top-hat do bring the holes out
(Figure 3), and the weak part is the rule-based decision after them: gates tuned on 13 val garments do not hold on 17 new ones. The
colour gate costs the most ({tc["S6 · colour-shift gate"]}); without the gates, however, FRR rises to {pct(ab["without S6 gates"]["FRR"])}
(Table 7). This trade-off is the main lesson.</p>
</div>
</div>
'''

    # ---------------- 6 conclusion ----------------
    h += f'''
<h2>6 · Conclusion and limits <span class="len">0.5 page</span></h2>
<p><b>What works.</b> On plain and lightly printed garments, slit-shaped dark tears stand out after the log band-pass and top-hat, and
the pipeline finds them with nothing learned and every stage visible ({found} of {n_holes} test holes boxed; {pct(o["TPR"])} of holed
photos flagged). It rejects far fewer good garments than our first try ({pct(o["FRR"])} vs {pct(d1["FRR"])}).</p>
<p><b>What does not.</b> Per garment it is barely better than chance (AUROC {f2(o["AUROC"])}, CI {f2(ci["OURS"]["AUROC"][0])}–{f2(ci["OURS"]["AUROC"][1])})
and far below YOLO11n ({f2(y11["AUROC"])}). Bright holes, saturated fabrics, printed stripes, grey stains and sleeve gaps defeat
the gates. <b>Limits of the evidence:</b> the photos are not ours, so we could not control light or add set-ups; the test set has 17
garments, so intervals are wide; parameters came from only 13 val garments.</p>
<p><b>With one more month we would</b> (1) tune on all 62 train + val garments by cross-validation over garments, instead of 13;
(2) test hue rather than normalised rgb in the colour gate, and add a white top-hat for bright holes; (3) merge fragments and reject
repeated parallel regions (prints); (4) photograph our own garments on a back-lit table, where a hole lets light through and a stain
does not; this physical cue would replace the colour gate.</p>
<div class="box">
<p><b>Bonus evidence.</b> <b>F1</b>: whole-garment QC with a per-garment decision, for the final inspection station (most fabric-defect work
uses close-up texture patches). <b>F3</b>: split by garment found with ORB + RANSAC and two eye passes; every good test photo carries
stains; two set-ups; a by-file split would have inflated YOLO11n's hole F1 to {f2(LEAKY_F1)}. <b>F4</b>: four methods on the same 69 test
photos with paired garment-bootstrap tests, an ablation and a stage trace; the result was not obvious beforehand: gates that lifted
val F1 to {f2(full["f1_val"])} removed {gate_lost} of {n_holes} test holes. <b>F2 not claimed</b>: the log-domain "shadow" trick helped on
val (F1 {f2(ab["without S2 band-pass"]["f1_val"])} → {f2(full["f1_val"])}) but not on test ({f2(ab["without S2 band-pass"]["F1"])} → {f2(o["F1"])}).</p>
</div>
<h3>References and credits</h3>
<div class="ref" style="columns:2;column-gap:6mm">
<p>[1] R. C. Gonzalez, R. E. Woods. <i>Digital Image Processing</i>, 4th ed. Pearson, 2018 (homomorphic filtering, morphology).</p>
<p>[2] N. Otsu. A threshold selection method from gray-level histograms. <i>IEEE Trans. SMC</i> 9(1), 1979.</p>
<p>[3] J. Canny. A computational approach to edge detection. <i>IEEE Trans. PAMI</i> 8(6), 1986.</p>
<p>[4] E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: an efficient alternative to SIFT or SURF. ICCV 2011.</p>
<p>[5] M. A. Fischler, R. C. Bolles. Random sample consensus. <i>Comm. ACM</i> 24(6), 1981.</p>
<p>[6] B. Efron, R. J. Tibshirani. <i>An Introduction to the Bootstrap</i>. Chapman &amp; Hall, 1993.</p>
<p>[7] G. Jocher et al. Ultralytics YOLOv8 (2023) and YOLO11 (2024), github.com/ultralytics. Used as baselines only.</p>
<p>[8] leandro-pinto. <i>stain-hole-garment-bbox</i>, version 3. Roboflow Universe, licence CC BY 4.0.</p>
<p><b>Image credits:</b> every photo here is from [8], with the author's boxes; none was taken by us. Charts and diagrams: ours.
<b>Code, how to run, data link:</b> README.md in the repository.</p>
</div>
'''
    return h


def render(html, pdf):
    base = [CHROME, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", "--virtual-time-budget=20000",
            "--run-all-compositor-stages-before-draw"]
    subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.resolve().as_uri()], capture_output=True, timeout=240)


def main():
    R = json.loads((PO.P / "results.json").read_text())
    if "--html" not in sys.argv:
        make_images(R)
    OUT.mkdir(exist_ok=True)
    css = CSS.replace("__F__", FONTS)
    html = OUT / "report.html"
    html.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ICE 415 report</title><style>{css}</style></head>'
                    f'<body>{build(R)}</body></html>')
    pdf = OUT / "ICE415_report.pdf"
    render(html, pdf)
    import fitz
    d = fitz.open(pdf)
    print("pages:", len(d), "| last page text lines:", len(d[-1].get_text().splitlines()))
    for i, pg in enumerate(d):
        heads = [l for l in pg.get_text().splitlines() if re.match(r"^[1-6] · ", l)]
        print(f"  page {i + 1}: {heads}")


if __name__ == "__main__":
    main()
