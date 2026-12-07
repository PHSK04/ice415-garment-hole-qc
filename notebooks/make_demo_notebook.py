"""Builds notebooks/dip_pipeline_demo.ipynb (run it with: .venv/bin/python notebooks/make_demo_notebook.py, then execute)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Finding small holes in new garments with classical DIP: pipeline demo

ICE 415 term project. This notebook runs **our method** (`training/dip_qc.py`, no learning) step by step on test photos and
re-computes the test numbers of the report.

* Needs the dataset folder `training/work/qc/dataset/` (see README: download v3 from Roboflow, then run `qc_group.py` and `qc_make_dataset.py`).
* Parameters are the ones chosen on the **validation** garments (`dip_qc.py search`); the test photos below were never used for tuning."""),
    code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "training"))
import cv2, numpy as np, matplotlib.pyplot as plt
import dip_qc as D, qc_eval as Q

P = dict(D.DEFAULT, **D.best_params())                         # chosen on VAL
TAU = json.loads((ROOT / "poster/ice415/results.json").read_text())["tau"]   # chosen on VAL
print("parameters:", P); print("tau:", TAU)"""),
    md("""## 1. One test photo and its ground truth
Red = `hole` label, grey = `stain` label (drawn by the dataset author)."""),
    code("""def load(stem, split="test"):
    img = cv2.imread(str(next((Q.DS / "images" / split).glob(stem + "*.jpg"))))
    H, W = img.shape[:2]
    boxes, cls = Q.gt(split, stem, W, H)
    return img, boxes, cls

def show(ax, im, title, cmap=None):
    ax.imshow(im if cmap else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap=cmap); ax.set_title(title); ax.axis("off")

img, gb, gc = load("IMG_4068_JPG")
vis = img.copy()
for b, c in zip(gb, gc):
    cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (61, 85, 200) if c == 0 else (160, 160, 160), 3)
fig, ax = plt.subplots(figsize=(8, 5)); show(ax, vis, f"IMG_4068 (test): {int((gc == 0).sum())} hole labels")"""),
    md("""## 2. Stages S1–S5
* **S1** garment mask: hue threshold (green screen) or Lab distance to the wall + Otsu (mannequin), largest component, fill small gaps, erode 15 px.
* **S2** band-pass on log lightness: `R = G_1.5 * ln L − G_σ*(M ln L) / G_σ*M`, Gaussians applied in the Fourier domain.
* **S3** black top-hat `T = (R • B) − R` with a square element B.
* **S4–S5** threshold `T > t`, opening 3×3, connected components."""),
    code("""M, kind, R, T = D.stage_maps(img, P["sigma"], P["se"])
B = D.regions(img, T, M, P["t"])[0]
print("background detected:", kind)
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
show(ax[0, 0], M, "S1 garment mask", "gray")
show(ax[0, 1], np.clip(R, -0.4, 0.4), "S2 band-pass R (log units)", "gray")
show(ax[1, 0], np.clip(T, 0, 0.5), f"S3 black top-hat T, {P['se']}x{P['se']}", "magma")
show(ax[1, 1], B * 255, f"S4-S5 T > {P['t']} + opening", "gray")
plt.tight_layout()"""),
    code("""# FFT check: the Fourier-domain Gaussian equals a spatial Gaussian blur (away from the border)
f = np.log1p(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32))
a = D.gauss_lp(f, 12); b = cv2.GaussianBlur(f, (0, 0), 12, borderType=cv2.BORDER_REFLECT)
print("max |FFT - spatial| inside:", float(np.abs(a - b)[60:-60, 60:-60].max()))"""),
    md("""## 3. S6 gates and S7 decision
Each region gets: area, elongation `√(λ1/λ2)` from its second central moments, colour shift (normalised rgb, inside vs a ring),
Canny edge density in the ring, and depth (90th percentile of T). Regions that pass every gate score `s = 1 − e^(−depth)`;
the garment FAILs if `max s ≥ τ`."""),
    code("""chrom, edges = D.side_maps(img)
cands = D.candidates(img, M, T, P["t"], chrom, edges)
def gates(c):
    bad = [n for n, ok in [("area<min", c["area"] >= P["amin"]), ("area>max", c["area"] <= P["amax"]), ("elong", c["elong"] >= P["elong"]),
                           ("colour", c["chroma"] <= P["chroma"]), ("edges", c["clutter"] <= P["clutter"])] if not ok]
    return "kept" if not bad else "removed: " + ", ".join(bad)
print(f"{'box':>22} {'area':>6} {'elong':>6} {'colour':>7} {'edges':>6} {'score':>6}  gates")
for c in sorted(cands, key=lambda c: -c["depth"])[:12]:
    print(f"{str([int(v) for v in c['box']]):>22} {c['area']:6d} {c['elong']:6.1f} {c['chroma']:7.3f} {c['clutter']:6.3f} {1 - np.exp(-c['depth']):6.2f}  {gates(c)}")
boxes, scores, _ = D.detect(img, P)
S = float(scores.max()) if len(scores) else 0.0
print(f"\\ngarment score S = {S:.2f}, tau = {TAU} ->", "FAIL" if S >= TAU else "PASS")"""),
    code("""def result(stem, split="test"):
    img, gb, gc = load(stem, split)
    boxes, scores, _ = D.detect(img, P)
    vis = img.copy()
    for b, c in zip(gb, gc):
        cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (61, 85, 200) if c == 0 else (160, 160, 160), 3)
    for b, s in zip(boxes, scores):
        if s >= TAU:
            cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (46, 150, 232), 3)
    S = float(scores.max()) if len(scores) else 0.0
    return vis, f"{stem}: S = {S:.2f} -> {'FAIL' if S >= TAU else 'PASS'} (truth: {'holed' if (gc == 0).any() else 'good'})"

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, stem in zip(ax, ["IMG_4068_JPG", "IMG_4143_JPG", "IMG_0427_JPG"]):
    vis, t = result(stem); show(a, vis, t)
plt.tight_layout()   # red = hole label, amber = our FAIL box; the last two are failure cases of the report (section 5)"""),
    md("""## 4. Re-compute the test numbers
All 69 test photos, scored once with the parameters and τ chosen on val (same scoring code as the report: `qc_eval.py`)."""),
    code("""import time
preds, t0 = {}, time.perf_counter()
for path in D.images("test"):
    im = cv2.imread(str(path)); preds[path.stem] = (im.shape[:2], *D.detect(im, P))
print(f"{len(preds)} photos in {time.perf_counter() - t0:.1f} s")
rows_all = Q.per_image(preds, "test"); rows_t = Q.per_image(preds, "test", TAU)
q = Q.qc(rows_t, rows_all); h = Q.prf(rows_t, 0)
print(f"TPR {q['TPR']:.3f}  FRR {q['FRR']:.3f}  AUROC {q['AUROC']:.3f}  hole P {h['P']:.3f} R {h['R']:.3f} F1 {h['F1']:.3f}")
ref = json.loads((ROOT / "poster/ice415/results.json").read_text())["res"]["OURS"]
print("report:", {k: round(ref[k], 3) for k in ["TPR", "FRR", "AUROC", "P", "R", "F1"]})"""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("dip_pipeline_demo.ipynb")
nbf.write(nb, out)
print("wrote", out)
