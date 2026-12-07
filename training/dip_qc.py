"""
Our method: a classical DIP pipeline for garment hole QC (no learning).  Works on the 1280-px photos.

    .venv/bin/python training/dip_qc.py search      # parameter study on VAL only, writes dip_search.json
    .venv/bin/python training/dip_qc.py final       # runs the chosen parameters once on VAL and TEST

Stages (each one is a technique from weeks 1-10 of ICE 415):
  S1 garment mask   colour threshold in HSV (green screen) or Lab distance from the wall (mannequin)
                    -> largest connected component -> hole filling -> erosion
  S2 band-pass      log(L), then a Difference-of-Gaussians band-pass done in the Fourier domain (homomorphic idea):
                    G_1.5 removes knit texture; a wide Gaussian average over garment pixels only (normalised
                    convolution) removes slow lighting fall-off; "x % darker" becomes the same number on every fabric
  S3 dark details   black top-hat (closing - image) with a square structuring element: keeps dark details
                    narrower than the element (a hole's shadow), drops wide dark areas (prints, folds, shadows)
  S4 threshold      B = T > t  (t in log units: t = 0.2 means at least 18 % darker than the surroundings)
  S5 clean + label  opening 3x3, then connected components (8-connected), area >= A_MIN
  S6 describe       per region: depth, area, elongation from second moments, colour shift in normalised rgb
                    (a shadow keeps the fabric's chromaticity, a stain changes it), edge clutter around it (Canny)
  S7 decide         score = 1 - exp(-depth / DEPTH_SCALE), DEPTH_SCALE = 1, depth = 90th percentile of the top-hat
                    in the region, for regions that pass the area / elongation / colour / clutter gates;
                    garment score s_g = max score; FAIL if s_g >= tau  (tau chosen on VAL)

Output: training/work/qc/eval/preds_OURS_{val,test}.pkl, same format as the YOLO predictions, so qc_eval scores
both the same way.
"""
import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402

A_MIN = 30          # px at 1280: smaller regions are knit texture / noise
ERODE = 15          # px: keeps the silhouette edge and its shadow out of the search
FILL_MAX = 0.01     # enclosed background below 1 % of the photo counts as garment (largest val hole box: 0.86 %)
DEPTH_SCALE = 1.0   # score = 1 - exp(-depth / DEPTH_SCALE): maps depth into 0..1 for the tau grid, ranking unchanged

# Starting values only; `final` uses the setting chosen on VAL by `search` (best_params(), from dip_search.json).
DEFAULT = dict(sigma=24, se=31, t=0.20, amin=30, amax=1e9, elong=1.0, chroma=1.0, clutter=1.0, grow=1.3)


# ---------- S1 garment mask ----------
def garment_mask(img):
    """bool mask of the garment, eroded by ERODE px.  Also returns which background was detected."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    if green.mean() > 0.25:                                    # green screen
        fg = (~green).astype(np.uint8); kind = "green"
    else:                                                      # mannequin against a plain wall
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        side = np.concatenate([lab[:, :int(.06 * W)].reshape(-1, 3), lab[:, -int(.06 * W):].reshape(-1, 3)])
        wall = np.median(side, 0)
        d = np.clip(np.linalg.norm(lab - wall, axis=2), 0, 255).astype(np.uint8)
        d = cv2.GaussianBlur(cv2.medianBlur(d, 9), (0, 0), 3)              # heathered knit makes d speckled
        t_otsu, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # wall vs garment
        fg = (d > max(15.0, t_otsu)).astype(np.uint8); kind = "mannequin"
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    m = np.zeros((H, W), np.uint8)
    if n > 1:
        m = (lab_ == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # fill SMALL enclosed background pieces (a hole that shows the screen/wall), but not the large gap between
    # a hanging sleeve and the body, which is wall and would put a dark crease into the search area
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), 4)
    for i in range(1, n2):
        x, y, w, h, a = st2[i]
        if a < FILL_MAX * H * W and x > 0 and y > 0 and x + w < W and y + h < H:
            m[lab2 == i] = 1
    edge = np.r_[m[:, :int(.05 * W)].ravel(), m[:, -int(.05 * W):].ravel()].mean()
    if m.mean() < 0.08 or edge > 0.15:     # failed (white shirt on white wall: the "garment" spills into the wall)
        m[:] = 0; m[int(.22 * H):int(.85 * H), int(.25 * W):int(.75 * W)] = 1; kind += "-roi"
    return cv2.erode(m, np.ones((ERODE, ERODE), np.uint8)).astype(bool), kind


# ---------- S2 band-pass (Difference of Gaussians) in the Fourier domain, on log(L) ----------
def gauss_lp(f, sigma):
    """Gaussian low-pass done in the frequency domain: F(u,v) * exp(-2 pi^2 sigma^2 (u^2 + v^2)), u, v in cycles/px."""
    Hh, Ww = f.shape
    pad = int(3 * sigma)
    ph, pw = cv2.getOptimalDFTSize(Hh + 2 * pad), cv2.getOptimalDFTSize(Ww + 2 * pad)
    fp = cv2.copyMakeBorder(f, pad, ph - Hh - pad, pad, pw - Ww - pad, cv2.BORDER_REFLECT)
    F = np.fft.rfft2(fp)
    u = np.fft.rfftfreq(pw)[None, :]; v = np.fft.fftfreq(ph)[:, None]
    G = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (u ** 2 + v ** 2))
    return np.fft.irfft2(F * G, s=fp.shape)[pad:pad + Hh, pad:pad + Ww].astype(np.float32)


def flatten(L, M, sigma, sigma_lo=1.5):
    """R = G_lo * log(L) - background.  G_lo removes the knit texture (period of a few px).
    The background is a wide Gaussian average over GARMENT pixels only (normalised convolution:
    G(f.M) / G(M)), so the green screen or the wall never leaks in and there is no halo at the silhouette.
    Together this is a Difference-of-Gaussians band-pass; log makes it a ratio: R = -0.2 means 18 % darker."""
    f = np.log1p(L.astype(np.float32)); m = M.astype(np.float32)
    bg = gauss_lp(f * m, sigma) / np.maximum(gauss_lp(m, sigma), 1e-3)
    R = gauss_lp(f, sigma_lo) - bg
    return np.where(M, R, 0).astype(np.float32)


# ---------- S3 black top-hat ----------
def dark_tophat(R, se):
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (se, se))
    return cv2.morphologyEx(R, cv2.MORPH_BLACKHAT, k)


# ---------- S4-S6 ----------
def regions(img, T, M, t):
    B = ((T > t) & M).astype(np.uint8)
    B = cv2.morphologyEx(B, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(B, 8)
    return B, n, lab, st


def describe(img, T, lab, st, i, edges, chrom):
    x, y, w, h, a = st[i]
    sub = lab[y:y + h, x:x + w] == i
    depth = float(np.percentile(T[y:y + h, x:x + w][sub], 90))
    mo = cv2.moments(sub.astype(np.uint8), True)
    c20, c02, c11 = mo["mu20"] / mo["m00"], mo["mu02"] / mo["m00"], mo["mu11"] / mo["m00"]
    r = np.sqrt(((c20 - c02) / 2) ** 2 + c11 ** 2)
    l1, l2 = (c20 + c02) / 2 + r, max((c20 + c02) / 2 - r, 1e-6)
    elong = float(np.sqrt(l1 / l2))
    H, W = lab.shape
    g = max(w, h)
    x0, y0, x1, y1 = max(0, x - g), max(0, y - g), min(W, x + w + g), min(H, y + h + g)
    ring = np.ones((y1 - y0, x1 - x0), bool)
    ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
    inside = chrom[y:y + h, x:x + w][sub]
    outside = chrom[y0:y1, x0:x1][ring]
    cshift = float(np.abs(np.median(inside, 0) - np.median(outside, 0)).sum()) if len(outside) else 0.0
    clutter = float(edges[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
    return dict(box=[x, y, x + w, y + h], area=int(a), depth=depth, elong=elong, chroma=cshift, clutter=clutter)


def stage_maps(img, sigma, se, bandpass=True, tophat=True):
    """S1-S3 (the slow part): cached per image during the parameter search.
    bandpass / tophat = False are the ablations: skip S2 (only subtract the garment's mean log-brightness)
    or skip S3 (use the darkness -R directly)."""
    M, kind = garment_mask(img)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    if bandpass:
        R = flatten(L, M, sigma)
    else:
        f = np.log1p(L.astype(np.float32)); R = np.where(M, f - f[M].mean(), 0).astype(np.float32)
    T = dark_tophat(R, se) if tophat else np.maximum(-R, 0)
    return M, kind, R, T


def side_maps(img):
    f = img.astype(np.float32) + 1
    chrom = f / f.sum(2, keepdims=True)                       # normalised rgb: unchanged by a shadow
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1.2), 40, 100) > 0
    return chrom, edges


def candidates(img, M, T, t, chrom, edges):
    B, n, lab, st = regions(img, T, M, t)
    return [describe(img, T, lab, st, i, edges, chrom) for i in range(1, n) if st[i][4] >= A_MIN]


def decide(cands, p, shape):
    H, W = shape
    bx, sc = [], []
    for c in cands:
        if c["area"] < p["amin"] or c["area"] > p["amax"] or c["elong"] < p["elong"] or c["chroma"] > p["chroma"] or c["clutter"] > p["clutter"]:
            continue
        x0, y0, x1, y1 = c["box"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = (x1 - x0) * p["grow"] / 2, (y1 - y0) * p["grow"] / 2
        bx.append([max(0, cx - hw), max(0, cy - hh), min(W, cx + hw), min(H, cy + hh)])
        sc.append(1 - np.exp(-c["depth"] / DEPTH_SCALE))
    b = np.array(bx, float).reshape(-1, 4); s = np.clip(np.array(sc, float), 0.001, 1)
    o = np.argsort(-s)[:300]
    return b[o], s[o], np.zeros(len(o), int)


def detect(img, p=None, keep=False):
    p = dict(DEFAULT, **(p or {}))
    M, kind, R, T = stage_maps(img, p["sigma"], p["se"], p.get("bandpass", True), p.get("tophat", True))
    chrom, edges = side_maps(img)
    cands = candidates(img, M, T, p["t"], chrom, edges)
    b, s, c = decide(cands, p, img.shape[:2])
    if keep:
        B = regions(img, T, M, p["t"])[0]
        return b, s, c, dict(mask=M, kind=kind, flat=R, tophat=T, binary=B, cands=cands, edges=edges)
    return b, s, c


# ---------- which stage lost a labelled hole ----------
GATE_NAMES = dict(amin="smaller than the area gate", amax="larger than the area gate", elong="not elongated enough",
                  chroma="colour shift too large (looks like a stain)", clutter="too many edges around (print)")


def trace(st, gbox, p, tau, found):
    """st = detect(..., keep=True)[3]; gbox = labelled hole box (x0, y0, x1, y1).  Returns (stage, reason)."""
    if found:
        return "found", "found"
    x0, y0, x1, y1 = [int(round(v)) for v in gbox]
    M = st["mask"][y0:y1, x0:x1]
    if M.size == 0 or M.mean() < 0.3:
        return "S1", "outside the garment mask"
    T = st["tophat"][y0:y1, x0:x1]
    if (T[M] if M.any() else T).max() <= p["t"]:
        return "S4", "not dark enough to pass the threshold t"
    best = None
    for c in st["cands"]:
        bx0, by0, bx1, by1 = c["box"]
        ov = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
        if ov > 0 and (best is None or ov > best[0]):
            best = (ov, c)
    if best is None:
        return "S5", "dark pixels too few after opening / below A_MIN"
    c = best[1]
    for k in ["amin", "amax", "elong", "chroma", "clutter"]:
        bad = c["area"] < p[k] if k == "amin" else c["area"] > p[k] if k == "amax" else \
            c["elong"] < p[k] if k == "elong" else c[k] > p[k]
        if bad:
            return "S6", GATE_NAMES[k]
    if 1 - np.exp(-c["depth"] / DEPTH_SCALE) < tau:
        return "S7", "kept, but its score is below tau"
    return "S7", "flagged, but the box does not overlap the label well (IoU < 0.5)"


# ---------- parameter study on VAL ----------
GRID_MAPS = dict(sigma=[12, 24, 48], se=[21, 31, 45])
GRID_T = [0.15, 0.20, 0.30, 0.40]
GRID_GATES = dict(amin=[30, 100, 300], amax=[3000, 6000, 1e9], elong=[1.0, 1.5, 2.5], chroma=[0.05, 1.0], clutter=[0.05, 0.10, 1.0],
                  grow=[1.0, 1.3, 1.6])
TAUS = np.round(np.arange(0.01, 0.91, 0.01), 2)       # same grid as qc_eval.pick_threshold


def images(split):
    return sorted((Q.DS / "images" / split).glob("*.jpg"))


def fast_score(preds, split, gts):
    """Same numbers as qc_eval.pick_threshold + AUROC, but fast: greedy matching in score order does not depend on
    tau (a box above tau is matched exactly as it would be with the lower boxes present), so match once."""
    S, Hit, ngt, img_s, img_pos = [], [], 0, [], []
    for stem, (shape, b, s, c) in preds.items():
        gb, gc = gts[stem]
        hit, _ = Q.match(b, s, c, gb, gc)
        S.append(s); Hit.append(hit); ngt += int((gc == 0).sum())
        img_s.append(float(s.max()) if len(s) else 0.0); img_pos.append(bool((gc == 0).any()))
    S = np.concatenate(S) if S else np.zeros(0); Hit = np.concatenate(Hit) if Hit else np.zeros(0, bool)
    best = (0, 0.25)
    for t in TAUS:
        k = S >= t; tp = int(Hit[k].sum()); fp = int(k.sum()) - tp
        P = tp / max(1, tp + fp); R = tp / max(1, ngt); f = 2 * P * R / max(1e-9, P + R)
        if f > best[0] + 1e-9:
            best = (f, float(t))
    img_s, img_pos = np.array(img_s), np.array(img_pos)
    return dict(th=best[1], f1=best[0], auroc=Q.auroc(img_s[img_pos], img_s[~img_pos]))


def search():
    imgs = [(p, cv2.imread(str(p))) for p in images("val")]
    gts = {p.stem: Q.gt("val", p.stem, im.shape[1], im.shape[0]) for p, im in imgs}
    side = {p.stem: side_maps(im) for p, im in imgs}
    out = []
    for sigma, se in itertools.product(GRID_MAPS["sigma"], GRID_MAPS["se"]):
        maps = {p.stem: stage_maps(im, sigma, se) for p, im in imgs}
        for t in GRID_T:
            cands = {p.stem: candidates(im, maps[p.stem][0], maps[p.stem][3], t, *side[p.stem]) for p, im in imgs}
            for vals in itertools.product(*GRID_GATES.values()):
                pr = dict(sigma=sigma, se=se, t=t, **dict(zip(GRID_GATES, vals)))
                preds = {p.stem: (im.shape[:2], *decide(cands[p.stem], pr, im.shape[:2])) for p, im in imgs}
                out.append(dict(params=pr, **fast_score(preds, "val", gts)))
            best = max(out, key=lambda r: (round(r["f1"], 6), r["auroc"]))
            print(f"sigma {sigma} se {se} t {t:.2f}: {len(out)} settings, best so far val F1 {best['f1']:.3f} "
                  f"AUROC {best['auroc']:.3f} {best['params']}", flush=True)
    Q.EV.mkdir(parents=True, exist_ok=True)
    (Q.EV / "dip_search.json").write_text(json.dumps(out))
    return out


def run(split, p):
    out, times = {}, []
    for k, path in enumerate(images(split)):
        img = cv2.imread(str(path)); t0 = time.perf_counter()
        b, s, c = detect(img, p); dt = time.perf_counter() - t0
        if k >= 3:
            times.append(dt)
        out[path.stem] = (img.shape[:2], b, s, c)
    return {"preds": out, "ms": float(np.median(times) * 1000), "params": p}


def final(p):
    Q.EV.mkdir(parents=True, exist_ok=True)
    for split in ["val", "test"]:
        d = run(split, p)
        (Q.EV / f"preds_OURS_{split}.pkl").write_bytes(pickle.dumps(d))
        print(split, f"{d['ms']:.0f} ms/photo")


def best_params():
    """The setting with the highest hole F1 on VAL (ties: higher garment AUROC on VAL), from dip_search.json."""
    out = json.loads((Q.EV / "dip_search.json").read_text())
    return max(out, key=lambda r: (round(r["f1"], 6), r["auroc"]))["params"]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "final"
    if cmd == "search":
        search()
    else:
        final(dict(DEFAULT, **best_params()))
