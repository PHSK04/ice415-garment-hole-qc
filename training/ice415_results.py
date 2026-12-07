"""
Every number and figure for the ICE 415 poster and report.
Ours = the classical DIP pipeline in dip_qc.py.  YOLO11n / YOLOv8n = declared deep-learning baselines.

    .venv/bin/python training/dip_qc.py search        # once: parameter study on VAL (dip_search.json)
    .venv/bin/python training/ice415_results.py       # NBOOT=200 for a quick run

Protocol (same for every method): parameters and the threshold tau are chosen on VAL (hole-box F1, the rule
qc_eval.py already used for YOLO); TEST is scored once.  Confidence intervals: cluster bootstrap over garments.

Writes poster/ice415/figs/*.svg|png and poster/ice415/results.json
"""
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_eval as Q  # noqa: E402
import qc_deep as DP  # noqa: E402
import dip_qc as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "ice415"
FIG = OUT / "figs"
NBOOT = int(os.environ.get("NBOOT", 2000))
DP.NBOOT = NBOOT

# course colours (template): amber = our result, teal = method, red = failure; greys for everything else
AMBER, TEAL, RED = "#E8962E", "#2F8F89", "#C8553D"
INK, MUTED, LIGHT, GRID = "#1F2430", "#6B7280", "#9AA1AE", "#E5E7EB"
DARKGREY = "#4B5260"
MM = 1 / 25.4
ORDER = ["OURS", "E2", "E1", "DIP"]
NAME = {"OURS": "Ours (DIP)", "E2": "YOLO11n (DL)", "E1": "YOLOv8n (DL)", "DIP": "First DIP try"}
COLOR = {"OURS": AMBER, "E2": DARKGREY, "E1": LIGHT, "DIP": "#C9CDD4"}

for f in ["Calibri.ttf", "Calibrib.ttf", "Calibrii.ttf"]:
    p = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": ["Calibri", "Helvetica Neue"], "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelsize": 8.5, "axes.labelcolor": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LIGHT, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.fonttype": "path", "savefig.facecolor": "white", "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlepad": 5, "axes.titlelocation": "left",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------- predictions ----------------
def ensure_ours(p):
    f = Q.EV / "preds_OURS_test.pkl"
    if f.exists() and pickle.loads(f.read_bytes()).get("params") == p:
        return
    D.final(p)


def variant_preds(p):
    out = {}
    for split in ["val", "test"]:
        out[split] = {path.stem: (lambda im: (im.shape[:2], *D.detect(im, p)))(cv2.imread(str(path))) for path in D.images(split)}
    return out


def score_variant(preds):
    va = Q.per_image(preds["val"], "val"); th, f1v = Q.pick_threshold(va)
    ta = Q.per_image(preds["test"], "test"); tt = Q.per_image(preds["test"], "test", th)
    q = Q.qc(tt, ta); h = Q.prf(tt, 0)
    pos = [r["score"] for r in va if r["has_hole"]]; neg = [r["score"] for r in va if not r["has_hole"]]
    return dict(th=th, f1_val=f1v, auroc_val=Q.auroc(pos, neg), F1=h["F1"], P=h["P"], R=h["R"],
                TPR=q["TPR"], FRR=q["FRR"], AUROC=q["AUROC"])


# ---------------- parameter study (from the VAL search) ----------------
def param_study(best):
    S = json.loads((Q.EV / "dip_search.json").read_text())
    curves = {}
    for k in ["t", "se", "sigma", "amin", "elong", "clutter", "chroma", "amax", "grow"]:
        pts = [r for r in S if all(r["params"][j] == best[j] for j in best if j != k)]
        pts.sort(key=lambda r: r["params"][k])
        curves[k] = dict(x=[r["params"][k] for r in pts], f1=[r["f1"] for r in pts], auroc=[r["auroc"] for r in pts])
    spread = {k: max(v["f1"]) - min(v["f1"]) for k, v in curves.items() if len(v["x"]) > 1}
    return curves, spread, len(S)


# ---------------- stage trace (which stage lost each labelled test hole) ----------------
def stage_trace(p, tau):
    T = {r["stem"]: r for r in Q.per_image(pickle.loads((Q.EV / "preds_OURS_test.pkl").read_bytes())["preds"], "test", tau)}
    out = []
    for path in D.images("test"):
        r = T[path.stem]
        if not (r["gc"] == 0).any():
            continue
        img = cv2.imread(str(path)); st = D.detect(img, p, keep=True)[3]
        for g, c, fd in zip(r["gb"], r["gc"], r["found"]):
            if c != 0:
                continue
            stage, why = D.trace(st, g, p, tau, bool(fd))
            out.append(dict(stem=path.stem, box=[float(v) for v in g], stage=stage, why=why,
                            flagged=bool((r["c"] == 0).any())))
    return out


def false_rejects(tau):
    T = Q.per_image(pickle.loads((Q.EV / "preds_OURS_test.pkl").read_bytes())["preds"], "test", tau)
    out = []
    for r in T:
        if r["has_hole"] or not (r["c"] == 0).any():
            continue
        b = r["b"][0]; sb = r["gb"][r["gc"] == 1]
        on_stain = bool(len(sb) and Q.iou(b[None], sb).max() >= 0.1)
        out.append(dict(stem=r["stem"], box=[float(v) for v in b], score=float(r["s"][0]), on_stain=on_stain,
                        n_boxes=int(len(r["b"])), green=bool(Q.SR[r["stem"]]["green"])))
    return out


# ---------------- figures ----------------
def fig_compare(res, ci):
    ks = [("TPR", "Holed photos\nflagged (TPR)", True), ("FRR", "Good photos\nrejected (FRR)", False),
          ("AUROC", "Garment\nAUROC", True), ("F1", "Hole boxes\nF1", True)]
    fig, ax = plt.subplots(1, 4, figsize=(92 * MM, 40 * MM), sharey=True, gridspec_kw=dict(wspace=0.12))
    y = np.arange(len(ORDER))[::-1]
    for a, (k, t, up) in zip(ax, ks):
        for yi, n in zip(y, ORDER):
            v = res[n][k]; lo, hi = ci[n][k]
            a.plot([lo, hi], [yi, yi], color=COLOR[n], lw=2.6, alpha=0.45, solid_capstyle="round")
            a.plot(v, yi, "o", color=COLOR[n], ms=5.5, mec="white", mew=1)
            a.annotate(f"{v:.2f}", (v, yi), xytext=(0, 4.5), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        a.set_title(t, fontsize=8, loc="center", linespacing=1.05); a.set_xlim(-0.08, 1.1); a.set_xticks([0, 0.5, 1]); a.grid(axis="y", visible=False)
        a.set_xticklabels(["0", ".5", "1"])
    ax[0].set_yticks(y); ax[0].set_yticklabels([NAME[n] for n in ORDER])
    ax[0].get_yticklabels()[0].set_fontweight("bold"); ax[0].get_yticklabels()[0].set_color(INK)
    ax[0].set_ylim(-0.6, len(ORDER) - 0.25)
    save(fig, "compare")


def fig_param(curves, key, best, test_curve):
    c = curves[key]
    lab = dict(t="threshold t on the top-hat (log units)", se="top-hat element size (px)", sigma="background σ (px)")[key]
    fig, a = plt.subplots(figsize=(92 * MM, 44 * MM))
    a.plot(c["x"], c["f1"], "-o", color=AMBER, ms=3.5, label="hole F1 · val (used to choose)")
    a.plot(c["x"], c["auroc"], "--o", color=DARKGREY, ms=3, lw=1.1, label="garment AUROC · val")
    if test_curve:
        a.plot(test_curve["x"], test_curve["f1"], "o", color=AMBER, mfc="white", ms=3.5, mew=1, label="hole F1 · test (after)")
        a.plot(test_curve["x"], test_curve["auroc"], "o", color=DARKGREY, mfc="white", ms=3, mew=0.9, label="AUROC · test (after)")
    a.axvline(best[key], color=INK, lw=0.8)
    a.annotate(f"chosen {key} = {best[key]:g}", (best[key], 0.97), xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=INK, va="top")
    a.set_ylim(0, 1); a.set_xlabel(lab); a.set_xticks(c["x"])
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7.5, handlelength=1.6, columnspacing=1.2)
    save(fig, "param")


def fig_trace(tr):
    order = [("found", None, "found (correct)"), ("S1", None, "S1 · outside garment mask"), ("S4", None, "S4 · not dark enough"),
             ("S5", None, "S5 · too few pixels"), ("S6", "colour", "S6 · colour-shift gate"), ("S6", "area", "S6 · area gate"),
             ("S6", "edges", "S6 · clutter gate"), ("S7", "tau", "S7 · score below τ"), ("S7", "IoU", "S7 · box IoU < 0.5")]
    def hit(t, st, sub):
        return t["stage"] == st and (sub is None or sub in t["why"] or (sub == "area" and "area gate" in t["why"])
                                     or (sub == "tau" and "below tau" in t["why"]) or (sub == "edges" and "edges" in t["why"]))
    cnt = [sum(hit(t, st, sub) for t in tr) for st, sub, _ in order]
    assert sum(cnt) == len(tr), (cnt, len(tr))
    fig, a = plt.subplots(figsize=(92 * MM, 42 * MM))
    a.set_axisbelow(True)
    y = np.arange(len(order))[::-1]
    a.barh(y, cnt, color=[AMBER] + [RED] * (len(order) - 1), height=0.68)
    for yi, v in zip(y, cnt):
        a.annotate(str(v), (v, yi), xytext=(2, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    a.set_yticks(y); a.set_yticklabels([l for _, _, l in order], fontsize=7.5); a.grid(axis="y", visible=False)
    a.set_xlabel(f"labelled holes in the test photos (n = {len(tr)})", fontsize=7.5); a.set_xlim(0, max(cnt) * 1.12)
    save(fig, "trace")
    return {l: v for (_, _, l), v in zip(order, cnt)}


def draw_boxes(img, gb, gc, b, s, tau, lw=3):
    o = img.copy()
    for g, c in zip(gb, gc):
        if c == 0:                                   # hole label = course red; stain labels are not drawn here
            cv2.rectangle(o, tuple(map(int, g[:2])), tuple(map(int, g[2:])), (61, 85, 200), lw, cv2.LINE_AA)
    for bb, ss in zip(b, s):
        if ss >= tau:
            cv2.rectangle(o, tuple(map(int, bb[:2])), tuple(map(int, bb[2:])), (46, 150, 232), lw + 1, cv2.LINE_AA)
    return o


def crop_to(img, box, pad=2.2, out=520):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0, 80) * pad / 2
    a, b, c, d = int(max(0, cx - s)), int(max(0, cy - s)), int(min(W, cx + s)), int(min(H, cy + s))
    return cv2.resize(img[b:d, a:c], (out, out), interpolation=cv2.INTER_AREA)


def steps_figure(stem, split, p, tau):
    path = next((Q.DS / "images" / split).glob(stem + "*.jpg")); img = cv2.imread(str(path))
    b, s, c, st = D.detect(img, p, keep=True)
    H, W = img.shape[:2]; gb, gc = Q.gt(split, stem, W, H)
    M = st["mask"]; R = st["flat"]; T = st["tophat"]; B = st["binary"]
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
    s1 = img.copy(); s1[~M] = (s1[~M] * 0.18 + np.array([40, 36, 31]) * 0.82).astype(np.uint8)
    s2 = g(np.clip(128 + R * 300, 0, 255).astype(np.uint8))
    s3 = g(np.clip(T / max(p["t"] * 2.5, 1e-3) * 255, 0, 255).astype(np.uint8))
    s4 = g((B * 255).astype(np.uint8))
    kept = {tuple(np.round(bb).astype(int)) for bb in b}
    s5 = img.copy()
    for cd in st["cands"]:
        x0, y0, x1, y1 = cd["box"]
        cv2.rectangle(s5, (x0, y0), (x1, y1), (170, 170, 170), 2)
    for bb, ss in zip(b, s):
        if ss >= tau:
            cv2.rectangle(s5, tuple(map(int, bb[:2])), tuple(map(int, bb[2:])), (46, 150, 232), 5)
    s6 = draw_boxes(img, gb, gc, b, s, tau, 4)
    full = [img, s1, s2, s3, s4, s5]
    focus = max(b, key=lambda bb: (bb[2] - bb[0]) * (bb[3] - bb[1])) if len(b) else gb[0]
    for i, (name, im) in enumerate(zip(["0_input", "1_mask", "2_bandpass", "3_tophat", "4_binary", "5_regions"], full)):
        cv2.imwrite(str(FIG / f"step_{name}.jpg"), cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    zoom = [crop_to(x, focus, 3.0) for x in [img, s2, s3, s4, s6]]
    for name, im in zip(["z_input", "z_bandpass", "z_tophat", "z_binary", "z_result"], zoom):
        cv2.imwrite(str(FIG / f"step_{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dict(stem=stem, split=split, n_cands=len(st["cands"]), n_kept=int(len(b)), flagged=bool((s >= tau).any()),
                top=float(s.max()) if len(s) else 0.0, kind=st["kind"])


def failure_tiles(cases, p, tau):
    out = []
    for k, cs in enumerate(cases):
        split = "test"; path = next((Q.DS / "images" / split).glob(cs["stem"] + "*.jpg")); img = cv2.imread(str(path))
        b, s, c, st = D.detect(img, p, keep=True); H, W = img.shape[:2]; gb, gc = Q.gt(split, cs["stem"], W, H)
        o = img.copy()
        x0, y0, x1, y1 = cs["box"]
        for cd in st["cands"]:                       # regions the gates removed near the case: light grey
            a0, b0, a1, b1 = cd["box"]
            if not (a1 < x0 or a0 > x1 or b1 < y0 or b0 > y1):
                cv2.rectangle(o, (a0, b0), (a1, b1), (215, 215, 215), 2, cv2.LINE_AA)
        o = draw_boxes(o, gb, gc, b, s, tau, 3)
        cv2.imwrite(str(FIG / f"fail_{k}.jpg"), crop_to(o, cs["box"], cs.get("pad", 3.2), 560), [cv2.IMWRITE_JPEG_QUALITY, 92])
        sm = cv2.resize(o, (W * 300 // max(H, W), H * 300 // max(H, W)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(FIG / f"fail_{k}_whole.jpg"), sm, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out.append(dict(cs, file=f"fail_{k}.jpg"))
    return out


def samples(stems):
    for k, (stem, split) in enumerate(stems):
        path = next((Q.DS / "images" / split).glob(stem + "*.jpg")); img = cv2.imread(str(path)); H, W = img.shape[:2]
        gb, gc = Q.gt(split, stem, W, H)
        o = img.copy()
        for g, c in zip(gb, gc):
            col = (61, 85, 200) if c == 0 else (174, 161, 154)
            cv2.rectangle(o, tuple(map(int, g[:2])), tuple(map(int, g[2:])), col, 6 if c == 0 else 4, cv2.LINE_AA)
        side = 640; sc = side / max(H, W)
        o = cv2.resize(o, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
        can = np.full((side, side, 3), 255, np.uint8)
        y0, x0 = (side - o.shape[0]) // 2, (side - o.shape[1]) // 2; can[y0:y0 + o.shape[0], x0:x0 + o.shape[1]] = o
        cv2.imwrite(str(FIG / f"sample_{k}.jpg"), can, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------- main ----------------
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    best = dict(D.DEFAULT, **D.best_params())
    ensure_ours(best)
    pv = pickle.loads((Q.EV / "preds_OURS_val.pkl").read_bytes()); pt = pickle.loads((Q.EV / "preds_OURS_test.pkl").read_bytes())
    R = json.loads((Q.EV / "results.json").read_text())
    R["OURS"] = Q.evaluate("OURS", pv, pt); R["OURS"]["desc"] = "DIP: band-pass (Fourier) -> black top-hat -> threshold -> regions -> gates"
    (Q.EV / "results.json").write_text(json.dumps(R, ensure_ascii=False))
    tau = R["OURS"]["th"]
    print("chosen params", best, "tau", tau, "val F1", round(R["OURS"]["f1_val"], 3), flush=True)

    data = {n: dict(A=DP.load_rows(n, "test"), T=DP.load_rows(n, "test", R[n]["th"]), Av=DP.load_rows(n, "val")) for n in ORDER}
    for n in ORDER:
        for r in data[n]["A"]:
            r["tpm"] = DP.match_multi(r["b"], r["s"], r["c"], r["gb"], r["gc"])
    res = {n: DP.metrics(data[n]["T"], data[n]["A"]) for n in ORDER}
    ci, delta = DP.bootstrap_all(data, ORDER, "OURS")
    BG = {n: DP.by_background(data[n]["T"], data[n]["A"]) for n in ORDER}
    E = {n: DP.errors(data[n]["T"]) for n in ORDER}
    tt = data["OURS"]["T"]; flag = lambda r: bool((r["c"] == 0).any())
    cm = dict(TP=sum(flag(r) and r["has_hole"] for r in tt), FN=sum((not flag(r)) and r["has_hole"] for r in tt),
              FP=sum(flag(r) and not r["has_hole"] for r in tt), TN=sum((not flag(r)) and not r["has_hole"] for r in tt))
    print("results done", flush=True)

    curves, spread, n_settings = param_study({k: best[k] for k in ["sigma", "se", "t", "amin", "amax", "elong", "chroma", "clutter", "grow"]})
    key = max(["t", "se", "sigma"], key=lambda k: spread.get(k, 0))
    test_curve = dict(x=[], f1=[], auroc=[])
    for v in curves[key]["x"]:
        sv = score_variant(variant_preds(dict(best, **{key: v})))
        test_curve["x"].append(v); test_curve["f1"].append(sv["F1"]); test_curve["auroc"].append(sv["AUROC"])
    fig_param(curves, key, best, test_curve)
    print("param study done", key, spread, flush=True)

    ablate = {}
    for lab, change in [("full pipeline", {}), ("without S2 band-pass", dict(bandpass=False)),
                        ("without S3 top-hat", dict(tophat=False)),
                        ("without S6 gates", dict(amin=D.A_MIN, amax=1e9, elong=1.0, chroma=1.0, clutter=1.0))]:
        ablate[lab] = score_variant(variant_preds(dict(best, **change)))
        print("ablation", lab, {k: round(v, 3) for k, v in ablate[lab].items()}, flush=True)

    tr = stage_trace(best, tau); cnt = fig_trace(tr)
    fr = false_rejects(tau)
    fig_compare(res, ci)
    out = dict(params=best, tau=tau, n_settings=n_settings, nboot=NBOOT, order=ORDER, names=NAME, res=res, ci=ci, delta=delta,
               background=BG, errors=E, confusion=cm, ms={n: R[n]["ms"] for n in ORDER}, th={n: R[n]["th"] for n in ORDER},
               f1_val={n: R[n]["f1_val"] for n in ORDER}, auroc_val_ours=None, param_key=key, param_curves=curves,
               param_spread=spread, param_test=test_curve, ablation=ablate, trace=tr, trace_counts=cnt, false_rejects=fr,
               size_recall={n: R[n]["size"] for n in ORDER})
    va = Q.per_image(pv["preds"], "val")
    out["auroc_val_ours"] = Q.auroc([r["score"] for r in va if r["has_hole"]], [r["score"] for r in va if not r["has_hole"]])
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    for n in ORDER:
        r = res[n]
        print(f"{NAME[n]:16s} tau {R[n]['th']:.2f} F1 {r['F1']:.3f} [{ci[n]['F1'][0]:.2f},{ci[n]['F1'][1]:.2f}] P {r['P']:.2f} R {r['R']:.2f} "
              f"TPR {r['TPR']:.2f} [{ci[n]['TPR'][0]:.2f},{ci[n]['TPR'][1]:.2f}] FRR {r['FRR']:.2f} [{ci[n]['FRR'][0]:.2f},{ci[n]['FRR'][1]:.2f}] "
              f"AUROC {r['AUROC']:.3f} [{ci[n]['AUROC'][0]:.2f},{ci[n]['AUROC'][1]:.2f}] {R[n]['ms']:.0f} ms")
    for n, d in delta.items():
        print(f"Ours − {NAME[n]}: F1 [{d['F1']['lo']:+.2f},{d['F1']['hi']:+.2f}] p={d['F1']['p']:.3f} · AUROC [{d['AUROC']['lo']:+.2f},"
              f"{d['AUROC']['hi']:+.2f}] p={d['AUROC']['p']:.3f} · TPR p={d['TPR']['p']:.3f} · FRR p={d['FRR']['p']:.3f}")
    print("confusion", cm, "trace", cnt, "false rejects", len(fr), "on stain", sum(f["on_stain"] for f in fr))
    print("background", json.dumps(BG["OURS"]))


if __name__ == "__main__":
    main()
