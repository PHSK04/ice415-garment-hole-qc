"""
Extra charts for the ICE 415 report (same style and colours as ice415_results.py), all from saved predictions:

  data_hist   hole size and holes per photo (dataset)
  roc_pr      ROC (garment), precision-recall (hole boxes), garment-score distribution of ours with fitted normals
  sweep       ours vs the threshold tau (boxes and garment decision) + YOLO11n score distribution for contrast

    .venv/bin/python training/ice415_extra_figs.py      -> poster/ice415/figs/*.svg|png, poster/ice415/extra.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ice415_results as IR  # noqa: E402  (sets the matplotlib style)
import qc_deep as DP  # noqa: E402
import qc_eval as Q  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MM, ORDER, NAME, COLOR = IR.MM, IR.ORDER, IR.NAME, IR.COLOR
AMBER, TEAL, RED, INK, MUTED, LIGHT = IR.AMBER, IR.TEAL, IR.RED, IR.INK, IR.MUTED, IR.LIGHT
BLUEISH = "#3B6EA8"                      # good garments in the score plots
LW = {"OURS": 1.8, "E2": 1.4, "E1": 1.2, "DIP": 1.2}


def gauss(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def dprime(pos, neg):
    mp, sp, mn, sn = np.mean(pos), np.std(pos, ddof=1), np.mean(neg), np.std(neg, ddof=1)
    return float((mp - mn) / np.sqrt(0.5 * (sp ** 2 + sn ** 2))), dict(mu_pos=float(mp), sd_pos=float(sp), mu_neg=float(mn), sd_neg=float(sn))


def score_panel(a, R, n, title):
    pos, neg = np.array(R[n]["scores"]["pos"]), np.array(R[n]["scores"]["neg"])
    bw = 0.05; bins = np.arange(0, 1 + bw / 2, bw); x = np.linspace(0, 1, 300)
    for v, c, lab, off in [(neg, BLUEISH, "good", -1), (pos, RED, "holed", 1)]:
        h, _ = np.histogram(np.clip(v, 0, 0.9999), bins)
        a.bar(bins[:-1] + bw / 2 + off * bw * 0.22, h, bw * 0.42, color=c, alpha=0.45, lw=0)
        m, s = float(v.mean()), float(max(v.std(ddof=1), 0.02))
        a.plot(x, gauss(x, m, s) * len(v) * bw, color=c, lw=1.5, label=f"{lab} (n={len(v)}): μ={m:.2f}, σ={s:.2f}")
    a.set_ylim(0, a.get_ylim()[1] * 1.55)
    a.axvline(R[n]["th"], color=INK, lw=0.9)
    a.text(R[n]["th"], a.get_ylim()[1] * 0.62, f" τ={R[n]['th']:.2f}", fontsize=7.5, va="top", color=INK)
    d, _ = dprime(pos, neg)
    a.set_title(f"{title}: d′ = {d:.2f}"); a.set_xlim(0, 1); a.set_xlabel("garment score S"); a.set_ylabel("photos")
    a.legend(loc="upper right", fontsize=6.4, handlelength=1.0, borderaxespad=0.05, labelspacing=0.2)
    a.grid(axis="x", visible=False)
    return d


def fig_data():
    rows = json.load(open(Q.QC / "split.json"))
    v = np.array([x for r in rows for x in r["hole_px_full"]])
    p = np.percentile(v, [10, 50, 90])
    fig, ax = plt.subplots(1, 2, figsize=(120 * MM, 40 * MM), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
    a = ax[0]
    a.hist(v, bins=np.arange(0, 1001, 40), color=TEAL, rwidth=0.86)
    top = a.get_ylim()[1]
    for q, lab, dx, ha, fy in zip(p, ["p10", "p50", "p90"], [-2, 2, 2], ["right", "left", "left"], [1.0, 1.0, 0.8]):
        a.axvline(q, color=INK, lw=0.8)
        a.annotate(f"{lab} {q:.0f}", (q, top * fy), xytext=(dx, -1), textcoords="offset points", fontsize=7.5, ha=ha, va="top", color=INK,
                   bbox=dict(fc="white", ec="none", pad=0.4))
    a.set_xlim(0, 800); a.set_xlabel("hole size √(w·h), px at full resolution"); a.set_ylabel("hole boxes")
    a.set_title(f"Hole size ({len(v)} hole boxes)")
    a = ax[1]; x = np.arange(4); w = 0.27
    for i, (s, c) in enumerate([("train", LIGHT), ("val", TEAL), ("test", AMBER)]):
        rr = [r for r in rows if r["split"] == s]
        cnt = [sum(r["holes"] == k for r in rr) for k in range(3)] + [sum(r["holes"] >= 3 for r in rr)]
        a.bar(x + (i - 1) * w, cnt, w - 0.03, color=c, label=s)
    a.set_xticks(x); a.set_xticklabels(["0", "1", "2", "3+"]); a.set_xlabel("holes in the photo"); a.set_ylabel("photos")
    a.set_title("Holes per photo"); a.legend(loc="upper right", handlelength=1, borderaxespad=0); a.grid(axis="x", visible=False)
    IR.save(fig, "data_hist")
    return dict(p10=float(p[0]), p50=float(p[1]), p90=float(p[2]), n=int(len(v)))


def fig_roc_pr(R, data):
    fig, ax = plt.subplots(1, 3, figsize=(178 * MM, 50 * MM), gridspec_kw=dict(wspace=0.36))
    for n in ORDER[::-1]:
        ax[0].plot(R[n]["roc"]["fpr"], R[n]["roc"]["tpr"], color=COLOR[n], lw=LW[n], drawstyle="steps-post",
                   label=f"{NAME[n]}  {R[n]['qc']['AUROC']:.2f}")
        P, Rc = DP.pr_curve(data[n]["A"])
        ax[1].plot(Rc, P, color=COLOR[n], lw=LW[n], label=NAME[n])
    ax[0].plot([0, 1], [0, 1], color=LIGHT, lw=0.7, ls="--")
    ax[0].set_xlabel("FRR (good photos flagged)"); ax[0].set_ylabel("TPR (holed photos flagged)")
    ax[0].set_title("ROC · garment level (AUROC)")
    h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h[::-1], l[::-1], loc="lower right", fontsize=7.2, handlelength=1.2)
    ax[1].set_xlabel("recall (hole boxes)"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision–recall · hole boxes")
    for a in ax[:2]:
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_aspect("equal")
    d = score_panel(ax[2], R, "OURS", "Ours · test scores")
    IR.save(fig, "roc_pr")
    return d


def fig_sweep(R, data):
    S = DP.sweep(data["OURS"]["A"], data["OURS"]["Av"]); th = R["OURS"]["th"]
    fig, ax = plt.subplots(1, 3, figsize=(178 * MM, 46 * MM), gridspec_kw=dict(wspace=0.36))
    t = S["th"]; P = np.array([np.nan if v is None else v for v in S["P"]], float)
    a = ax[0]
    a.plot(t, S["F1_val"], color=LIGHT, lw=1.6, label="F1 val (used to choose τ)")
    a.plot(t, P, color=TEAL, lw=1.1, label="precision test")
    a.plot(t, S["R"], color=RED, lw=1.1, label="recall test")
    a.plot(t, S["F1"], color=AMBER, lw=1.8, label="F1 test")
    a.set_title("Ours · hole boxes vs τ")
    a = ax[1]
    a.plot(t, S["TPR"], color=RED, lw=1.6, label="TPR (holed flagged)")
    a.plot(t, S["FRR"], color=BLUEISH, lw=1.6, label="FRR (good rejected)")
    a.set_title("Ours · garment decision vs τ")
    for a in ax[:2]:
        a.axvline(th, color=INK, lw=0.8); a.set_ylim(0, 1.25); a.set_xlim(0, 0.9); a.set_xlabel("threshold τ")
        a.text(th, 0.74, f" τ={th:.2f}", fontsize=7.5, va="top")
    ax[0].legend(loc="upper left", fontsize=6.8, handlelength=1.1, borderaxespad=0.1)
    ax[1].legend(loc="upper right", fontsize=6.8, handlelength=1.1, borderaxespad=0.1)
    d = score_panel(ax[2], R, "E2", "YOLO11n · test scores")
    IR.save(fig, "sweep")
    i = t.index(th)
    return dict(d_yolo=d, at_tau=dict(F1=S["F1"][i], TPR=S["TPR"][i], FRR=S["FRR"][i]),
                f1_test_max=float(np.nanmax(S["F1"])), tau_test_best=float(t[int(np.nanargmax(S["F1"]))]))


def confusion(rows):
    flag = lambda r: bool((r["c"] == 0).any())
    return dict(TP=sum(flag(r) and r["has_hole"] for r in rows), FN=sum((not flag(r)) and r["has_hole"] for r in rows),
                FP=sum(flag(r) and not r["has_hole"] for r in rows), TN=sum((not flag(r)) and not r["has_hole"] for r in rows))


def main():
    R = json.loads((Q.EV / "results.json").read_text())
    data = {n: dict(A=DP.load_rows(n, "test"), T=DP.load_rows(n, "test", R[n]["th"]), Av=DP.load_rows(n, "val")) for n in ORDER}
    out = dict(data=fig_data(), d_ours=fig_roc_pr(R, data))
    out.update(fig_sweep(R, data))
    out["confusion"] = {n: confusion(data[n]["T"]) for n in ORDER}
    out["dprime_detail"] = {n: dprime(R[n]["scores"]["pos"], R[n]["scores"]["neg"])[1] | dict(d=dprime(R[n]["scores"]["pos"], R[n]["scores"]["neg"])[0])
                            for n in ORDER}
    (IR.OUT / "extra.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
