"""Figures for the paper. Reads only saved results; recomputes nothing that was tested.

    python paper/figures/make_figures.py

Inputs (all under stage_c/data unless noted):
  preds/eval_jun_jul_aug_sep.json                 per-cutoff Spearman (sealed run 1)
  diagnostics/phase2/sign_baselines.json          sign accuracy vs baselines
  diagnostics/phase2/amount_calibration.json      sign accuracy by predicted-size decile
  diagnostics/phase2/recon/active_*.parquet       active pairs, for the concentration curve
  validation/diag_res48.log (hard-coded below)    1-hour drift by group and placebo
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "stage_c" / "data"
OUT = Path(__file__).resolve().parent

# Reference palette (dataviz skill, light mode, slots 1-2) plus neutral inks.
BLUE, ORANGE, GRAY, LIGHTGRAY = "#257de0", "#f47230", "#8c8c8c", "#c8c8c8"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def fig_per_cutoff():
    d = json.load(open(SC / "preds" / "eval_jun_jul_aug_sep.json"))
    pc = pd.DataFrame(d["per_cutoff"])
    piv = pc.pivot_table(index="T", columns="model", values="spearman").sort_index()
    ref = d["primary"]["reference"]                       # best non-wallet model per fold (run 1)
    fold_of = pc.drop_duplicates("T").set_index("T")["fold"]
    best_nw = [piv.loc[t, ref[fold_of[t]]] for t in piv.index]
    x = pd.to_datetime(piv.index)
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(x, piv["R0_sealed"], color=LIGHTGRAY, marker="o", ms=4, label="R0: last week continues")
    ax.plot(x, best_nw, color=ORANGE, marker="s", ms=4, label="Best non-wallet model (M; A in Sep)")
    ax.plot(x, piv["W2_sealed"], color=BLUE, marker="o", ms=4, label="W2: summed wallet forecasts")
    ax.set_ylabel("Spearman, predicted vs\nrealised weekly net flow")
    ax.set_ylim(0, 0.62)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=7.5, handlelength=1.6)
    fig.autofmt_xdate(rotation=0, ha="center")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    fig.savefig(OUT / "fig_per_cutoff.pdf")
    plt.close(fig)


def fig_sign():
    s = json.load(open(SC / "diagnostics" / "phase2" / "sign_baselines.json"))
    a = json.load(open(SC / "diagnostics" / "phase2" / "amount_calibration.json"))
    ap = s["all_pairs"]
    rows = [("Always NO", ap["B0_always_no"]["acc"], LIGHTGRAY),
            ("Market's last-week flow", ap["B1_market_last_week_fallback_no"]["acc"], LIGHTGRAY),
            ("Wallet's YES/NO habit", ap["B3_wallet_habit_fallback_no"]["acc"], GRAY),
            ("Amount model (W2)", ap["model_e"]["acc"], BLUE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(rows))
    a1.barh(y, [r[1] * 100 for r in rows], color=[r[2] for r in rows], height=0.6)
    for i, r in enumerate(rows):
        a1.text(r[1] * 100 + 0.6, i, f"{r[1] * 100:.1f}%", va="center", fontsize=8)
    a1.set_yticks(y, [r[0] for r in rows])
    a1.set_xlim(50, 72)
    a1.set_xlabel("Sign accuracy (%)")
    a1.grid(axis="y", visible=False)
    a1.set_title("(a) Model vs simple rules", loc="left")
    dec = a["by_predicted_abs_e_decile"]
    a2.plot([b["b"] for b in dec], [b["sign_acc_directional"] * 100 for b in dec], color=BLUE, marker="o", ms=4)
    a2.axhline(50, color=GRAY, lw=1, ls="--")
    a2.set_xticks(range(1, 11))
    a2.set_xlabel("Predicted |amount| decile")
    a2.set_ylabel("Sign accuracy (%)")
    a2.set_ylim(45, 85)
    a2.set_title("(b) By predicted size", loc="left")
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "fig_sign.pdf")
    plt.close(fig)


def fig_concentration():
    df = pd.concat([pd.read_parquet(SC / "diagnostics" / "phase2" / "recon" / f"active_{f}.parquet", columns=["net"])
                    for f in ["jun", "jul", "aug", "sep"]])
    v = np.sort(df["net"].abs().to_numpy()[df["net"].abs().to_numpy() >= 10])[::-1]
    cum = np.cumsum(v) / v.sum()
    share = np.arange(1, len(v) + 1) / len(v)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.plot(share * 100, cum * 100, color=BLUE)
    ax.plot([0, 100], [0, 100], color=LIGHTGRAY, lw=1, ls="--")
    for q in (0.01, 0.10):
        k = int(q * len(v)) - 1
        ax.plot(q * 100, cum[k] * 100, "o", color=BLUE, ms=5, mec="white", mew=1.5)
        ax.annotate(f"top {q:.0%} of pairs:\n{cum[k]:.0%} of net $", (q * 100, cum[k] * 100),
                    xytext=(q * 100 + 14, cum[k] * 100 - 22), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("Share of directional active pairs (%),\nlargest first")
    ax.set_ylabel("Cumulative share of |net| $ (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    fig.savefig(OUT / "fig_concentration.pdf")
    plt.close(fig)
    return {"n": len(v), "top1": float(cum[int(0.01 * len(v)) - 1]), "top10": float(cum[int(0.10 * len(v)) - 1])}


def fig_drift():
    # Gross 1-hour drift per share, trades >= 48 h from resolution, one observation per market.
    # Source: validation/diag_res48.log (also tabulated in Project1/CLAUDE.md, "Re-run at realistic latency").
    folds = ["Oct 25", "Jan 26", "Apr 26", "Jul 26"]
    groups = {"All classifiable wallets": ([0.0127, 0.0146, 0.0150, 0.0059], BLUE, "o"),
              "LLM-labelled 'informed'": ([0.0122, 0.0128, 0.0164, 0.0090], ORANGE, "s"),
              "Random, same size": ([0.0092, 0.0127, 0.0080, -0.0031], GRAY, "^"),
              "Placebo (+12 h, same token)": ([-0.0003, -0.0001, -0.0000, 0.0002], LIGHTGRAY, "D")}
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    x = np.arange(len(folds))
    off = np.linspace(-0.24, 0.24, len(groups))
    for (name, (vals, c, m)), o in zip(groups.items(), off):
        ax.plot(x + o, np.array(vals) * 100, ls="none", marker=m, ms=6, color=c, mec="white", mew=1, label=name)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.text(3.45, 1.03, "assumed 1¢ round trip", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x, [f"Fold from {f}" for f in folds])
    ax.set_ylabel("Gross 1-h drift (¢ per share)")
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="lower left")
    ax.set_ylim(-1.2, 2.0)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "fig_drift.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_per_cutoff()
    fig_sign()
    print("concentration:", fig_concentration())
    fig_drift()
    print("figures written to", OUT)
