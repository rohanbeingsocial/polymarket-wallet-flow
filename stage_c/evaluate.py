"""Flow metrics for phase 2, as fixed in reports/phase2_prereg.md SS4-SS6, from the market-level
predictions models.py writes (data/preds/<fold>_markets.parquet).

    python evaluate.py --folds may                                   # design fold
    python evaluate.py --folds jun,jul,aug,sep --wallet-model W2     # wallet model fixed on May

Primary metric: per test cutoff, Spearman across open markets between predicted and actual
all-wallet thresholded 7d net taker flow (net_10_7d); equal-weight mean over cutoffs. The bar:
the chosen wallet model beats the best non-wallet model (max of R0, M, A per fold, by fold mean)
by >= +0.05 pooled, with the 95% CI of the paired difference above 0 under BOTH resamplings:
events (indexed over the whole test period, so an event open in several months is one cluster)
and circular blocks of consecutive test weeks (calendar shocks shared by every market in a week).
Writes data/preds/eval_<folds>.json.

Test separation is enforced: the design fold is never pooled with test folds, and test folds are
refused unless --wallet-model equals the choice frozen in data/preds/eval_may.json.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import corpus
from models import PRED_DIR

MODELS = ["R0", "R1", "M", "A", "W1", "W2", "W2d"]
NON_WALLET = ["R0", "M", "A"]
MIN_GAIN = 0.05
N_BOOT = 1000
SEED = 20260926
BLOCK = 4  # time-block bootstrap: blocks of 4 consecutive test weeks (about a month)
DESIGN = "may"
# Test cutoffs that informed design in phase 1 (reports/phase2_prereg.md SS1): disclosed, and the
# bar is also reported without them.
DESIGN_TOUCHED = {"2026-08-03": "phase 1 used it to design candidate generation (topic floor, coverage)"}
# First-run predictions (W2 frozen, test folds scored but never evaluated), kept when the folds were
# re-run for the per-wallet models (phase2_prereg.md SS8). W2's primary bar uses these.
SEALED_DIR = PRED_DIR / "run1_sealed"
# Run 2: the registered PW test (PW_n100_k100 frozen on May) with its own same-run W2. Moved here
# before the W2X/PWX run (run 3) overwrote data/preds/.
RUN2_DIR = PRED_DIR / "run2_pw"
# Families chosen on the design fold, one frozen setting each (prefix of the pred_ columns)
DESIGN_FAMILIES = ("PW_", "PWX_")


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return 0.0  # a constant prediction ranks nothing
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def models_in(df):
    """The fixed models, the sealed run-1 W2, and every variant column present (PW grid, W2X, PWX grid)."""
    extra = [c[5:] for c in df.columns if c.startswith("pred_") and c[5:] not in MODELS]
    return MODELS + sorted(extra)


def cutoff_metrics(g, models):
    out = {}
    act, cand = g.net_10_7d.values, g.net_cand_10_7d.values
    ev = g.groupby("event_key")
    for m in models:
        p = g[f"pred_{m}"].values
        evs = ev[[f"pred_{m}", "net_10_7d"]].sum()
        out[m] = {
            "spearman": spearman(p, act),
            "spearman_event": spearman(evs[f"pred_{m}"].values, evs.net_10_7d.values),
            "spearman_cand_target": spearman(p, cand),
            "dwd": float((np.sign(p) * act).sum() / np.abs(act).sum()) if np.abs(act).sum() else 0.0,
            "mae": float(np.abs(p - act).mean()),
            "sum_pred": float(p.sum()), "sum_actual": float(act.sum()),
        }
    return out


def load(folds):
    parts = []
    for f in folds:
        d = pd.read_parquet(PRED_DIR / f"{f}_markets.parquet")
        sealed = SEALED_DIR / f"{f}_markets.parquet"
        if sealed.exists() and "pred_PW_n30_k10" in d.columns:  # a re-run: bring the sealed run 1 alongside
            # with run 1's own non-wallet models: the registered W2 test is against ITS run's M / A / R0
            cols = ["pred_W2"] + [f"pred_{m}" for m in NON_WALLET]
            s = pd.read_parquet(sealed)[["T", "market_id"] + cols].rename(columns={c: f"{c}_sealed" for c in cols})
            d = d.merge(s, on=["T", "market_id"], how="left")
            for c in cols:
                d[f"{c}_sealed"] = d[f"{c}_sealed"].fillna(0.0)
        run2 = RUN2_DIR / f"{f}_markets.parquet"
        if run2.exists():  # the latest run is run 3: bring run 2's W2, PW grid and non-wallet models, suffixed _run2
            r = pd.read_parquet(run2)
            cols = ["pred_W2"] + [f"pred_{m}" for m in NON_WALLET] + [c for c in r.columns if c.startswith("pred_PW_")]
            r = r[["T", "market_id"] + cols].rename(columns={c: f"{c}_run2" for c in cols})
            d = d.merge(r, on=["T", "market_id"], how="left")
            for c in cols:
                d[f"{c}_run2"] = d[f"{c}_run2"].fillna(0.0)
        d["fold"] = f
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def coverage_by_cutoff():
    """Candidate share of each cutoff's taker-active (>= $10, 7d) pairs, by taker $ and by the
    sum over (wallet, market) pairs of |that pair's own net|. The second is NOT a share of signed
    market-wide net flow: wallets that offset each other inside a market count in full. The
    market-level signed view is the per-cutoff Spearman of candidate vs all-wallet net (oracle_cand)."""
    log = corpus.load_cutoffs_json()
    out = {}
    for t, v in log.items():
        c = v.get("coverage_buckets_taker_10_7d", {}).get("candidate", {}) or {}
        out[t] = (c.get("usd"), c.get("abs_net"))
    return out


def event_bootstrap(df, wallet_model, best_nw, rng):
    """Event-cluster bootstrap of the pooled mean Spearman difference (model - reference per fold).
    Events are indexed over the whole test period and resampled once per replicate, so an event
    open in several months keeps the same weight in every cutoff of every fold."""
    events = pd.Index(df.event_key.unique())
    cuts = []
    for (f, _), g in df.groupby(["fold", "T"]):
        cuts.append((events.get_indexer(g.event_key), g[f"pred_{wallet_model}"].values,
                     g[f"pred_{best_nw[f]}"].values, g.net_10_7d.values))
    n_ev = len(events)
    reps = np.empty(N_BOOT)
    for b in range(N_BOOT):
        counts = rng.multinomial(n_ev, np.full(n_ev, 1.0 / n_ev))
        diffs = []
        for ev_idx, pw, pn, act in cuts:
            idx = np.repeat(np.arange(len(act)), counts[ev_idx])
            if len(idx) < 3:
                continue
            diffs.append(spearman(pw[idx], act[idx]) - spearman(pn[idx], act[idx]))
        reps[b] = np.mean(diffs)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def time_block_bootstrap(diff_by_date, rng):
    """Circular moving-block bootstrap of the mean per-cutoff difference, over test cutoffs in date
    order, blocks of BLOCK weeks. With ~16 test weeks this CI is itself rough and is not a
    guaranteed bound; it and the event CI are separate checks, not a joint treatment."""
    d = diff_by_date.values
    n = len(d)
    blocks = math.ceil(n / BLOCK)
    reps = np.empty(N_BOOT)
    for b in range(N_BOOT):
        starts = rng.integers(0, n, blocks)
        idx = ((starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]) % n
        reps[b] = d[idx].mean()
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def design_record():
    path = PRED_DIR / f"eval_{DESIGN}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def frozen_choice():
    return design_record().get("wallet_model_choice")


def compare(df, per, folds, model, ref, label, rng, bar=True):
    """Paired per-cutoff Spearman difference model - ref[fold], with both CIs."""
    per_cut = per.pivot_table(index=["fold", "T"], columns="model", values="spearman")
    ref_series = pd.Series([per_cut.loc[(f, t), ref[f]] for f, t in per_cut.index], index=per_cut.index)
    diff = (per_cut[model] - ref_series).sort_index(level="T")
    ev_lo, ev_hi = event_bootstrap(df, model, ref, rng)
    tb_lo, tb_hi = time_block_bootstrap(diff, rng)
    ok = bool(diff.mean() >= (MIN_GAIN if bar else 0) and ev_lo > 0 and tb_lo > 0)
    # the verdict keeps "better, but by less than the bar" apart from "no evidence of a difference"
    if ok:
        verdict = "PASS" if bar else "POSITIVE"
    elif ev_lo > 0 and tb_lo > 0:
        verdict = "POSITIVE BUT BELOW THE BAR"
    elif ev_hi < 0 and tb_hi < 0:
        verdict = "WORSE"
    else:
        verdict = "NO CLEAR DIFFERENCE (a CI includes 0)"
    dates = diff.index.get_level_values("T")
    touched = [t for t in dates if t in DESIGN_TOUCHED]
    clean = diff[~dates.isin(touched)]
    print(f"\n{label}: {model} vs {ref if len(set(ref.values())) > 1 else next(iter(ref.values()))}")
    print(f"  pooled mean Spearman difference {diff.mean():+.4f} (per-cutoff sd {diff.std():.4f}, {len(diff)} cutoffs)")
    print(f"  95% CI, events resampled over the whole test period: [{ev_lo:+.4f}, {ev_hi:+.4f}]")
    print(f"  95% CI, circular blocks of {BLOCK} consecutive test weeks:   [{tb_lo:+.4f}, {tb_hi:+.4f}]")
    need = f">= +{MIN_GAIN} with both CIs above 0" if bar else "both CIs above 0"
    print(f"  {'bar' if bar else 'check'}: {need} -> {verdict}")
    for t in touched:
        print(f"  disclosure: {t} is not untouched test data -- {DESIGN_TOUCHED[t]}")
    if touched:
        print(f"  without those cutoffs: pooled difference {clean.mean():+.4f} ({len(clean)} cutoffs)")
    return {"model": model, "reference": ref, "pooled_diff": float(diff.mean()), "ci95_event": [ev_lo, ev_hi],
            "ci95_time_block": [tb_lo, tb_hi], "block_weeks": BLOCK, "is_bar": bar, "passed": ok, "verdict": verdict,
            "design_touched_cutoffs": {t: DESIGN_TOUCHED[t] for t in touched},
            "pooled_diff_without_touched": float(clean.mean()) if len(clean) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--wallet-model", default=None, help="fixed on the design fold; required for test folds")
    args = ap.parse_args()
    folds = [f.strip() for f in args.folds.split(",")]
    test = [f for f in folds if f != DESIGN]
    if test and DESIGN in folds:
        ap.error(f"the design fold ({DESIGN}) is never pooled with test folds")
    if not test and args.wallet_model:
        ap.error("on the design fold the wallet model is chosen, not given")
    if test:
        frozen = frozen_choice()
        if frozen is None:
            ap.error(f"test folds need the wallet model frozen on {DESIGN}: run `python evaluate.py --folds {DESIGN}` first")
        if args.wallet_model != frozen:
            ap.error(f"--wallet-model must be the choice frozen on {DESIGN} ({frozen}), got {args.wallet_model}")
    df = load(folds)
    models = models_in(df)
    record = design_record()
    choices = {fam: record.get(f"choice_{fam}") for fam in DESIGN_FAMILIES}
    if test:
        for fam in DESIGN_FAMILIES:
            if any(m.startswith(fam) for m in models) and not choices[fam]:
                ap.error(f"{fam}* predictions present but no setting frozen on {DESIGN}: evaluate --folds {DESIGN} first")
    cov = coverage_by_cutoff()

    rows = []
    for (f, t), g in df.groupby(["fold", "T"]):
        cm = cutoff_metrics(g, models)
        tk = pd.Timestamp(t).date().isoformat()
        for m, v in cm.items():
            usd_cov, abs_net_cov = cov.get(tk, (None, None))
            rows.append({"fold": f, "T": tk, "model": m, "markets": len(g), "cand_usd_cov": usd_cov,
                         "cand_pair_abs_net_cov": abs_net_cov,
                         "oracle_cand": spearman(g.net_cand_10_7d.values, g.net_10_7d.values), **v})
    per = pd.DataFrame(rows)

    print("\nPer-cutoff Spearman (primary: all-wallet net_10_7d across open markets)")
    def is_family(m):
        return next((fam for fam in DESIGN_FAMILIES if m.startswith(fam)), None)
    shown = [m for m in models if not is_family(m) or not test
             or m in (choices.get(is_family(m)), f"{choices.get(is_family(m))}_run2")]
    piv = per.pivot_table(index=["fold", "T"], columns="model", values="spearman")[shown]
    piv["cand$cov"] = per.groupby(["fold", "T"]).cand_usd_cov.first()
    piv["cand_pair|net|cov"] = per.groupby(["fold", "T"]).cand_pair_abs_net_cov.first()
    piv["oracle_cand"] = per.groupby(["fold", "T"]).oracle_cand.first()
    piv["markets"] = per.groupby(["fold", "T"]).markets.first()
    print(piv.round(3).to_string())
    print("  cand$cov / cand_pair|net|cov: candidate share of taker-active pairs' $ / of the sum of each pair's |net|"
          " (not signed market-wide net); oracle_cand: Spearman of the candidates' actual net vs all-wallet net")

    summary = {}
    print("\nFold means")
    for metric in ("spearman", "spearman_event", "spearman_cand_target", "dwd"):
        fm = per.pivot_table(index="fold", columns="model", values=metric, aggfunc="mean")[shown]
        fm.loc["pooled"] = per.groupby("model")[metric].mean()[shown]
        summary[metric] = fm.round(4).to_dict(orient="index")
        print(f"\n  {metric}\n" + fm.round(3).to_string())

    fold_sp = per.pivot_table(index="fold", columns="model", values="spearman", aggfunc="mean")

    def best_of(suffix=""):
        """Per fold, the best non-wallet model of one run (suffix "" = the latest run, "_sealed" = run 1,
        "_run2" = run 2). Every comparison uses its own run's non-wallet models: M and A are LightGBM
        fits that differ between runs, so mixing runs would move the reference, not the model."""
        names = [m + suffix for m in NON_WALLET]
        if not all(n in fold_sp.columns for n in names):
            return None
        return {f: fold_sp.loc[f, names].astype(float).idxmax() for f in folds}
    best_nw = best_of()
    best_nw_sealed, best_nw_run2 = best_of("_sealed") or best_nw, best_of("_run2") or best_nw
    wallet_choices = ["W1", "W2", "W2d"]
    pooled = per.groupby("model").spearman.mean()
    result = {"folds": folds, "summary": summary, "best_non_wallet_per_fold": best_nw,
              "best_non_wallet_per_fold_run1": best_nw_sealed, "best_non_wallet_per_fold_run2": best_nw_run2,
              "per_cutoff": [r for r in rows if r["model"] in shown]}
    if not test:
        # Design fold. The wallet model is frozen once and never re-picked (a re-run retrains W2).
        pick = pooled[wallet_choices].idxmax()
        frozen = record.get("wallet_model_choice")
        print(f"\nDesign-fold choice of wallet model (highest pooled Spearman among {wallet_choices}): {pick}"
              + (f"; frozen earlier: {frozen} (kept)" if frozen else ""))
        result.update({k: v for k, v in record.items() if k.startswith("choice_")})
        result["wallet_model_choice"] = frozen or pick
        for fam in DESIGN_FAMILIES:
            grid = [m for m in models if m.startswith(fam) and not m.endswith("_run2")]
            if grid and not record.get(f"choice_{fam}"):
                best = pooled[grid].idxmax()
                print(f"Design-fold choice for {fam}* (highest pooled Spearman among {len(grid)} settings): {best} "
                      f"({pooled[best]:.4f}; grid {pooled[grid].round(4).to_dict()})")
                result[f"choice_{fam}"] = best
            elif grid:
                print(f"{fam}* setting frozen earlier: {record[f'choice_{fam}']} (kept)")
        for k in ("wallet_model_choice",) + tuple(f"choice_{fam}" for fam in DESIGN_FAMILIES):
            if k in result:
                record[k] = result[k]
        result["frozen"] = {k: v for k, v in record.items() if k == "wallet_model_choice" or k.startswith("choice_")}
    else:
        wm = args.wallet_model
        rng = np.random.default_rng(SEED)
        primary = f"{wm}_sealed" if f"{wm}_sealed" in models else wm
        primary_ref = best_nw_sealed if primary.endswith("_sealed") else best_nw
        comps = [compare(df, per, folds, primary, primary_ref,
                         f"PRIMARY, CONFIRMATORY (pre-registered): {primary}, frozen on {DESIGN}", rng)]
        r0 = "R0_sealed" if primary.endswith("_sealed") and "R0_sealed" in fold_sp.columns else "R0"
        beats_r0 = {f: bool(fold_sp.loc[f, primary] > fold_sp.loc[f, r0]) for f in folds}
        print(f"  secondary (ML_PLAN): beats R0 by fold mean in {sum(beats_r0.values())} of {len(folds)} folds: {beats_r0}")
        n_add = 0
        # PW: the registered test is run 2 (with run 2's own W2) when run 2 was moved aside
        c = choices.get("PW_")
        pw, pw_ref = (f"{c}_run2", f"{wm}_run2") if c and f"{c}_run2" in models else (c, wm)
        if c and pw in models:
            n_add += 1
            pw_nw = best_nw_run2 if pw.endswith("_run2") else best_nw
            comps.append(compare(df, per, folds, pw, pw_nw, f"EXPLORATORY comparison {n_add}: {pw}, frozen on {DESIGN}", rng))
            comps.append(compare(df, per, folds, pw, {f: pw_ref for f in folds},
                                 f"  does per-wallet fitting add to the shared model? {pw} vs {pw_ref} (same run)", rng, bar=False))
        if "W2X" in models:
            n_add += 1
            comps.append(compare(df, per, folds, "W2X", best_nw, f"EXPLORATORY comparison {n_add}: W2X", rng))
            comps.append(compare(df, per, folds, "W2X", {f: wm for f in folds},
                                 f"  does cross-market history add to the shared model? W2X vs {wm} (same run)", rng, bar=False))
        c = choices.get("PWX_")
        if c and c in models:
            n_add += 1
            comps.append(compare(df, per, folds, c, best_nw, f"EXPLORATORY comparison {n_add}: {c}, frozen on {DESIGN}", rng))
            comps.append(compare(df, per, folds, c, {f: "W2X" for f in folds},
                                 f"  does per-wallet fitting add to the cross-market shared model? {c} vs W2X (same run)",
                                 rng, bar=False))
        if primary != wm:
            same = per.pivot_table(index=["fold", "T"], columns="model", values="spearman")
            gap = (same[wm] - same[primary]).abs()
            print(f"\nDeterminism: {wm} re-run vs sealed run 1, per-cutoff |Spearman gap| mean {gap.mean():.4f}, max {gap.max():.4f}")
            result["determinism_w2_rerun_vs_sealed"] = {"mean_abs_gap": float(gap.mean()), "max_abs_gap": float(gap.max())}
        print(f"\n{1 + n_add} comparisons against the best non-wallet model: 1 primary, confirmatory (pre-registered "
              f"first), {n_add} exploratory (pre-registered in SS8 before any test score was opened).")
        print("Only the primary comparison can support the claim that wallet information helps. An exploratory model "
              "clearing the bar makes it a candidate for a fresh forward test; it cannot turn a primary failure into a "
              "success (phase2_prereg.md change log, 2026-09-27 review).")
        result.update({"wallet_model": wm, "primary": comps[0], "comparisons": comps, "beats_R0_by_fold": beats_r0,
                       "n_bar_comparisons": 1 + n_add})
    out = PRED_DIR / f"eval_{'_'.join(folds)}.json"
    if not test and out.exists():  # keep the earlier design records alongside the new one
        result["history"] = design_record().get("history", []) + [{k: v for k, v in design_record().items()
                                                                  if k not in ("history", "per_cutoff")}]
    out.write_text(json.dumps(result, indent=1, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
