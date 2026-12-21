"""SS1 of PHASE2_DIAGNOSTIC_INSTRUCTIONS.md: reproduce the registered Phase 2 score and rule out
scoring errors, from the archived market-level files only (nothing is refitted, nothing overwritten).

1. Integrity: unique (T, market_id) keys per run, identical key sets / row order / targets / event
   mapping across run 1 (sealed), run 2 and run 3; NaNs; constant predictions; ties; zero-activity
   markets; markets without candidate pairs. Any missing join raises.
2. Independent per-cutoff average-rank Spearman (common.spearman), cross-checked against
   scipy.stats.spearmanr and against the per-cutoff rows of the original evaluation record.
3. Fold means, equal-cutoff pooled mean, monthly best opponent (registered), fixed-M, and the
   registered comparison without 2026-08-03 (a sensitivity only).
4. Uncertainty: the original bootstraps re-run bit-for-bit (evaluate.py's own functions, same seed,
   same call order, same row order), then two SENSITIVITIES that do not replace the registered test:
   an event bootstrap that re-selects the best opponent per fold inside every replicate, and the
   fixed-M comparison under both resampling schemes.

    python diagnostics/reproduce.py      (from stage_c/)
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (DESIGN_TOUCHED, NON_WALLET, OUT, RUN1, RUN2, RUN3, TEST_FOLDS, Resources, load_markets, sha256,
                    spearman, versions, write_json)
import evaluate  # only its pure bootstrap functions are called; evaluate.main() is never run

MODELS = ["W2", "R0", "M", "A", "W1", "W2d", "R1"]
KEY = ["T", "market_id"]
res = Resources()


# ------------------------------------------------------------------------------------------------ 1
def integrity():
    runs = {"run1": load_markets(RUN1), "run2": load_markets(RUN2), "run3": load_markets(RUN3)}
    out = {}
    for name, d in runs.items():
        dup = int(d.duplicated(KEY).sum())
        if dup:
            raise SystemExit(f"{name}: {dup} duplicate (T, market_id) keys")
        out[f"{name}_rows"] = len(d)
        out[f"{name}_duplicate_keys"] = dup
    base = runs["run1"]
    for name in ("run2", "run3"):
        other = runs[name]
        m = base[KEY + ["fold", "event_key", "net_10_7d", "net_cand_10_7d", "n_cand_pairs", "gross_10_7d"]].merge(
            other[KEY + ["fold", "event_key", "net_10_7d", "net_cand_10_7d", "n_cand_pairs", "gross_10_7d"]],
            on=KEY, how="outer", indicator=True, suffixes=("", "_o"), validate="one_to_one")
        only = m._merge.value_counts().to_dict()
        if only.get("left_only", 0) or only.get("right_only", 0):
            raise SystemExit(f"run1 vs {name}: key sets differ {only}")
        same_order = bool((base[KEY].values == other[KEY].values).all())
        out[f"run1_vs_{name}"] = {
            "keys_identical": True, "row_order_identical": same_order,
            "fold_mismatch": int((m.fold != m.fold_o).sum()),
            "event_key_mismatch": int((m.event_key != m.event_key_o).sum()),
            **{f"max_abs_diff_{c}": float((m[c] - m[f"{c}_o"]).abs().max())
               for c in ("net_10_7d", "net_cand_10_7d", "n_cand_pairs", "gross_10_7d")}}
    d = base
    pred_cols = [f"pred_{m}" for m in MODELS]
    out["nan_counts"] = {c: int(d[c].isna().sum()) for c in pred_cols + ["net_10_7d", "event_key"]}
    per_cut = []
    for (f, t), g in d.groupby(["fold", "T"], sort=False):
        per_cut.append({
            "fold": f, "T": pd.Timestamp(t).date().isoformat(), "markets": len(g),
            "zero_activity_markets": int(((g.net_10_7d == 0) & (g.gross_10_7d == 0)).sum()),
            "target_exact_zero": int((g.net_10_7d == 0).sum()),
            "target_tied_share": float(1 - g.net_10_7d.nunique() / len(g)),
            "no_candidate_pairs": int((g.n_cand_pairs == 0).sum()),
            "no_corpus_rows": int((~g.has_corpus_rows).sum()),
            "W2_nonzero_without_candidates": int(((g.n_cand_pairs == 0) & (g.pred_W2 != 0)).sum()),
            "constant_prediction_models": [m for m in MODELS if g[f"pred_{m}"].nunique() <= 1],
            "W2_zero_share": float((g.pred_W2 == 0).mean())})
    out["per_cutoff_population"] = per_cut
    return runs, out


# ------------------------------------------------------------------------------------------------ 2
def scores(d):
    rows = []
    for (f, t), g in d.groupby(["fold", "T"], sort=False):
        act = g.net_10_7d.values
        for m in MODELS:
            p = g[f"pred_{m}"].values
            own = spearman(p, act)
            sp = spearmanr(p, act).statistic
            sp = 0.0 if np.isnan(sp) else float(sp)
            rows.append({"fold": f, "T": pd.Timestamp(t).date().isoformat(), "model": m, "spearman": own,
                         "scipy": sp})
    per = pd.DataFrame(rows)
    rec = json.loads((RUN3 / "eval_jun_jul_aug_sep.json").read_text())
    orig = pd.DataFrame(rec["per_cutoff"])
    orig = orig[orig.model.isin([f"{m}_sealed" for m in ("W2", "R0", "M", "A")])].assign(
        model=lambda x: x.model.str.replace("_sealed", "", regex=False))
    chk = per.merge(orig[["T", "model", "spearman"]], on=["T", "model"], how="inner", suffixes=("", "_orig"),
                    validate="one_to_one")
    if len(chk) != 16 * 4:
        raise SystemExit(f"expected 64 (cutoff, model) rows in the original record, got {len(chk)}")
    return per, {"max_abs_own_vs_scipy": float((per.spearman - per.scipy).abs().max()),
                 "max_abs_own_vs_original_record": float((chk.spearman - chk.spearman_orig).abs().max()),
                 "rows_checked_against_record": len(chk)}


# ------------------------------------------------------------------------------------------------ 3
def comparisons(per):
    wide = per.pivot_table(index=["fold", "T"], columns="model", values="spearman").sort_index(level="T")
    fold_mean = wide.groupby(level="fold").mean()
    best = {f: fold_mean.loc[f, NON_WALLET].astype(float).idxmax() for f in TEST_FOLDS}
    ref = pd.Series([wide.loc[(f, t), best[f]] for f, t in wide.index], index=wide.index)
    diff = wide["W2"] - ref
    dates = wide.index.get_level_values("T")
    touched = dates == DESIGN_TOUCHED
    out = {
        "fold_mean_spearman": fold_mean[["W2"] + NON_WALLET].round(6).to_dict(orient="index"),
        "pooled_equal_cutoff": wide[["W2"] + NON_WALLET + ["W1", "W2d", "R1"]].mean().round(6).to_dict(),
        "monthly_best_opponent": best,
        "registered_diff_W2_minus_monthly_best": float(diff.mean()),
        "fixed_M_diff": float((wide["W2"] - wide["M"]).mean()),
        "fixed_A_diff": float((wide["W2"] - wide["A"]).mean()),
        "fixed_R0_diff": float((wide["W2"] - wide["R0"]).mean()),
        "registered_diff_without_2026_08_03": float(diff[~touched].mean()),
        "fixed_M_diff_without_2026_08_03": float((wide["W2"] - wide["M"])[~touched].mean()),
        "per_cutoff_diff_registered": {t: round(float(v), 6) for (_, t), v in diff.items()},
        # effect of choosing the opponent on test performance, quantified: the registered opponent is
        # never weaker than any fixed one, so the registered diff is the smallest of the fixed diffs or below
        "opponent_selection_effect": {
            "registered_minus_fixed_M": float(diff.mean() - (wide["W2"] - wide["M"]).mean()),
            "best_fixed_opponent_diff": float(min((wide["W2"] - wide[m]).mean() for m in NON_WALLET)),
        },
        "time_order_used_for_blocks": list(dict.fromkeys(dates)),
        "time_order_is_chronological": bool(list(dates) == sorted(dates)),
    }
    return wide, diff, out


# ------------------------------------------------------------------------------------------------ 4
def original_bootstrap(d, best, order):
    """evaluate.compare()'s first call, bit for bit: rng seeded once, event bootstrap then time blocks.
    evaluate.load() used the LATEST run's file as the base frame and merged the sealed columns into it,
    so the rows (and hence the event index order the multinomial draws map onto) follow run 3's order,
    not run 1's; `order` is run 3's (T, market_id) sequence."""
    d = order.merge(d, on=KEY, how="left", validate="one_to_one")
    if d.pred_W2.isna().any():
        raise SystemExit("run-3 key missing from run 1")
    df = d.rename(columns={f"pred_{m}": f"pred_{m}_sealed" for m in ["W2"] + NON_WALLET})
    rng = np.random.default_rng(evaluate.SEED)
    ref = {f: f"{best[f]}_sealed" for f in TEST_FOLDS}
    ev = evaluate.event_bootstrap(df, "W2_sealed", ref, rng)
    per_cut = pd.DataFrame([{"fold": f, "T": t, "model": m,
                             "spearman": spearman(g[f"pred_{m}_sealed"], g.net_10_7d)}
                            for (f, t), g in df.groupby(["fold", "T"]) for m in ["W2"] + NON_WALLET])
    w = per_cut.pivot_table(index=["fold", "T"], columns="model", values="spearman")
    diff = (w["W2"] - pd.Series([w.loc[(f, t), best[f]] for f, t in w.index], index=w.index)).sort_index(level="T")
    tb = evaluate.time_block_bootstrap(diff, rng)
    return {"event_ci95": list(ev), "time_block_ci95": list(tb)}


def cut_arrays(d, events):
    cuts = []
    for (f, t), g in d.groupby(["fold", "T"]):
        cuts.append((f, events.get_indexer(g.event_key), g.net_10_7d.values,
                     {m: g[f"pred_{m}"].values for m in ["W2"] + NON_WALLET}))
    return cuts


def event_bootstrap_sensitivity(d, n_boot=1000, seed=20260928):
    """Events resampled over the whole test period (as registered). Per replicate: (a) the best
    opponent re-selected per fold on the RESAMPLED fold means, (b) fixed M."""
    events = pd.Index(d.event_key.unique())
    cuts = cut_arrays(d, events)
    rng = np.random.default_rng(seed)
    n_ev = len(events)
    rep_resel, rep_m = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        counts = rng.multinomial(n_ev, np.full(n_ev, 1.0 / n_ev))
        rows = []
        for f, ev_idx, act, preds in cuts:
            idx = np.repeat(np.arange(len(act)), counts[ev_idx])
            if len(idx) < 3:
                continue
            a = act[idx]
            rows.append((f, {m: spearman(p[idx], a) for m, p in preds.items()}))
        by_fold = {}
        for f, s in rows:
            by_fold.setdefault(f, []).append(s)
        diffs_resel, diffs_m = [], []
        for f, lst in by_fold.items():
            means = {m: np.mean([s[m] for s in lst]) for m in NON_WALLET}
            bm = max(means, key=means.get)
            diffs_resel += [s["W2"] - s[bm] for s in lst]
            diffs_m += [s["W2"] - s["M"] for s in lst]
        rep_resel[b], rep_m[b] = np.mean(diffs_resel), np.mean(diffs_m)
    pct = lambda r: [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]  # noqa: E731
    return {"seed": seed, "n_boot": n_boot, "event_reselect_best_ci95": pct(rep_resel),
            "event_reselect_best_mean": float(rep_resel.mean()), "event_fixed_M_ci95": pct(rep_m),
            "event_fixed_M_mean": float(rep_m.mean())}


def time_block_fixed_m(wide, seed=20260929):
    diff = (wide["W2"] - wide["M"]).sort_index(level="T")
    return {"seed": seed, "time_block_fixed_M_ci95": list(evaluate.time_block_bootstrap(diff, np.random.default_rng(seed)))}


def main():
    runs, integ = integrity()
    d = runs["run1"]
    per, xchk = scores(d)
    wide, diff, comp = comparisons(per)
    boot = {"original_reproduced": original_bootstrap(d, comp["monthly_best_opponent"], runs["run3"][KEY]),
            "run1_row_order_variant": original_bootstrap(d, comp["monthly_best_opponent"], d[KEY]),
            "original_reported": {"event_ci95": [-0.0054, 0.0184], "time_block_ci95": [-0.0036, 0.0144]}}
    boot["sensitivity_event"] = event_bootstrap_sensitivity(d)
    boot["sensitivity_time_block"] = time_block_fixed_m(wide)
    inputs = {str(p.relative_to(RUN3.parents[1])): sha256(p)
              for r in (RUN1, RUN2, RUN3) for p in sorted(r.glob("*_markets.parquet")) if p.name[:3] in TEST_FOLDS}
    inputs["preds/eval_jun_jul_aug_sep.json"] = sha256(RUN3 / "eval_jun_jul_aug_sep.json")
    result = {"what": "SS1 reproduction of the registered Phase 2 score (post-test diagnostic; original files only read)",
              "integrity": integ, "spearman_crosscheck": xchk, "comparisons": comp, "bootstrap": boot,
              "per_cutoff_spearman": per.drop(columns="scipy").round(6).to_dict(orient="records"),
              "inputs_sha256": inputs, "versions": versions(), "resources": res.record()}
    write_json("reproduce.json", result)
    c = comp
    print(f"registered W2 - monthly best: {c['registered_diff_W2_minus_monthly_best']:+.6f} (best {c['monthly_best_opponent']})")
    print(f"fixed M: {c['fixed_M_diff']:+.6f}; without 08-03: {c['registered_diff_without_2026_08_03']:+.6f}")
    print(f"own vs scipy max |diff| {xchk['max_abs_own_vs_scipy']:.2e}; vs original record {xchk['max_abs_own_vs_original_record']:.2e}")
    print(f"bootstrap reproduced {boot['original_reproduced']}; sensitivities {boot['sensitivity_event']} {boot['sensitivity_time_block']}")
    print(f"integrity: {json.dumps({k: v for k, v in integ.items() if k != 'per_cutoff_population'})}")
    print(f"resources {res.record()} -> {OUT / 'reproduce.json'}")


if __name__ == "__main__":
    main()
