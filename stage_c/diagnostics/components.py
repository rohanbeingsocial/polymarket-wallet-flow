"""SS2 analysis: where does the wallet-to-market forecast lose value? Uses the labelled deterministic
reconstruction (recon/, run-3 settings; NOT sealed run 1 -- its market-level distance from run 1 is
reported alongside).

W2's market prediction is sum_w p_wm * e_wm (models.py predict_pairs). The separate YES/NO
classifier (dir_lgb) only feeds the reported direction log-loss and is never part of that sum, so
this evaluates the component that IS used, the signed-dollar regressor e, on the declared candidate
population:

  * sign accuracy / balanced sign accuracy / $-weighted sign accuracy of e on directional active
    pairs (|actual taker net| >= $10; active pairs below that are 'neutral' and excluded; e is
    never exactly 0, near-zero |e| < $1 is counted);
  * raw-$ MAE (and MAE against the clipped target e was trained on), signed aggregate bias,
    predicted vs actual by market and cutoff;
  * errors by actual |net| decile (retrospective buckets, never a live selection rule), by entry
    probability, by market and by event;
  * entry calibration over all candidate pairs, and $-weighted: where the future |net| $ sit in p;
  * DESCRIPTIVE substitutions (not an additive or causal decomposition):
      S1 sum over wallets that actually became active of e   (amount/sign with perfect entry)
      S2 sum over active wallets of p * realised net          (entry weighting; amounts revealed only
                                                               for realised activity)
      S3 sum of realised candidate net                         (what the candidate population carries)

    python diagnostics/components.py      (from stage_c/)
"""
import json

import numpy as np
import pandas as pd

from common import OUT, RUN1, RUN3, TEST_FOLDS, Resources, sha256, spearman, versions, write_json

REC = OUT / "recon"
res = Resources()


def acc(sign_pred, sign_act, w=None):
    ok = (sign_pred == sign_act).astype(float)
    return float(ok.mean()) if w is None else float((ok * w).sum() / w.sum())


def main():
    man = json.loads((REC / "manifest.json").read_text())
    act_all, mk_all, calib = [], [], {}
    for f in TEST_FOLDS:
        clip = man["folds"][f]["clip_bounds"]
        a = pd.read_parquet(REC / f"active_{f}.parquet").assign(fold=f, lo=clip[0], hi=clip[1])
        act_all.append(a)
        m = pd.read_parquet(REC / f"market_{f}.parquet").assign(fold=f)
        arch = pd.read_parquet(RUN1 / f"{f}_markets.parquet",
                               columns=["T", "market_id", "event_key", "net_10_7d", "net_cand_10_7d", "n_cand_pairs",
                                        "pred_W2", "pred_M", "pred_A", "pred_R0"])
        arch["T"], m["T"] = pd.to_datetime(arch["T"]), pd.to_datetime(m["T"])
        m = arch.merge(m, on=["T", "market_id"], how="left", validate="one_to_one")
        m[["recon_W2", "sum_p", "pairs", "pe_active", "e_active", "p_net_active", "net_active", "n_active"]] = \
            m[["recon_W2", "sum_p", "pairs", "pe_active", "e_active", "p_net_active", "net_active", "n_active"]].fillna(0.0)
        m["fold"] = f
        bad = (m.net_active - m.net_cand_10_7d).abs().max()
        if bad > 0.01:
            raise SystemExit(f"{f}: reconstruction's active net != panel net_cand_10_7d (max {bad})")
        mk_all.append(m)
        calib.update(json.loads((REC / f"calib_{f}.json").read_text()))
    A = pd.concat(act_all, ignore_index=True)
    M = pd.concat(mk_all, ignore_index=True)
    res.tick()

    # ---- the signed-dollar regressor on active pairs
    A["abs_net"] = A.net.abs()
    A["net_clipped"] = A.net.clip(A.lo, A.hi)
    D = A[A.abs_net >= 10].copy()
    sp, sa = np.sign(D.e.values), np.sign(D.net.values)
    yes, no = sa > 0, sa < 0
    sign = {"directional_active_pairs": len(D), "neutral_active_pairs_excluded": int((A.abs_net < 10).sum()),
            "near_zero_e_lt_1usd": int((D.e.abs() < 1).sum()),
            "accuracy": acc(sp, sa), "balanced_accuracy": float(((sp[yes] > 0).mean() + (sp[no] < 0).mean()) / 2),
            "recall_yes": float((sp[yes] > 0).mean()), "recall_no": float((sp[no] < 0).mean()),
            "share_actual_yes": float(yes.mean()), "share_pred_yes": float((sp > 0).mean()),
            "usd_weighted_accuracy": acc(sp, sa, D.abs_net.values),
            "mae_raw_usd": float((D.e - D.net).abs().mean()), "mae_vs_clipped_target_usd": float((D.e - D.net_clipped).abs().mean()),
            "median_abs_err_usd": float((D.e - D.net).abs().median()),
            "mean_e": float(D.e.mean()), "mean_net": float(D.net.mean()), "mean_net_clipped": float(D.net_clipped.mean()),
            "sum_e_over_sum_abs_net": float(D.e.sum() / D.abs_net.sum()), "sum_net_over_sum_abs_net": float(D.net.sum() / D.abs_net.sum()),
            "e_range": [float(A.e.min()), float(A.e.max())]}
    per_fold = []
    for f, g in D.groupby("fold", sort=False):
        s1, s2 = np.sign(g.e.values), np.sign(g.net.values)
        per_fold.append({"fold": f, "pairs": len(g), "accuracy": acc(s1, s2),
                         "balanced": float(((s1[s2 > 0] > 0).mean() + (s1[s2 < 0] < 0).mean()) / 2),
                         "usd_weighted_accuracy": acc(s1, s2, g.abs_net.values), "mae_raw": float((g.e - g.net).abs().mean())})
    sign["per_fold"] = per_fold

    # ---- by actual |net| decile (retrospective), by p, by market / event
    D["dec"] = pd.qcut(D.abs_net.rank(method="first"), 10, labels=False) + 1
    by_dec = D.groupby("dec").apply(lambda g: pd.Series({
        "pairs": len(g), "abs_net_min": g.abs_net.min(), "abs_net_max": g.abs_net.max(), "mean_abs_net": g.abs_net.mean(),
        "share_of_abs_net_usd": g.abs_net.sum() / D.abs_net.sum(), "mean_abs_e": g.e.abs().mean(),
        "sign_acc": acc(np.sign(g.e.values), np.sign(g.net.values)), "mae_raw": (g.e - g.net).abs().mean(),
        "mean_p": g.p.mean(), "median_p": g.p.median(), "share_p_lt_0.01": (g.p < 0.01).mean(),
        "beyond_clip_share": ((g.net > g.hi) | (g.net < g.lo)).mean()}), include_groups=False).reset_index()
    pb = pd.cut(D.p, [0, 1e-3, 0.01, 0.03, 0.1, 0.3, 1.0], include_lowest=True)
    by_p = D.groupby(pb, observed=True).apply(lambda g: pd.Series({
        "pairs": len(g), "share_of_abs_net_usd": g.abs_net.sum() / D.abs_net.sum(),
        "sign_acc": acc(np.sign(g.e.values), np.sign(g.net.values)), "mae_raw": (g.e - g.net).abs().mean(),
        "mean_abs_net": g.abs_net.mean()}), include_groups=False).reset_index()
    by_p["p_bin"] = by_p.p.astype(str)
    A["err"] = (A.e - A.net).abs()
    mk_err = A.groupby(["T", "market_id"]).err.sum().sort_values(ascending=False)
    ev = A.merge(M[["T", "market_id", "event_key"]], on=["T", "market_id"], how="left")
    ev_err = ev.groupby("event_key").err.sum().sort_values(ascending=False)
    concentration = {"top10_markets_share_of_pair_abs_error": float(mk_err.head(10).sum() / mk_err.sum()),
                     "top10_events_share_of_pair_abs_error": float(ev_err.head(10).sum() / ev_err.sum()),
                     "top10_events": [[k, float(v)] for k, v in ev_err.head(10).items()]}

    # ---- entry calibration over ALL candidate pairs
    edges = man["p_bin_edges"]
    tot = np.sum([np.array(v) for v in calib.values()], axis=0)
    cal = [{"p_bin": f"[{edges[i]:g}, {min(edges[i + 1], 1):g})", "pairs": int(tot[i, 0]),
            "mean_p": float(tot[i, 1] / tot[i, 0]) if tot[i, 0] else None,
            "observed_rate": float(tot[i, 2] / tot[i, 0]) if tot[i, 0] else None,
            "actives": int(tot[i, 2]), "share_of_actives": float(tot[i, 2] / tot[:, 2].sum()),
            "share_of_active_abs_net_usd": float(tot[i, 3] / tot[:, 3].sum())} for i in range(len(tot))]
    big = D[D.dec == 10]
    large = {"top_decile_abs_net_min_usd": float(big.abs_net.min()), "top_decile_median_p": float(big.p.median()),
             "rest_median_p": float(D[D.dec < 10].p.median()),
             "top_decile_share_p_lt_0.01": float((big.p < 0.01).mean()),
             "rest_share_p_lt_0.01": float((D[D.dec < 10].p < 0.01).mean()),
             "expected_vs_actual_actives_all_pairs": [float(tot[:, 1].sum()), int(tot[:, 2].sum())]}

    # ---- market level: reconstruction vs sealed, and the substitutions
    rows = []
    for (f, t), g in M.groupby(["fold", "T"], sort=False):
        act, cand = g.net_10_7d.values, g.net_cand_10_7d.values
        r = {"fold": f, "T": t.date().isoformat(), "markets": len(g)}
        for name, v in [("W2_sealed", g.pred_W2), ("W2_recon", g.recon_W2), ("M", g.pred_M), ("A", g.pred_A),
                        ("R0", g.pred_R0), ("S1_sum_e_active", g.e_active), ("S2_sum_p_net_active", g.p_net_active),
                        ("S3_cand_realised", g.net_cand_10_7d), ("W2_active_part", g.pe_active),
                        ("W2_inactive_part", g.recon_W2 - g.pe_active)]:
            r[f"{name}_vs_all"] = spearman(v, act)
            r[f"{name}_vs_cand"] = spearman(v, cand)
        r["recon_vs_sealed_pred_spearman"] = spearman(g.recon_W2, g.pred_W2)
        r["W2_recon_sum_pred"] = float(g.recon_W2.sum())
        r["cand_sum_actual"] = float(cand.sum())
        r["all_sum_actual"] = float(act.sum())
        r["W2_recon_mae_vs_cand"] = float((g.recon_W2 - cand).abs().mean())
        r["M_mae_vs_all"] = float((g.pred_M - act).abs().mean())
        r["W2_recon_mae_vs_all"] = float((g.recon_W2 - act).abs().mean())
        inactive = (g.recon_W2 - g.pe_active)
        r["share_abs_W2_from_inactive_pairs"] = float(inactive.abs().sum() / (inactive.abs().sum() + g.pe_active.abs().sum()))
        r["expected_active_vs_actual"] = [float(g.sum_p.sum()), float(g.n_active.sum())]
        rows.append(r)
    mk = pd.DataFrame(rows)
    pooled = {c: float(mk[c].mean()) for c in mk.columns if c.endswith(("_vs_all", "_vs_cand"))}
    write_json("components.json", {
        "what": "SS2 component diagnostics on the labelled deterministic reconstruction (run-3 settings), post-test",
        "aggregation_used_by_W2": "pred_W2 = sum_w p_wm * e_wm (models.py predict_pairs); dir_lgb only in score_cutoff's direction log-loss",
        "sign_and_amount": sign, "by_actual_abs_net_decile": by_dec.round(6).to_dict(orient="records"),
        "by_entry_probability": by_p.drop(columns="p").round(6).to_dict(orient="records"),
        "error_concentration": concentration, "entry_calibration_all_pairs": cal, "large_future_traders": large,
        "market_level_pooled_spearman": pooled, "market_level_per_cutoff": mk.round(6).to_dict(orient="records"),
        "inputs_sha256": {p.name: sha256(p) for p in sorted(REC.glob("*.parquet"))},
        "versions": versions(), "resources": res.record()})
    print(json.dumps({"sign_and_amount": {k: v for k, v in sign.items() if k != "per_fold"}, "large": large,
                      "pooled": pooled, "concentration": {k: v for k, v in concentration.items() if k != "top10_events"}},
                     indent=1))
    print(by_dec.round(3).to_string())
    print(pd.DataFrame(cal).round(4).to_string())
    print(res.record())


if __name__ == "__main__":
    main()
