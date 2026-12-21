"""SS3: how much does clipping the WALLET-level training target distort the MARKET-level quantity
that is evaluated?

W2 / A / W1 learn E[net | active] on a target clipped per (wallet, market) pair at the fold's
training 0.5% / 99.5% quantiles of active pair net (models.WINSOR), while the evaluation target is
the unclipped market sum. M clips at MARKET level instead (quantiles of training net_10_7d), which
is a different operation. For every test cutoff this measures, on the declared candidate population:

  * actual candidate net vs the same realised pairs' net clipped at that fold's TRAINING bounds;
  * $ removed on the positive and the negative side, pairs beyond the bounds, sign reversals of
    the market sum, and the rank change across markets (Spearman raw vs clipped);
  * the share of pair |net| mass beyond the bounds, and of W2's absolute / squared market error on
    the candidate target that is matched by the clipped-away excess;
  * the existing (sealed run-1) predictions scored against the raw and the clipped candidate
    targets -- DIAGNOSTICS OF DIFFERENT TARGETS, not alternative scores of the registered test.

Bounds come from each fold's own pairs.json (training data only); nothing here chooses a bound
from June-September outcomes.

    python diagnostics/clipping.py      (from stage_c/)
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, RUN1, RUN2, RUN3, TEST_FOLDS, Resources, connect, sha256, spearman, versions, write_json
import corpus  # noqa: E402
import models  # noqa: E402

REF_T, REF_MARKET = "2026-09-14", 4234
res = Resources()


def fold_bounds(fold):
    b = [json.loads((r / f"{fold}_pairs.json").read_text())["train_stats"]["winsor_bounds"] for r in (RUN1, RUN2, RUN3)]
    if not all(np.allclose(b[0], x) for x in b[1:]):
        raise SystemExit(f"{fold}: winsor bounds differ between runs {b}")
    return b[0]


def market_bounds(con, fold):
    """M's market-level clip, recomputed exactly as models.Models.fit does (training cutoffs only)."""
    fit_c, _, _ = models.fold_cutoffs(fold)
    cs = ", ".join(f"DATE '{c.isoformat()}'" for c in fit_c)
    v = con.execute(f"SELECT net_10_7d FROM read_parquet('{(DATA / 'market_panel.parquet').as_posix()}') "
                    f"WHERE T IN ({cs})").fetch_df().net_10_7d.values
    return [float(x) for x in np.quantile(v, models.WINSOR)]


def per_market(con, c, lo, hi):
    path = (corpus.CORPUS_DIR / f"T={c}.parquet").as_posix()
    return con.execute(f"""
        SELECT market_id,
               sum(taker_net_yes_usd_7d) AS raw,
               sum(least(greatest(taker_net_yes_usd_7d, {lo}), {hi})) AS clipped,
               sum(greatest(taker_net_yes_usd_7d - {hi}, 0)) AS removed_pos,
               sum(greatest({lo} - taker_net_yes_usd_7d, 0)) AS removed_neg,
               count(*) FILTER (WHERE taker_net_yes_usd_7d > {hi}) AS pairs_above,
               count(*) FILTER (WHERE taker_net_yes_usd_7d < {lo}) AS pairs_below,
               count(*) AS active_pairs,
               sum(abs(taker_net_yes_usd_7d)) AS abs_mass,
               sum(abs(taker_net_yes_usd_7d)) FILTER (WHERE taker_net_yes_usd_7d > {hi} OR taker_net_yes_usd_7d < {lo}) AS abs_mass_beyond
        FROM read_parquet('{path}') WHERE NOT c_random AND active_taker_7d GROUP BY market_id""").fetch_df()


def main():
    con = connect()
    per_cut, ref_case, largest, fold_info = [], None, [], {}
    for fold in TEST_FOLDS:
        lo, hi = fold_bounds(fold)
        fold_info[fold] = {"wallet_pair_bounds": [lo, hi], "market_bounds_M": market_bounds(con, fold)}
        mk = pd.read_parquet(RUN1 / f"{fold}_markets.parquet")
        mk["Tstr"] = pd.to_datetime(mk["T"]).dt.date.astype(str)
        for t, g in mk.groupby("Tstr"):
            pm = per_market(con, t, lo, hi)
            g = g.merge(pm, on="market_id", how="left", validate="one_to_one")
            fill = ["raw", "clipped", "removed_pos", "removed_neg", "pairs_above", "pairs_below", "active_pairs",
                    "abs_mass", "abs_mass_beyond"]
            g[fill] = g[fill].fillna(0.0)
            bad = (g.raw - g.net_cand_10_7d).abs().max()
            if bad > 0.01:
                raise SystemExit(f"{t}: corpus candidate net != panel net_cand_10_7d (max {bad})")
            rev = (np.sign(g.raw) != np.sign(g.clipped)) & (g.raw != 0)
            e_raw, e_clip = g.pred_W2 - g.raw, g.pred_W2 - g.clipped
            row = {"fold": fold, "T": t, "markets": len(g), "active_pairs": int(g.active_pairs.sum()),
                   "pairs_above": int(g.pairs_above.sum()), "pairs_below": int(g.pairs_below.sum()),
                   "share_pairs_beyond": float((g.pairs_above.sum() + g.pairs_below.sum()) / max(g.active_pairs.sum(), 1)),
                   "share_pair_abs_mass_beyond": float(g.abs_mass_beyond.sum() / g.abs_mass.sum()),
                   "removed_pos_usd": float(g.removed_pos.sum()), "removed_neg_usd": float(g.removed_neg.sum()),
                   "share_pair_abs_mass_removed": float((g.removed_pos.sum() + g.removed_neg.sum()) / g.abs_mass.sum()),
                   "sum_abs_cand_net_raw": float(g.raw.abs().sum()), "sum_abs_cand_net_clipped": float(g.clipped.abs().sum()),
                   "markets_sign_reversed": int(rev.sum()),
                   "share_abs_raw_in_reversed_markets": float(g.raw[rev].abs().sum() / max(g.raw.abs().sum(), 1e-9)),
                   "spearman_raw_vs_clipped_target": spearman(g.raw, g.clipped),
                   "W2_sum_abs_err_raw": float(e_raw.abs().sum()), "W2_sum_abs_err_clipped": float(e_clip.abs().sum()),
                   "W2_sum_sq_err_raw": float((e_raw ** 2).sum()), "W2_sum_sq_err_clipped": float((e_clip ** 2).sum()),
                   "excess_abs_over_W2_abs_err_raw": float((g.raw - g.clipped).abs().sum() / e_raw.abs().sum())}
            for m in ("W2", "M", "A", "R0"):
                p = g[f"pred_{m}"]
                row[f"sp_{m}_vs_cand_raw"] = spearman(p, g.raw)
                row[f"sp_{m}_vs_cand_clipped"] = spearman(p, g.clipped)
                row[f"sp_{m}_vs_all_wallet"] = spearman(p, g.net_10_7d)
            per_cut.append(row)
            top = g.assign(removed=g.removed_pos + g.removed_neg).nlargest(3, "removed")
            for _, r in top.iterrows():
                largest.append({"T": t, "market_id": int(r.market_id), "event_key": r.event_key,
                                "cand_net_raw": float(r.raw), "cand_net_clipped": float(r.clipped),
                                "removed_pos": float(r.removed_pos), "removed_neg": float(r.removed_neg),
                                "all_wallet_net": float(r.net_10_7d), "pred_W2_sealed": float(r.pred_W2),
                                "pred_M_sealed": float(r.pred_M), "pairs_beyond": int(r.pairs_above + r.pairs_below)})
            if t == REF_T:
                r = g[g.market_id == REF_MARKET].iloc[0]
                ref_case = {"T": t, "market_id": REF_MARKET, "bounds": [lo, hi], "cand_net_raw": float(r.raw),
                            "cand_net_clipped": float(r.clipped), "pred_W2_sealed": float(r.pred_W2),
                            "pred_M_sealed": float(r.pred_M), "all_wallet_net": float(r.net_10_7d),
                            "pairs_above": int(r.pairs_above), "pairs_below": int(r.pairs_below),
                            "active_pairs": int(r.active_pairs), "event_key": r.event_key}
            res.tick()
    pc = pd.DataFrame(per_cut)
    summary = {
        "pairs_beyond_share_range": [float(pc.share_pairs_beyond.min()), float(pc.share_pairs_beyond.max())],
        "pair_abs_mass_beyond_share_mean": float(pc.share_pair_abs_mass_beyond.mean()),
        "pair_abs_mass_removed_share_mean": float(pc.share_pair_abs_mass_removed.mean()),
        "markets_sign_reversed_total": int(pc.markets_sign_reversed.sum()),
        "spearman_raw_vs_clipped_target_mean": float(pc.spearman_raw_vs_clipped_target.mean()),
        "pooled": {f"{m}_{k}": float(pc[f"sp_{m}_vs_{k}"].mean()) for m in ("W2", "M", "A", "R0")
                   for k in ("cand_raw", "cand_clipped", "all_wallet")},
        "W2_abs_err_ratio_clipped_over_raw": float(pc.W2_sum_abs_err_clipped.sum() / pc.W2_sum_abs_err_raw.sum()),
        "W2_sq_err_ratio_clipped_over_raw": float(pc.W2_sum_sq_err_clipped.sum() / pc.W2_sum_sq_err_raw.sum()),
    }
    write_json("clipping.json", {
        "what": "SS3 clipping distortion (post-test diagnostic). Bounds are each fold's training bounds; "
                "scores vs the clipped target are diagnostics of a different target, not the registered test.",
        "fold_bounds": fold_info, "summary": summary, "reference_case": ref_case, "per_cutoff": per_cut,
        "largest_removed_per_cutoff": largest,
        "inputs_sha256": {"market_panel.parquet": sha256(DATA / "market_panel.parquet"),
                          **{f"run1/{f}_markets.parquet": sha256(RUN1 / f"{f}_markets.parquet") for f in TEST_FOLDS}},
        "versions": versions(), "resources": res.record()})
    print(json.dumps({"fold_bounds": fold_info, "reference_case": ref_case, "summary": summary}, indent=1, default=str))
    print(res.record())


if __name__ == "__main__":
    main()
