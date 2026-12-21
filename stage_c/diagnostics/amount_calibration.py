"""SS2 follow-up (external review, 2026-09-28): is the signed-amount regressor e miscalibrated, or
does the 'shrinks large trades ~7x' finding come from bucketing on the realised outcome?

Buckets defined by the REALISED |net| select on the outcome, so even a correctly calibrated
expected-value predictor under-predicts the top bucket and over-predicts the bottom one (regression
to the mean). And |E[signed net]| is not E[|net|]: with an uncertain side the signed expectation is
shrunk towards 0. This script therefore buckets active pairs by the PREDICTION (which is known at T)
and compares, per bucket:

  * mean e with mean realised net, and with mean clipped net (the target e was trained on);
  * mean |e| with mean sign(e) * net (realised flow in the predicted direction) and mean |net|;
  * the OLS slope of net on e (1.0 = calibrated in scale; > 1 = e is too small).

Population: all active pairs of the labelled reconstruction (recon/, run-3 settings), i.e. the
population e is fitted for (E[clip(net) | active, x]). Exploratory, post-test, read-only.

    python diagnostics/amount_calibration.py      (from stage_c/)
"""
import json

import numpy as np
import pandas as pd

from common import OUT, TEST_FOLDS, Resources, sha256, versions, write_json

REC = OUT / "recon"
res = Resources()


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def buckets(D, key, n=10):
    D = D.assign(b=pd.qcut(D[key].rank(method="first"), n, labels=False) + 1)
    tot = D.abs_net.sum()
    out = D.groupby("b").apply(lambda g: pd.Series({
        "pairs": len(g), f"{key}_min": g[key].min(), f"{key}_max": g[key].max(),
        "mean_e": g.e.mean(), "mean_net": g.net.mean(), "mean_net_clipped": g.net_clipped.mean(),
        "mean_abs_e": g.abs_e.mean(), "mean_net_in_pred_direction": (np.sign(g.e) * g.net).mean(),
        "mean_net_clipped_in_pred_direction": (np.sign(g.e) * g.net_clipped).mean(),
        "mean_abs_net": g.abs_net.mean(), "share_of_abs_net_usd": g.abs_net.sum() / tot,
        "sign_acc_directional": float((np.sign(g.e[g.abs_net >= 10]) == np.sign(g.net[g.abs_net >= 10])).mean())}),
        include_groups=False).reset_index()
    return out


def main():
    man = json.loads((REC / "manifest.json").read_text())
    parts = []
    for f in TEST_FOLDS:
        lo, hi = man["folds"][f]["clip_bounds"]
        parts.append(pd.read_parquet(REC / f"active_{f}.parquet").assign(fold=f, lo=lo, hi=hi))
    A = pd.concat(parts, ignore_index=True)
    A["net_clipped"] = A.net.clip(A.lo, A.hi)
    A["abs_net"], A["abs_e"] = A.net.abs(), A.e.abs()
    res.tick()

    by_e = buckets(A, "e")              # signed prediction deciles: calibration in level
    by_abs_e = buckets(A, "abs_e")      # predicted size deciles: is the largest predicted size too small?
    by_abs_net = buckets(A, "abs_net")  # the original, outcome-selected view, for contrast

    fit = {"active_pairs": len(A),
           "slope_net_on_e": slope(A.e, A.net), "slope_clipped_net_on_e": slope(A.e, A.net_clipped),
           "sum_e": float(A.e.sum()), "sum_net": float(A.net.sum()), "sum_net_clipped": float(A.net_clipped.sum()),
           "per_fold": [{"fold": f, "pairs": len(g), "slope_net_on_e": slope(g.e, g.net),
                         "slope_clipped_net_on_e": slope(g.e, g.net_clipped),
                         "mean_e": float(g.e.mean()), "mean_net": float(g.net.mean()),
                         "mean_net_clipped": float(g.net_clipped.mean())} for f, g in A.groupby("fold", sort=False)]}
    top_pred = by_abs_e.iloc[-1]
    top_real = by_abs_net.iloc[-1]
    headline = {
        "top_decile_by_realised_abs_net": {"mean_abs_e": float(top_real.mean_abs_e), "mean_abs_net": float(top_real.mean_abs_net),
                                           "ratio_abs_net_to_abs_e": float(top_real.mean_abs_net / top_real.mean_abs_e)},
        "top_decile_by_predicted_abs_e": {"mean_abs_e": float(top_pred.mean_abs_e),
                                          "mean_net_in_pred_direction": float(top_pred.mean_net_in_pred_direction),
                                          "mean_net_clipped_in_pred_direction": float(top_pred.mean_net_clipped_in_pred_direction),
                                          "mean_abs_net": float(top_pred.mean_abs_net),
                                          "ratio_directional_net_to_abs_e": float(top_pred.mean_net_in_pred_direction / top_pred.mean_abs_e),
                                          "ratio_directional_clipped_net_to_abs_e": float(top_pred.mean_net_clipped_in_pred_direction / top_pred.mean_abs_e)}}
    write_json("amount_calibration.json", {
        "what": "SS2 follow-up: calibration of the signed-amount regressor e on active pairs, bucketed by the prediction "
                "(known at T) rather than by the realised outcome; labelled reconstruction, post-test, exploratory",
        "headline": headline, "fit": fit,
        "by_predicted_e_decile": by_e.round(4).to_dict(orient="records"),
        "by_predicted_abs_e_decile": by_abs_e.round(4).to_dict(orient="records"),
        "by_realised_abs_net_decile": by_abs_net.round(4).to_dict(orient="records"),
        "inputs_sha256": {p.name: sha256(p) for p in sorted(REC.glob("active_*.parquet"))},
        "versions": versions(), "resources": res.record()})
    print(json.dumps({"headline": headline, "fit": {k: v for k, v in fit.items() if k != "per_fold"}}, indent=1))
    pd.set_option("display.width", 250)
    cols = ["b", "pairs", "mean_e", "mean_net", "mean_net_clipped", "mean_abs_e", "mean_net_in_pred_direction",
            "mean_net_clipped_in_pred_direction", "mean_abs_net", "share_of_abs_net_usd", "sign_acc_directional"]
    for name, t in [("by predicted e", by_e), ("by predicted |e|", by_abs_e), ("by realised |net|", by_abs_net)]:
        print(f"\n{name}\n", t[cols].round(3).to_string(index=False))
    print(pd.DataFrame(fit["per_fold"]).round(3).to_string(index=False))
    print(res.record())


if __name__ == "__main__":
    main()
