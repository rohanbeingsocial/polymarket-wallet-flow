"""Stage D, step 2: train and evaluate the one-wallet 1-5 min entry model on development months only.

Walk-forward folds (validation = a later, unseen month; June-September stays locked):
  A  train 2026-02..03  -> validate 2026-04
  B  train 2026-02..04  -> validate 2026-05
Early stopping uses the last 14 days of each training period, never the validation month.

Scored on the FULL validation grid (no subsampling):
  * average precision (PR-AUC) against the base rate, and ROC-AUC;
  * operating points by alert budget (rows flagged per day, threshold set from the validation score
    distribution, label-free):
      precision     share of "yes, it enters this market 1-5 min from now" calls that came true
      entry recall  share of ALL the wallet's entries that month (off-grid ones count as misses)
                    that had at least one such call 1-5 min before them;
  * the same for simple baselines (market activity, wallet recency), so the model has to beat rules.

    python stage_d/train_eval.py --wallet 2143 [--tag v1] [--extra ufeat]
--extra ufeat adds the underlying-price features (underlying_features.py). Whenever those files exist the
report also scores the price-target-market rows on their own ("price_markets"), with or without them.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "stage_d" / "data"
FOLDS = {"A": (["2026-02", "2026-03"], "2026-04"), "B": (["2026-02", "2026-03", "2026-04"], "2026-05")}
NON_FEATURES = {"market_id", "event_slug", "tau", "y", "entry_ts", "entry_sgn", "entry_is_buy", "entry_usd",
                "_price_mkt"}
NEG_RATE = 0.10
BUDGETS = [10, 30, 100, 300]
SEED = 20260928
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric="average_precision", verbose=-1,
              num_threads=4, seed=SEED, deterministic=True, force_col_wise=True)


def load(W, month, neg_rate=None, extra=()):
    """A month's grid; with neg_rate, keep every positive and that share of negatives (drawn per month
    with a fixed seed, before any extra columns are joined, so every variant sees the same rows), so a
    training period never sits in memory at full size."""
    d = pd.read_parquet(DATA / f"w{W}" / f"grid_{month}.parquet")
    if neg_rate is not None:
        rng = np.random.default_rng([SEED, int(month.replace("-", ""))])
        d = d[(d.y.values == 1) | (rng.random(len(d)) < neg_rate)].reset_index(drop=True)
    uf = DATA / f"w{W}" / f"ufeat_{month}.parquet"
    if uf.exists():
        u = pd.read_parquet(uf)
        if "ufeat" in extra:
            d = d.merge(u, on=["market_id", "tau"], how="left")
        else:   # only the flag that marks price-target markets, for the subset report
            d = d.merge(u[["market_id", "tau", "u_kind"]].rename(columns={"u_kind": "_price_mkt"}),
                        on=["market_id", "tau"], how="left")
            d["_price_mkt"] = d._price_mkt.notna()
    return d


def baselines(d):
    big = 1e7
    return {
        "B1_market_usd_5min": d.usd_5.fillna(0).values,
        "B2_wallet_event_recency": -d.w_ev_min_since.fillna(big).values,
        "B3_wallet_any_recency": -d.w_min_since_fill.fillna(big).values,
        "B4_rank_mean_B1_B2": (pd.Series(d.usd_5.fillna(0).values).rank().values
                               + pd.Series(-d.w_ev_min_since.fillna(big).values).rank().values),
    }


def score(name, s, d, entries_month, days):
    y = d.y.values
    out = {"name": name, "average_precision": float(average_precision_score(y, s)),
           "roc_auc": float(roc_auc_score(y, s)), "ops": []}
    order = np.argsort(-s, kind="stable")
    for k in BUDGETS:
        n = min(len(s), int(k * days))
        top = order[:n]
        hit = y[top] == 1
        caught = set(d.entry_ts.values[top][hit])
        out["ops"].append({"calls_per_day": k, "calls": n, "precision": float(hit.mean()) if n else None,
                           "entries_caught": len(caught), "entry_recall": len(caught) / max(entries_month, 1)})
    return out


def fit(t, feats):
    """t is already subsampled (all positives, NEG_RATE of negatives); negatives are weighted back up."""
    w = np.where(t.y.values == 1, 1.0, 1.0 / NEG_RATE)
    cut = t.tau.max() - pd.Timedelta(days=14)
    tr, es = t.tau < cut, t.tau >= cut
    dtr = lgb.Dataset(t.loc[tr, feats], t.y[tr], weight=w[tr.values])
    des = lgb.Dataset(t.loc[es, feats], t.y[es], weight=w[es.values], reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[des],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    # refit on the whole training period with the chosen number of rounds
    full = lgb.train(PARAMS, lgb.Dataset(t[feats], t.y, weight=w), num_boost_round=max(m.best_iteration, 20))
    return full, m.best_iteration, len(t), int(t.y.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wallet", type=int, required=True)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--folds", nargs="+", default=list(FOLDS))
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    W = args.wallet
    entries = pd.read_parquet(DATA / f"w{W}" / "entries.parquet")
    report = {"wallet": W, "tag": args.tag, "extra": args.extra, "params": PARAMS, "neg_rate": NEG_RATE, "folds": {}}
    for fold in args.folds:
        train_months, val_month = FOLDS[fold]
        t0 = time.time()
        train = pd.concat([load(W, m, NEG_RATE, args.extra) for m in train_months], ignore_index=True)
        val = load(W, val_month, extra=args.extra)
        feats = [c for c in val.columns if c not in NON_FEATURES]
        model, best_it, n_train, n_pos = fit(train, feats)
        del train
        s = model.predict(val[feats], num_threads=4)
        v0 = pd.Timestamp(val_month + "-01")
        v1 = v0 + pd.offsets.MonthBegin(1)
        em = entries[(entries.ts >= v0) & (entries.ts < v1)]
        days = (v1 - v0).days
        on_grid = val.entry_ts.dropna().nunique()
        res = {"train_months": train_months, "val_month": val_month, "best_iteration": best_it,
               "train_rows_after_subsample": n_train, "train_positive_rows": n_pos,
               "val_rows": len(val), "val_positive_rows": int(val.y.sum()), "base_rate": float(val.y.mean()),
               "entries_in_month": len(em), "entries_on_grid": int(on_grid),
               "entry_side_mix": {"buy_share": float(em.is_buy.mean()) if len(em) else None},
               "model": score("model", s, val, len(em), days),
               "baselines": [score(k, v, val, len(em), days) for k, v in baselines(val).items()]}
        pm = (val.u_kind.notna() if "u_kind" in val else val._price_mkt if "_price_mkt" in val else None)
        if pm is not None and pm.any():
            pm = pm.values
            pm_ids = set(val.market_id.values[pm])
            em_p = em[em.market_id.isin(pm_ids)]
            vp = val[pm].reset_index(drop=True)
            res["price_markets"] = {"rows": int(pm.sum()), "positive_rows": int(vp.y.sum()),
                                    "entries_in_month": len(em_p), "base_rate": float(vp.y.mean()),
                                    "model": score("model", s[pm], vp, len(em_p), days),
                                    "baselines": [score(k, v, vp, len(em_p), days)
                                                  for k, v in baselines(vp).items()]}
        imp = pd.Series(model.feature_importance("gain"), index=feats)
        res["importance_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).head(20).round(4).to_dict()
        report["folds"][fold] = res
        pd.DataFrame({"market_id": val.market_id, "tau": val.tau, "y": val.y, "score": s}).to_parquet(
            DATA / f"w{W}" / f"scores_{args.tag}_{val_month}.parquet", index=False)
        print(f"\n=== fold {fold}: train {train_months} -> {val_month} ({time.time() - t0:.0f}s, {best_it} rounds)")
        print(f"rows {len(val):,}  positive rows {int(val.y.sum())}  base rate {val.y.mean():.2e}  "
              f"entries {len(em)} (on grid {on_grid})")
        rows = []
        for r in [res["model"]] + res["baselines"]:
            row = {"scorer": r["name"], "AP": r["average_precision"], "lift_AP": r["average_precision"] / val.y.mean(),
                   "AUC": r["roc_auc"]}
            for o in r["ops"]:
                row[f"prec@{o['calls_per_day']}/d"] = o["precision"]
                row[f"recall@{o['calls_per_day']}/d"] = o["entry_recall"]
            rows.append(row)
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        if "price_markets" in res:
            r = res["price_markets"]
            print(f"price-target markets only: rows {r['rows']:,}  positive rows {r['positive_rows']}  "
                  f"entries {r['entries_in_month']}")
            rows = []
            for x in [r["model"]] + r["baselines"]:
                row = {"scorer": x["name"], "AP": x["average_precision"], "lift_AP": x["average_precision"] / r["base_rate"],
                       "AUC": x["roc_auc"]}
                for o in x["ops"]:
                    row[f"prec@{o['calls_per_day']}/d"] = o["precision"]
                    row[f"recall@{o['calls_per_day']}/d"] = o["entry_recall"]
                rows.append(row)
            print(pd.DataFrame(rows).round(3).to_string(index=False))
        print("top features:", {k: v for k, v in list(res["importance_gain_share"].items())[:10]})
    (DATA / f"w{W}" / f"eval_{args.tag}.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
