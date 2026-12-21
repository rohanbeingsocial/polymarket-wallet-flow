"""Baselines for the amount model's 67% sign accuracy (post-test, exploratory, read-only).

The diagnostic review reports e's sign accuracy on directional active pairs (|taker net| >= $10)
as 67.4% but compares it to nothing. This script scores simple non-ML rules on exactly the same
pairs, using only information available before each cutoff T:

  B0  always NO (the majority side)
  B1  the market's own net flow last week (net_10_prev_7d) continues
  B2  the wallet's own net side in THIS market before T (only pairs where it traded it before)
  B3  the wallet's overall habit: side of the majority of its prior finance positions
  B4  B2 where available, else B3, else NO   (best simple "who is this wallet" rule)

Point-in-time: every wallet statistic uses taker fills with ts < T only. Pairs, model output and
targets are read from data/diagnostics/phase2/recon (written by the diagnostic review).

Writes data/diagnostics/phase2/sign_baselines.json.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RECON = HERE / "data" / "diagnostics" / "phase2" / "recon"
PREDS = HERE / "data" / "preds"
OUT = HERE / "data" / "diagnostics" / "phase2" / "sign_baselines.json"
DSN = "host=localhost port=5432 dbname=pmwi user=postgres"
FOLDS = ["jun", "jul", "aug", "sep"]
NET_YES = ("CASE WHEN outcome_idx=0 AND is_buy THEN price*size "
           "WHEN outcome_idx=0 AND NOT is_buy THEN -price*size "
           "WHEN outcome_idx=1 AND is_buy THEN -price*size ELSE price*size END")


def score(y, pred, mask=None):
    """y, pred in {-1,+1}. Accuracy, balanced accuracy, coverage."""
    if mask is None:
        mask = np.ones(len(y), bool)
    y, pred = y[mask], pred[mask]
    acc = float((y == pred).mean())
    rec = [float((pred[y == s] == s).mean()) for s in (1, -1) if (y == s).any()]
    return {"n": int(mask.sum()), "acc": round(acc, 4), "balanced": round(float(np.mean(rec)), 4)}


def main():
    pairs = pd.concat([pd.read_parquet(RECON / f"active_{f}.parquet").assign(fold=f) for f in FOLDS])
    pairs = pairs[pairs["net"].abs() >= 10].reset_index(drop=True)
    pairs["T"] = pd.to_datetime(pairs["T"])
    y = np.sign(pairs["net"].to_numpy()).astype(int)
    print(f"directional active pairs: {len(pairs):,}  YES share {np.mean(y > 0):.3f}")

    mk = pd.concat([pd.read_parquet(PREDS / f"{f}_markets.parquet", columns=["T", "market_id", "net_10_prev_7d"])
                    for f in FOLDS])
    mk["T"] = pd.to_datetime(mk["T"])
    pairs = pairs.merge(mk, on=["T", "market_id"], how="left")

    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='2GB'")
    con.execute("INSTALL postgres; LOAD postgres")
    con.execute(f"ATTACH '{DSN}' AS pg (TYPE postgres, READ_ONLY)")
    wallets = pd.DataFrame({"wallet_id": pairs["wallet_id"].unique().astype("int64")})
    con.register("w", wallets)
    t_max = pairs["T"].max()
    # Per (wallet, market, day) taker net; small enough to keep, and enough to rebuild any T < day+1.
    daily = con.execute(f"""
        SELECT f.wallet_id, f.market_id, date_trunc('day', f.ts AT TIME ZONE 'UTC') AS d,
               sum({NET_YES}) AS net
        FROM pg.fills f JOIN w USING (wallet_id)
        WHERE f.is_taker AND f.ts < TIMESTAMPTZ '{t_max.isoformat()}+00'
        GROUP BY 1, 2, 3
    """).fetch_df()
    daily["d"] = pd.to_datetime(daily["d"])
    print(f"daily wallet-market rows: {len(daily):,}")

    # Sanity: cutoffs fall on midnight UTC, so "day < T" is exactly "ts < T".
    assert (pairs["T"] == pairs["T"].dt.normalize()).all(), "cutoff not at midnight"

    b2 = np.zeros(len(pairs), int)
    b3 = np.zeros(len(pairs), int)
    for T, idx in pairs.groupby("T").groups.items():
        hist = daily[daily["d"] < T].groupby(["wallet_id", "market_id"], as_index=False)["net"].sum()
        hist = hist[hist["net"].abs() >= 10]
        own = hist.set_index(["wallet_id", "market_id"])["net"]
        habit = np.sign(hist["net"]).groupby(hist["wallet_id"]).mean()   # >0: mostly YES positions
        sub = pairs.loc[idx]
        key = pd.MultiIndex.from_arrays([sub["wallet_id"], sub["market_id"]])
        b2[idx] = np.sign(own.reindex(key).fillna(0).to_numpy())
        b3[idx] = np.sign(habit.reindex(sub["wallet_id"]).fillna(0).to_numpy())

    e = np.sign(pairs["e"].to_numpy()).astype(int)
    b0 = -np.ones(len(pairs), int)
    b1 = np.sign(pairs["net_10_prev_7d"].fillna(0).to_numpy()).astype(int)
    b4 = np.where(b2 != 0, b2, np.where(b3 != 0, b3, -1))

    has_b1, has_b2, has_b3 = b1 != 0, b2 != 0, b3 != 0
    res = {
        "pairs": len(pairs), "yes_share": round(float(np.mean(y > 0)), 4),
        "all_pairs": {
            "model_e": score(y, e), "B0_always_no": score(y, b0),
            "B1_market_last_week_fallback_no": score(y, np.where(has_b1, b1, -1)),
            "B3_wallet_habit_fallback_no": score(y, np.where(has_b3, b3, -1)),
            "B4_own_market_else_habit_else_no": score(y, b4),
        },
        "subsets": {
            "market_had_flow_last_week": {"model_e": score(y, e, has_b1), "B1": score(y, b1, has_b1)},
            "wallet_traded_this_market_before": {"model_e": score(y, e, has_b2), "B2": score(y, b2, has_b2)},
            "wallet_has_finance_history": {"model_e": score(y, e, has_b3), "B3": score(y, b3, has_b3)},
            "no_wallet_history": {"model_e": score(y, e, ~has_b3), "B0": score(y, b0, ~has_b3)},
        },
        "per_fold": {f: {"model_e": score(y, e, (pairs["fold"] == f).to_numpy()),
                         "B4": score(y, b4, (pairs["fold"] == f).to_numpy())} for f in FOLDS},
    }
    b3f = np.where(has_b3, b3, -1)
    for f in FOLDS:
        m = (pairs["fold"] == f).to_numpy()
        res["per_fold"][f]["B3"] = score(y, b3f, m)
    # Accuracy gap model - B3, bootstrap resampling whole markets (pairs in one market are not
    # independent: one Fed decision moves thousands of wallets the same way).
    hit = pd.DataFrame({"m": pairs["market_id"].to_numpy(), "d": (e == y).astype(float) - (b3f == y)})
    g = hit.groupby("m")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        boots.append(s["sum"].sum() / s["count"].sum())
    res["gap_model_minus_B3"] = {"point": round(float(hit["d"].mean()), 4),
                                 "ci95_market_clustered": [round(float(np.percentile(boots, q)), 4) for q in (2.5, 97.5)],
                                 "markets": len(g)}
    # Dollar-weighted: does the model win where the money is?
    w = pairs["net"].abs().to_numpy()
    res["dollar_weighted"] = {name: round(float((w * (p == y)).sum() / w.sum()), 4)
                              for name, p in [("model_e", e), ("B0", b0), ("B3", b3f), ("B4", b4)]}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
