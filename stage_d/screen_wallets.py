"""Stage D screen: which active taker wallets have trade starts that can be seen coming 1-5 minutes ahead?

Cheap stand-in for the full per-market grid, split into the two halves of the question:
  WHEN   one row per minute tau (Feb-Apr 2026); label = the wallet starts a trade in ANY market in
         [tau+1m, tau+5m). Features from the wallet's own fills before tau (recency, counts, entry
         counts), the finance-wide taker tape, and the clock. LightGBM trained Feb-Mar, scored on April.
  WHICH  for each April trade start at t, rank the wallet's markets by its own last fill before t-1m;
         hit@k = the start was in one of the k most recent (a never-traded market is a miss).
Upper-bound-ish combined precision = WHEN precision x WHICH hit@1 (not independent; ranking only).

Candidates: >= 80% taker fills, >= 150 trade starts Feb-Apr, <= 50% of starts at <= 5c or >= 95c
(99c sweepers and 1c longshot sprayers are excluded: their timing says nothing about price).
Trade start = taker fill >= $10 whose previous >= $10 taker fill by the wallet in that market is >= 60 min
earlier (same rule as build_grid.py).

    python stage_d/screen_wallets.py
Writes stage_d/data/screen.parquet and prints the ranking.
"""
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
FILLS = (ROOT / "stage_c" / "data" / "fills.parquet").as_posix()
OUT = ROOT / "stage_d" / "data" / "screen.parquet"
T0, T_TRAIN_END, T1 = pd.Timestamp("2026-02-01"), pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-01")
LOOKBACK = pd.Timestamp("2026-01-25")
MIN_USD, GAP_MIN = 10, 60
PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_data_in_leaf=50, lambda_l2=10.0,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4,
              seed=20260928, deterministic=True, force_col_wise=True)
ROUNDS = 200
TOP_SHARES = [0.01, 0.05]      # alert on the top 1% / 5% of minutes (~14 / ~72 calls a day)


def con_():
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='1GB'")
    con.execute("PRAGMA threads=2")
    con.execute(f"PRAGMA temp_directory='{(ROOT / 'stage_d' / 'data' / 'tmp_duckdb').as_posix()}'")
    return con


def candidates(con):
    con.execute(f"""CREATE TEMP TABLE f AS SELECT wallet_id, market_id, ts, is_taker, price, price*size AS usd
        FROM '{FILLS}' WHERE ts >= TIMESTAMP '{LOOKBACK}' AND ts < TIMESTAMP '{T1}'""")
    con.execute(f"""CREATE TEMP TABLE st AS
        WITH t AS (SELECT wallet_id, market_id, ts, price,
                          lag(ts) OVER (PARTITION BY wallet_id, market_id ORDER BY ts) AS prev
                   FROM f WHERE is_taker AND usd >= {MIN_USD})
        SELECT wallet_id, market_id, ts, price FROM t
        WHERE (prev IS NULL OR ts - prev >= INTERVAL {GAP_MIN} MINUTE) AND ts >= TIMESTAMP '{T0}'""")
    return con.execute("""
        WITH a AS (SELECT wallet_id, count(*) n_fills, avg(is_taker::INT) taker_share, sum(usd) usd
                   FROM f WHERE ts >= TIMESTAMP '2026-02-01' GROUP BY 1),
             b AS (SELECT wallet_id, count(*) n_starts, count(DISTINCT market_id) n_mkts,
                          avg((price <= 0.05 OR price >= 0.95)::INT) extreme_share,
                          count(DISTINCT ts::DATE) n_days,
                          sum((ts >= TIMESTAMP '2026-04-01')::INT) n_starts_apr
                   FROM st GROUP BY 1)
        SELECT * FROM a JOIN b USING (wallet_id)
        WHERE taker_share >= 0.8 AND n_starts >= 150 AND extreme_share <= 0.5 AND n_starts_apr >= 30
        ORDER BY n_starts DESC""").fetchdf()


def minute_counts(ts_min, grid):
    """number of events at or before each grid minute (ts in integer minutes, sorted)."""
    return np.searchsorted(ts_min, grid, side="left")


def when_features(fill_min, start_min, grid, tape_cum, grid0):
    X = {}
    # fills strictly before tau: searchsorted left on tau gives count(ts < tau); fill_min are floor minutes,
    # so a fill at 10:04:30 has minute 10:04 and counts as "before" tau 10:05 only
    cf = np.searchsorted(fill_min, grid, side="left")
    cs = np.searchsorted(start_min, grid, side="left")
    last_f = np.where(cf > 0, fill_min[np.maximum(cf - 1, 0)], np.nan)
    last_s = np.where(cs > 0, start_min[np.maximum(cs - 1, 0)], np.nan)
    X["min_since_fill"] = grid - last_f
    X["min_since_start"] = grid - last_s
    for w in (5, 15, 60, 240, 1440):
        X[f"fills_{w}"] = cf - np.searchsorted(fill_min, grid - w, side="left")
    for w in (60, 240, 1440, 10080):
        X[f"starts_{w}"] = cs - np.searchsorted(start_min, grid - w, side="left")
    i = grid - grid0
    for w in (5, 60):
        X[f"tape_usd_{w}"] = tape_cum[i] - tape_cum[np.maximum(i - w, 0)]
    t = pd.to_datetime(grid * 60, unit="s")
    et = t.tz_localize("UTC").tz_convert("America/New_York")
    X["hour_et"], X["dow"], X["minute_of_hour"] = et.hour.values, et.dayofweek.values, et.minute.values
    return pd.DataFrame(X)


def main():
    con = con_()
    cand = candidates(con)
    print(f"{len(cand)} candidate wallets")
    grid0 = int(T0.value // 60e9)
    grid = np.arange(grid0, int(T1.value // 60e9), dtype=np.int64)
    tape = con.execute(f"""SELECT (epoch(ts)::BIGINT // 60) m, sum(usd) u FROM f
        WHERE is_taker AND ts >= TIMESTAMP '{T0}' GROUP BY 1""").fetchdf()
    tape_arr = np.zeros(len(grid) + 1)
    k = tape.m.values - grid0
    ok = (k >= 0) & (k < len(grid))
    np.add.at(tape_arr, k[ok] + 1, tape.u.values[ok])      # usd traded in minute m counts from tau = m+1
    tape_cum = np.cumsum(tape_arr)[:-1]
    ntr = int((T_TRAIN_END - T0).total_seconds() // 60)
    rows = []
    for W in cand.wallet_id:
        fills = con.execute(f"SELECT epoch(ts) s, market_id FROM f WHERE wallet_id={W} ORDER BY ts").fetchnumpy()
        st = con.execute(f"SELECT epoch(ts) s, market_id FROM st WHERE wallet_id={W} ORDER BY ts").fetchnumpy()
        fill_min = (fills["s"] // 60).astype(np.int64)
        start_sec = st["s"].astype(float)
        start_min = (start_sec // 60).astype(np.int64)
        X = when_features(fill_min, start_min, grid, tape_cum, grid0)
        # label: a start in [tau+1m, tau+5m) using exact seconds
        tsec = grid * 60.0
        y = (np.searchsorted(start_sec, tsec + 300, side="left") - np.searchsorted(start_sec, tsec + 60, side="left")) > 0
        tr, va = slice(0, ntr), slice(ntr, None)
        m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr].astype(int)), num_boost_round=ROUNDS)
        s = m.predict(X.iloc[va], num_threads=4)
        yv = y[va]
        r = {"wallet_id": W, "base_rate_when": yv.mean(), "ap_when": average_precision_score(yv, s)}
        r["lift_when"] = r["ap_when"] / r["base_rate_when"]
        order = np.argsort(-s, kind="stable")
        apr_starts = start_sec[start_sec >= T_TRAIN_END.value / 1e9]
        for q in TOP_SHARES:
            top = order[: int(q * len(s))]
            r[f"prec_when_top{q:g}"] = yv[top].mean()
            # starts caught: a flagged minute tau with the start in [tau+1m, tau+5m)
            fl = np.sort(tsec[va][top])
            lo = np.searchsorted(fl, apr_starts - 300, side="right")
            hi = np.searchsorted(fl, apr_starts - 60, side="right")
            r[f"recall_when_top{q:g}"] = float(((hi - lo) > 0).mean())
        # WHICH: rank the wallet's markets by its own last fill before t - 1m
        fs, fm = fills["s"].astype(float), fills["market_id"]
        hits = {1: 0, 3: 0, 10: 0}
        new = 0
        n_apr = 0
        for t, mk in zip(st["s"], st["market_id"]):
            if t < T_TRAIN_END.value / 1e9:
                continue
            n_apr += 1
            j = np.searchsorted(fs, t - 60, side="left")
            if j == 0:
                new += 1
                continue
            last = pd.Series(fs[:j], index=fm[:j]).groupby(level=0).max().sort_values(ascending=False)
            if mk not in last.index:
                new += 1
                continue
            rank = int(np.where(last.index.values == mk)[0][0]) + 1
            for kk in hits:
                hits[kk] += rank <= kk
        for kk, v in hits.items():
            r[f"which_hit{kk}"] = v / max(n_apr, 1)
        r["which_new_market_share"] = new / max(n_apr, 1)
        r["combined_top0.01"] = r["prec_when_top0.01"] * r["which_hit1"]
        rows.append(r)
        print(f"{W}: when AP lift {r['lift_when']:.1f}, prec@1% {r['prec_when_top0.01']:.3f} "
              f"(recall {r['recall_when_top0.01']:.3f}), which hit@1 {r['which_hit1']:.2f}, "
              f"new-market {r['which_new_market_share']:.2f}", flush=True)
    res = cand.merge(pd.DataFrame(rows), on="wallet_id").sort_values("combined_top0.01", ascending=False)
    res.to_parquet(OUT, index=False)
    pd.set_option("display.width", 250)
    print(res[["wallet_id", "n_starts", "n_starts_apr", "n_mkts", "taker_share", "extreme_share", "base_rate_when",
               "lift_when", "prec_when_top0.01", "recall_when_top0.01", "prec_when_top0.05", "which_hit1",
               "which_hit3", "which_new_market_share", "combined_top0.01"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
