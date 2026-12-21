"""Stage D, step 1: a minute-level grid for ONE wallet's trade starts, predicted 1-5 minutes ahead.

Question: at minute boundary tau, using only fills before tau, will wallet W start a new taker trade
in market m between tau + 1 min and tau + 5 min?

Definitions
  entry      a taker fill by W worth >= $10 in market m whose previous >= $10 taker fill by W in m is
             at least 60 min earlier (or there is none). Buys and sells both count; the side is kept.
  universe   markets of events W traded before tau (95% of 2143's entries are in such events).
  grid rows  (m, tau), tau on minute boundaries, with
               - m in the universe at tau and start_at <= tau < end_at,
               - at least one taker fill in m in [tau - 120 min, tau)  ("live" market),
               - W's last >= $10 taker fill in m NOT in (tau - 55 min, tau): such a row cannot be
                 followed by an entry within 5 min, by the definition of an entry.
  label      y = 1 if an entry by W in m has ts in [tau + 1 min, tau + 5 min).
Entries outside the grid (quiet markets, first trades in new events) are kept in entries.parquet and
count as misses in the evaluation.

Every feature uses fills strictly before tau (ASOF joins on bar minute < tau / fill ts < tau).

    python stage_d/build_grid.py --wallet 2143 --months 2026-02 2026-03 2026-04 2026-05
"""
import argparse
import os
import time
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILLS = (ROOT / "stage_c" / "data" / "fills.parquet").as_posix()
MARKETS = (ROOT / "stage_c" / "data" / "markets.parquet").as_posix()
OUT = ROOT / "stage_d" / "data"
LIVE_MIN = 120
GAP_MIN = 60
MIN_USD = 10.0
LOOKBACK_DAYS = 2


def connect():
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{os.environ.get('STAGE_D_DUCKDB_MEM', '1GB')}'")
    con.execute(f"PRAGMA threads={int(os.environ.get('STAGE_D_DUCKDB_THREADS', '2'))}")
    tmp = OUT / "tmp_duckdb"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def base_tables(con, W, t0):
    """Universe, bars and the wallet's own sequences, from t0 - LOOKBACK_DAYS on."""
    lb = f"TIMESTAMP '{t0}' - INTERVAL {LOOKBACK_DAYS} DAY"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE wf AS
        SELECT f.market_id, m.event_slug, f.ts, f.is_taker, f.is_buy, f.outcome_idx, f.price, f.size,
               f.price * f.size AS usd,
               CASE WHEN f.outcome_idx = 0 THEN f.price ELSE 1 - f.price END AS yes_px,
               CASE WHEN (f.is_buy AND f.outcome_idx = 0) OR (NOT f.is_buy AND f.outcome_idx = 1) THEN 1 ELSE -1 END AS sgn
        FROM '{FILLS}' f JOIN '{MARKETS}' m ON m.id = f.market_id WHERE f.wallet_id = {W}""")
    con.execute("""CREATE OR REPLACE TEMP TABLE evfirst AS SELECT event_slug, min(ts) AS first_ts FROM wf GROUP BY 1""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE um AS
        SELECT m.id AS market_id, m.event_slug, m.start_at, m.end_at, m.neg_risk::INT AS neg_risk, e.first_ts
        FROM '{MARKETS}' m JOIN evfirst e USING (event_slug) WHERE m.end_at >= {lb}""")
    # every taker fill in universe markets (all wallets, W included: its fills are public too)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE tf AS
        SELECT f.market_id, u.event_slug, f.ts, f.price * f.size AS usd,
               CASE WHEN f.outcome_idx = 0 THEN f.price ELSE 1 - f.price END AS yes_px,
               CASE WHEN (f.is_buy AND f.outcome_idx = 0) OR (NOT f.is_buy AND f.outcome_idx = 1) THEN 1 ELSE -1 END
                 * f.price * f.size AS net_yes
        FROM '{FILLS}' f JOIN um u USING (market_id) WHERE f.is_taker AND f.ts >= {lb}""")
    con.execute("""CREATE OR REPLACE TEMP TABLE mb AS
        SELECT *, sum(n) OVER w AS cn, sum(usd) OVER w AS cu, sum(net) OVER w AS cnet FROM (
          SELECT market_id, date_trunc('minute', ts) AS mi, count(*) AS n, sum(usd) AS usd, sum(net_yes) AS net,
                 arg_max(yes_px, ts) AS px, max(usd) AS maxusd
          FROM tf GROUP BY 1, 2)
        WINDOW w AS (PARTITION BY market_id ORDER BY mi ROWS UNBOUNDED PRECEDING)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE eb AS
        SELECT *, sum(n) OVER w AS cn, sum(usd) OVER w AS cu, sum(nm) OVER w AS cnm FROM (
          SELECT event_slug, date_trunc('minute', ts) AS mi, count(*) AS n, sum(usd) AS usd,
                 count(DISTINCT market_id) AS nm
          FROM tf GROUP BY 1, 2)
        WINDOW w AS (PARTITION BY event_slug ORDER BY mi ROWS UNBOUNDED PRECEDING)""")
    # W's >= $10 taker fills, entry flag, and running counts (any market / per market / per event)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE went AS
        SELECT *, (prev IS NULL OR ts - prev >= INTERVAL {GAP_MIN} MINUTE)::INT AS is_entry FROM (
          SELECT market_id, event_slug, ts, is_buy, outcome_idx, price, usd, yes_px, sgn,
                 lag(ts) OVER (PARTITION BY market_id ORDER BY ts) AS prev
          FROM wf WHERE is_taker AND usd >= {MIN_USD})""")
    con.execute("""CREATE OR REPLACE TEMP TABLE wseq AS
        SELECT ts, count(*) OVER w AS cfill, sum(is_entry) OVER w AS cent FROM went
        WINDOW w AS (ORDER BY ts ROWS UNBOUNDED PRECEDING)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE wmk AS
        SELECT market_id, ts, sum(is_entry) OVER w AS cent FROM went
        WINDOW w AS (PARTITION BY market_id ORDER BY ts ROWS UNBOUNDED PRECEDING)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE wev AS
        SELECT event_slug, ts, sum(is_entry) OVER w AS cent FROM went
        WINDOW w AS (PARTITION BY event_slug ORDER BY ts ROWS UNBOUNDED PRECEDING)""")
    # position and last traded price per market from ALL of W's fills (maker too), in YES-equivalent shares
    con.execute("""CREATE OR REPLACE TEMP TABLE wpos AS
        SELECT market_id, ts, yes_px, sgn, sum(sgn * size) OVER w AS pos, sum(usd) OVER w AS cusd FROM wf
        WINDOW w AS (PARTITION BY market_id ORDER BY ts ROWS UNBOUNDED PRECEDING)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE ent AS SELECT market_id, ts, is_buy, outcome_idx, price, usd, sgn
        FROM went WHERE is_entry = 1""")


def build_month(con, month):
    m0 = pd.Timestamp(month + "-01")
    m1 = m0 + pd.offsets.MonthBegin(1)
    a, b = f"TIMESTAMP '{m0}'", f"TIMESTAMP '{m1}'"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE g0 AS
        WITH bm AS (SELECT market_id, mi, lead(mi) OVER (PARTITION BY market_id ORDER BY mi) AS nx FROM mb),
        s AS (SELECT market_id, unnest(generate_series(mi + INTERVAL 1 MINUTE,
                        least(mi + INTERVAL {LIVE_MIN} MINUTE, coalesce(nx, mi + INTERVAL {LIVE_MIN} MINUTE)),
                        INTERVAL 1 MINUTE)) AS tau
              FROM bm WHERE mi >= {a} - INTERVAL {LIVE_MIN} MINUTE AND mi < {b})
        SELECT s.market_id, u.event_slug, s.tau, u.start_at, u.end_at, u.neg_risk,
               s.tau + INTERVAL 1 MINUTE AS tau1,
               s.tau - INTERVAL 5 MINUTE AS t5, s.tau - INTERVAL 15 MINUTE AS t15,
               s.tau - INTERVAL 60 MINUTE AS t60, s.tau - INTERVAL 1440 MINUTE AS t1440
        FROM s JOIN um u USING (market_id)
        WHERE s.tau >= {a} AND s.tau < {b} AND s.tau > u.first_ts AND s.tau >= u.start_at AND s.tau < u.end_at""")
    n0 = con.execute("SELECT count(*) FROM g0").fetchone()[0]
    con.execute("""CREATE OR REPLACE TEMP TABLE g AS
        SELECT g0.*,
          m0.px AS px, m0.mi AS last_mi, m0.usd AS last_bar_usd, m0.maxusd AS last_bar_maxusd,
          m0.cn AS cn0, m0.cu AS cu0, m0.cnet AS cnet0,
          m5.px AS px5, m5.cn AS cn5, m5.cu AS cu5, m5.cnet AS cnet5,
          m15.px AS px15, m15.cn AS cn15, m15.cu AS cu15,
          m60.px AS px60, m60.cn AS cn60, m60.cu AS cu60, m60.cnet AS cnet60,
          m1440.px AS px1440, m1440.cn AS cn1440, m1440.cu AS cu1440,
          e0.mi AS ev_last_mi, e0.cn AS ecn0, e0.cu AS ecu0, e0.cnm AS ecnm0,
          e5.cn AS ecn5, e5.cu AS ecu5, e5.cnm AS ecnm5, e60.cn AS ecn60, e60.cu AS ecu60,
          ws0.ts AS w_last_ts, ws0.cfill AS wcf0, ws0.cent AS wce0, ws60.cfill AS wcf60, ws60.cent AS wce60,
          ws1440.cent AS wce1440,
          wm0.ts AS wm_last_ts, wm0.cent AS wmce0,
          we0.ts AS we_last_ts, we0.cent AS wece0, we1440.cent AS wece1440,
          wp.yes_px AS wm_last_px, wp.sgn AS wm_last_sgn, wp.pos AS wm_pos, wp.cusd AS wm_cusd,
          nx.ts AS next_entry_ts, nx.is_buy AS next_is_buy, nx.outcome_idx AS next_outcome, nx.sgn AS next_sgn,
          nx.usd AS next_usd
        FROM g0
        ASOF LEFT JOIN mb m0 ON g0.market_id = m0.market_id AND g0.tau > m0.mi
        ASOF LEFT JOIN mb m5 ON g0.market_id = m5.market_id AND g0.t5 > m5.mi
        ASOF LEFT JOIN mb m15 ON g0.market_id = m15.market_id AND g0.t15 > m15.mi
        ASOF LEFT JOIN mb m60 ON g0.market_id = m60.market_id AND g0.t60 > m60.mi
        ASOF LEFT JOIN mb m1440 ON g0.market_id = m1440.market_id AND g0.t1440 > m1440.mi
        ASOF LEFT JOIN eb e0 ON g0.event_slug = e0.event_slug AND g0.tau > e0.mi
        ASOF LEFT JOIN eb e5 ON g0.event_slug = e5.event_slug AND g0.t5 > e5.mi
        ASOF LEFT JOIN eb e60 ON g0.event_slug = e60.event_slug AND g0.t60 > e60.mi
        ASOF LEFT JOIN wseq ws0 ON g0.tau > ws0.ts
        ASOF LEFT JOIN wseq ws60 ON g0.t60 > ws60.ts
        ASOF LEFT JOIN wseq ws1440 ON g0.t1440 > ws1440.ts
        ASOF LEFT JOIN wmk wm0 ON g0.market_id = wm0.market_id AND g0.tau > wm0.ts
        ASOF LEFT JOIN wev we0 ON g0.event_slug = we0.event_slug AND g0.tau > we0.ts
        ASOF LEFT JOIN wev we1440 ON g0.event_slug = we1440.event_slug AND g0.t1440 > we1440.ts
        ASOF LEFT JOIN wpos wp ON g0.market_id = wp.market_id AND g0.tau > wp.ts
        ASOF LEFT JOIN ent nx ON g0.market_id = nx.market_id AND g0.tau1 <= nx.ts""")
    # exclusion: W's last >= $10 taker fill in m within (tau - 55 min, tau) -> no entry possible within 5 min
    df = con.execute(f"""
        SELECT market_id, event_slug, tau,
          (next_entry_ts IS NOT NULL AND next_entry_ts < tau + INTERVAL 5 MINUTE)::INT AS y,
          CASE WHEN next_entry_ts < tau + INTERVAL 5 MINUTE THEN next_entry_ts END AS entry_ts,
          CASE WHEN next_entry_ts < tau + INTERVAL 5 MINUTE THEN next_sgn END AS entry_sgn,
          CASE WHEN next_entry_ts < tau + INTERVAL 5 MINUTE THEN next_is_buy::INT END AS entry_is_buy,
          CASE WHEN next_entry_ts < tau + INTERVAL 5 MINUTE THEN next_usd END AS entry_usd,
          -- market
          px, px - px5 AS px_chg_5, px - px15 AS px_chg_15, px - px60 AS px_chg_60, px - px1440 AS px_chg_1440,
          abs(px - 0.5) AS px_dist_mid,
          cn0 - coalesce(cn5, 0) AS n_5, cn0 - coalesce(cn15, 0) AS n_15, cn0 - coalesce(cn60, 0) AS n_60,
          cn0 - coalesce(cn1440, 0) AS n_1440,
          cu0 - coalesce(cu5, 0) AS usd_5, cu0 - coalesce(cu15, 0) AS usd_15, cu0 - coalesce(cu60, 0) AS usd_60,
          cu0 - coalesce(cu1440, 0) AS usd_1440,
          cnet0 - coalesce(cnet5, 0) AS net_5, cnet0 - coalesce(cnet60, 0) AS net_60,
          epoch(tau - last_mi) / 60 - 1 AS min_since_mkt_fill, last_bar_usd, last_bar_maxusd,
          epoch(end_at - tau) / 3600 AS h_to_end, epoch(tau - start_at) / 3600 AS h_since_start, neg_risk,
          -- event
          ecn0 - coalesce(ecn5, 0) AS ev_n_5, ecu0 - coalesce(ecu5, 0) AS ev_usd_5,
          ecn0 - coalesce(ecn60, 0) AS ev_n_60, ecu0 - coalesce(ecu60, 0) AS ev_usd_60,
          ecnm0 - coalesce(ecnm5, 0) AS ev_mkt_minutes_5, epoch(tau - ev_last_mi) / 60 - 1 AS min_since_ev_fill,
          -- wallet, any market
          epoch(tau - w_last_ts) / 60 AS w_min_since_fill, wcf0 - coalesce(wcf60, 0) AS w_fills_60,
          wce0 - coalesce(wce60, 0) AS w_entries_60, wce0 - coalesce(wce1440, 0) AS w_entries_1440,
          -- wallet, this event / this market
          epoch(tau - we_last_ts) / 60 AS w_ev_min_since, wece0 - coalesce(wece1440, 0) AS w_ev_entries_1440,
          wece0 AS w_ev_entries_total,
          epoch(tau - wm_last_ts) / 60 AS w_m_min_since, coalesce(wmce0, 0) AS w_m_entries_total,
          wm_pos AS w_m_pos, wm_cusd AS w_m_usd_total, wm_last_px AS w_m_last_px, px - wm_last_px AS px_minus_w_last,
          wm_last_sgn AS w_m_last_sgn,
          -- time
          hour(tau) AS hour, dayofweek(tau) AS dow, minute(tau) AS minute_of_hour
        FROM g
        WHERE wm_last_ts IS NULL OR wm_last_ts <= tau - INTERVAL 55 MINUTE""").fetchdf()
    return n0, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wallet", type=int, required=True)
    ap.add_argument("--months", nargs="+", required=True)
    args = ap.parse_args()
    W = args.wallet
    out = OUT / f"w{W}"
    out.mkdir(parents=True, exist_ok=True)
    con = connect()
    t = time.time()
    base_tables(con, W, pd.Timestamp(min(args.months) + "-01"))
    # every entry of W, all time, for recall denominators (grid membership is decided at evaluation)
    con.execute(f"COPY (SELECT e.*, u.event_slug, u.first_ts FROM ent e LEFT JOIN um u USING (market_id) ORDER BY ts) "
                f"TO '{(out / 'entries.parquet').as_posix()}' (FORMAT PARQUET)")
    print(f"base tables {time.time() - t:.0f}s", flush=True)
    for month in args.months:
        t = time.time()
        n0, df = build_month(con, month)
        for c in df.columns:
            if df[c].dtype == "float64":
                df[c] = df[c].astype("float32")
        df.to_parquet(out / f"grid_{month}.parquet", index=False)
        print(f"{month}: {n0:,} live rows, {len(df):,} after exclusion, {int(df.y.sum()):,} positive rows, "
              f"{df.entry_ts.nunique():,} entries on grid, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
