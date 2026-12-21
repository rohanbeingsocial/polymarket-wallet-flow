"""Market-level panel for the phase-2 flow evaluation: one row per (cutoff T, market open at T).

Targets are ALL wallets' taker flow -- the realised consensus the board shows -- thresholded the
same way as the pair labels: a (wallet, market) pair counts only if its taker gross in the window
is >= $10, and the sub-$10 remainder is its own column so it is reported, not silently dropped
(reports/phase2_prereg.md SS2). The same sums over the week and the day before T feed the "last
week's flow continues" baseline (R0) and the market-only model (M). Market features at T are
copied from the corpus rows (corpus.py computes them once per market, identical on every row of
that market); an open market with no corpus row gets NULLs and has_corpus_rows = false. The
candidate-population target (net_cand_10_7d) and candidate count come from the corpus too.

    python market_panel.py        # every cutoff with a corpus file -> data/market_panel.parquet
"""
import time
from datetime import datetime, timedelta

import corpus
from corpus import ACTIVE_USD, CORPUS_DIR, DATA, NET_YES

OUT = DATA / "market_panel.parquet"
MKT_COLS = ["mkt_last_price", "mkt_price_chg_24h", "mkt_price_chg_7d", "mkt_taker_usd_24h", "mkt_taker_usd_7d",
            "mkt_traders_7d", "mkt_days_since_start", "mkt_days_to_end", "mkt_markets_in_event",
            "mkt_neg_risk", "mkt_fee_rate", "mkt_primary_tag", "mkt_fed_dir"]


def ts(dt):
    return f"TIMESTAMP '{dt.isoformat(sep=' ')}'"


def panel_for(con, t_date, corpus_path):
    T = datetime(t_date.year, t_date.month, t_date.day)
    corpus.create_open_markets(con, T)
    # Forward windows (T, T+h] are targets; prev windows (T-h, T] are features known at T.
    windows = {"7d": (T, T + timedelta(days=7)), "24h": (T, T + timedelta(hours=24)),
               "prev_7d": (T - timedelta(days=7), T), "prev_24h": (T - timedelta(hours=24), T)}
    sums = ",\n".join(
        f"sum(f.price*f.size) FILTER (WHERE f.ts > {ts(a)} AND f.ts <= {ts(b)}) AS g_{k}, "
        f"sum({NET_YES}) FILTER (WHERE f.ts > {ts(a)} AND f.ts <= {ts(b)}) AS n_{k}"
        for k, (a, b) in windows.items())
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pair_w AS
        SELECT f.wallet_id, f.market_id, {sums}
        FROM fills f
        WHERE f.is_taker AND f.ts > {ts(T - timedelta(days=7))} AND f.ts <= {ts(T + timedelta(days=7))}
          AND f.market_id IN (SELECT market_id FROM open_markets)
        GROUP BY f.wallet_id, f.market_id
    """)
    aggs = ",\n".join(
        f"coalesce(sum(n_{k}) FILTER (WHERE g_{k} >= {ACTIVE_USD}), 0) AS net_10_{k}, "
        f"coalesce(sum(g_{k}) FILTER (WHERE g_{k} >= {ACTIVE_USD}), 0) AS gross_10_{k}, "
        f"coalesce(sum(g_{k}) FILTER (WHERE g_{k} < {ACTIVE_USD}), 0) AS sub10_gross_{k}, "
        f"count(*) FILTER (WHERE g_{k} >= {ACTIVE_USD}) AS active_pairs_{k}"
        for k in windows)
    con.execute(f"CREATE OR REPLACE TEMP TABLE mkt_flow AS SELECT market_id, {aggs} FROM pair_w GROUP BY market_id")

    feats = ", ".join(f"any_value({c}) AS {c}" for c in MKT_COLS)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE mkt_corpus AS
        SELECT market_id, {feats},
               count(*) FILTER (WHERE NOT c_random) AS n_cand_pairs,
               coalesce(sum(taker_net_yes_usd_7d) FILTER (WHERE NOT c_random AND active_taker_7d), 0) AS net_cand_10_7d,
               coalesce(sum(taker_gross_usd_7d) FILTER (WHERE NOT c_random AND active_taker_7d), 0) AS gross_cand_10_7d,
               coalesce(sum(taker_net_yes_usd_24h) FILTER (WHERE NOT c_random AND active_taker_24h), 0) AS net_cand_10_24h
        FROM read_parquet('{corpus_path.as_posix()}') GROUP BY market_id
    """)
    flow_cols = [f"{p}_{k}" for k in windows for p in ("net_10", "gross_10", "sub10_gross", "active_pairs")]
    return f"""
        SELECT DATE '{t_date.isoformat()}' AS T, om.market_id, om.event_key, om.primary_tag,
               {", ".join(f"coalesce(fl.{c}, 0) AS {c}" for c in flow_cols)},
               {", ".join(f"mc.{c}" for c in MKT_COLS)},
               coalesce(mc.n_cand_pairs, 0) AS n_cand_pairs, coalesce(mc.net_cand_10_7d, 0) AS net_cand_10_7d,
               coalesce(mc.gross_cand_10_7d, 0) AS gross_cand_10_7d, coalesce(mc.net_cand_10_24h, 0) AS net_cand_10_24h,
               (mc.market_id IS NOT NULL) AS has_corpus_rows
        FROM open_markets om
        LEFT JOIN mkt_flow fl ON fl.market_id = om.market_id
        LEFT JOIN mkt_corpus mc ON mc.market_id = om.market_id
    """


def main():
    t0 = time.time()
    con = corpus.connect()
    done = []
    for t_date in corpus.cutoffs():
        path = CORPUS_DIR / f"T={t_date.isoformat()}.parquet"
        if not path.exists():
            print(f"skip {t_date}: no corpus file")
            continue
        select = panel_for(con, t_date, path)
        if not done:
            con.execute(f"CREATE OR REPLACE TABLE panel AS {select}")
        else:
            con.execute(f"INSERT INTO panel {select}")
        done.append(t_date)
        n, nc, net, sub = con.execute(f"""
            SELECT count(*), count(*) FILTER (WHERE has_corpus_rows), sum(abs(net_10_7d)), sum(sub10_gross_7d)
            FROM panel WHERE T = DATE '{t_date.isoformat()}'
        """).fetchone()
        print(f"{t_date}: {n:,} open markets ({n - nc} without corpus rows), sum|net_10_7d| ${net:,.0f}, "
              f"sub-$10 taker $ {sub:,.0f}", flush=True)
    con.execute(f"COPY panel TO '{OUT.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    print(f"wrote {OUT} ({len(done)} cutoffs) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
