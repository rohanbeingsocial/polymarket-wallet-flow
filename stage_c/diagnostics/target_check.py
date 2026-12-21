"""SS1.4: horizon and threshold consistency between the corpus pair labels and the market-panel
targets, recomputed from the raw fill export for every test cutoff.

For each test cutoff T (markets = the panel's open markets at T):
  * all-wallet target: taker fills with T < ts <= T+7d, per (wallet, market) gross and signed YES $,
    summed over pairs with gross >= $10  ->  must equal market_panel.net_10_7d;
  * candidate target: the same per-pair recomputation joined to the corpus's candidate pairs
    (NOT c_random), summed over active ones  ->  must equal net_cand_10_7d;
  * pair level: the corpus's taker_net_yes_usd_7d / taker_gross_usd_7d / active_taker_7d vs the
    recomputation, for every candidate pair.
Read-only; DuckDB at the diagnostic limits.

    python diagnostics/target_check.py      (from stage_c/)
"""
from datetime import datetime, timedelta

from common import DATA, Resources, connect, sha256, versions, write_json
import corpus  # noqa: E402  (common puts stage_c on sys.path)

PANEL = DATA / "market_panel.parquet"
FILLS = DATA / "fills.parquet"
TEST_CUTOFFS = [c for c in corpus.cutoffs() if c.isoformat() >= "2026-06-01"]
res = Resources()


def ts(dt):
    return f"TIMESTAMP '{dt.isoformat(sep=' ')}'"


def main():
    con = connect()
    rows = []
    for c in TEST_CUTOFFS:
        T = datetime(c.year, c.month, c.day)
        corp = (corpus.CORPUS_DIR / f"T={c.isoformat()}.parquet").as_posix()
        con.execute(f"""CREATE OR REPLACE TEMP TABLE pw AS
            SELECT f.wallet_id, f.market_id, sum(f.price*f.size) AS g,
                   sum({corpus.NET_YES}) AS n
            FROM read_parquet('{FILLS.as_posix()}') f
            WHERE f.is_taker AND f.ts > {ts(T)} AND f.ts <= {ts(T + timedelta(days=7))}
              AND f.market_id IN (SELECT market_id FROM read_parquet('{PANEL.as_posix()}') WHERE T = DATE '{c}')
            GROUP BY f.wallet_id, f.market_id""")
        mk = con.execute(f"""
            WITH rec AS (SELECT market_id, sum(n) FILTER (WHERE g >= {corpus.ACTIVE_USD}) AS net_all FROM pw GROUP BY market_id),
                 cand AS (SELECT c.market_id, sum(pw.n) FILTER (WHERE pw.g >= {corpus.ACTIVE_USD}) AS net_cand
                          FROM read_parquet('{corp}') c JOIN pw ON pw.wallet_id = c.wallet_id AND pw.market_id = c.market_id
                          WHERE NOT c.c_random GROUP BY c.market_id)
            SELECT count(*) AS markets,
                   max(abs(coalesce(rec.net_all, 0) - p.net_10_7d)) AS max_abs_all,
                   count(*) FILTER (WHERE abs(coalesce(rec.net_all, 0) - p.net_10_7d) > 0.01) AS mismatched_all,
                   max(abs(coalesce(cand.net_cand, 0) - p.net_cand_10_7d)) AS max_abs_cand,
                   count(*) FILTER (WHERE abs(coalesce(cand.net_cand, 0) - p.net_cand_10_7d) > 0.01) AS mismatched_cand
            FROM read_parquet('{PANEL.as_posix()}') p
            LEFT JOIN rec ON rec.market_id = p.market_id LEFT JOIN cand ON cand.market_id = p.market_id
            WHERE p.T = DATE '{c}'""").fetchone()
        pr = con.execute(f"""
            SELECT count(*) AS cand_pairs,
                   count(*) FILTER (WHERE abs(coalesce(pw.n, 0) - c.taker_net_yes_usd_7d) > 1e-6) AS net_mismatch,
                   count(*) FILTER (WHERE abs(coalesce(pw.g, 0) - c.taker_gross_usd_7d) > 1e-6) AS gross_mismatch,
                   count(*) FILTER (WHERE (coalesce(pw.g, 0) >= {corpus.ACTIVE_USD}) != c.active_taker_7d) AS active_mismatch,
                   count(*) FILTER (WHERE c.active_taker_7d) AS active
            FROM read_parquet('{corp}') c LEFT JOIN pw ON pw.wallet_id = c.wallet_id AND pw.market_id = c.market_id
            WHERE NOT c.c_random""").fetchone()
        r = {"T": c.isoformat(), "markets": mk[0], "max_abs_all_wallet_diff": mk[1], "markets_mismatched_all": mk[2],
             "max_abs_candidate_diff": mk[3], "markets_mismatched_candidate": mk[4], "candidate_pairs": pr[0],
             "pair_net_mismatch": pr[1], "pair_gross_mismatch": pr[2], "pair_active_mismatch": pr[3], "active_pairs": pr[4]}
        rows.append(r)
        res.tick()
        print(r, flush=True)
    ok = all(r["markets_mismatched_all"] == 0 and r["markets_mismatched_candidate"] == 0 and r["pair_net_mismatch"] == 0
             and r["pair_active_mismatch"] == 0 for r in rows)
    write_json("target_check.json", {
        "what": "SS1.4 targets recomputed from fills.parquet vs market_panel and corpus labels (7d window (T, T+7d], taker, >= $10 gross per pair)",
        "all_consistent": ok, "per_cutoff": rows,
        "inputs_sha256": {"market_panel.parquet": sha256(PANEL), "fills.parquet": sha256(FILLS)},
        "duckdb": {"memory_limit": con.execute("SELECT current_setting('memory_limit')").fetchone()[0],
                   "threads": con.execute("SELECT current_setting('threads')").fetchone()[0]},
        "versions": versions(), "resources": res.record()})
    print("ALL CONSISTENT" if ok else "MISMATCHES FOUND", res.record())


if __name__ == "__main__":
    main()
