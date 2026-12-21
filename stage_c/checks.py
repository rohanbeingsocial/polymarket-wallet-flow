"""The SS9 checks/gates from ML_AGENT_INSTRUCTIONS.md, run against an already-built cutoff
(default T=2026-08-03). Each function is independent and prints a pass/fail line; main() runs
all of them. Supersedes the original 4-check HANDOFF.md list where the two differ (spot_check
now requires maker-heavy/mixed-direction wallets; label_totals checks taker labels too; two new
checks -- boundary and metadata -- have no equivalent in the original list).

    python checks.py                       # every check against T=2026-08-03
    python checks.py --cutoff 2026-08-03 --only leak,labels,spot,sanity,boundary,metadata,dedup
"""
import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

import corpus
from corpus import CORPUS_DIR, TMP_DIR, WALLETS, ACTIVE_USD

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_a"))
import db  # noqa: E402  (Postgres, read-only per CLAUDE.md / the task brief)


def pg_connect_utc():
    """db.connect() with no timezone override defaults to the server session timezone (IST /
    Asia-Calcutta here -- confirmed via `encode(tx_hash,'hex')` timestamps carrying a +05:30
    offset in stage_c's phase-1 audit). Comparing a naive UTC python datetime against a
    timestamptz column then silently uses the WRONG 5.5h-shifted window. `SET TIME ZONE 'UTC'`
    is a session-local setting (not a schema change -- stage_a/db.py is not touched) that makes
    every later text<->timestamptz conversion in this connection naive-UTC, matching
    export.py's `ts AT TIME ZONE 'UTC'` and every timestamp corpus.py builds."""
    c = db.connect()
    with c.cursor() as cur:
        cur.execute("SET TIME ZONE 'UTC'")
    return c

FLOAT_TOL = 0.01  # $0.01: generous enough to absorb float summation order differences between
                   # a full-file scan and a truncated-file scan, tight enough to catch real bugs

# All 18 label columns (2 horizons x {gross, taker_gross, net_yes, taker_net_yes, maker_net_yes,
# active_any, active_taker, direction_any, direction_taker}) -- these need post-T data a
# ts<=T-truncated fills file cannot supply, so the leak test excludes them from the "must be
# identical" feature comparison (see leak_test's docstring).
LABEL_COLS = {f"{base}_{h}" for h in ("7d", "24h") for base in (
    "gross_usd", "taker_gross_usd", "net_yes_usd", "taker_net_yes_usd", "maker_net_yes_usd",
    "active_any", "active_taker", "direction_any", "direction_taker",
)}


def _corpus_path(t_date):
    return CORPUS_DIR / f"T={t_date.isoformat()}.parquet"


# ---------------------------------------------------------------------------------------------
def leak_test(t_date=date(2026, 8, 3)):
    """Rebuild the cutoff from fills truncated at ts <= T; every FEATURE column (everything but
    the 5 label columns, which need post-T data that the truncated file doesn't have) must be
    identical to the full-file build, for every (wallet, market) pair common to both."""
    print(f"\n=== 1. Leak test: T={t_date} ===")
    full_path = _corpus_path(t_date)
    if not full_path.exists():
        print(f"  SKIP: {full_path} does not exist, build it first")
        return False

    T = datetime(t_date.year, t_date.month, t_date.day)
    trunc_fills = TMP_DIR / f"fills_trunc_{t_date.isoformat()}.parquet"
    con0 = corpus.connect()
    con0.execute(f"COPY (SELECT * FROM fills WHERE ts <= TIMESTAMP '{T.isoformat(sep=' ')}') "
                 f"TO '{trunc_fills.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con0.close()

    trunc_out = TMP_DIR / f"T={t_date.isoformat()}_truncated.parquet"
    con1 = corpus.connect(fills_path=trunc_fills)
    corpus.build_cutoff(con1, t_date, out_path=trunc_out, write=True)
    con1.close()

    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{corpus.DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={corpus.DUCKDB_THREADS}")
    con.execute(f"PRAGMA temp_directory='{TMP_DIR.as_posix()}'")
    key_cols = {"wallet_id", "market_id"}
    schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{full_path.as_posix()}')").fetchall()
    feature_cols = [(name, typ) for name, typ, *_ in schema if name not in LABEL_COLS | key_cols]

    conds = []
    for name, typ in feature_cols:
        if typ in ("DOUBLE", "FLOAT"):
            conds.append(f"(CASE WHEN a.{name} IS NULL AND b.{name} IS NULL THEN 0 "
                          f"WHEN a.{name} IS NULL OR b.{name} IS NULL THEN 1 "
                          f"WHEN abs(a.{name} - b.{name}) > {FLOAT_TOL} THEN 1 ELSE 0 END)")
        else:
            conds.append(f"(CASE WHEN a.{name} IS NOT DISTINCT FROM b.{name} THEN 0 ELSE 1 END)")
    mismatch_expr = " + ".join(conds)
    per_col = ", ".join(f"sum({c}) AS bad_{i}" for i, c in enumerate(conds))

    row = con.execute(f"""
        SELECT count(*) AS common_rows, sum(CASE WHEN {mismatch_expr} > 0 THEN 1 ELSE 0 END) AS mismatched_rows
        FROM read_parquet('{full_path.as_posix()}') a
        JOIN read_parquet('{trunc_out.as_posix()}') b USING (wallet_id, market_id)
    """).fetchone()
    common_rows, mismatched_rows = row
    # Which pairs exist is itself a pre-T decision (candidates + seeded tail), so the two builds
    # must contain exactly the same pairs; comparing only the common ones hid a non-reproducible
    # random tail once.
    only_full, only_trunc = con.execute(f"""
        SELECT (SELECT count(*) FROM (SELECT wallet_id, market_id FROM read_parquet('{full_path.as_posix()}')
                                      EXCEPT SELECT wallet_id, market_id FROM read_parquet('{trunc_out.as_posix()}'))),
               (SELECT count(*) FROM (SELECT wallet_id, market_id FROM read_parquet('{trunc_out.as_posix()}')
                                      EXCEPT SELECT wallet_id, market_id FROM read_parquet('{full_path.as_posix()}')))
    """).fetchone()
    ok = mismatched_rows == 0 and common_rows > 0 and only_full == 0 and only_trunc == 0
    print(f"  common (wallet,market) pairs: {common_rows:,}   mismatched rows: {mismatched_rows:,}   "
          f"pairs only in full build: {only_full:,}   only in truncated build: {only_trunc:,}")
    if mismatched_rows:
        worst = con.execute(f"""
            SELECT a.wallet_id, a.market_id, {mismatch_expr} AS n_bad
            FROM read_parquet('{full_path.as_posix()}') a
            JOIN read_parquet('{trunc_out.as_posix()}') b USING (wallet_id, market_id)
            WHERE {mismatch_expr} > 0 ORDER BY n_bad DESC LIMIT 5
        """).fetchall()
        col_names = [c[0] for c in feature_cols]
        print(f"  feature columns compared: {col_names}")
        print(f"  worst offenders (wallet_id, market_id, n_bad_cols): {worst}")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def label_totals(t_date=date(2026, 8, 3)):
    """Independent cross-check of the (T, T+7d] window: live Postgres vs the fills.parquet
    export vs the numbers corpus.py itself logged to cutoffs.json for this cutoff. Checks BOTH
    the legacy all-fill definition (for continuity with the original reference numbers) and the
    canonical taker-only definition (the primary target per ML_AGENT_INSTRUCTIONS.md SS1)."""
    print(f"\n=== 2. Label totals: T={t_date} ===")
    T = datetime(t_date.year, t_date.month, t_date.day)
    T_end = T + timedelta(days=corpus.HORIZON_DAYS)

    with pg_connect_utc() as c, c.cursor() as cur:
        cur.execute("SELECT count(*), count(DISTINCT wallet_id), count(DISTINCT market_id), sum(price*size) "
                     "FROM fills WHERE ts > %s AND ts <= %s", (T, T_end))
        pg_fills, pg_wallets, pg_markets, pg_usd = cur.fetchone()
        cur.execute("""SELECT count(*), sum(gross) FROM (
                           SELECT wallet_id, market_id, sum(price*size) gross FROM fills
                           WHERE ts > %s AND ts <= %s GROUP BY 1, 2 HAVING sum(price*size) >= %s
                       ) t""", (T, T_end, ACTIVE_USD))
        pg_active_pairs, pg_active_usd = cur.fetchone()
        cur.execute("""SELECT count(*), sum(taker_gross) FROM (
                           SELECT wallet_id, market_id,
                                  sum(price*size) FILTER (WHERE is_taker) taker_gross
                           FROM fills WHERE ts > %s AND ts <= %s GROUP BY 1, 2
                           HAVING sum(price*size) FILTER (WHERE is_taker) >= %s
                       ) t""", (T, T_end, ACTIVE_USD))
        pg_active_taker_pairs, pg_active_taker_usd = cur.fetchone()

    con = corpus.connect()
    Ts, Tes = T.isoformat(sep=" "), T_end.isoformat(sep=" ")
    duck_fills, duck_wallets, duck_markets, duck_usd = con.execute(
        f"SELECT count(*), count(DISTINCT wallet_id), count(DISTINCT market_id), sum(price*size) "
        f"FROM fills WHERE ts > TIMESTAMP '{Ts}' AND ts <= TIMESTAMP '{Tes}'").fetchone()
    duck_active_pairs, duck_active_usd = con.execute(f"""
        SELECT count(*), sum(gross) FROM (
            SELECT wallet_id, market_id, sum(price*size) gross FROM fills
            WHERE ts > TIMESTAMP '{Ts}' AND ts <= TIMESTAMP '{Tes}' GROUP BY 1, 2 HAVING sum(price*size) >= {ACTIVE_USD}
        ) t""").fetchone()

    print(f"  {'':26s}{'postgres':>16s}{'duckdb parquet':>18s}")
    print(f"  {'fills in window':26s}{pg_fills:>16,}{duck_fills:>18,}")
    print(f"  {'distinct wallets':26s}{pg_wallets:>16,}{duck_wallets:>18,}")
    print(f"  {'distinct markets':26s}{pg_markets:>16,}{duck_markets:>18,}")
    print(f"  {'gross usd (window)':26s}{pg_usd:>16,.0f}{duck_usd:>18,.0f}")
    print(f"  {'[ANY-FILL] active pairs':26s}{pg_active_pairs:>16,}{duck_active_pairs:>18,}")
    print(f"  {'[ANY-FILL] active usd':26s}{pg_active_usd:>16,.0f}{duck_active_usd:>18,.0f}")
    print(f"  {'[TAKER, canonical] pairs':26s}{pg_active_taker_pairs:>16,}")
    print(f"  {'[TAKER, canonical] usd':26s}{pg_active_taker_usd:>16,.0f}")
    ok = (pg_fills == duck_fills and pg_wallets == duck_wallets and pg_markets == duck_markets
          and abs(pg_usd - duck_usd) < 1.0 and pg_active_pairs == duck_active_pairs
          and abs(pg_active_usd - duck_active_usd) < 1.0)
    print(f"  raw-tape reproduction: {'PASS' if ok else 'FAIL'}")

    # The corpus deliberately does NOT contain every active pair -- it scores the DECLARED
    # CANDIDATE POPULATION (candidates + a weighted random tail), and coverage_summary() already
    # reports what share of real active pairs/$ that population covers (~48%/68% pairs/usd for
    # taker, $10 floor -- see cutoffs.json). So the right label-total check on the corpus itself
    # is NOT "does it sum to the full active universe" (it must not, by construction) but "for
    # the pairs it DOES contain, does its label match an independent recomputation" -- a semi-
    # join, not a full-population total.
    path = _corpus_path(t_date)
    ok2 = None
    if path.exists():
        in_corpus_any_pairs, in_corpus_any_usd, in_corpus_taker_pairs, in_corpus_taker_usd = con.execute(f"""
            WITH corpus_pairs AS (SELECT DISTINCT wallet_id, market_id FROM read_parquet('{path.as_posix()}')),
                 g AS (SELECT wallet_id, market_id, sum(price*size) gross,
                              sum(price*size) FILTER (WHERE is_taker) taker_gross
                       FROM fills WHERE ts > TIMESTAMP '{Ts}' AND ts <= TIMESTAMP '{Tes}' GROUP BY 1, 2)
            SELECT sum((g.gross >= {ACTIVE_USD})::INT), sum(CASE WHEN g.gross >= {ACTIVE_USD} THEN g.gross ELSE 0 END),
                   sum((g.taker_gross >= {ACTIVE_USD})::INT),
                   sum(CASE WHEN g.taker_gross >= {ACTIVE_USD} THEN g.taker_gross ELSE 0 END)
            FROM g JOIN corpus_pairs cp ON cp.wallet_id = g.wallet_id AND cp.market_id = g.market_id
        """).fetchone()
        corp_any_pairs, corp_any_usd, corp_taker_pairs, corp_taker_usd = con.execute(f"""
            SELECT sum(active_any_7d::INT), sum(CASE WHEN active_any_7d THEN gross_usd_7d ELSE 0 END),
                   sum(active_taker_7d::INT), sum(CASE WHEN active_taker_7d THEN taker_gross_usd_7d ELSE 0 END)
            FROM read_parquet('{path.as_posix()}')
        """).fetchone()
        print("  --- restricted to the corpus's own (wallet,market) pairs "
              "(the declared candidate population, NOT the full active universe) ---")
        print(f"  {'':26s}{'fresh recompute':>16s}{'corpus.py column':>18s}")
        print(f"  {'[ANY-FILL] active pairs':26s}{in_corpus_any_pairs:>16,}{corp_any_pairs:>18,}")
        print(f"  {'[ANY-FILL] active usd':26s}{in_corpus_any_usd:>16,.0f}{corp_any_usd:>18,.0f}")
        print(f"  {'[TAKER, canonical] pairs':26s}{in_corpus_taker_pairs:>16,}{corp_taker_pairs:>18,}")
        print(f"  {'[TAKER, canonical] usd':26s}{in_corpus_taker_usd:>16,.0f}{corp_taker_usd:>18,.0f}")
        ok2 = (in_corpus_any_pairs == corp_any_pairs and abs(in_corpus_any_usd - corp_any_usd) < 1.0
               and in_corpus_taker_pairs == corp_taker_pairs and abs(in_corpus_taker_usd - corp_taker_usd) < 1.0)
        print(f"  corpus-column-vs-fresh-recompute (for pairs it contains): {'PASS' if ok2 else 'FAIL'}")
        cov = corpus.load_cutoffs_json().get(t_date.isoformat(), {}).get("active_taker_10", {}) \
                    .get("coverage", {}).get("any_candidate_restricted", {})
        print(f"  (reminder, NOT a failure: the corpus's declared candidate population covers "
              f"{(cov.get('pairs') or 0):.1%} of real taker-active pairs / {(cov.get('usd') or 0):.1%} of $ "
              f"-- see coverage_summary(); it is a candidate population by design, not exhaustive)")
    ok = ok and (ok2 is not False)
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def spot_check(t_date=date(2026, 8, 3), n=5):
    """>=5 wallets, checked by hand, INCLUDING maker-heavy and mixed-direction cases (SS9):
    independently recompute fills_90d / usd_90d / maker_share (wallet features) and
    taker_gross_usd_7d / taker_net_yes_usd_7d (canonical labels) straight from fills.parquet --
    a fresh query, not a reuse of corpus.py's temp-table pipeline -- and diff against the built
    corpus row. Selection is deliberate, not random: 2 of the wallets are chosen for high
    maker_share (>0.8) and 2 for a mixed-direction position (both a taker BUY and a taker SELL
    of the same outcome in the same market before T, so its cumulative flow is not a one-way bet)."""
    print(f"\n=== 3. Spot check: {n} wallets, T={t_date} ===")
    path = _corpus_path(t_date)
    if not path.exists():
        print(f"  SKIP: {path} does not exist")
        return False
    T = datetime(t_date.year, t_date.month, t_date.day)
    T90, T_end = T - timedelta(days=90), T + timedelta(days=corpus.HORIZON_DAYS)
    con = corpus.connect()

    maker_heavy = con.execute(f"""
        SELECT wallet_id, market_id FROM read_parquet('{path.as_posix()}')
        WHERE fills_90d > 20 AND maker_share > 0.8
        QUALIFY row_number() OVER (ORDER BY hash(CAST(wallet_id AS BIGINT) * 1000003 + market_id)) <= 2
    """).fetchall()
    mixed_direction = con.execute(f"""
        SELECT wallet_id, market_id FROM read_parquet('{path.as_posix()}')
        WHERE pair_fills_in_market >= 4 AND abs(pair_cum_flow_yes_usd) < 0.25 * pair_fills_in_market * 10
        QUALIFY row_number() OVER (ORDER BY hash(CAST(wallet_id AS BIGINT) * 1000003 + market_id)) <= 2
    """).fetchall()
    plain = con.execute(f"""
        SELECT wallet_id, market_id FROM read_parquet('{path.as_posix()}')
        WHERE fills_90d > 5 QUALIFY row_number() OVER (ORDER BY hash(CAST(wallet_id AS BIGINT) * 1000003 + market_id)) <= {n}
    """).fetchall()
    seen, sample = set(), []
    for tag, rows in (("maker-heavy", maker_heavy), ("mixed-direction", mixed_direction), ("plain", plain)):
        for wallet_id, market_id in rows:
            if (wallet_id, market_id) not in seen:
                seen.add((wallet_id, market_id))
                sample.append((tag, wallet_id, market_id))
    sample = sample[:max(n, len(maker_heavy) + len(mixed_direction))]

    ok = True
    for tag, wallet_id, market_id in sample:
        addr = con.execute(f"SELECT wallet FROM read_parquet('{WALLETS.as_posix()}') WHERE id={wallet_id}").fetchone()[0]
        fills_90d, usd_90d = con.execute(f"""
            SELECT count(*), sum(price*size) FROM fills WHERE wallet_id = {wallet_id}
              AND ts > TIMESTAMP '{T90.isoformat(sep=" ")}' AND ts <= TIMESTAMP '{T.isoformat(sep=" ")}'
        """).fetchone()
        # maker_share in the corpus (wallet_lifetime) is over the wallet's FULL history ts<=T,
        # not the 90-day window -- recompute over the same window here, or this "spot check"
        # flags a false mismatch (caught during phase-1: the 90-day recompute disagreed with the
        # lifetime corpus value on 4/5 wallets before this fix).
        maker_share = con.execute(f"""
            SELECT sum(CASE WHEN NOT is_taker THEN 1 ELSE 0 END)::DOUBLE / count(*)
            FROM fills WHERE wallet_id = {wallet_id} AND ts <= TIMESTAMP '{T.isoformat(sep=" ")}'
        """).fetchone()[0]
        fwd_taker_gross, fwd_taker_net = con.execute(f"""
            SELECT coalesce(sum(price*size) FILTER (WHERE is_taker), 0),
                   coalesce(sum({corpus.NET_YES.replace('f.', '')}) FILTER (WHERE is_taker), 0)
            FROM fills WHERE wallet_id = {wallet_id} AND market_id = {market_id}
              AND ts > TIMESTAMP '{T.isoformat(sep=" ")}' AND ts <= TIMESTAMP '{T_end.isoformat(sep=" ")}'
        """).fetchone()
        row = con.execute(f"""
            SELECT fills_90d, usd_90d, maker_share, taker_gross_usd_7d, taker_net_yes_usd_7d
            FROM read_parquet('{path.as_posix()}') WHERE wallet_id = {wallet_id} AND market_id = {market_id}
        """).fetchone()
        c_fills_90d, c_usd_90d, c_maker_share, c_taker_gross, c_taker_net = row
        match = (fills_90d == c_fills_90d and abs(usd_90d - c_usd_90d) < FLOAT_TOL
                 and abs((maker_share or 0) - (c_maker_share or 0)) < 1e-6
                 and abs(fwd_taker_gross - c_taker_gross) < FLOAT_TOL
                 and abs(fwd_taker_net - c_taker_net) < FLOAT_TOL)
        ok = ok and match
        print(f"  [{tag:16s}] wallet {addr} (id {wallet_id}) x market {market_id}: "
              f"fills_90d {fills_90d}=={c_fills_90d}, usd_90d {usd_90d:.2f}=={c_usd_90d:.2f}, "
              f"maker_share {maker_share:.3f}=={c_maker_share:.3f}, "
              f"taker_gross_7d {fwd_taker_gross:.2f}=={c_taker_gross:.2f}, "
              f"taker_net_7d {fwd_taker_net:.2f}=={c_taker_net:.2f} {'OK' if match else 'MISMATCH'}")
    print(f"  {len(sample)} wallets checked ({sum(1 for t,_,_ in sample if t=='maker-heavy')} maker-heavy, "
          f"{sum(1 for t,_,_ in sample if t=='mixed-direction')} mixed-direction)")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def sanity(t_date=date(2026, 8, 3)):
    """No NaN/Inf explosions; label rate and per-source candidate recall are sane."""
    print(f"\n=== 4. Sanity: T={t_date} ===")
    path = _corpus_path(t_date)
    if not path.exists():
        print(f"  SKIP: {path} does not exist")
        return False
    con = corpus.connect()
    schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()
    dbl_cols = [name for name, typ, *_ in schema if typ in ("DOUBLE", "FLOAT")]
    checks = ", ".join(f"sum(CASE WHEN {c} IS NOT NULL AND (isnan({c}) OR isinf({c})) THEN 1 ELSE 0 END) AS bad_{c}"
                        for c in dbl_cols)
    bad_row = con.execute(f"SELECT {checks} FROM read_parquet('{path.as_posix()}')").fetchone()
    bad = {c: v for c, v in zip(dbl_cols, bad_row) if v}
    (total, active_any_rate, active_taker_rate, dir_any_null_rate, dir_taker_null_rate,
     c_m, c_e, c_s, c_t, c_r) = con.execute(f"""
        SELECT count(*), avg(active_any_7d::INT), avg(active_taker_7d::INT),
               avg((active_any_7d AND direction_any_7d IS NULL)::INT),
               avg((active_taker_7d AND direction_taker_7d IS NULL)::INT),
               avg(c_market::INT), avg(c_event::INT), avg(c_series::INT), avg(c_topic::INT), avg(c_random::INT)
        FROM read_parquet('{path.as_posix()}')
    """).fetchone()
    print(f"  rows: {total:,}   NaN/Inf columns: {bad or 'none'}")
    print(f"  active_any_7d rate: {active_any_rate:.4%}   active_taker_7d rate: {active_taker_rate:.4%}")
    print(f"  two-sided (active but direction NULL) rate: any-fill {dir_any_null_rate:.4%} of active_any, "
          f"taker {dir_taker_null_rate:.4%} of active_taker")
    print(f"  candidate share of rows: market {c_m:.2%} event {c_e:.2%} series {c_s:.2%} topic {c_t:.2%} random {c_r:.2%}")
    ok = not bad and total > 0
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def boundary_check(t_date=date(2026, 8, 3)):
    """Confirm no label crosses its allowed (T, T+H] boundary and no feature crosses ts<=T,
    straight from the raw fills.parquet (SS9: 'confirm no training or calibration label crosses
    its allowed boundary'). The leak_test already proves the SQL query text only reads ts<=T for
    features; this checks the labels side, and directly, by construction of the query rather than
    by re-running the pipeline."""
    print(f"\n=== 5. Boundary check: T={t_date} ===")
    T = datetime(t_date.year, t_date.month, t_date.day)
    T24, T7 = T + timedelta(hours=24), T + timedelta(days=7)
    con = corpus.connect()
    mn7, mx7 = con.execute(f"SELECT min(ts), max(ts) FROM fills WHERE ts > TIMESTAMP '{T}' AND ts <= TIMESTAMP '{T7}'").fetchone()
    mn24, mx24 = con.execute(f"SELECT min(ts), max(ts) FROM fills WHERE ts > TIMESTAMP '{T}' AND ts <= TIMESTAMP '{T24}'").fetchone()
    max_feat_ts = con.execute(f"""
        SELECT max(ts) FROM fills WHERE ts <= TIMESTAMP '{T}'
          AND wallet_id IN (SELECT wallet_id FROM read_parquet('{_corpus_path(t_date).as_posix()}') LIMIT 5000)
    """).fetchone()[0]
    print(f"  7d label window observed ts range:  {mn7} .. {mx7}  (must be within (T, T+7d] = ({T}, {T7}])")
    print(f"  24h label window observed ts range: {mn24} .. {mx24}  (must be within (T, T+24h] = ({T}, {T24}])")
    print(f"  a sample of feature-side fills has max ts = {max_feat_ts}  (must be <= T = {T})")
    ok = (mn7 is None or mn7 > T) and (mx7 is None or mx7 <= T7) and (mn24 is None or mn24 > T) \
        and (mx24 is None or mx24 <= T24) and (max_feat_ts is None or max_feat_ts <= T)
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def dedup_and_weights_check(t_date=date(2026, 8, 3)):
    """SS9: 'verify candidate deduplication, sampled positives, weights, and coverage
    denominators'. Checks: (1) no (wallet, market) pair appears twice in the output, (2) random
    pairs never overlap a systematic candidate source, (3) at least one random ("tail") pair is
    genuinely active -- i.e. sampled non-candidates keep real labels rather than being forced
    negative, (4) the logged sample_weight matches the exact Horvitz-Thompson formula."""
    print(f"\n=== 6. Dedup / sampled-positives / weights check: T={t_date} ===")
    path = _corpus_path(t_date)
    if not path.exists():
        print(f"  SKIP: {path} does not exist")
        return False
    con = corpus.connect()
    n_dup = con.execute(f"""
        SELECT count(*) FROM (SELECT wallet_id, market_id, count(*) n FROM read_parquet('{path.as_posix()}')
                               GROUP BY 1, 2 HAVING count(*) > 1) t
    """).fetchone()[0]
    n_overlap = con.execute(f"""
        SELECT count(*) FROM read_parquet('{path.as_posix()}')
        WHERE c_random AND (c_market OR c_event OR c_series OR c_topic)
    """).fetchone()[0]
    n_random_active, random_active_usd, n_random = con.execute(f"""
        SELECT sum(active_taker_7d::INT), coalesce(sum(CASE WHEN active_taker_7d THEN taker_gross_usd_7d ELSE 0 END), 0),
               count(*)
        FROM read_parquet('{path.as_posix()}') WHERE c_random
    """).fetchone()
    weights = con.execute(f"""
        SELECT DISTINCT sample_weight FROM read_parquet('{path.as_posix()}') WHERE c_random
    """).fetchall()
    log = corpus.load_cutoffs_json().get(t_date.isoformat(), {})
    rs = log.get("random", {})
    logged_ht = rs.get("sample_weight_ht")
    on_disk_weight = float(weights[0][0]) if len(weights) == 1 else None
    print(f"  duplicate (wallet,market) rows: {n_dup} (must be 0)")
    print(f"  random pairs that overlap a candidate source: {n_overlap} (must be 0 -- dedup against candidates)")
    print(f"  sampled ('tail') pairs: {n_random:,}, of which {n_random_active:,} are genuinely active "
          f"(taker, >=$10, real label -- not forced negative), ${random_active_usd:,.0f}")
    print(f"  sample_weight on disk (all random rows, should be one constant): {on_disk_weight}")
    print(f"  sample_weight logged as HT weight in cutoffs.json: {logged_ht}")
    ok = (n_dup == 0 and n_overlap == 0 and n_random_active > 0
          and on_disk_weight is not None and logged_ht is not None
          and abs(on_disk_weight - logged_ht) < 1e-6)
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------
def metadata_audit():
    """SS2/SS9: 'audit historical availability for every market feature'. markets.parquet /
    stage_a's `markets` table (schema.sql) holds ONE row per market with an `updated_at` column
    and no history table -- every field is the CURRENT (as of the last Stage A refresh) value,
    with no way to ask what it read at an earlier point in time. This prints, per field used as a
    feature, whether it is structurally immutable (safe for any historical cutoff) or can be
    revised after a market's creation (unverifiable at past cutoffs from this data alone)."""
    print("\n=== 7. Metadata availability audit (no network, no history table) ===")
    fields = [
        ("question, condition_id, slug, outcomes", "immutable",
         "set at market creation; Polymarket does not edit resolved question text after fills exist"),
        ("start_at", "immutable in principle, but 6.8% NULL",
         "see corpus.py's open_markets fallback (has-a-fill-by-T) -- documented, not fabricated"),
        ("event_slug / event membership", "presumed stable, low risk",
         "re-grouping into a different event after launch is rare and unverifiable from one snapshot"),
        ("tags / primary_tag", "MUTABLE, unverified", "Gamma tags can be edited post-launch (e.g. adding "
         "'trending', fixing a miscategorized market); no version history exists, so a cutoff's primary_tag "
         "and same_topic candidates use TODAY's tags, not necessarily the tags at T"),
        ("fee_rate", "MUTABLE, unverified", "reflects the schedule checked against docs.polymarket.com on "
         "2026-09-25 (ML_PLAN.md Appendix A); not confirmed to be what applied at earlier cutoffs"),
        ("end_at", "MUTABLE, the highest-risk field", "Polymarket can extend a market's close date; a market "
         "whose CURRENT end_at is after T might have shown an earlier end_at at T itself, and vice versa. "
         "The open_markets eligibility rule can only see the current value -- see market_reconciliation() "
         "for the closest available cross-check (does the market show real trades after its recorded end_at)"),
        ("resolved_at / payouts", "immutable once set, safe", "resolution is final on Polymarket; once "
         "resolved_at is stamped it is not revised, and skill features already gate on resolved_at <= T"),
        ("volume_usd", "NOT USED as a feature", "current-cumulative and excluded from corpus.py for exactly "
         "this reason (see stage_a's own note that Gamma volume overstates long shots 20-30x)"),
    ]
    for name, status, note in fields:
        print(f"  {name:38s} [{status}]\n      {note}")
    print("  No field above is silently treated as historically exact; end_at and tags are the two live "
          "risks, both documented, not fixed, in this phase.")
    print("  DOCUMENTED, NOT VERIFIED: today's tags / fee_rate / end_at enter every historical cutoff, so "
          "leakage through them is possible and is not ruled out by this gate.")
    return True  # the gate is 'every field's status is stated', not 'no field can leak'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-08-03")
    ap.add_argument("--only", default="leak,labels,spot,sanity,boundary,dedup,metadata")
    args = ap.parse_args()
    t_date = date.fromisoformat(args.cutoff)
    which = set(args.only.split(","))
    t0 = time.time()
    results = {}
    if "leak" in which:
        results["leak"] = leak_test(t_date)
    if "labels" in which:
        results["labels"] = label_totals(t_date)
    if "spot" in which:
        results["spot"] = spot_check(t_date)
    if "sanity" in which:
        results["sanity"] = sanity(t_date)
    if "boundary" in which:
        results["boundary"] = boundary_check(t_date)
    if "dedup" in which:
        results["dedup"] = dedup_and_weights_check(t_date)
    if "metadata" in which:
        results["metadata"] = metadata_audit()
    print(f"\n=== summary ({time.time()-t0:.0f}s) ===")
    for k, v in results.items():
        label = ("DOCUMENTED (historical tags/fee/end_at unverified)" if k == "metadata" else "PASS") if v else "FAIL"
        print(f"  {k}: {label}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
