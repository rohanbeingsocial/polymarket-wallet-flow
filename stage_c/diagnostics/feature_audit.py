"""SS5: semantic and historical feature audit (post-test; corpus files and corpus.py are only read).

A. mkt_markets_in_event (corpus.py builds it from `SELECT event_key, count(*) FROM markets_x GROUP BY
   event_key` with no cutoff filter). For every cutoff (training and test): the stored feature vs
   the count over ALL listed markets, vs siblings started by T (start_at <= T, or NULL start_at with a
   fill by T, i.e. corpus's own open-market rule), vs siblings OBSERVED by T (any fill <= T). The
   reviewer's 2026-09-14 count (open markets with a non-null start date whose event has a sibling
   starting after T) is reproduced. Creation / listing timestamps are looked for, not invented.
B. Invariance check with the real corpus code: build one cutoff with corpus.build_cutoff(write=False)
   (nothing is written), append ONE synthetic sibling that starts after T and has no fills to the
   in-memory markets_x, build again, and compare every market feature. A correct pipeline leaves
   every feature unchanged; the same check is applied to the observed-by-T alternative.
C. pair_event_sibling_net_yes_usd: where it is used, its importance, and on test active pairs how its
   sign relates to the realised direction, split by neg_risk (mutually exclusive outcomes).
D. pair_price_fit: |wallet avg_entry_price (YES and NO tokens pooled, each at its own price) -
   YES last price|; how often the wallet's buys are mostly NO tokens, and how far the value moves
   if the NO-token price is used for them.

    python diagnostics/feature_audit.py      (from stage_c/)
"""
import json
import os
from datetime import date, datetime, timedelta

os.environ.setdefault("STAGE_C_DUCKDB_MEM", "1GB")
os.environ.setdefault("STAGE_C_DUCKDB_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import DATA, RUN1, TEST_FOLDS, Resources, sha256, versions, write_json  # noqa: E402
import corpus  # noqa: E402

PANEL = DATA / "market_panel.parquet"
INVARIANCE_T = date(2025, 10, 6)
from common import OUT  # noqa: E402
OUT_JSON = OUT / "feature_audit.json"
res = Resources()


def ts(dt):
    return f"TIMESTAMP '{dt.isoformat(sep=' ')}'"


# ------------------------------------------------------------------------------------------------ A
def event_size_audit(con):
    rows = []
    for c in corpus.cutoffs():
        T = datetime(c.year, c.month, c.day)
        r = con.execute(f"""
            WITH open AS (SELECT market_id, mkt_markets_in_event AS stored FROM read_parquet('{PANEL.as_posix()}')
                          WHERE T = DATE '{c}' AND has_corpus_rows),
                 om AS (SELECT o.market_id, o.stored, mx.event_key, mx.start_at FROM open o JOIN markets_x mx ON mx.id = o.market_id),
                 seen AS (SELECT DISTINCT market_id FROM fills WHERE ts <= {ts(T)}),
                 sib AS (SELECT mx.event_key, count(*) AS n_all,
                                count(*) FILTER (WHERE mx.start_at <= {ts(T)} OR (mx.start_at IS NULL AND s.market_id IS NOT NULL)) AS n_started,
                                count(*) FILTER (WHERE s.market_id IS NOT NULL) AS n_observed,
                                count(*) FILTER (WHERE mx.start_at > {ts(T)}) AS n_future_start
                         FROM markets_x mx LEFT JOIN seen s ON s.market_id = mx.id
                         WHERE mx.event_key IN (SELECT event_key FROM om) GROUP BY mx.event_key)
            SELECT count(*) AS open_markets,
                   count(*) FILTER (WHERE om.stored != sib.n_all) AS stored_ne_all,
                   count(*) FILTER (WHERE sib.n_all != sib.n_started) AS all_ne_started,
                   count(*) FILTER (WHERE sib.n_all != sib.n_observed) AS all_ne_observed,
                   count(*) FILTER (WHERE om.start_at IS NOT NULL AND sib.n_future_start > 0) AS nonnull_start_with_future_sibling,
                   avg(sib.n_all - sib.n_started) FILTER (WHERE sib.n_all != sib.n_started) AS mean_excess_vs_started,
                   max(sib.n_all - sib.n_started) AS max_excess_vs_started,
                   avg(sib.n_all - sib.n_observed) FILTER (WHERE sib.n_all != sib.n_observed) AS mean_excess_vs_observed
            FROM om JOIN sib USING (event_key)""").fetchone()
        rows.append(dict(zip(["open_markets", "stored_ne_all", "all_ne_started", "all_ne_observed",
                              "nonnull_start_with_future_sibling", "mean_excess_vs_started", "max_excess_vs_started",
                              "mean_excess_vs_observed"], r), T=c.isoformat()))
        res.tick()
    return rows


# ------------------------------------------------------------------------------------------------ B
def observed_by_T_count(con, T):
    """The alternative: siblings with at least one fill at or before T (named, not a creation time)."""
    return con.execute(f"""
        SELECT o.market_id, count(DISTINCT s.market_id) AS n
        FROM open_markets o JOIN markets_x mx ON mx.event_key = o.event_key
        LEFT JOIN (SELECT DISTINCT market_id FROM fills WHERE ts <= {ts(T)}) s ON s.market_id = mx.id
        GROUP BY o.market_id ORDER BY o.market_id""").fetch_df()


def invariance(con):
    c = INVARIANCE_T
    T = datetime(c.year, c.month, c.day)
    corpus.build_cutoff(con, c, write=False)
    base = con.execute("SELECT * FROM om ORDER BY market_id").fetch_df()
    alt_base = observed_by_T_count(con, T)
    ev = con.execute("SELECT event_key, count(*) n FROM open_markets GROUP BY 1 ORDER BY n DESC, event_key LIMIT 1").fetchone()[0]
    new_id = con.execute("SELECT max(id) + 1 FROM markets_x").fetchone()[0]
    con.execute(f"""INSERT INTO markets_x SELECT * REPLACE ({new_id} AS id, 'synthetic-future-sibling' AS condition_id,
                        {ts(T + timedelta(days=60))} AS start_at, {ts(T + timedelta(days=120))} AS end_at,
                        NULL AS resolved_at, NULL AS payouts)
                    FROM markets_x WHERE event_key = '{ev}' LIMIT 1""")
    corpus.build_cutoff(con, c, write=False)
    after = con.execute("SELECT * FROM om ORDER BY market_id").fetch_df()
    alt_after = observed_by_T_count(con, T)
    con.execute(f"DELETE FROM markets_x WHERE id = {new_id}")  # in-memory table only; markets.parquet untouched
    if list(base.market_id) != list(after.market_id):
        raise SystemExit("open-market set changed: the synthetic sibling must not be open at T")
    changed = {}
    for col in base.columns:
        a, b = base[col], after[col]
        diff = ~((a == b) | (a.isna() & b.isna()))
        if diff.any():
            num = pd.api.types.is_numeric_dtype(a)
            rel = float(((a[diff] - b[diff]).abs() / a[diff].abs().clip(lower=1e-12)).max()) if num else None
            changed[col] = {"markets": int(diff.sum()), "max_rel_diff": rel,
                            "max_abs_diff": float((a[diff] - b[diff]).abs().max()) if num else None}
    in_ev = base.event_key == ev
    return {"T": c.isoformat(), "event": ev, "event_open_markets": int(in_ev.sum()), "synthetic_start": str(T + timedelta(days=60)),
            "columns_changed": changed,
            "mkt_markets_in_event_before_after": [int(base.loc[in_ev, "mkt_markets_in_event"].iloc[0]),
                                                  int(after.loc[in_ev, "mkt_markets_in_event"].iloc[0])],
            # a float SUM's last bits can differ between two parallel DuckDB runs; only changes above 1e-9
            # relative count as a feature change
            "current_definition_invariant": not any(v["max_rel_diff"] is None or v["max_rel_diff"] > 1e-9
                                                    for v in changed.values()),
            "changes_above_1e-9_relative": sorted(k for k, v in changed.items()
                                                  if v["max_rel_diff"] is None or v["max_rel_diff"] > 1e-9),
            "observed_by_T_invariant": bool((alt_base.n.values == alt_after.n.values).all()),
            "observed_by_T_value_for_event": int(alt_base[alt_base.market_id.isin(base.market_id[in_ev])].n.iloc[0])}


# ------------------------------------------------------------------------------------------------ C, D
def test_files():
    fs = []
    for f in TEST_FOLDS:
        for t in pd.read_parquet(RUN1 / f"{f}_markets.parquet", columns=["T"])["T"].unique():
            fs.append((corpus.CORPUS_DIR / f"T={pd.Timestamp(t).date().isoformat()}.parquet").as_posix())
    return "[" + ", ".join(f"'{p}'" for p in fs) + "]"


def sibling_audit(con):
    files = test_files()
    q = con.execute(f"""
        SELECT mkt_neg_risk AS neg_risk,
               count(*) AS directional_active,
               count(*) FILTER (WHERE pair_event_sibling_net_yes_usd != 0) AS with_sibling_flow,
               avg((sign(pair_event_sibling_net_yes_usd) = sign(taker_net_yes_usd_7d))::INT)
                   FILTER (WHERE pair_event_sibling_net_yes_usd != 0) AS sibling_sign_agrees,
               count(*) FILTER (WHERE pair_cum_taker_flow_yes_usd = 0 AND pair_series_sibling_net_yes_usd = 0
                                AND pair_event_sibling_net_yes_usd != 0) AS r1_direction_from_event_sibling,
               avg((sign(pair_event_sibling_net_yes_usd) = sign(taker_net_yes_usd_7d))::INT)
                   FILTER (WHERE pair_cum_taker_flow_yes_usd = 0 AND pair_series_sibling_net_yes_usd = 0
                           AND pair_event_sibling_net_yes_usd != 0) AS r1_sibling_rule_agrees,
               avg((sign(pair_cum_taker_flow_yes_usd) = sign(taker_net_yes_usd_7d))::INT)
                   FILTER (WHERE pair_cum_taker_flow_yes_usd != 0) AS own_history_sign_agrees
        FROM read_parquet({files})
        WHERE NOT c_random AND active_taker_7d AND abs(taker_net_yes_usd_7d) >= 10
        GROUP BY 1 ORDER BY 1""").fetch_df()
    imp = {}
    for f in TEST_FOLDS:
        d = json.loads((RUN1 / f"{f}_pairs.json").read_text())["importance"]
        imp[f] = {k: {n: g for n, g in v if n in ("pair_event_sibling_net_yes_usd", "mkt_markets_in_event",
                                                    "pair_price_fit", "pair_event_sibling_fills")} for k, v in d.items()}
    return {"by_neg_risk": q.to_dict(orient="records"), "importance_top15_gain_share_run1": imp,
            "used_in": {"W2/W2d/A-free": "feature in models.ALL (W2 entry + size, W2d, W2X)",
                        "R1": "rule_dir(): sign fallback after own pair flow and same-series flow",
                        "W1": "simple_size_X 'event_dir'", "PW/PWX": "pw_size_X signed_log feature"}}


def price_fit_audit(con):
    files = test_files()
    q = con.execute(f"""
        WITH a AS (SELECT yes_share, avg_entry_price, mkt_last_price, pair_price_fit
                   FROM read_parquet({files})
                   WHERE NOT c_random AND active_taker_7d AND avg_entry_price IS NOT NULL AND mkt_last_price IS NOT NULL)
        SELECT count(*) AS active_pairs,
               avg((yes_share < 0.5)::INT) AS share_mostly_no_buyer,
               avg(abs(abs(avg_entry_price - (1 - mkt_last_price)) - pair_price_fit)) FILTER (WHERE yes_share < 0.5) AS mean_change_if_no_price_used,
               avg((abs(abs(avg_entry_price - (1 - mkt_last_price)) - pair_price_fit) > 0.3)::INT) FILTER (WHERE yes_share < 0.5) AS share_change_gt_0_3,
               avg((pair_price_fit < 0.05 AND abs(avg_entry_price - (1 - mkt_last_price)) > 0.5)::INT) FILTER (WHERE yes_share < 0.5) AS share_looks_fitting_but_wrong_token,
               avg((pair_price_fit > 0.5 AND abs(avg_entry_price - (1 - mkt_last_price)) < 0.05)::INT) FILTER (WHERE yes_share < 0.5) AS share_looks_misfit_but_fits_no_token
        FROM a""").fetchone()
    cols = ["active_pairs", "share_mostly_no_buyer", "mean_change_if_no_price_used", "share_change_gt_0_3",
            "share_looks_fitting_but_wrong_token", "share_looks_misfit_but_fits_no_token"]
    return dict(zip(cols, q))


def main():
    import sys
    con = corpus.connect()
    if "--invariance-only" in sys.argv:
        rec = json.loads((OUT_JSON).read_text())
        rec["invariance"] = invariance(con)
        rec["resources_invariance_rerun"] = res.record()
        write_json("feature_audit.json", rec)
        print(json.dumps(rec["invariance"], indent=1, default=str))
        return
    out = {"what": "SS5 feature audit (post-test diagnostic)",
           "creation_timestamps": "none stored: markets.parquet / Postgres markets have start_at (Gamma startDate, "
                                  "createdAt only as a fallback), end_at, resolved_at, updated_at (row update time); "
                                  "no local cache of Gamma createdAt for finance markets. Availability is NOT invented."}
    out["event_size"] = event_size_audit(con)
    print("A done", res.record(), flush=True)
    out["sibling_feature"] = sibling_audit(con)
    out["price_fit"] = price_fit_audit(con)
    print("C/D done", res.record(), flush=True)
    out["invariance"] = invariance(con)
    print("B done", res.record(), flush=True)
    out["inputs_sha256"] = {"markets.parquet": sha256(DATA / "markets.parquet"), "market_panel.parquet": sha256(PANEL)}
    out["versions"] = versions()
    out["resources"] = res.record()
    write_json("feature_audit.json", out)
    es = pd.DataFrame(out["event_size"])
    print(es.tail(16).to_string())
    print(json.dumps({k: out[k] for k in ("sibling_feature", "price_fit", "invariance")}, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
