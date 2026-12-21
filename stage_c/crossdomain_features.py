"""Point-in-time cross-market wallet features (reports/phase2_prereg.md SS8) from the Colab download
(validation/fetch_crossdomain.py -> xd_pack, copied to data/crossdomain/):
  fills_*.parquet  wallet, timestamp, condition_id, outcome, outcome_index, side, size, price, maker
  markets.parquet  condition_id, known, question, category, tags (json), outcomes (json), payouts (json),
                   resolved_at, closed
  wallets.parquet  per wallet: status (done / skipped_big), lifetime_fills, volume_usdc, ...

For every cutoff T (history weeks + main weeks), per downloaded wallet, using fills with day < T only
(T is Monday 00:00 UTC, so "day < T" is exactly "timestamp before T"):
  activity   xd_fills_{7,30,90}d, xd_usd_{7,30,90}d, xd_days_active_30d, xd_nonfin_fills_7d,
             xd_days_since_last_fill
  mix        xd_share_{finance,sports,politics,crypto,other,unknown}_90d (share of 90-day $)
  style      xd_yes_share, xd_longshot_share (buys < 0.2), xd_favorite_share (buys > 0.8), xd_maker_share
Finance means "in Stage A's finance market list" (data/markets.parquet); other categories come from
Gamma tag slugs; "unknown" is a market Gamma does not return at all (mostly parlays, which Gamma does
not list), kept apart from "other". xd_yes_share counts only markets whose outcomes are exactly
Yes / No, matched by outcome LABEL, never by the reported outcome_index (CLAUDE.md: /v2/trades reports
it wrong for ~0.1% of tokens); on "Team A vs Team B" markets the first outcome is not a YES.

No results features (resolved-market count, win rate, edge per bet), by design since the 2026-09-27
review: Gamma's resolved_at falls back to endDate, and a closed market's prices count as payouts once
one reaches 0.99, so neither is a verified settlement known before T (phase2_prereg.md change log).

    python crossdomain_features.py        # -> data/crossdomain/features.parquet
"""
import json
import time

import duckdb
import pandas as pd

import corpus
from corpus import DATA, TMP_DIR

XD_DIR = DATA / "crossdomain"
OUT = XD_DIR / "features.parquet"
XD_FEATURES = ["xd_fills_7d", "xd_fills_30d", "xd_fills_90d", "xd_usd_7d", "xd_usd_30d", "xd_usd_90d",
               "xd_days_active_30d", "xd_nonfin_fills_7d", "xd_days_since_last_fill",
               "xd_share_finance_90d", "xd_share_sports_90d", "xd_share_politics_90d", "xd_share_crypto_90d",
               "xd_share_other_90d", "xd_share_unknown_90d", "xd_yes_share", "xd_longshot_share",
               "xd_favorite_share", "xd_maker_share"]
CATEGORY_WORDS = {  # first match wins, checked against every tag slug (and Gamma's category)
    "sports": ("sport", "nba", "nfl", "nhl", "mlb", "soccer", "football", "tennis", "ufc", "mma", "boxing", "golf",
               "cricket", "esport", "basketball", "baseball", "hockey", "f1", "formula", "epl", "premier-league",
               "champions-league", "la-liga", "serie-a", "bundesliga", "ncaa", "olympic", "world-cup"),
    "crypto": ("crypto", "bitcoin", "btc", "ethereum", "eth", "solana", "memecoin", "airdrop", "defi", "token", "xrp"),
    "politics": ("politic", "election", "trump", "biden", "congress", "senate", "president", "geopolitic", "world",
                 "ukraine", "russia", "israel", "gaza", "iran", "china", "middle-east", "government", "primary"),
}


def category_of(tags, category):
    labels = [str(t).lower() for t in (tags or [])] + ([str(category).lower()] if category else [])
    for cat, words in CATEGORY_WORDS.items():
        if any(w in lab for lab in labels for w in words):
            return cat
    return "other"


def is_yes_no(o):
    return isinstance(o, list) and [str(x).strip().lower() for x in o] == ["yes", "no"]


def market_table(markets_path, finance_ids):
    m = pd.read_parquet(markets_path, columns=["condition_id", "known", "category", "tags", "outcomes"])
    tags = m.tags.map(lambda s: json.loads(s) if isinstance(s, str) else None)
    outcomes = m.outcomes.map(lambda s: json.loads(s) if isinstance(s, str) else None)
    cat = [("finance" if cid in finance_ids else category_of(t, c) if known else "unknown")
           for cid, known, t, c in zip(m.condition_id, m.known, tags, m.category)]
    return pd.DataFrame({
        "condition_id": m.condition_id, "cat": cat,
        "yes_label": [o[0] if is_yes_no(o) else None for o in outcomes],  # only a real Yes / No market has a YES
    })


def build(con, fills_glob, markets_df, wallet_map, cutoffs):
    """features for every (T in cutoffs, wallet_id) with any downloaded fill before T."""
    con.register("mk_df", markets_df)
    con.register("wmap_df", wallet_map)
    # explicit types: a column that is all-null in pandas would otherwise register as INTEGER
    con.execute("""CREATE OR REPLACE TEMP TABLE mk AS
        SELECT CAST(condition_id AS VARCHAR) AS condition_id, CAST(cat AS VARCHAR) AS cat,
               CAST(yes_label AS VARCHAR) AS yes_label
        FROM mk_df""")
    # a view, not a table: only the aggregate below reads it, and the full download is ~121M fills
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW xf AS
        SELECT w.wallet_id, CAST(to_timestamp(f.timestamp) AT TIME ZONE 'UTC' AS DATE) AS day,
               coalesce(mk.cat, 'unknown') AS cat, f.side = 'BUY' AS is_buy, f.maker, f.price,
               f.price * f.size AS usd, f.outcome = mk.yes_label AS is_yes
        FROM read_parquet('{fills_glob}') f
        JOIN wmap_df w ON w.wallet = lower(f.wallet)
        LEFT JOIN mk ON mk.condition_id = f.condition_id
        WHERE f.timestamp IS NOT NULL AND f.price IS NOT NULL AND f.size IS NOT NULL""")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily AS
        SELECT wallet_id, day, cat, count(*) AS n, sum(usd) AS usd,
               count(*) FILTER (WHERE is_buy) AS buys, count(*) FILTER (WHERE is_buy AND is_yes) AS yes_buys,
               count(*) FILTER (WHERE is_buy AND is_yes IS NOT NULL) AS labelled_buys,
               count(*) FILTER (WHERE is_buy AND price < 0.2) AS longshot_buys,
               count(*) FILTER (WHERE is_buy AND price > 0.8) AS fav_buys, count(*) FILTER (WHERE maker) AS maker_n
        FROM xf GROUP BY ALL""")
    parts = []
    for T in cutoffs:
        t = f"DATE '{T.isoformat()}'"
        parts.append(con.execute(f"""
            WITH d AS (SELECT * FROM daily WHERE day < {t}),
            act AS (
              SELECT wallet_id,
                sum(n) FILTER (WHERE day >= {t} - 7) AS xd_fills_7d, sum(n) FILTER (WHERE day >= {t} - 30) AS xd_fills_30d,
                sum(n) FILTER (WHERE day >= {t} - 90) AS xd_fills_90d, sum(usd) FILTER (WHERE day >= {t} - 7) AS xd_usd_7d,
                sum(usd) FILTER (WHERE day >= {t} - 30) AS xd_usd_30d, sum(usd) FILTER (WHERE day >= {t} - 90) AS usd90,
                count(DISTINCT day) FILTER (WHERE day >= {t} - 30) AS xd_days_active_30d,
                sum(n) FILTER (WHERE day >= {t} - 7 AND cat <> 'finance') AS xd_nonfin_fills_7d,
                date_diff('day', max(day), {t}) AS xd_days_since_last_fill,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'finance') AS u_fin,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'sports') AS u_sp,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'politics') AS u_pol,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'crypto') AS u_cr,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'other') AS u_ot,
                sum(usd) FILTER (WHERE day >= {t} - 90 AND cat = 'unknown') AS u_unk,
                sum(yes_buys) / nullif(sum(labelled_buys), 0) AS xd_yes_share,
                sum(longshot_buys) / nullif(sum(buys), 0) AS xd_longshot_share,
                sum(fav_buys) / nullif(sum(buys), 0) AS xd_favorite_share,
                sum(maker_n) / nullif(sum(n), 0) AS xd_maker_share
              FROM d GROUP BY wallet_id)
            SELECT {t} AS T, a.wallet_id, a.xd_fills_7d, a.xd_fills_30d, a.xd_fills_90d, a.xd_usd_7d, a.xd_usd_30d,
                   a.usd90 AS xd_usd_90d, a.xd_days_active_30d, a.xd_nonfin_fills_7d, a.xd_days_since_last_fill,
                   a.u_fin / nullif(a.usd90, 0) AS xd_share_finance_90d, a.u_sp / nullif(a.usd90, 0) AS xd_share_sports_90d,
                   a.u_pol / nullif(a.usd90, 0) AS xd_share_politics_90d, a.u_cr / nullif(a.usd90, 0) AS xd_share_crypto_90d,
                   a.u_ot / nullif(a.usd90, 0) AS xd_share_other_90d, a.u_unk / nullif(a.usd90, 0) AS xd_share_unknown_90d,
                   a.xd_yes_share, a.xd_longshot_share, a.xd_favorite_share, a.xd_maker_share
            FROM act a""").fetch_df())
    out = pd.concat(parts, ignore_index=True)
    for c in XD_FEATURES:  # windows with no activity are 0, not missing; ratios stay missing when undefined
        if c.startswith(("xd_fills_", "xd_usd_", "xd_days_active", "xd_nonfin")):
            out[c] = out[c].fillna(0)
    return out


def main():
    t0 = time.time()
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{corpus.DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={corpus.DUCKDB_THREADS}")
    con.execute(f"PRAGMA temp_directory='{TMP_DIR.as_posix()}'")
    finance_ids = set(pd.read_parquet(DATA / "markets.parquet", columns=["condition_id"]).condition_id)
    wallet_map = pd.read_parquet(DATA / "wallets.parquet").rename(columns={"id": "wallet_id"})
    wallet_map["wallet"] = wallet_map.wallet.str.lower()
    mk = market_table(XD_DIR / "markets.parquet", finance_ids)
    cutoffs = corpus.history_cutoffs() + corpus.cutoffs()
    feats = build(con, (XD_DIR / "fills_*.parquet").as_posix(), mk, wallet_map, cutoffs)
    feats.to_parquet(OUT, index=False)
    st = pd.read_parquet(XD_DIR / "wallets.parquet")
    print(f"wrote {OUT}: {len(feats):,} (cutoff, wallet) rows, {feats.wallet_id.nunique():,} wallets, "
          f"{len(cutoffs)} cutoffs; download statuses {st.status.value_counts().to_dict()}; "
          f"market categories {mk.cat.value_counts().to_dict()}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
