"""Build the Stage C training corpus: one row per (wallet, market, cutoff T) candidate pair,
with point-in-time features and forward-looking labels. Spec: ML_PLAN.md SS4, SS8, SS10, CORRECTED
by ML_AGENT_INSTRUCTIONS.md (2026-09-26) where the two conflict -- see stage_c/reports/phase1.md.

Phase-1 correction summary (ML_AGENT_INSTRUCTIONS.md SS1, SS2, SS4):
  * Signed TAKER flow is the primary target, not all-fill net. Section 1's audit (see
    audit_trade_accounting.py) found that a "regular" matched trade (one taker row + one maker
    row, same outcome, opposite side, identical price/size) cancels to EXACTLY zero in the
    all-fill net_yes_usd sum, by construction -- so all-fill net only reflects complementary
    mint/merge trades (where the matched rows sit on *different* outcomes) plus whatever the
    maker population happens to be doing, not "how much the crowd wants YES". Every label below
    is built in taker-only AND all-fill flavours; the taker one is canonical.
  * 7-day (primary) and 24-hour (secondary) labels are built in the same pass, both frozen now.
  * Sampled non-candidate ("tail") pairs get their real computed label, never a forced negative
    (this was already true of the original design's plain LEFT JOIN -- verified, not changed).
  * open_markets now falls back to "has a fill by T" when start_at is NULL (6.8% of markets),
    instead of silently excluding them -- see the metadata-availability audit in phase1.md.
  * "position" is not a valid word for a cumulative signed-$ sum here: no transfers, splits,
    merges or redemptions are reconstructed from this tape, so the pair-level running total is
    named pair_cum_*_flow_yes_usd, never "position".

Everything is computed in DuckDB straight off stage_c/data/{fills,markets}.parquet (built once
by export.py -- do not re-run it here). Nothing is pulled into pandas except the 56k-row markets
table (to add series_key/primary_tag/fed_dir, all cheap Python) and small id lists used to draw
the random-negative sample; the corpus itself is written straight from SQL with COPY, one cutoff
at a time, so peak memory is bounded by DuckDB's own spill-to-disk rather than by row count.

Cutoffs: every Monday 00:00 UTC from 2025-10-06 to 2026-09-14 (50 weeks), horizon 7 days.

Candidate sources (ML_PLAN SS4.2), a pair (w, m) is a candidate at T if any hold:
  c_market  w traded m in the 90 days before T
  c_event   w traded ANY market in m's event in the 90 days before T (superset of c_market,
            since m is trivially a member of its own event -- matches the reference numbers,
            which note the event row "includes the row above")
  c_series  w traded a market with the same question template (SS4.2) before T -- full
            history, not 90-day-limited (the plan does not cap this one)
  c_topic   w put >= 20% of its 90-day $ into m's primary tag AND traded >= $500 in that tag in
            90 days (see TOPIC_MIN_USD90 below -- a deviation from the plan, measured), AND m is
            one of the top 50 open markets in that tag by pre-T 7-day taker $
  c_random  200k uniform draws (with replacement) from universe x open markets; every unique
            non-candidate draw is kept (~198k) and weighted by 1 / its exact inclusion
            probability, so tail totals recover

same_market / same_event candidate generation is additionally restricted to markets that are
OPEN at T (only an open market can be traded in the next 7 days -- see open_markets below); the
*coverage* numbers used to reproduce ML_PLAN's reference table use the unrestricted historical
membership instead, since "w traded m before T" is a plain fact about the past, not about what's
tradeable now. Both are computed; see coverage_summary().

    python corpus.py --cutoff 2026-08-03      # build one cutoff (skips if the file exists)
    python corpus.py --cutoff 2026-08-03 --force
    python corpus.py --all                    # build every missing cutoff, in order
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_a"))
from build_snapshots import fed_direction  # noqa: E402  (reused verbatim, per CLAUDE.md)

DATA = Path(__file__).with_name("data")
FILLS = DATA / "fills.parquet"
MARKETS = DATA / "markets.parquet"
WALLETS = DATA / "wallets.parquet"
CORPUS_DIR = DATA / "corpus"
TMP_DIR = DATA / "tmp"
CUTOFFS_JSON = CORPUS_DIR / "cutoffs.json"
# History weeks before FIRST_CUTOFF, built with the same code into their own folder and log. Only the
# per-wallet models (phase2_prereg.md SS8) read them; cutoffs() and every shared model are unchanged.
HISTORY_DIR = DATA / "corpus_history"
HISTORY_JSON = HISTORY_DIR / "cutoffs.json"
HISTORY_FIRST = date(2024, 7, 1)
# DuckDB caps its buffers at this, not the process: peak RSS ran ~0.7GB above it. Lower both
# when the box is short on RAM; DuckDB spills to TMP_DIR and results are identical, only slower.
DUCKDB_MEM = os.environ.get("STAGE_C_DUCKDB_MEM", "2GB")
DUCKDB_THREADS = int(os.environ.get("STAGE_C_DUCKDB_THREADS", "8"))

FIRST_CUTOFF = date(2025, 10, 6)
LAST_CUTOFF = date(2026, 9, 14)
HORIZON_DAYS = 7
RANDOM_TARGET = 200_000
TOPIC_SHARE_MIN = 0.20
TOPIC_TOP_N = 50
# DEVIATION from the letter of ML_PLAN SS4.2: same-topic also requires >= $500 of 90-day $ in
# the tag, not just the >=20% share the plan specifies. Measured on T=2026-08-03 (see HANDOFF.md
# progress log): with no floor, 204,448 of 207,099 universe wallets (98.7%) clear a bare 20%
# share -- almost everyone trades in only one or two markets, so "20% of $ in one tag" is true
# of nearly the whole universe by construction, not a meaningful signal of topic affinity. That
# blew candidate rows out to 9.2M/cutoff (71% of the corpus) for a marginal recall contribution
# of 1,141 active pairs / $229k beyond what same_market+same_event already cover (1,427 pairs /
# $775k retained at this $500 floor -- 95% of the unique $ recall for 15% of the row count).
# same_series, by contrast, needed no such floor: 2.4M rows for 5,057 unique active pairs, ~17x
# more efficient per row than unfiltered same_topic.
TOPIC_MIN_USD90 = 500
ACTIVE_USD = 10.0
# Dual horizon, frozen 2026-09-26 per ML_AGENT_INSTRUCTIONS.md SS2: 7d is the primary, pre-
# registered experiment; 24h is the secondary one. Both are built in the same labels pass so
# there is one fills_fwd scan, not two.
HORIZONS = {"7d": timedelta(days=7), "24h": timedelta(hours=24)}

# Signed $ in YES terms: buy outcome 0 (Yes) or sell outcome 1 (No) is +, the reverse is -.
# Every finance market in this table has exactly 2 outcomes (checked against markets.parquet:
# len(outcomes) is always 2, fills.outcome_idx is always 0 or 1), so this covers every fill.
NET_YES = ("CASE WHEN f.outcome_idx=0 AND f.is_buy THEN f.price*f.size "
           "WHEN f.outcome_idx=0 AND NOT f.is_buy THEN -f.price*f.size "
           "WHEN f.outcome_idx=1 AND f.is_buy THEN -f.price*f.size "
           "ELSE f.price*f.size END")

# --------------------------------------------------------------------------------------------
# Series key: lowercase, strip month names / years / day-of-month dates / "week of ..." phrases,
# KEEP other numbers (strike prices, bps) so "WTI hits $105 in September" and "... in October"
# land on the same key but a $105 strike and a $110 strike do not.
MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|"
          "december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec")
_WEEK_OF = re.compile(
    rf"week of\s+(?:{MONTHS})\.?\s*\d{{1,2}}(?:st|nd|rd|th)?"
    rf"(?:\s*[-–—]\s*(?:{MONTHS})\.?\s*\d{{1,2}}(?:st|nd|rd|th)?)?"
    rf"(?:,?\s*\d{{4}})?"
)
_MONTH_DAY_YEAR = re.compile(rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?\b")
_MONTH_YEAR = re.compile(rf"\b(?:{MONTHS})\.?\s+\d{{4}}\b")
_BARE_MONTH = re.compile(rf"\b(?:{MONTHS})\b")
_BARE_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_ORDINAL_DAY = re.compile(r"\b\d{1,2}(st|nd|rd|th)\b")
_PUNCT = re.compile(r"[^a-z0-9$.%]+")
_SPACE = re.compile(r"\s+")


def series_key(question):
    q = (question or "").lower()
    q = _WEEK_OF.sub(" ", q)
    q = _MONTH_DAY_YEAR.sub(" ", q)
    q = _MONTH_YEAR.sub(" ", q)
    q = _BARE_MONTH.sub(" ", q)
    q = _BARE_YEAR.sub(" ", q)
    q = _ORDINAL_DAY.sub(" ", q)
    q = _PUNCT.sub(" ", q)
    return _SPACE.sub(" ", q).strip()


# Primary tag: Gamma's tags array runs from specific to generic, e.g.
# ['aapl','equities','daily','finance','hide-from-new','stocks'] or
# ['finance','oil','commodities','up-or-down', ...]. DENY lists the tags that describe a
# market's *format* (frequency, granularity, reward-program bucket) rather than its topic; the
# first tag not in that list is taken as the primary one. If every tag is generic, fall back to
# the first tag so primary_tag is never null on a market that has any tags at all.
DENY_TAGS = {
    "finance", "hide-from-new", "equities", "stocks", "weekly", "finance-updown",
    "pyth-finance", "daily", "multi-strikes", "hit-price", "up-or-down", "daily-close",
    "stock-prices", "monthly", "recurring", "mention-markets", "equity-daily-pyth",
    "monthly-hit", "all",
}


def primary_tag(tags):
    tags = list(tags) if tags is not None else []
    for t in tags:
        if t in DENY_TAGS or t.startswith("rewards-automation") or t.startswith("finance-rewards"):
            continue
        return t
    return tags[0] if tags else None


# --------------------------------------------------------------------------------------------
def connect(fills_path=FILLS):
    """One DuckDB connection, memory-capped per the machine's ~3GB free RAM (a server was
    already killed for low memory on this box -- see stage_c/HANDOFF.md)."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA disable_progress_bar")  # its \r-redrawn lines otherwise garble piped logs
    con.execute(f"PRAGMA memory_limit='{DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={DUCKDB_THREADS}")
    con.execute(f"PRAGMA temp_directory='{TMP_DIR.as_posix()}'")
    con.execute(f"CREATE OR REPLACE VIEW fills AS SELECT * FROM read_parquet('{fills_path.as_posix()}')")
    load_markets_x(con)
    return con


def load_markets_x(con):
    """markets.parquet (56k rows) plus derived, T-independent columns. Small enough to round-
    trip through pandas once; every later per-cutoff query joins against this table, not the
    original markets.parquet, so the regexes and fed_direction() only run once for the whole
    build, not once per cutoff."""
    df = con.execute(f"SELECT * FROM read_parquet('{MARKETS.as_posix()}')").fetch_df()
    df["event_key"] = [e if isinstance(e, str) and e else f"m:{i}" for e, i in zip(df["event_slug"], df["id"])]
    df["series_key"] = df["question"].map(series_key)
    df["primary_tag"] = df["tags"].map(primary_tag)
    df["fed_dir"] = df["question"].map(fed_direction)
    con.register("markets_x_df", df)
    con.execute("CREATE OR REPLACE TABLE markets_x AS SELECT * FROM markets_x_df")
    con.unregister("markets_x_df")


def cutoffs():
    n = (LAST_CUTOFF - FIRST_CUTOFF).days // 7 + 1
    return [FIRST_CUTOFF + timedelta(weeks=i) for i in range(n)]


def history_cutoffs():
    n = (FIRST_CUTOFF - HISTORY_FIRST).days // 7
    return [HISTORY_FIRST + timedelta(weeks=i) for i in range(n)]


# --------------------------------------------------------------------------------------------
def create_open_markets(con, T):
    """Temp table open_markets: markets started, not yet resolved and not yet ended at T (naive
    UTC datetime). Shared with market_panel.py so both use one eligibility rule.

    `start_at IS NULL` on 3,835/56,073 markets (6.8%) used to fail `start_at <= T` outright and
    silently drop the market from "open" regardless of whether it was actually trading. Audited
    on T=2026-08-03 (phase1.md SS2): of the 192 NULL-start_at markets that traded in this
    cutoff's (T,T+7d] window, 3,792/3,828 NULL-start_at markets overall (99.1%) already had a
    fill before T, i.e. they were open in every sense that matters except the metadata field.
    Fix: a NULL start_at market counts as started-by-T if it has any fill at or before T; this
    never *invents* a start date, it only stops a missing field from vetoing observed activity."""
    t = f"TIMESTAMP '{T.isoformat(sep=' ')}'"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE open_markets AS
        SELECT id AS market_id, event_slug, event_key, series_key, primary_tag, fed_dir AS mkt_fed_dir,
               fee_rate, neg_risk, start_at, end_at, resolved_at
        FROM markets_x
        WHERE (start_at <= {t}
               OR (start_at IS NULL AND id IN (SELECT DISTINCT market_id FROM fills WHERE ts <= {t})))
          AND (resolved_at IS NULL OR resolved_at > {t})
          AND (end_at IS NULL OR end_at > {t})
    """)


def build_cutoff(con, t_date, out_path=None, write=True):
    """Build one cutoff. Returns the summary dict logged to cutoffs.json. `t_date` is a
    datetime.date (the Monday); every timestamp comparison below is naive UTC, matching
    export.py's `ts AT TIME ZONE 'UTC'`."""
    t0 = time.time()
    T = datetime(t_date.year, t_date.month, t_date.day)
    T_end = T + timedelta(days=HORIZON_DAYS)
    T90, T30, T7, T24 = T - timedelta(days=90), T - timedelta(days=30), T - timedelta(days=7), T - timedelta(days=1)
    ts = lambda dt: f"TIMESTAMP '{dt.isoformat(sep=' ')}'"  # noqa: E731

    create_open_markets(con, T)

    # ---- rolling windows, chained so each is a filter on the previous (no re-scan of parquet)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fills90 AS
        SELECT f.wallet_id, f.market_id, f.outcome_idx, f.is_buy, f.price, f.size, f.ts, f.is_taker,
               mx.event_key, mx.primary_tag
        FROM fills f JOIN markets_x mx ON mx.id = f.market_id
        WHERE f.ts > {ts(T90)} AND f.ts <= {ts(T)}
    """)
    con.execute(f"CREATE OR REPLACE TEMP TABLE fills30 AS SELECT * FROM fills90 WHERE ts > {ts(T30)}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE fills7  AS SELECT * FROM fills30 WHERE ts > {ts(T7)}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE fills24 AS SELECT * FROM fills7  WHERE ts > {ts(T24)}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE fills_fwd AS SELECT * FROM fills WHERE ts > {ts(T)} AND ts <= {ts(T_end)}")

    # ---- universe: every wallet with >=1 finance fill in the 90 days before T --------------
    con.execute("CREATE OR REPLACE TEMP TABLE universe AS SELECT DISTINCT wallet_id FROM fills90")

    # ---- candidate source: same market (90d, unrestricted -- used for coverage) ------------
    con.execute("CREATE OR REPLACE TEMP TABLE hist_market90 AS SELECT DISTINCT wallet_id, market_id FROM fills90")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE cand_market AS
        SELECT h.wallet_id, h.market_id FROM hist_market90 h JOIN open_markets om ON om.market_id = h.market_id
    """)

    # ---- candidate source: same event (90d, unrestricted -- used for coverage too) ---------
    con.execute("CREATE OR REPLACE TEMP TABLE hist_event90 AS SELECT DISTINCT wallet_id, event_key FROM fills90")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE cand_event AS
        SELECT h.wallet_id, om.market_id FROM hist_event90 h JOIN open_markets om ON om.event_key = h.event_key
    """)

    # ---- candidate source: same series (full history before T, not 90d-limited) ------------
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_series AS
        SELECT DISTINCT f.wallet_id, mx.series_key
        FROM fills f JOIN markets_x mx ON mx.id = f.market_id
        WHERE f.ts <= {ts(T)} AND mx.series_key IN (SELECT DISTINCT series_key FROM open_markets)
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE cand_series AS
        SELECT ws.wallet_id, om.market_id FROM wallet_series ws JOIN open_markets om ON om.series_key = ws.series_key
    """)

    # ---- candidate source: same topic -------------------------------------------------------
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wallet_tag90 AS
        SELECT wallet_id, primary_tag, sum(price*size) usd FROM fills90 GROUP BY wallet_id, primary_tag
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wallet_topic_share AS
        SELECT t.wallet_id, t.primary_tag, t.usd / tot.total_usd AS share, tot.total_usd
        FROM wallet_tag90 t JOIN (SELECT wallet_id, sum(usd) total_usd FROM wallet_tag90 GROUP BY wallet_id) tot
             USING (wallet_id)
        WHERE tot.total_usd > 0
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE market_taker_7d AS
        SELECT market_id, sum(price*size) taker_usd_7d FROM fills7 WHERE is_taker GROUP BY market_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE tag_top50 AS
        SELECT primary_tag, market_id FROM (
            SELECT om.primary_tag, om.market_id,
                   row_number() OVER (PARTITION BY om.primary_tag
                                       ORDER BY coalesce(mt.taker_usd_7d, 0) DESC, om.market_id) rn
            FROM open_markets om LEFT JOIN market_taker_7d mt ON mt.market_id = om.market_id
        ) t WHERE rn <= {TOPIC_TOP_N}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cand_topic AS
        SELECT wt.wallet_id, tt.market_id
        FROM wallet_topic_share wt JOIN tag_top50 tt ON tt.primary_tag = wt.primary_tag
        WHERE wt.share >= {TOPIC_SHARE_MIN} AND wt.total_usd >= {TOPIC_MIN_USD90}
    """)

    # ---- union candidates with per-source flags ---------------------------------------------
    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidates AS
        SELECT wallet_id, market_id,
               bool_or(src = 'market') AS c_market, bool_or(src = 'event') AS c_event,
               bool_or(src = 'series') AS c_series, bool_or(src = 'topic') AS c_topic
        FROM (
            SELECT wallet_id, market_id, 'market' AS src FROM cand_market
            UNION ALL SELECT wallet_id, market_id, 'event' FROM cand_event
            UNION ALL SELECT wallet_id, market_id, 'series' FROM cand_series
            UNION ALL SELECT wallet_id, market_id, 'topic' FROM cand_topic
        ) GROUP BY wallet_id, market_id
    """)

    # ---- weighted random tail: drawn in Python from the small id lists, then anti-joined -------
    # ORDER BY matters: DISTINCT/filters on 8 threads return rows in varying order, and the same
    # seed over a reordered array draws different pairs. Unsorted, the sample was not reproducible
    # (the leak-test rebuild shared only ~64 of 200k tail pairs with the original).
    universe_ids = con.execute("SELECT wallet_id FROM universe ORDER BY wallet_id").fetchnumpy()["wallet_id"]
    open_ids = con.execute("SELECT market_id FROM open_markets ORDER BY market_id").fetchnumpy()["market_id"]
    n_universe, n_open = len(universe_ids), len(open_ids)
    rng = np.random.default_rng(int(t_date.strftime("%Y%m%d")))
    n_draw = min(RANDOM_TARGET, max(n_universe, 1) * max(n_open, 1))
    n_draw = max(n_draw, 1)
    w = rng.choice(universe_ids, size=n_draw, replace=True)
    m = rng.choice(open_ids, size=n_draw, replace=True)
    draw = pd.DataFrame({"wallet_id": w, "market_id": m}).drop_duplicates()
    con.register("rand_draw_df", draw)
    # Every non-candidate draw is kept. A LIMIT here would cut the sample to an arbitrary,
    # thread-order-dependent subset and make the inclusion probability below wrong (it was:
    # 230k draws truncated to 200k understated the tail weight by ~14%).
    con.execute("""
        CREATE OR REPLACE TEMP TABLE rand_pairs AS
        SELECT r.wallet_id, r.market_id FROM rand_draw_df r
        ANTI JOIN candidates c ON c.wallet_id = r.wallet_id AND c.market_id = r.market_id
    """)
    con.unregister("rand_draw_df")
    n_candidates = con.execute("SELECT count(*) FROM candidates").fetchone()[0]
    n_random = con.execute("SELECT count(*) FROM rand_pairs").fetchone()[0]
    # Exact (Horvitz-Thompson) inclusion probability, not the K/M approximation: n_draw = K
    # independent uniform draws with replacement from the full universe x open_markets grid
    # (size M); a *specific* non-candidate pair is included at least once with probability
    # p_incl = 1 - ((M-1)/M)^K. weight = 1/p_incl is the same for every random row here because
    # the draw is i.i.d. uniform over the whole grid (every pair, candidate or not, has the same
    # per-draw probability 1/M) -- it is not assumed to be uniform, it follows from the sampler.
    # log1p keeps this stable for M in the hundreds of millions and K ~ 2.3e5.
    grid_size = n_universe * n_open
    if grid_size > 0 and n_draw > 0:
        p_incl = -np.expm1(n_draw * np.log1p(-1.0 / grid_size))
    else:
        p_incl = 1.0
    ht_weight = (1.0 / p_incl) if p_incl > 0 else 0.0
    # Old, simpler approximation kept only as a printed cross-check: non_cand_total / n_random.
    # With no truncation it should agree with ht_weight to within sampling noise (~0.2%); a
    # large gap means the sampler and the weight have drifted apart again.
    non_cand_total = grid_size - n_candidates
    approx_weight = (non_cand_total / n_random) if n_random else 0.0
    rand_weight = ht_weight
    seed = int(t_date.strftime("%Y%m%d"))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE full_pairs AS
        SELECT wallet_id, market_id, c_market, c_event, c_series, c_topic, FALSE AS c_random, 1.0 AS sample_weight
        FROM candidates
        UNION ALL
        SELECT wallet_id, market_id, FALSE, FALSE, FALSE, FALSE, TRUE, {rand_weight}
        FROM rand_pairs
    """)

    # ---- wallet features (all from fills with ts <= T) --------------------------------------
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wallet_act90 AS
        SELECT wallet_id, count(*) fills_90d, count(DISTINCT market_id) markets_90d, sum(price*size) usd_90d
        FROM fills90 GROUP BY wallet_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wallet_act30 AS
        SELECT wallet_id, count(*) fills_30d, count(DISTINCT market_id) markets_30d, sum(price*size) usd_30d
        FROM fills30 GROUP BY wallet_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wallet_act7 AS
        SELECT wallet_id, count(*) fills_7d, count(DISTINCT market_id) markets_7d, sum(price*size) usd_7d
        FROM fills7 GROUP BY wallet_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_lifetime AS
        SELECT f.wallet_id,
               min(f.ts) first_fill_ts, max(f.ts) last_fill_ts,
               sum(CASE WHEN NOT f.is_taker THEN 1 ELSE 0 END)::DOUBLE / count(*) AS maker_share,
               sum(f.price*f.size) FILTER (WHERE f.is_buy AND f.outcome_idx = 0)
                   / NULLIF(sum(f.price*f.size) FILTER (WHERE f.is_buy), 0) AS yes_share,
               sum(f.price*f.size) FILTER (WHERE f.is_buy AND f.price > 0.5)
                   / NULLIF(sum(f.price*f.size) FILTER (WHERE f.is_buy), 0) AS favorite_share,
               sum(f.price*f.size) FILTER (WHERE f.is_buy)
                   / NULLIF(sum(f.size) FILTER (WHERE f.is_buy), 0) AS avg_entry_price,
               median(f.price*f.size) AS median_fill_usd,
               quantile_cont(f.price*f.size, 0.9) AS p90_fill_usd,
               sum(f.price*f.size * (CASE WHEN f.outcome_idx = 0 THEN mx.fed_dir ELSE -mx.fed_dir END))
                   FILTER (WHERE f.is_buy AND mx.fed_dir != 0)
                   / NULLIF(sum(f.price*f.size) FILTER (WHERE f.is_buy AND mx.fed_dir != 0), 0) AS wallet_fed_lean
        FROM fills f JOIN markets_x mx ON mx.id = f.market_id
        WHERE f.ts <= {ts(T)}
        GROUP BY f.wallet_id
    """)
    # Skill, point in time: resolved markets only, edge = payout share - entry price, over BUYS.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_skill AS
        WITH positions AS (
            SELECT f.wallet_id, f.market_id, f.outcome_idx,
                   sum(f.size) FILTER (WHERE f.is_buy) buy_size,
                   sum(f.price*f.size) FILTER (WHERE f.is_buy) buy_cost
            FROM fills f JOIN markets_x mx ON mx.id = f.market_id
            WHERE f.ts <= {ts(T)} AND mx.resolved_at IS NOT NULL AND mx.resolved_at <= {ts(T)}
            GROUP BY f.wallet_id, f.market_id, f.outcome_idx
            HAVING sum(f.size) FILTER (WHERE f.is_buy) > 0
        ), scored AS (
            SELECT p.wallet_id,
                   mx.payouts[p.outcome_idx + 1] / list_sum(mx.payouts) AS value,
                   p.buy_cost / p.buy_size AS price
            FROM positions p JOIN markets_x mx ON mx.id = p.market_id
            WHERE mx.payouts IS NOT NULL AND list_sum(mx.payouts) > 0
        )
        SELECT wallet_id, count(*) resolved_bets, count(*) resolved_markets,
               avg((value >= 0.99)::INT) win_rate, avg(value - price) edge_per_bet
        FROM scored GROUP BY wallet_id
    """)
    # NOTE: resolved_markets here counts resolved (wallet, market, outcome) positions, which is
    # a very close but not exact stand-in for distinct resolved markets (one market can have at
    # most 2 outcomes and a wallet holding both is rare); documented in HANDOFF as a deviation.

    # ---- market features ----------------------------------------------------------------------
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE market_last_price AS
        SELECT market_id, arg_max(CASE WHEN outcome_idx = 0 THEN price ELSE 1 - price END, ts) AS last_price
        FROM fills WHERE ts <= {ts(T)} AND market_id IN (SELECT market_id FROM open_markets) GROUP BY market_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE market_price_24h AS
        SELECT market_id, arg_max(CASE WHEN outcome_idx = 0 THEN price ELSE 1 - price END, ts) AS price_24h_ago
        FROM fills WHERE ts <= {ts(T24)} AND market_id IN (SELECT market_id FROM open_markets) GROUP BY market_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE market_price_7d AS
        SELECT market_id, arg_max(CASE WHEN outcome_idx = 0 THEN price ELSE 1 - price END, ts) AS price_7d_ago
        FROM fills WHERE ts <= {ts(T7)} AND market_id IN (SELECT market_id FROM open_markets) GROUP BY market_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE market_taker_24h AS
        SELECT market_id, sum(price*size) taker_usd_24h FROM fills24 WHERE is_taker GROUP BY market_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE market_traders_7d AS
        SELECT market_id, count(DISTINCT wallet_id) traders_7d FROM fills7 GROUP BY market_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE om AS
        SELECT o.*,
               date_diff('day', o.start_at, {ts(T)}) AS mkt_days_since_start,
               CASE WHEN o.end_at IS NULL THEN NULL ELSE date_diff('day', {ts(T)}, o.end_at) END AS mkt_days_to_end,
               coalesce(mev.n_siblings, 1) AS mkt_markets_in_event,
               lp.last_price AS mkt_last_price,
               lp.last_price - p24.price_24h_ago AS mkt_price_chg_24h,
               lp.last_price - p7.price_7d_ago AS mkt_price_chg_7d,
               coalesce(t24.taker_usd_24h, 0) AS mkt_taker_usd_24h,
               coalesce(mt7.taker_usd_7d, 0) AS mkt_taker_usd_7d,
               coalesce(tr7.traders_7d, 0) AS mkt_traders_7d
        FROM open_markets o
        LEFT JOIN market_last_price lp ON lp.market_id = o.market_id
        LEFT JOIN market_price_24h p24 ON p24.market_id = o.market_id
        LEFT JOIN market_price_7d p7 ON p7.market_id = o.market_id
        LEFT JOIN market_taker_24h t24 ON t24.market_id = o.market_id
        LEFT JOIN market_taker_7d mt7 ON mt7.market_id = o.market_id
        LEFT JOIN market_traders_7d tr7 ON tr7.market_id = o.market_id
        LEFT JOIN (SELECT event_key, count(*) n_siblings FROM markets_x GROUP BY event_key) mev
               ON mev.event_key = o.event_key
    """)

    # ---- pair features -------------------------------------------------------------------------
    # Named *flow*, not "position": this is a running SUM of signed $ across fills, with no
    # reconstruction of transfers, splits, merges or redemptions -- it can disagree with the
    # wallet's actual token holdings and must not be read as one. See module docstring / SS1.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_open_market_flow AS
        SELECT f.wallet_id, f.market_id,
               sum({NET_YES}) cum_flow_yes_usd,
               sum({NET_YES}) FILTER (WHERE f.is_taker) cum_taker_flow_yes_usd,
               count(*) fills_in_market, max(f.ts) last_fill_ts
        FROM fills f WHERE f.ts <= {ts(T)} AND f.market_id IN (SELECT market_id FROM open_markets)
        GROUP BY f.wallet_id, f.market_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_event_hist AS
        SELECT f.wallet_id, mx.event_key, sum({NET_YES}) net_yes_usd, count(*) fills
        FROM fills f JOIN markets_x mx ON mx.id = f.market_id
        WHERE f.ts <= {ts(T)} AND mx.event_key IN (SELECT DISTINCT event_key FROM open_markets)
        GROUP BY f.wallet_id, mx.event_key
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wallet_series_hist AS
        SELECT f.wallet_id, mx.series_key, sum({NET_YES}) net_yes_usd, count(*) fills
        FROM fills f JOIN markets_x mx ON mx.id = f.market_id
        WHERE f.ts <= {ts(T)} AND mx.series_key IN (SELECT DISTINCT series_key FROM open_markets)
        GROUP BY f.wallet_id, mx.series_key
    """)

    # ---- labels: fills strictly after T, up to and including T + 7d, both horizons in one pass -
    # Primary target is signed TAKER flow (ML_AGENT_INSTRUCTIONS.md SS1): a taker actively crossed
    # the spread to act, so taker_net_yes_usd is the closest thing this tape has to "demand". The
    # all-fill net_yes_usd is kept as a secondary/reference column (it is what the maker+taker
    # audit in phase1.md shows is NOT a clean demand measure) and maker_net_yes_usd (= all - taker)
    # as an auxiliary target/feature. Every sampled random pair gets these same real, computed
    # labels -- there is no special-cased "sampled pairs are negative" branch anywhere below.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE labels AS
        SELECT f.wallet_id, f.market_id,
               sum(f.price*f.size) gross_usd_7d,
               sum(f.price*f.size) FILTER (WHERE f.ts <= {ts(T + HORIZONS['24h'])}) gross_usd_24h,
               sum(f.price*f.size) FILTER (WHERE f.is_taker) taker_gross_usd_7d,
               sum(f.price*f.size) FILTER (WHERE f.is_taker AND f.ts <= {ts(T + HORIZONS['24h'])}) taker_gross_usd_24h,
               sum({NET_YES}) net_yes_usd_7d,
               sum({NET_YES}) FILTER (WHERE f.ts <= {ts(T + HORIZONS['24h'])}) net_yes_usd_24h,
               sum({NET_YES}) FILTER (WHERE f.is_taker) taker_net_yes_usd_7d,
               sum({NET_YES}) FILTER (WHERE f.is_taker AND f.ts <= {ts(T + HORIZONS['24h'])}) taker_net_yes_usd_24h
        FROM fills_fwd f GROUP BY f.wallet_id, f.market_id
    """)

    # ---- assemble + write ------------------------------------------------------------------------
    out_path = out_path or (CORPUS_DIR / f"T={t_date.isoformat()}.parquet")
    select = f"""
        SELECT
            DATE '{t_date.isoformat()}' AS T, fp.wallet_id, fp.market_id, om.event_slug,
            fp.sample_weight, fp.c_market, fp.c_event, fp.c_series, fp.c_topic, fp.c_random,

            coalesce(a7.fills_7d, 0) AS fills_7d, coalesce(a30.fills_30d, 0) AS fills_30d,
            coalesce(a90.fills_90d, 0) AS fills_90d,
            coalesce(a7.markets_7d, 0) AS markets_7d, coalesce(a30.markets_30d, 0) AS markets_30d,
            coalesce(a90.markets_90d, 0) AS markets_90d,
            coalesce(a7.usd_7d, 0) AS usd_7d, coalesce(a30.usd_30d, 0) AS usd_30d, coalesce(a90.usd_90d, 0) AS usd_90d,
            date_diff('day', wl.last_fill_ts, {ts(T)}) AS days_since_last_fill,
            date_diff('day', wl.first_fill_ts, {ts(T)}) AS tenure_days,
            wl.maker_share, wl.yes_share, wl.favorite_share, wl.avg_entry_price,
            wl.median_fill_usd, wl.p90_fill_usd, wl.wallet_fed_lean,
            coalesce(sk.resolved_markets, 0) AS resolved_markets, sk.win_rate, sk.edge_per_bet,

            om.mkt_last_price, om.mkt_price_chg_24h, om.mkt_price_chg_7d,
            om.mkt_taker_usd_24h, om.mkt_taker_usd_7d, om.mkt_traders_7d,
            om.mkt_days_since_start, om.mkt_days_to_end, om.mkt_markets_in_event,
            om.neg_risk AS mkt_neg_risk, om.fee_rate AS mkt_fee_rate, om.primary_tag AS mkt_primary_tag,
            om.mkt_fed_dir,

            coalesce(pos.cum_flow_yes_usd, 0) AS pair_cum_flow_yes_usd,
            coalesce(pos.cum_taker_flow_yes_usd, 0) AS pair_cum_taker_flow_yes_usd,
            coalesce(pos.fills_in_market, 0) AS pair_fills_in_market,
            date_diff('day', pos.last_fill_ts, {ts(T)}) AS pair_days_since_last_fill,
            coalesce(evh.net_yes_usd, 0) - coalesce(pos.cum_flow_yes_usd, 0) AS pair_event_sibling_net_yes_usd,
            coalesce(evh.fills, 0) - coalesce(pos.fills_in_market, 0) AS pair_event_sibling_fills,
            coalesce(sph.net_yes_usd, 0) - coalesce(pos.cum_flow_yes_usd, 0) AS pair_series_sibling_net_yes_usd,
            coalesce(sph.fills, 0) - coalesce(pos.fills_in_market, 0) AS pair_series_sibling_fills,
            coalesce(wts.share, 0) AS pair_topic_share,
            abs(coalesce(wl.avg_entry_price, om.mkt_last_price) - om.mkt_last_price) AS pair_price_fit,

            -- Labels: taker_* is the canonical (primary) target; net_yes_usd_* / maker_net_yes_usd_*
            -- are kept as secondary/reference columns (see phase1.md SS1 on why all-fill net is not
            -- a clean demand measure). active_taker_*/direction_taker_* are the canonical activity
            -- and direction labels; active_any_*/direction_any_* reproduce the original (all-fill,
            -- no distinction from maker flow) definition for comparison only.
            coalesce(lb.gross_usd_7d, 0) AS gross_usd_7d, coalesce(lb.taker_gross_usd_7d, 0) AS taker_gross_usd_7d,
            coalesce(lb.net_yes_usd_7d, 0) AS net_yes_usd_7d, coalesce(lb.taker_net_yes_usd_7d, 0) AS taker_net_yes_usd_7d,
            coalesce(lb.net_yes_usd_7d, 0) - coalesce(lb.taker_net_yes_usd_7d, 0) AS maker_net_yes_usd_7d,
            (coalesce(lb.gross_usd_7d, 0) >= {ACTIVE_USD}) AS active_any_7d,
            (coalesce(lb.taker_gross_usd_7d, 0) >= {ACTIVE_USD}) AS active_taker_7d,
            CASE WHEN abs(coalesce(lb.net_yes_usd_7d, 0)) >= {ACTIVE_USD} THEN sign(lb.net_yes_usd_7d) ELSE NULL END AS direction_any_7d,
            CASE WHEN abs(coalesce(lb.taker_net_yes_usd_7d, 0)) >= {ACTIVE_USD} THEN sign(lb.taker_net_yes_usd_7d) ELSE NULL END AS direction_taker_7d,

            coalesce(lb.gross_usd_24h, 0) AS gross_usd_24h, coalesce(lb.taker_gross_usd_24h, 0) AS taker_gross_usd_24h,
            coalesce(lb.net_yes_usd_24h, 0) AS net_yes_usd_24h, coalesce(lb.taker_net_yes_usd_24h, 0) AS taker_net_yes_usd_24h,
            coalesce(lb.net_yes_usd_24h, 0) - coalesce(lb.taker_net_yes_usd_24h, 0) AS maker_net_yes_usd_24h,
            (coalesce(lb.gross_usd_24h, 0) >= {ACTIVE_USD}) AS active_any_24h,
            (coalesce(lb.taker_gross_usd_24h, 0) >= {ACTIVE_USD}) AS active_taker_24h,
            CASE WHEN abs(coalesce(lb.net_yes_usd_24h, 0)) >= {ACTIVE_USD} THEN sign(lb.net_yes_usd_24h) ELSE NULL END AS direction_any_24h,
            CASE WHEN abs(coalesce(lb.taker_net_yes_usd_24h, 0)) >= {ACTIVE_USD} THEN sign(lb.taker_net_yes_usd_24h) ELSE NULL END AS direction_taker_24h

        FROM full_pairs fp
        JOIN om ON om.market_id = fp.market_id
        LEFT JOIN wallet_act7 a7 ON a7.wallet_id = fp.wallet_id
        LEFT JOIN wallet_act30 a30 ON a30.wallet_id = fp.wallet_id
        LEFT JOIN wallet_act90 a90 ON a90.wallet_id = fp.wallet_id
        LEFT JOIN wallet_lifetime wl ON wl.wallet_id = fp.wallet_id
        LEFT JOIN wallet_skill sk ON sk.wallet_id = fp.wallet_id
        LEFT JOIN wallet_open_market_flow pos ON pos.wallet_id = fp.wallet_id AND pos.market_id = fp.market_id
        LEFT JOIN wallet_event_hist evh ON evh.wallet_id = fp.wallet_id AND evh.event_key = om.event_key
        LEFT JOIN wallet_series_hist sph ON sph.wallet_id = fp.wallet_id AND sph.series_key = om.series_key
        LEFT JOIN wallet_topic_share wts ON wts.wallet_id = fp.wallet_id AND wts.primary_tag = om.primary_tag
        LEFT JOIN labels lb ON lb.wallet_id = fp.wallet_id AND lb.market_id = fp.market_id
    """
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({select}) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        n_rows = con.execute(f"SELECT count(*) FROM read_parquet('{out_path.as_posix()}')").fetchone()[0]
    else:
        n_rows = con.execute(f"SELECT count(*) FROM ({select})").fetchone()[0]

    n_dup_pairs = con.execute(f"""
        SELECT count(*) FROM (SELECT wallet_id, market_id, count(*) n FROM ({select})
                               GROUP BY 1, 2 HAVING count(*) > 1) t
    """).fetchone()[0]

    summary = coverage_summary(con, t_date, T, T_end)
    summary.update({
        "T": t_date.isoformat(), "rows": n_rows, "universe": n_universe, "open_markets": n_open,
        "candidate_pairs": n_candidates, "duplicate_pair_rows": n_dup_pairs,
        "random": {
            "seed": seed, "grid_size": int(grid_size), "draw_attempts_K": int(n_draw),
            "sampled_unique": int(n_random), "inclusion_prob": float(p_incl),
            "sample_weight_ht": float(ht_weight), "sample_weight_approx": float(approx_weight),
        },
        "random_pairs": n_random, "random_weight": rand_weight,
        "market_reconciliation": market_reconciliation(con, T),
        "coverage_buckets_taker_10_7d": coverage_buckets(con),
        "seconds": round(time.time() - t0, 1),
    })
    return summary


def market_reconciliation(con, T):
    """Reconcile markets that actually traded in (T, T+7d] against open_markets (eligible at T):
    how much of the gap is genuinely-new markets (start after T, correctly excluded) versus a
    metadata inconsistency (already resolved/ended per the CURRENT record, yet still traded) --
    ML_AGENT_INSTRUCTIONS.md SS2/SS3's explicit ask ("reconcile 3,478 traded vs 2,910 eligible")."""
    Ts = f"TIMESTAMP '{T.isoformat(sep=' ')}'"
    row = con.execute(f"""
        WITH traded AS (SELECT DISTINCT market_id FROM fills_fwd)
        SELECT
            (SELECT count(*) FROM traded) AS traded_markets,
            (SELECT count(*) FROM open_markets) AS open_eligible_markets,
            (SELECT count(*) FROM open_markets WHERE market_id IN (SELECT market_id FROM traded)) AS intersection,
            (SELECT count(*) FROM open_markets WHERE market_id NOT IN (SELECT market_id FROM traded)) AS open_but_dormant,
            sum(CASE WHEN m.start_at > {Ts} THEN 1 ELSE 0 END) AS traded_not_open_started_after_T,
            sum(CASE WHEN m.resolved_at IS NOT NULL AND m.resolved_at <= {Ts} THEN 1 ELSE 0 END)
                AS traded_not_open_resolved_by_T,
            sum(CASE WHEN m.end_at IS NOT NULL AND m.end_at <= {Ts} THEN 1 ELSE 0 END)
                AS traded_not_open_ended_by_T,
            count(*) AS traded_not_open_total
        FROM traded t JOIN markets_x m ON m.id = t.market_id
        WHERE t.market_id NOT IN (SELECT market_id FROM open_markets)
    """).fetchone()
    cols = ["traded_markets", "open_eligible_markets", "intersection", "open_but_dormant",
            "traded_not_open_started_after_T", "traded_not_open_resolved_by_T",
            "traded_not_open_ended_by_T", "traded_not_open_total"]
    return dict(zip(cols, row))


def coverage_buckets(con):
    """Every taker-active (>= $10, 7d) pair tagged with the first bucket that applies, as shares of
    pairs, taker $ and |net taker flow|. |net| is the share that matters for a consensus of signed
    flow: gross can be dominated by wallets trading both sides (T=2026-01-05: wallets outside the
    universe were 45% of taker $ but 7% of |net|). 'candidate' is tested before the universe
    because same-series candidates come from full pre-T history. Leaves temp table active_buckets
    (coverage_exact.py reads it)."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE active_buckets AS
        SELECT l.wallet_id, l.market_id, l.taker_gross_usd_7d AS usd, l.taker_net_yes_usd_7d AS net,
               CASE WHEN om.market_id IS NULL THEN 'market_not_open_at_T'
                    WHEN c.wallet_id IS NOT NULL THEN 'candidate'
                    WHEN u.wallet_id IS NULL THEN 'wallet_outside_universe'
                    ELSE 'eligible_missed' END AS bucket
        FROM labels l
        LEFT JOIN open_markets om ON om.market_id = l.market_id
        LEFT JOIN universe u ON u.wallet_id = l.wallet_id
        LEFT JOIN candidates c ON c.wallet_id = l.wallet_id AND c.market_id = l.market_id
        WHERE l.taker_gross_usd_7d >= {ACTIVE_USD}
    """)
    tot_n, tot_usd, tot_abs = con.execute("SELECT count(*), sum(usd), sum(abs(net)) FROM active_buckets").fetchone()
    if not tot_n:
        return {}
    return {bucket: {"pairs": n / tot_n, "usd": usd / tot_usd, "abs_net": (a / tot_abs) if tot_abs else None}
            for bucket, n, usd, a in con.execute(
                "SELECT bucket, count(*), sum(usd), sum(abs(net)) FROM active_buckets GROUP BY 1").fetchall()}


def coverage_summary(con, t_date, T, T_end):
    """Real active pairs/$ in (T, T+7d], any-fill and >=$10, and how much of that is covered by
    the universe / by each *unrestricted* candidate source -- the numbers ML_PLAN.md SS10 and
    HANDOFF.md's reproduction table ask for. Also the corpus's own (open-market-restricted)
    candidate recall by source, which is the operationally relevant number for training."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE real_active_any AS
        SELECT wallet_id, market_id, sum(price*size) gross,
               sum(price*size) FILTER (WHERE is_taker) taker_gross
        FROM fills_fwd GROUP BY wallet_id, market_id
    """)

    def agg(floor, taker_only=False):
        col = "taker_gross" if taker_only else "gross"
        cond = f"{col} >= {floor}" if floor else f"{col} > 0"
        row = con.execute(f"""
            SELECT count(*), count(DISTINCT wallet_id), count(DISTINCT market_id), coalesce(sum({col}), 0),
                   sum(CASE WHEN wallet_id IN (SELECT wallet_id FROM universe) THEN 1 ELSE 0 END),
                   sum(CASE WHEN wallet_id IN (SELECT wallet_id FROM universe) THEN {col} ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM hist_market90)
                            THEN 1 ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM hist_market90)
                            THEN {col} ELSE 0 END),
                   sum(CASE WHEN (wallet_id, m.event_key) IN (SELECT wallet_id, event_key FROM hist_event90)
                            THEN 1 ELSE 0 END),
                   sum(CASE WHEN (wallet_id, m.event_key) IN (SELECT wallet_id, event_key FROM hist_event90)
                            THEN {col} ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM candidates)
                            THEN 1 ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM candidates)
                            THEN {col} ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM cand_series)
                            THEN 1 ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM cand_series)
                            THEN {col} ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM cand_topic)
                            THEN 1 ELSE 0 END),
                   sum(CASE WHEN (wallet_id, market_id) IN (SELECT wallet_id, market_id FROM cand_topic)
                            THEN {col} ELSE 0 END)
            FROM real_active_any ra JOIN markets_x m ON m.id = ra.market_id
            WHERE {cond}
        """).fetchone()
        (pairs, wallets, markets, usd, p_uni, u_uni, p_mkt, u_mkt, p_evt, u_evt,
         p_cand, u_cand, p_ser, u_ser, p_top, u_top) = row
        pct = lambda a, b: (a / b) if b else None  # noqa: E731
        return {
            "pairs": pairs, "wallets": wallets, "markets": markets, "usd": round(usd, 2),
            "coverage": {
                "universe_90d":  {"pairs": pct(p_uni, pairs), "usd": pct(u_uni, usd)},
                "same_market":   {"pairs": pct(p_mkt, pairs), "usd": pct(u_mkt, usd)},
                "same_event":    {"pairs": pct(p_evt, pairs), "usd": pct(u_evt, usd)},
                "same_series":   {"pairs": pct(p_ser, pairs), "usd": pct(u_ser, usd)},
                "same_topic":    {"pairs": pct(p_top, pairs), "usd": pct(u_top, usd)},
                "any_candidate_restricted": {"pairs": pct(p_cand, pairs), "usd": pct(u_cand, usd)},
            },
        }

    # active_any / active_10: the ORIGINAL (all-fill) definition, kept to reproduce ML_PLAN's
    # reference numbers. active_taker_10: the CORRECTED, canonical definition (taker gross, the
    # primary target) -- report both, per ML_AGENT_INSTRUCTIONS.md SS2 ("still reproduce the old
    # reference numbers... then report the corrected versions next to them").
    excluded_taker_usd = con.execute("""
        SELECT coalesce(sum(taker_gross), 0) FROM real_active_any WHERE taker_gross > 0 AND taker_gross < 10
    """).fetchone()[0]
    total_taker_usd = con.execute("SELECT coalesce(sum(taker_gross), 0) FROM real_active_any").fetchone()[0]
    return {
        "active_any": agg(0), "active_10": agg(ACTIVE_USD),
        "active_taker_any": agg(0, taker_only=True), "active_taker_10": agg(ACTIVE_USD, taker_only=True),
        "excluded_subthreshold_taker_usd": round(excluded_taker_usd, 2),
        "excluded_subthreshold_taker_usd_share": (excluded_taker_usd / total_taker_usd) if total_taker_usd else None,
    }


# --------------------------------------------------------------------------------------------
REFERENCE_2026_08_03 = {
    "active_pairs": 100_361, "wallets": 22_154, "markets": 3_478, "usd": 20_346_612,
    "universe": 207_099, "open_markets": 2_910,
    "coverage": {"universe_90d": (0.90, 0.95), "same_market": (0.22, 0.51), "same_event": (0.30, 0.62)},
}


def print_reproduction(summary):
    """Compare the any-fill numbers for T=2026-08-03 against HANDOFF.md's reference table, then
    print the corrected (taker-primary, NULL-start_at-fixed) versions next to them, per
    ML_AGENT_INSTRUCTIONS.md SS2."""
    r = REFERENCE_2026_08_03
    a = summary["active_any"]
    print("\n=== Reproduction check: T=2026-08-03 (any-fill, no $10 floor, ORIGINAL definition) ===")
    print(f"  active pairs   got {a['pairs']:>10,}   ref {r['active_pairs']:>10,}")
    print(f"  wallets        got {a['wallets']:>10,}   ref {r['wallets']:>10,}")
    print(f"  markets        got {a['markets']:>10,}   ref {r['markets']:>10,}")
    print(f"  usd            got {a['usd']:>14,.0f}   ref {r['usd']:>14,.0f}")
    print(f"  universe (90d) got {summary['universe']:>10,}   ref {r['universe']:>10,}")
    print(f"  open markets   got {summary['open_markets']:>10,}   ref {r['open_markets']:>10,}")
    for k, (pp, pu) in r["coverage"].items():
        c = a["coverage"][k]
        print(f"  {k:14s} pairs got {c['pairs']:.2%}  ref {pp:.0%}   |   usd got {c['usd']:.2%}  ref {pu:.0%}")
    print("=== $10-floor version (all-fill gross, ORIGINAL definition) ===")
    b = summary["active_10"]
    print(f"  active pairs {b['pairs']:,}   wallets {b['wallets']:,}   markets {b['markets']:,}   "
          f"usd {b['usd']:,.0f}")
    for k in ("universe_90d", "same_market", "same_event", "same_series", "same_topic"):
        c = b["coverage"][k]
        print(f"  {k:14s} pairs {c['pairs']:.2%}   usd {c['usd']:.2%}")

    print("\n=== CORRECTED numbers (taker gross, primary target; open_markets w/ NULL-start_at fix) ===")
    ta, tb = summary["active_taker_any"], summary["active_taker_10"]
    print(f"  any-taker-fill: pairs {ta['pairs']:,}  wallets {ta['wallets']:,}  markets {ta['markets']:,}  "
          f"taker usd {ta['usd']:,.0f}")
    print(f"  >=$10 taker:    pairs {tb['pairs']:,}  wallets {tb['wallets']:,}  markets {tb['markets']:,}  "
          f"taker usd {tb['usd']:,.0f}")
    for k in ("universe_90d", "same_market", "same_event", "same_series", "same_topic"):
        c = tb["coverage"][k]
        print(f"  {k:14s} pairs {c['pairs']:.2%}   usd {c['usd']:.2%}")
    print(f"  excluded sub-$10 taker $ : {summary['excluded_subthreshold_taker_usd']:,.0f} "
          f"({(summary['excluded_subthreshold_taker_usd_share'] or 0):.2%} of total taker $ traded)")
    mr = summary["market_reconciliation"]
    print(f"  market reconciliation: traded={mr['traded_markets']:,} open_eligible={mr['open_eligible_markets']:,} "
          f"intersection={mr['intersection']:,} open_but_dormant={mr['open_but_dormant']:,}")
    print(f"    traded-not-open breakdown: started_after_T={mr['traded_not_open_started_after_T']:,} "
          f"resolved_by_T={mr['traded_not_open_resolved_by_T']:,} ended_by_T={mr['traded_not_open_ended_by_T']:,} "
          f"(of {mr['traded_not_open_total']:,} total)")
    print(f"  duplicate (wallet,market) rows in output: {summary['duplicate_pair_rows']} (must be 0)")
    rs = summary["random"]
    print(f"  random sampling: seed={rs['seed']} grid_size={rs['grid_size']:,} K={rs['draw_attempts_K']:,} "
          f"unique_sampled={rs['sampled_unique']:,} p_incl={rs['inclusion_prob']:.6e} "
          f"weight_HT={rs['sample_weight_ht']:.2f} weight_approx={rs['sample_weight_approx']:.2f}")


def load_cutoffs_json(path=CUTOFFS_JSON):
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_cutoffs_json(d, path=CUTOFFS_JSON):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", help="YYYY-MM-DD, a Monday in the cutoff list")
    ap.add_argument("--all", action="store_true", help="build every cutoff not already on disk")
    ap.add_argument("--force", action="store_true", help="rebuild even if the parquet file exists")
    ap.add_argument("--history", action="store_true",
                    help=f"build the history weeks {HISTORY_FIRST} .. {FIRST_CUTOFF - timedelta(weeks=1)} into {HISTORY_DIR.name}/")
    args = ap.parse_args()
    if not args.cutoff and not args.all and not args.history:
        ap.error("pass --cutoff YYYY-MM-DD, --all or --history")

    if args.history:
        targets, out_dir, log_path = history_cutoffs(), HISTORY_DIR, HISTORY_JSON
    else:
        targets = cutoffs() if args.all else [date.fromisoformat(args.cutoff)]
        out_dir, log_path = CORPUS_DIR, CUTOFFS_JSON
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect()
    log = load_cutoffs_json(log_path)
    for t_date in targets:
        out_path = out_dir / f"T={t_date.isoformat()}.parquet"
        # COPY writes to a tmp_ file and renames when done, so an existing parquet is complete;
        # also require its log entry, which is saved just after the parquet.
        if out_path.exists() and t_date.isoformat() in log and not args.force:
            print(f"skip {t_date} (exists)")
            continue
        summary = build_cutoff(con, t_date, out_path)
        log[t_date.isoformat()] = summary
        save_cutoffs_json(log, log_path)
        cand = summary["coverage_buckets_taker_10_7d"].get("candidate", {})
        print(f"{t_date}: {summary['rows']:,} rows, {summary['universe']:,} universe, "
              f"{summary['open_markets']:,} open, {summary['candidate_pairs']:,} candidates, "
              f"{summary['active_taker_10']['pairs']:,} taker-active(>=$10), candidates cover "
              f"{cand.get('usd', 0):.1%} taker $ / {cand.get('abs_net') or 0:.1%} |net|, in {summary['seconds']}s",
              flush=True)
        if t_date == date(2026, 8, 3):
            print_reproduction(summary)


if __name__ == "__main__":
    sys.exit(main())
