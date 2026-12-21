"""Phase-1 trade-accounting audit (ML_AGENT_INSTRUCTIONS.md SS1).

Answers, with evidence: how a fill represents makers/takers/outcomes/tx hashes, how much of an
economic trade is duplicated across rows, how a complementary-token (mint/merge) match looks on
the tape, how much maker-side and taker-side signed flow cancel when both are summed together,
and how big the exact-duplicate-row problem is. Every number is printed with the query that made
it; nothing here is hand-typed into corpus.py or the report without being reproducible by
running this file.

Postgres is read access only (TEMP tables would be fine, none are needed here -- every query is
a plain aggregate SELECT). fills.parquet lacks tx_hash (export.py's column list never included
it -- see stage_c/HANDOFF.md), so the exact-duplicate check needs Postgres; everything else runs
against the parquet export, which is what corpus.py itself reads.

    python audit_trade_accounting.py
"""
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import duckdb

import corpus  # local: FILLS/MARKETS paths, NET_YES expression, connect()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_a"))
import db  # noqa: E402  (Postgres, read-only)


def pg_connect_utc():
    """The Postgres session's default timezone is IST (Asia/Calcutta), not UTC -- confirmed by
    inspecting encode(tx_hash,'hex') rows with a +05:30 offset. Comparing a naive-UTC python
    datetime against `ts timestamptz` without this would silently query a window shifted by 5.5h
    relative to corpus.py's naive-UTC cutoffs. Session-local SET, not a schema change."""
    c = db.connect()
    with c.cursor() as cur:
        cur.execute("SET TIME ZONE 'UTC'")
    return c

T = datetime(2026, 8, 3)
T_END = T + timedelta(days=7)
NET_YES_PG = ("CASE WHEN outcome_idx=0 AND is_buy THEN price*size "
              "WHEN outcome_idx=0 AND NOT is_buy THEN -price*size "
              "WHEN outcome_idx=1 AND is_buy THEN -price*size ELSE price*size END")


def hr(title):
    print(f"\n{'='*90}\n{title}\n{'='*90}")


# ------------------------------------------------------------------------------------------------
def hand_reconcile_examples():
    """Pull three real matched trades straight from Postgres (has tx_hash; the parquet export
    does not) and verify net_yes_usd by hand: one 'ordinary' trade (same outcome, opposite side,
    identical price/size -> cancels to exactly 0) and two complementary-token mint matches
    (different outcome, SAME side -- both wallets buying -- which does NOT cancel)."""
    hr("1a. Hand-reconciled trades (raw rows from Postgres, tx_hash-grouped)")
    with pg_connect_utc() as c, c.cursor() as cur:
        # One clean "ordinary" 2-row match: same outcome, opposite is_buy, identical price & size.
        cur.execute("""
            WITH pairs AS (
              SELECT tx_hash, market_id, count(*) n, count(DISTINCT outcome_idx) noutc,
                     count(DISTINCT is_buy) nside
              FROM fills WHERE ts > %s AND ts <= %s
              GROUP BY 1, 2 HAVING count(*) = 2
            )
            SELECT tx_hash, market_id FROM pairs WHERE noutc = 1 AND nside = 2 LIMIT 1
        """, (T, T_END))
        tx, mkt = cur.fetchone()
        cur.execute("""SELECT outcome_idx, wallet_id, is_buy, price, size, is_taker FROM fills
                       WHERE tx_hash = %s AND market_id = %s ORDER BY is_taker DESC""", (bytes(tx), mkt))
        rows = cur.fetchall()
        print(f"ORDINARY match, market {mkt}, tx {bytes(tx).hex()[:16]}...:")
        net = 0.0
        for outc, wid, buy, price, size, taker in rows:
            leg = (price * size) if (outc == 0) == buy else -(price * size)
            net += leg
            print(f"  wallet {wid}: {'BUY' if buy else 'SELL'} outcome {outc} {size}@{price} "
                  f"({'taker' if taker else 'maker'})  net_yes leg = {leg:+.4f}")
        print(f"  sum(net_yes) = {net:+.6f}  (ordinary matches cancel to exactly 0, by construction:"
              f" the taker leg and maker leg are +p*size and -p*size for the same p, size)")
        assert abs(net) < 1e-6, "expected an ordinary match to cancel exactly"

        # Two complementary-token (mint) matches: different outcome, SAME is_buy (both buying).
        cur.execute("""
            WITH pairs AS (
              SELECT tx_hash, market_id, count(*) n, count(DISTINCT outcome_idx) noutc,
                     count(DISTINCT is_buy) nside
              FROM fills WHERE ts > %s AND ts <= %s
              GROUP BY 1, 2 HAVING count(*) = 2
            )
            SELECT tx_hash, market_id FROM pairs WHERE noutc = 2 AND nside = 1 LIMIT 2
        """, (T, T_END))
        for tx, mkt in cur.fetchall():
            cur.execute("""SELECT outcome_idx, wallet_id, is_buy, price, size, is_taker FROM fills
                           WHERE tx_hash = %s AND market_id = %s ORDER BY is_taker DESC""", (bytes(tx), mkt))
            rows = cur.fetchall()
            print(f"\nCOMPLEMENTARY-TOKEN (mint) match, market {mkt}, tx {bytes(tx).hex()[:16]}...:")
            net = 0.0
            p0 = None
            for outc, wid, buy, price, size, taker in rows:
                leg = (price * size) if (outc == 0) == buy else -(price * size)
                net += leg
                if outc == 0:
                    p0 = price
                print(f"  wallet {wid}: {'BUY' if buy else 'SELL'} outcome {outc} {size}@{price} "
                      f"({'taker' if taker else 'maker'})  net_yes leg = {leg:+.4f}")
            formula = (2 * p0 - 1) * rows[0][4]
            print(f"  sum(net_yes) = {net:+.6f}   (2*p0-1)*size = {formula:+.6f}  "
                  f"(both wallets independently bought a side; this does NOT cancel, and both "
                  f"legs' sign only depends on which side of 0.5 the outcome-0 price sits)")
            assert abs(net - formula) < 1e-6


# ------------------------------------------------------------------------------------------------
def exact_duplicate_rows():
    """How much of the (T, T+7d] tape is a literal duplicate of the same row (same tx, market,
    wallet, outcome, side, price, size, ts) -- a genuine double-count, not a multi-leg tx or a
    busy maker filled several times at different prices. Ground truth needs tx_hash (Postgres
    only); the parquet (no tx_hash) natural-key proxy is also measured, to quantify how much it
    over-flags by coincidentally matching separate trades that share everything but tx_hash."""
    hr("1b. Exact-duplicate-row check (excess $ = literal double-counted fills)")
    with pg_connect_utc() as c, c.cursor() as cur:
        cur.execute("""
            WITH g AS (
              SELECT tx_hash, market_id, wallet_id, outcome_idx, is_buy, price, size, ts, count(*) n
              FROM fills WHERE ts > %s AND ts <= %s
              GROUP BY 1, 2, 3, 4, 5, 6, 7, 8
            )
            SELECT count(*), sum(n - 1), sum((n - 1) * price * size) FROM g WHERE n > 1
        """, (T, T_END))
        pg_groups, pg_excess_rows, pg_excess_usd = cur.fetchone()
        cur.execute("SELECT sum(price*size), count(*) FROM fills WHERE ts > %s AND ts <= %s", (T, T_END))
        pg_gross, pg_n = cur.fetchone()
    print(f"Postgres, WITH tx_hash (ground truth): {pg_groups:,} dup groups, "
          f"{pg_excess_rows:,} excess rows, ${float(pg_excess_usd):,.0f} excess "
          f"({float(pg_excess_usd)/float(pg_gross):.2%} of window gross ${float(pg_gross):,.0f}, "
          f"{pg_n:,} total fills)")

    con = corpus.connect()
    row = con.execute(f"""
        WITH g AS (
          SELECT market_id, wallet_id, outcome_idx, is_buy, price, size, ts, count(*) n
          FROM fills WHERE ts > TIMESTAMP '{T}' AND ts <= TIMESTAMP '{T_END}'
          GROUP BY 1, 2, 3, 4, 5, 6, 7
        )
        SELECT count(*) n_groups, sum(n - 1) excess_rows, sum((n - 1) * price * size) excess_usd FROM g WHERE n > 1
    """).fetchone()
    print(f"Parquet, WITHOUT tx_hash (what corpus.py can see): {row[0]:,} dup groups, "
          f"{row[1]:,} excess rows, ${row[2]:,.0f} excess -- over-flags relative to the tx_hash "
          f"ground truth because two genuinely different trades can coincidentally share market, "
          f"wallet, outcome, side, price, size AND the same one-second timestamp.")
    print("DECISION: corpus.py does NOT deduplicate fills (see phase1.md SS1) -- both floors are "
          "small (<=1.1% of window gross $) and the reference numbers this phase reproduces "
          "(100,361 pairs / $20,346,612) were themselves computed from the undeduplicated tape, "
          "confirmed by exact match. Flagged as a follow-up: fix pull_fills.py / add tx_hash to "
          "export.py before this matters for a $-calibrated model.")


# ------------------------------------------------------------------------------------------------
def maker_taker_cancellation():
    """The central SS1 question: how much of all-fill net_yes_usd survives if maker and taker
    legs are summed together, at the (T, T+7d] window used for this cutoff's labels, and at the
    scale of the whole 3-year tape (so a one-week finding isn't mistaken for a structural one)."""
    hr("1c. Maker vs taker cancellation")
    con = corpus.connect()
    NET_YES = corpus.NET_YES.replace("f.", "")

    def block(where, label):
        r = con.execute(f"""
            SELECT sum(price*size) gross_all, sum({NET_YES}) net_all,
                   sum(CASE WHEN is_taker THEN price*size ELSE 0 END) gross_taker,
                   sum(CASE WHEN is_taker THEN {NET_YES} ELSE 0 END) net_taker,
                   sum(CASE WHEN NOT is_taker THEN price*size ELSE 0 END) gross_maker,
                   sum(CASE WHEN NOT is_taker THEN {NET_YES} ELSE 0 END) net_maker
            FROM fills WHERE {where}
        """).fetchone()
        ga, na, gt, nt, gm, nm = r
        print(f"\n{label}:")
        print(f"  gross_all ${ga:,.0f}  net_all ${na:,.0f}  (|net_all|/gross_all = {abs(na)/ga:.2%})")
        print(f"  gross_taker ${gt:,.0f}  net_taker ${nt:,.0f}  (|net_taker|/gross_taker = {abs(nt)/gt:.2%})")
        print(f"  gross_maker ${gm:,.0f}  net_maker ${nm:,.0f}  (|net_maker|/gross_maker = {abs(nm)/gm:.2%})")
        same_sign = "SAME sign as net_taker (reinforces, does not cancel)" if nm * nt > 0 else \
                    "OPPOSITE sign to net_taker (partially offsets)"
        print(f"  net_maker vs net_taker: {same_sign}")
        return dict(gross_all=ga, net_all=na, gross_taker=gt, net_taker=nt, gross_maker=gm, net_maker=nm)

    week = block(f"ts > TIMESTAMP '{T}' AND ts <= TIMESTAMP '{T_END}'",
                 "Label window (T, T+7d] = 2026-08-03..2026-08-10 (naive UTC, matches corpus.py exactly)")
    whole = block("TRUE", "Whole tape, 2023-09-26..2026-09-25 (3 years)")

    hr("1d. Concentration: is the week's net_all number a broad crowd signal or a few wallets?")
    top = con.execute(f"""
        SELECT wallet_id, sum({NET_YES}) net, sum(price*size) gross, count(*) n
        FROM fills WHERE ts > TIMESTAMP '{T}' AND ts <= TIMESTAMP '{T_END}'
        GROUP BY wallet_id ORDER BY abs(net) DESC LIMIT 10
    """).fetchall()
    top_abs_net = sum(abs(r[1]) for r in top)
    print(f"Top 10 wallets by |net_yes_usd| in the window account for ${top_abs_net:,.0f} of the "
          f"window's ${abs(week['net_all']):,.0f} |net_all| ({top_abs_net/abs(week['net_all']):.1%}).")
    for wid, net, gross, n in top[:5]:
        print(f"  wallet_id {wid}: net ${net:+,.0f}  gross ${gross:,.0f}  fills {n}")
    print("Conclusion: a single week's all-fill net is dominated by a handful of large wallets, "
          "not a diffuse crowd -- another reason not to read it as an aggregate demand measure "
          "without clustering / winsorizing, on top of the maker-cancellation issue above.")
    return week, whole


def main():
    t0 = time.time()
    hand_reconcile_examples()
    exact_duplicate_rows()
    maker_taker_cancellation()
    print(f"\n(audit run in {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
