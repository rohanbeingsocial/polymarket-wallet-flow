"""Re-test the same-topic wallet floor (TOPIC_MIN_USD90) on cutoffs other than the one it was tuned on.

The $500 floor was chosen on T=2026-08-03 alone (reports/phase1.md, Section 6, deviation 1): it cut
topic rows ~85% and kept ~95% of topic's unique $ recall. For each cutoff and each floor this
prints the rows the topic source adds beyond same-market/event/series, and the taker-active
(>= $10, 7d) pairs and $ that only topic reaches -- the part the floor can actually lose.

    python topic_floor_check.py --cutoffs 2026-01-05,2026-08-03
"""
import argparse
from datetime import date

import corpus
from corpus import ACTIVE_USD, TOPIC_MIN_USD90, TOPIC_SHARE_MIN

FLOORS = [0, 100, 250, TOPIC_MIN_USD90, 1000, 2500]


def check(t_date):
    con = corpus.connect()
    corpus.build_cutoff(con, t_date, write=False)  # leaves wallet_topic_share / tag_top50 / cand_* / labels
    con.execute("""
        CREATE OR REPLACE TEMP TABLE non_topic AS
        SELECT wallet_id, market_id FROM cand_market UNION SELECT wallet_id, market_id FROM cand_event
        UNION SELECT wallet_id, market_id FROM cand_series
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE active AS
        SELECT wallet_id, market_id, taker_gross_usd_7d AS usd FROM labels WHERE taker_gross_usd_7d >= {ACTIVE_USD}
    """)
    tot_n, tot_usd = con.execute("SELECT count(*), sum(usd) FROM active").fetchone()
    base_n, base_usd = con.execute("SELECT count(*), coalesce(sum(a.usd), 0) FROM active a SEMI JOIN non_topic USING (wallet_id, market_id)").fetchone()
    print(f"\nT={t_date}: taker-active pairs {tot_n:,} (${tot_usd:,.0f}); market+event+series reach "
          f"{base_n / tot_n:.1%} pairs / {base_usd / tot_usd:.1%} $")
    print(f"{'floor $':>8}{'topic rows':>13}{'rows added':>13}{'uniq pairs':>12}{'uniq $':>13}{'$ vs no floor':>15}{'union $ %':>11}")
    ref_usd = None
    for floor in FLOORS:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE topic_f AS
            SELECT DISTINCT wt.wallet_id, tt.market_id
            FROM wallet_topic_share wt JOIN tag_top50 tt ON tt.primary_tag = wt.primary_tag
            WHERE wt.share >= {TOPIC_SHARE_MIN} AND wt.total_usd >= {floor}
        """)
        rows, added = con.execute("""
            SELECT count(*), count(*) - (SELECT count(*) FROM topic_f SEMI JOIN non_topic USING (wallet_id, market_id))
            FROM topic_f
        """).fetchone()
        uniq_n, uniq_usd = con.execute("""
            SELECT count(*), coalesce(sum(a.usd), 0) FROM active a
            SEMI JOIN topic_f USING (wallet_id, market_id) ANTI JOIN non_topic USING (wallet_id, market_id)
        """).fetchone()
        ref_usd = uniq_usd if ref_usd is None else ref_usd
        keep = uniq_usd / ref_usd if ref_usd else float("nan")
        mark = "  <- current" if floor == TOPIC_MIN_USD90 else ""
        print(f"{floor:>8,}{rows:>13,}{added:>13,}{uniq_n:>12,}{uniq_usd:>13,.0f}{keep:>15.1%}"
              f"{(base_usd + uniq_usd) / tot_usd:>11.1%}{mark}")
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", default="2026-01-05,2026-08-03")
    for s in ap.parse_args().cutoffs.split(","):
        check(date.fromisoformat(s.strip()))


if __name__ == "__main__":
    main()
