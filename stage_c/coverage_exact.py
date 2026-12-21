"""Exact coverage breakdown of one cutoff's taker-active flow, against the tape itself.

ML_AGENT_INSTRUCTIONS.md SS3 asks for unavailable-at-T markets, wallets outside the universe and
candidate misses inside the eligible population to be reported separately, and for the inference
population to be justified. The full forward tape is on disk, so every bucket here is an exact
count, not an estimate (the shares also land in cutoffs.json per cutoff, via
corpus.coverage_buckets). The last block compares the exact eligible-miss total with what the
random tail's Horvitz-Thompson estimator would have said, which is how we know whether the tail
can be used to estimate what the candidates miss at inference time.

    python coverage_exact.py --cutoff 2026-08-03
"""
import argparse
import math
from datetime import date

import corpus
from corpus import ACTIVE_USD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-08-03")
    t_date = date.fromisoformat(ap.parse_args().cutoff)

    con = corpus.connect()
    corpus.build_cutoff(con, t_date, write=False)  # leaves universe/open_markets/candidates/rand_pairs/labels/active_buckets

    tot_n, tot_usd, tot_abs_net = con.execute("SELECT count(*), sum(usd), sum(abs(net)) FROM active_buckets").fetchone()
    print(f"\nT={t_date}: taker-active (>= ${ACTIVE_USD:.0f}) pairs {tot_n:,}, taker gross ${tot_usd:,.0f}")
    print(f"{'bucket':<34}{'pairs':>10}{'pair %':>9}{'gross $':>15}{'$ %':>8}{'|net| %':>9}")
    for bucket, n, usd, abs_net in con.execute("""
            SELECT bucket, count(*), sum(usd), sum(abs(net)) FROM active_buckets GROUP BY bucket ORDER BY sum(usd) DESC
    """).fetchall():
        print(f"{bucket:<34}{n:>10,}{n / tot_n:>9.1%}{usd:>15,.0f}{usd / tot_usd:>8.1%}{abs_net / tot_abs_net:>9.1%}")
    n_out, usd_out = con.execute("""
        SELECT count(*), coalesce(sum(a.usd), 0) FROM active_buckets a ANTI JOIN universe u USING (wallet_id)
        WHERE a.bucket = 'candidate'
    """).fetchone()
    print(f"  of the candidate pairs, {n_out:,} (${usd_out:,.0f}) are wallets outside the 90d universe (same-series, full history)")

    # Random tail: y_i = taker gross (0 unless active). With-replacement uniform draws over the
    # grid, deduplicated, weight = 1/p_incl; SE uses the with-replacement approximation
    # M * sd(y) / sqrt(K), fine while K << M.
    rs = con.execute("""
        SELECT count(*), sum(CASE WHEN a.usd IS NOT NULL THEN 1 ELSE 0 END), coalesce(sum(a.usd), 0),
               var_samp(coalesce(a.usd, 0))
        FROM rand_pairs r LEFT JOIN active_buckets a USING (wallet_id, market_id)
    """).fetchone()
    n_rand, hits, hit_usd, var_y = rs
    n_univ = con.execute("SELECT count(*) FROM universe").fetchone()[0]
    n_open = con.execute("SELECT count(*) FROM open_markets").fetchone()[0]
    n_cand = con.execute("SELECT count(*) FROM candidates").fetchone()[0]
    grid = n_univ * n_open
    k = min(corpus.RANDOM_TARGET, grid)
    weight = 1.0 / -math.expm1(k * math.log1p(-1.0 / grid))
    est = hit_usd * weight
    se = (grid - n_cand) * math.sqrt(var_y or 0.0) / math.sqrt(n_rand) if n_rand > 1 else float("nan")
    exact = con.execute("SELECT coalesce(sum(usd), 0) FROM active_buckets WHERE bucket = 'eligible_missed'").fetchone()[0]
    print(f"\nrandom tail: {n_rand:,} pairs, {hits} active (${hit_usd:,.0f}), weight {weight:,.1f}")
    print(f"eligible-miss taker $: exact ${exact:,.0f}  vs  tail HT estimate ${est:,.0f} (SE ~${se:,.0f})")
    con.close()


if __name__ == "__main__":
    main()
