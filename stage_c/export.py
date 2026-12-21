"""Export `fills` and `markets` from Postgres to Parquet, once, so corpus.py can build every
cutoff with DuckDB instead of re-querying Postgres 50 times.

Uses DuckDB's postgres scanner (attach, read-only) rather than psycopg2 + COPY: it streams
column-by-column without materialising 35M Python row objects, and DuckDB does the parquet
write itself. timestamptz columns come back tagged with the *session* timezone (Asia/Calcutta
here) but are the correct absolute instant either way; `AT TIME ZONE 'UTC'` converts to a plain
(naive) UTC timestamp so every later query in corpus.py can compare against naive UTC cutoffs
without re-deriving this.

fills.parquet is written ORDER BY ts so DuckDB's parquet row-group stats can skip whole chunks
for the ts <= T / ts BETWEEN ... filters corpus.py does on every cutoff -- that's the difference
between a fast build and a slow one over 50 cutoffs.

    python export.py
"""
import sys
import time

import duckdb

DSN = "host=localhost port=5432 dbname=pmwi user=postgres"
OUT = __import__("pathlib").Path(__file__).with_name("data")


def main():
    OUT.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=16")
    con.execute("INSTALL postgres")
    con.execute("LOAD postgres")
    con.execute("INSTALL json")
    con.execute("LOAD json")
    con.execute(f"ATTACH '{DSN}' AS pg (TYPE postgres, READ_ONLY)")

    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT id, market_id, outcome_idx, wallet_id, is_buy, price, size,
                   ts AT TIME ZONE 'UTC' AS ts, is_taker
            FROM pg.fills
            ORDER BY ts
        ) TO '{OUT / "fills.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{OUT / 'fills.parquet'}')").fetchone()[0]
    print(f"fills.parquet: {n:,} rows in {time.time()-t0:.0f}s", flush=True)

    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT id, condition_id, question, slug, event_slug, tags,
                   CAST(outcomes AS JSON)::VARCHAR[] AS outcomes,
                   CAST(payouts AS JSON)::DOUBLE[] AS payouts,
                   closed,
                   start_at AT TIME ZONE 'UTC' AS start_at,
                   end_at AT TIME ZONE 'UTC' AS end_at,
                   resolved_at AT TIME ZONE 'UTC' AS resolved_at,
                   volume_usd, fee_rate, neg_risk
            FROM pg.markets
        ) TO '{OUT / "markets.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{OUT / 'markets.parquet'}')").fetchone()[0]
    print(f"markets.parquet: {n:,} rows in {time.time()-t0:.0f}s", flush=True)

    # Small lookup, address <-> surrogate id, kept only so spot-checks can print a real address.
    t0 = time.time()
    con.execute(f"""
        COPY (SELECT id, wallet FROM pg.wallets) TO '{OUT / "wallets.parquet"}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{OUT / 'wallets.parquet'}')").fetchone()[0]
    print(f"wallets.parquet: {n:,} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
