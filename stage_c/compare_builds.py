"""Compare two corpus builds of the same cutoff: identical (wallet, market) pair sets, and every
column (features AND labels) equal, floats within checks.FLOAT_TOL. Used to confirm that a code
refactor did not change output, e.g.

    python compare_builds.py data/tmp/T=2026-08-03_prerefactor.parquet data/corpus/T=2026-08-03.parquet
"""
import sys

import duckdb

import corpus
from corpus import TMP_DIR

FLOAT_TOL = 0.01  # same as checks.FLOAT_TOL (importing checks would pull in the Postgres module)


def compare(a_path, b_path):
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{corpus.DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={corpus.DUCKDB_THREADS}")
    con.execute(f"PRAGMA temp_directory='{TMP_DIR.as_posix()}'")
    a, b = f"read_parquet('{a_path}')", f"read_parquet('{b_path}')"
    sa = con.execute(f"DESCRIBE SELECT * FROM {a}").fetchall()
    sb = con.execute(f"DESCRIBE SELECT * FROM {b}").fetchall()
    if [(n, t) for n, t, *_ in sa] != [(n, t) for n, t, *_ in sb]:
        print("schemas differ:\n  a:", [(n, t) for n, t, *_ in sa], "\n  b:", [(n, t) for n, t, *_ in sb])
        return False
    cols = [(n, t) for n, t, *_ in sa if n not in ("wallet_id", "market_id")]
    conds = []
    for n, t in cols:
        if t in ("DOUBLE", "FLOAT"):
            conds.append(f"(CASE WHEN x.{n} IS NULL AND y.{n} IS NULL THEN 0 WHEN x.{n} IS NULL OR y.{n} IS NULL THEN 1 "
                         f"WHEN abs(x.{n} - y.{n}) > {FLOAT_TOL} THEN 1 ELSE 0 END)")
        else:
            conds.append(f"(CASE WHEN x.{n} IS NOT DISTINCT FROM y.{n} THEN 0 ELSE 1 END)")
    per_col = ", ".join(f"sum({c})" for c in conds)
    res = con.execute(f"SELECT count(*), {per_col} FROM {a} x JOIN {b} y USING (wallet_id, market_id)").fetchone()
    common, bad = res[0], res[1:]
    only_a, only_b = con.execute(f"""
        SELECT (SELECT count(*) FROM (SELECT wallet_id, market_id FROM {a} EXCEPT SELECT wallet_id, market_id FROM {b})),
               (SELECT count(*) FROM (SELECT wallet_id, market_id FROM {b} EXCEPT SELECT wallet_id, market_id FROM {a}))
    """).fetchone()
    bad_cols = {n: int(v) for (n, _), v in zip(cols, bad) if v}
    ok = common > 0 and only_a == 0 and only_b == 0 and not bad_cols
    print(f"common pairs {common:,}, only in a {only_a:,}, only in b {only_b:,}, "
          f"columns compared {len(cols)}, columns with mismatches {bad_cols or 'none'}")
    print("IDENTICAL" if ok else "DIFFERENT")
    return ok


if __name__ == "__main__":
    sys.exit(0 if compare(sys.argv[1], sys.argv[2]) else 1)
