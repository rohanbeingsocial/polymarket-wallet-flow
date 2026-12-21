"""Stage D guard: recompute a sample of grid rows straight from the raw fills (plain pandas, no ASOF
joins) and compare. Catches look-ahead or off-by-one-minute errors in build_grid.py.

    python stage_d/check_grid.py --wallet 2143 --month 2026-03
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILLS = (ROOT / "stage_c" / "data" / "fills.parquet").as_posix()
DATA = ROOT / "stage_d" / "data"
M1, M5, M60 = pd.Timedelta(minutes=1), pd.Timedelta(minutes=5), pd.Timedelta(minutes=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wallet", type=int, required=True)
    ap.add_argument("--month", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    g = pd.read_parquet(DATA / f"w{a.wallet}" / f"grid_{a.month}.parquet")
    rng = np.random.default_rng(1)
    pos = g[g.y == 1]
    s = pd.concat([pos.sample(min(len(pos), a.n // 3), random_state=1),
                   g[g.y == 0].sample(a.n - min(len(pos), a.n // 3), random_state=2)])
    mk = ",".join(map(str, s.market_id.unique()))
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='1GB'")
    con.execute("PRAGMA threads=2")
    f = con.execute(f"""SELECT market_id, wallet_id, ts, is_taker, is_buy, outcome_idx, price, price*size AS usd
        FROM '{FILLS}' WHERE market_id IN ({mk}) AND ts >= TIMESTAMP '{pd.Timestamp(a.month + '-01') - pd.Timedelta(days=3)}'
          AND ts < TIMESTAMP '{pd.Timestamp(a.month + '-01') + pd.offsets.MonthBegin(1) + pd.Timedelta(days=1)}'
        ORDER BY ts""").fetchdf()
    tk = f[f.is_taker]
    tk = tk.assign(yes_px=np.where(tk.outcome_idx == 0, tk.price, 1 - tk.price))
    w = tk[(tk.wallet_id == a.wallet) & (tk.usd >= 10)].copy()
    w["prev"] = w.groupby("market_id").ts.shift()
    w["is_entry"] = w.prev.isna() | ((w.ts - w.prev) >= M60)
    # entries whose previous fill is before the loaded window are flagged as entries here too; only rows
    # well inside the window are compared
    bad = {}
    for _, r in s.iterrows():
        t, m = r.tau, r.market_id
        x = tk[(tk.market_id == m) & (tk.ts < t)]
        exp = {
            "n_5": ((x.ts >= t - M5)).sum(),
            "usd_60": x.usd[x.ts >= t - M60].sum(),
            "px": x.yes_px.iloc[-1] if len(x) else np.nan,
            "y": int(((w.market_id == m) & w.is_entry & (w.ts >= t + M1) & (w.ts < t + M5)).any()),
        }
        wm = w[(w.market_id == m) & (w.ts < t)]
        exp["w_m_min_since"] = (t - wm.ts.iloc[-1]).total_seconds() / 60 if len(wm) else np.nan
        for k, v in exp.items():
            got = r[k]
            if k == "w_m_min_since" and np.isnan(v):
                ok = True   # the check window is only a few days; the grid may see an older fill
            elif np.isnan(v) and np.isnan(got):
                ok = True
            else:
                ok = abs(float(got) - float(v)) <= max(1e-3, 1e-4 * abs(float(v)))
            if not ok:
                bad.setdefault(k, []).append((int(m), str(t), float(got), float(v)))
    print(f"{a.month}: checked {len(s)} rows ({int(s.y.sum())} positive).",
          "ALL MATCH" if not bad else {k: (len(v), v[:3]) for k, v in bad.items()})


if __name__ == "__main__":
    main()
