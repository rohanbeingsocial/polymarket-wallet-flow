"""Stage D, outside triggers: real-world price features for "will X hit / close above $K" markets.

For each grid row (market, tau) whose question names a tradable asset and a strike, using only
1-minute underlying bars that have closed by tau (bar open_time <= tau - 1 min):
  u_ret_1/5/15/60   log return of the underlying
  u_rv_60           std of 1-minute log returns over the last hour
  u_sigma           annualised volatility over the last 3 days (used for the fair value)
  u_dist            log distance still to travel to the strike (<= 0 once hit / inside the range)
  u_dist_sd         u_dist / (sigma * sqrt(time left))
  u_dist_chg_5/15   how much closer the strike got in the last 5 / 15 minutes
  u_crossed_15      the price crossed the strike in the last 15 minutes
  u_fair            probability of YES under a driftless log-normal (reflection rule for "hit" markets)
  u_gap             u_fair - Polymarket YES price; u_gap_chg_5 its change over 5 minutes
Plus, for every row: u_us_session (NYSE regular hours) and u_min_since_open.

    python stage_d/underlying_features.py --wallet 2143 --months 2026-02 2026-03 2026-04
Writes stage_d/data/w<W>/ufeat_<month>.parquet keyed by (market_id, tau).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "stage_d" / "data"
UND = DATA / "underlying"
MARKETS = ROOT / "stage_c" / "data" / "markets.parquet"
M1 = pd.Timedelta(minutes=1)

# name in the question -> Binance perp; order matters (first match wins)
ASSETS = [(r"\bGold\b|\(GC\)", "XAUUSDT"), (r"\bSilver\b|\(SI\)", "XAGUSDT"), (r"\bWTI\b|Crude Oil", "CLUSDT"),
          (r"Natural Gas|\(NG\)", "NATGASUSDT"), (r"\bTesla\b|\(TSLA\)", "TSLAUSDT"),
          (r"\bNVIDIA\b|\(NVDA\)", "NVDAUSDT"), (r"\bCoinbase\b|\(COIN\)", "COINUSDT"),
          (r"\bPalantir\b|\(PLTR\)", "PLTRUSDT"), (r"\bNetflix\b|\(NFLX\)", "NFLXUSDT"),
          (r"\bMeta\b|\(META\)", "METAUSDT"), (r"\bApple\b|\(AAPL\)", "AAPLUSDT"),
          (r"\bAmazon\b|\(AMZN\)", "AMZNUSDT"), (r"\bMicrosoft\b|\(MSFT\)", "MSFTUSDT"),
          (r"\bGoogle\b|\bAlphabet\b|\(GOOGL?\)", "GOOGLUSDT"), (r"\(SPY\)", "SPYUSDT"), (r"\(QQQ\)", "QQQUSDT"),
          (r"\bAMD\b", "AMDUSDT"), (r"MicroStrategy|\(MSTR\)", "MSTRUSDT"), (r"Robinhood|\(HOOD\)", "HOODUSDT"),
          (r"\bCircle\b|\(CRCL\)", "CRCLUSDT")]
NUM = r"\$([\d,]+(?:\.\d+)?)(?![\d.]*[KMBT]\b)"
KINDS = {"hi": 0, "lo": 1, "above": 2, "below": 3, "range": 4}


def parse(q):
    """(symbol, kind, k1, k2) for a price-target question, else None. Valuation markets are skipped."""
    if re.search(r"valuation|market cap", q, re.I):
        return None
    sym = next((s for p, s in ASSETS if re.search(p, q)), None)
    if sym is None:
        return None
    f = lambda x: float(x.replace(",", ""))
    if m := re.search(r"(?:close|settle) at \$([\d,.]+)\s*-\s*\$([\d,.]+)", q):
        return sym, "range", f(m.group(1)), f(m.group(2))
    if m := re.search(r"(?:close|settle) (?:at )?(?:above|over|>)\s*" + NUM, q):
        return sym, "above", f(m.group(1)), np.nan
    if m := re.search(r"(?:close|settle) (?:at )?(?:below|under|<)\s*" + NUM, q):
        return sym, "below", f(m.group(1)), np.nan
    if m := re.search(r"\(HIGH\)\s*" + NUM, q) or re.search(r"\breach\s*" + NUM, q):
        return sym, "hi", f(m.group(1)), np.nan
    if m := re.search(r"\(LOW\)\s*" + NUM, q) or re.search(r"\bdip to\s*" + NUM, q):
        return sym, "lo", f(m.group(1)), np.nan
    return None


def load_und(sym):
    p = UND / f"{sym}.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    b["t_known"] = b.ts + M1                      # a bar's close is known when the bar ends
    lr = np.log(b.close).diff()
    b["sig"] = lr.rolling(4320, min_periods=600).std() * np.sqrt(525600)
    b["rv60"] = lr.rolling(60, min_periods=20).std()
    b["hi_c"] = b.high
    b["lo_c"] = b.low
    return b.set_index("t_known")


def at(b, col, t):
    """Value of column col as known at times t (last bar that closed at or before t)."""
    i = b.index.searchsorted(t, side="right") - 1
    v = b[col].values[np.clip(i, 0, None)].astype(float)
    v[i < 0] = np.nan
    return v


def fair_value(kind, S, run_hi, run_lo, k1, k2, sig, T):
    sT = sig * np.sqrt(np.maximum(T, 1e-6))
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "hi":
            p = np.where(run_hi >= k1, 1.0, np.minimum(1.0, 2 * norm.cdf(-np.log(k1 / S) / sT)))
            dist = np.where(run_hi >= k1, 0.0, np.log(k1 / S))
        elif kind == "lo":
            p = np.where(run_lo <= k1, 1.0, np.minimum(1.0, 2 * norm.cdf(-np.log(S / k1) / sT)))
            dist = np.where(run_lo <= k1, 0.0, np.log(S / k1))
        elif kind == "above":
            p, dist = norm.cdf(np.log(S / k1) / sT), np.log(k1 / S)
        elif kind == "below":
            p, dist = norm.cdf(np.log(k1 / S) / sT), np.log(S / k1)
        else:
            p = norm.cdf(np.log(k2 / S) / sT) - norm.cdf(np.log(k1 / S) / sT)
            inside = (S >= k1) & (S < k2)
            dist = np.where(inside, -np.minimum(np.log(S / k1), np.log(k2 / S)),
                            np.minimum(np.abs(np.log(k1 / S)), np.abs(np.log(k2 / S))))
    return p, dist


def session(tau):
    et = pd.DatetimeIndex(tau).tz_localize("UTC").tz_convert("America/New_York")
    mins = et.hour * 60 + et.minute - (9 * 60 + 30)
    wk = et.dayofweek < 5
    return ((mins >= 0) & (mins < 390) & wk).astype(np.int8), np.where(wk & (mins >= 0), mins, np.nan)


def build(W, month, mk):
    g = pd.read_parquet(DATA / f"w{W}" / f"grid_{month}.parquet",
                        columns=["market_id", "tau", "px", "px_chg_5", "h_to_end"])
    out = pd.DataFrame({"market_id": g.market_id.values, "tau": g.tau.values})
    sess, since = session(g.tau.values)
    out["u_us_session"], out["u_min_since_open"] = sess, since.astype(np.float32)
    cols = ["u_kind", "u_ret_1", "u_ret_5", "u_ret_15", "u_ret_60", "u_rv_60", "u_sigma", "u_dist", "u_dist_sd",
            "u_dist_chg_5", "u_dist_chg_15", "u_crossed_15", "u_fair", "u_gap", "u_gap_chg_5"]
    for c in cols:
        out[c] = np.nan
    cache = {}
    for mid, idx in g.groupby("market_id").indices.items():
        if mid not in mk.index:
            continue
        r = mk.loc[mid]
        if r.sym not in cache:
            cache[r.sym] = load_und(r.sym)
        b = cache[r.sym]
        if b is None:
            continue
        t = g.tau.values[idx]
        S = at(b, "close", t)
        if np.isnan(S).all():
            continue
        # running high / low since the market opened, as known at tau
        seg = b[(b.index > r.start_at)]
        ch, cl = seg.hi_c.cummax(), seg.lo_c.cummin()
        j = seg.index.searchsorted(t, side="right") - 1
        run_hi = np.where(j >= 0, ch.values[np.clip(j, 0, None)], np.nan)
        run_lo = np.where(j >= 0, cl.values[np.clip(j, 0, None)], np.nan)
        sig = at(b, "sig", t)
        T = g.h_to_end.values[idx].astype(float) / 8760
        fair, dist = fair_value(r.kind, S, run_hi, run_lo, r.k1, r.k2, sig, T)
        S5, S15 = at(b, "close", t - 5 * M1), at(b, "close", t - 15 * M1)
        fair5, dist5 = fair_value(r.kind, S5, run_hi, run_lo, r.k1, r.k2, sig, T + 5 / 525600)
        _, dist15 = fair_value(r.kind, S15, run_hi, run_lo, r.k1, r.k2, sig, T + 15 / 525600)
        px = g.px.values[idx].astype(float)
        px5 = px - g.px_chg_5.values[idx].astype(float)
        v = {"u_kind": KINDS[r.kind], "u_ret_1": np.log(S / at(b, "close", t - M1)), "u_ret_5": np.log(S / S5),
             "u_ret_15": np.log(S / S15), "u_ret_60": np.log(S / at(b, "close", t - 60 * M1)),
             "u_rv_60": at(b, "rv60", t), "u_sigma": sig, "u_dist": dist,
             "u_dist_sd": dist / (sig * np.sqrt(np.maximum(T, 1e-6))),
             "u_dist_chg_5": dist - dist5, "u_dist_chg_15": dist - dist15,
             "u_crossed_15": (np.sign(dist) != np.sign(dist15)).astype(float), "u_fair": fair,
             "u_gap": fair - px, "u_gap_chg_5": (fair - px) - (fair5 - px5)}
        for c in cols:
            out.loc[out.index[idx], c] = v[c]
    for c in cols:
        out[c] = out[c].astype(np.float32)
    return out


def market_map(ids):
    m = pd.read_parquet(MARKETS, columns=["id", "question", "start_at"])
    m = m[m.id.isin(ids)]
    rows = []
    for mid, q, st in m.itertuples(index=False):
        p = parse(q)
        if p:
            rows.append((mid, *p, st))
    return pd.DataFrame(rows, columns=["market_id", "sym", "kind", "k1", "k2", "start_at"]).set_index("market_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wallet", type=int, required=True)
    ap.add_argument("--months", nargs="+", required=True)
    a = ap.parse_args()
    for month in a.months:
        ids = pd.read_parquet(DATA / f"w{a.wallet}" / f"grid_{month}.parquet", columns=["market_id"]).market_id.unique()
        mk = market_map(ids)
        out = build(a.wallet, month, mk)
        out.to_parquet(DATA / f"w{a.wallet}" / f"ufeat_{month}.parquet", index=False)
        has = out.u_fair.notna()
        print(f"{month}: {len(out):,} rows, {len(mk)} price-target markets parsed "
              f"({mk.sym.value_counts().to_dict()}), {has.mean():.1%} of rows have underlying features")


if __name__ == "__main__":
    main()
