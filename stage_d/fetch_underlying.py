"""Stage D, outside data: 1-minute prices of the real-world assets behind the "will X hit $Y" markets.

Source: Binance USD-M perpetual futures bulk files (data.binance.vision, free, no key). They trade
around the clock; stock perps track the US listing during market hours and drift outside them, and
XAUUSDT tracks spot gold (the Polymarket GC markets settle on COMEX futures, a few dollars away).

Only development months are fetched (Jan-May 2026): June-September is spent test data.

    python stage_d/fetch_underlying.py
Writes stage_d/data/underlying/<SYMBOL>.parquet with ts (bar open, UTC), open, high, low, close, volume.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage_d" / "data" / "underlying"
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"]
SYMBOLS = ["XAUUSDT", "XAGUSDT", "XPTUSDT", "XPDUSDT", "COPPERUSDT", "CLUSDT", "BZUSDT", "NATGASUSDT",
           "TSLAUSDT", "NVDAUSDT", "COINUSDT", "PLTRUSDT", "NFLXUSDT", "METAUSDT", "AAPLUSDT", "AMZNUSDT",
           "MSFTUSDT", "GOOGLUSDT", "AMDUSDT", "MSTRUSDT", "HOODUSDT", "CRCLUSDT", "SPYUSDT", "QQQUSDT"]
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1m/{s}-1m-{m}.zip"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
        "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SYMBOLS:
        parts = []
        for m in MONTHS:
            r = requests.get(URL.format(s=s, m=m), timeout=120)
            if r.status_code != 200:
                continue            # symbol not listed yet that month
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0]).decode()
            first = raw.split("\n", 1)[0]
            d = pd.read_csv(io.StringIO(raw), header=0 if first.startswith("open_time") else None, names=COLS)
            parts.append(d)
        if not parts:
            print(f"{s}: nothing in {MONTHS[0]}..{MONTHS[-1]}")
            continue
        d = pd.concat(parts, ignore_index=True)
        unit = "us" if d.open_time.max() > 1e14 else "ms"
        d["ts"] = pd.to_datetime(d.open_time, unit=unit)
        d = d[["ts", "open", "high", "low", "close", "volume"]].drop_duplicates("ts").sort_values("ts")
        d.to_parquet(OUT / f"{s}.parquet", index=False)
        print(f"{s}: {len(d):,} bars {d.ts.min()} .. {d.ts.max()}")


if __name__ == "__main__":
    main()
