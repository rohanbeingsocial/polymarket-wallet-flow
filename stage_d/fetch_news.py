"""Stage D, outside triggers: news volume in 15-minute slots from the GDELT DOC 2.0 API (free, no key).

GDELT only returns 15-minute resolution for short spans, so the period is pulled in 2-day windows,
one request every 6 seconds (their limit is one per 5 s). A slot's count is when GDELT *saw* the
articles, which trails the news itself by up to ~15 minutes; a slot is only usable once it has ended.
Development months only (Feb-May 2026).

    python stage_d/fetch_news.py
Writes stage_d/data/news/<topic>.parquet with slot (UTC start), n (articles), norm (all articles that slot).
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage_d" / "data" / "news"
START, END = pd.Timestamp("2026-01-30"), pd.Timestamp("2026-06-01")
TOPICS = {
    "fed": '("Federal Reserve" OR Powell OR FOMC OR "rate cut" OR "rate hike") sourcelang:english',
    "ipo": '(IPO OR "initial public offering") (OpenAI OR SpaceX OR Anthropic OR Stripe OR Databricks OR Kraken '
           'OR Discord OR Cerebras OR Shein OR Revolut) sourcelang:english',
}
URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def get(q, a, b):
    params = {"query": q, "mode": "timelinevolraw", "format": "json",
              "startdatetime": a.strftime("%Y%m%d%H%M%S"), "enddatetime": b.strftime("%Y%m%d%H%M%S")}
    for attempt in range(6):
        r = requests.get(URL, params=params, timeout=90)
        try:
            d = json.loads(r.text)
            if d["query_details"]["date_resolution"] != "15m":
                raise ValueError(d["query_details"])
            return pd.DataFrame(d["timeline"][0]["data"]) if d.get("timeline") else pd.DataFrame()
        except (json.JSONDecodeError, KeyError):
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"GDELT failed for {a}..{b}: {r.text[:200]}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for topic, q in TOPICS.items():
        parts = []
        a = START
        while a < END:
            b = min(a + pd.Timedelta(days=2), END)
            parts.append(get(q, a, b))
            time.sleep(6)
            a = b
        d = pd.concat(parts, ignore_index=True)
        d["slot"] = pd.to_datetime(d.date, format="%Y%m%dT%H%M%SZ")
        d = d.rename(columns={"value": "n"})[["slot", "n", "norm"]].drop_duplicates("slot").sort_values("slot")
        d.to_parquet(OUT / f"{topic}.parquet", index=False)
        print(f"{topic}: {len(d):,} slots {d.slot.min()} .. {d.slot.max()}, articles {d.n.sum():,}", flush=True)


if __name__ == "__main__":
    main()
