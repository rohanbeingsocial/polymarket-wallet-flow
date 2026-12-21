"""List every finance market on Polymarket into the markets table.

Finance = the same definition the domain scan measured the signal on (economy, finance, fed,
economic policy, stocks, business, plus the rate and earnings sub-tags), minus anything also
tagged sports, crypto or weather, which the scan assigned to those domains first.

Gamma rejects offsets past ~2000, so this walks /markets/keyset per tag, closed and open.
A market that was open and is now closed has its fills_pulled_at reset, so pull_fills.py
re-pulls it to the end of its tape.

    python finance_markets.py
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from psycopg2.extras import Json, execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import compute_stats  # noqa: E402
import markets as mk  # noqa: E402

import db  # noqa: E402

FINANCE_TAGS = {"economy": 100328, "finance": 120, "fed": 159, "economic-policy": 101800, "stocks": 604,
                "business": 107, "earnings": 1013, "fed-rates": 100196, "fomc": 100478,
                "macro-indicators": 102000}
CLAIMED_FIRST = {"sports", "esports", "crypto", "weather"}  # domain_scan priority


def ts(value):
    t = compute_stats.parse_time(value)
    return datetime.fromtimestamp(t, timezone.utc) if t else None


def walk(tag_id, closed):
    """Every market under one tag. The cursor param is `after_cursor` (Gamma's OpenAPI); any other
    name is silently ignored and page 1 comes back forever, so a page with nothing new also stops."""
    seen, cursor = {}, None
    while True:
        page = mk.gamma_get("/markets/keyset", {"tag_id": tag_id, "closed": str(closed).lower(), "limit": 100,
                                                "include_tag": "true", "after_cursor": cursor})
        markets = page.get("markets") or []
        fresh = [m for m in markets if m.get("conditionId") and m["conditionId"] not in seen]
        for m in fresh:
            seen[m["conditionId"]] = m
        cursor = page.get("next_cursor")
        if not cursor or not fresh:
            return list(seen.values())
        if len(seen) % 5000 < 100:
            print(f"    tag {tag_id} closed={closed}: {len(seen):,} so far", flush=True)


def row(m):
    slugs = [(t.get("slug") or "").lower() for t in m.get("tags") or []]
    entry = mk.market_entry(m)  # payouts only once settled, outcome labels in payout order
    schedule = m.get("feeSchedule") or {}
    events = m.get("events") or [{}]
    return (m["conditionId"], m.get("question") or "", m.get("description"), m.get("slug"),
            events[0].get("slug"), "finance", slugs, Json(entry["outcomes"]),
            mk.parse_list(m.get("clobTokenIds")), Json(entry["payouts"]) if entry["payouts"] else None,
            bool(m.get("closed")), ts(m.get("startDate") or m.get("createdAt")), ts(m.get("endDate")),
            ts(m.get("closedTime")) if m.get("closed") else None, float(m.get("volumeNum") or 0),
            float(schedule.get("rate") or 0) if m.get("feesEnabled") else 0.0, m.get("negRisk"))


def main():
    t0 = time.time()
    found = {}  # condition_id -> slim row tuple, not the full Gamma JSON
    for closed in (True, False):
        for slug, tag_id in FINANCE_TAGS.items():
            ms = walk(tag_id, closed)
            for m in ms:
                slugs = {(t.get("slug") or "").lower() for t in m.get("tags") or []}
                if not slugs & CLAIMED_FIRST:
                    found[m["conditionId"]] = row(m)
            del ms
            print(f"  {'closed' if closed else 'open  '} {slug:17} {len(found):>7,} finance markets so far "
                  f"({time.time()-t0:.0f}s)", flush=True)

    rows = list(found.values())
    with db.connect() as conn, conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO markets (condition_id, question, description, slug, event_slug, domain, tags, outcomes,
                                 token_ids, payouts, closed, start_at, end_at, resolved_at, volume_usd, fee_rate,
                                 neg_risk)
            VALUES %s
            ON CONFLICT (condition_id) DO UPDATE SET
                question = EXCLUDED.question, description = EXCLUDED.description, tags = EXCLUDED.tags,
                outcomes = EXCLUDED.outcomes, token_ids = EXCLUDED.token_ids, payouts = EXCLUDED.payouts,
                closed = EXCLUDED.closed, end_at = EXCLUDED.end_at, resolved_at = EXCLUDED.resolved_at,
                volume_usd = EXCLUDED.volume_usd, fee_rate = EXCLUDED.fee_rate, updated_at = now(),
                -- open -> closed: the tape grew since the last pull, so pull it again to the end
                fills_pulled_at = CASE WHEN markets.closed = false AND EXCLUDED.closed = true
                                       THEN NULL ELSE markets.fills_pulled_at END
        """, rows, page_size=500)
        cur.execute("""SELECT closed, count(*), sum(volume_usd), count(*) FILTER (WHERE payouts IS NOT NULL)
                       FROM markets WHERE domain = 'finance' GROUP BY closed ORDER BY closed DESC""")
        for closed, n, vol, settled in cur.fetchall():
            print(f"{'closed' if closed else 'open':6} {n:>7,} markets  ${vol or 0:>16,.0f} volume  {settled:,} settled")
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
