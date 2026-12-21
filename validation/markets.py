"""Market facts from the Gamma API: final payouts, question text, and a politics flag.

Replaces /v2/resolutions, which returned nothing for most older markets. One Gamma
call covers up to BATCH markets. Closed markets are persisted to
<data>/markets.json.gz; open or unknown ones are re-checked on the next run because
they may have resolved since.

MarketCache.get(condition_id) -> {"payouts", "resolved_at", "politics", "question"} or None,
the interface compute_stats expects.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pm

BATCH = 40  # condition ids per Gamma request (keeps the URL around 4 KB)
PARALLEL = 2  # lookup threads per calling thread; big market makers touch 100k+ markets
POLITICS_WORDS = ("politic", "election")
# Gamma sits behind Cloudflare, which answers a burst with "error 1015" (HTTP 429) regardless of
# the documented per-endpoint limits. Every Gamma request in the process goes through this gate:
# at most GAMMA_CONCURRENCY at once, and one start every GAMMA_MIN_GAP_S.
GAMMA_CONCURRENCY = 6
GAMMA_MIN_GAP_S = 0.05  # 20/s; the documented /markets limit is 300 per 10s
_gamma_slots = threading.Semaphore(GAMMA_CONCURRENCY)
_gamma_lock = threading.Lock()
_gamma_next_start = 0.0


def gamma_get(path, params):
    global _gamma_next_start
    with _gamma_slots:
        with _gamma_lock:
            now = time.monotonic()
            start_at = max(now, _gamma_next_start)
            _gamma_next_start = start_at + GAMMA_MIN_GAP_S
        if start_at > now:
            time.sleep(start_at - now)
        return pm.get(path, params, base=pm.GAMMA_URL)


def parse_list(value):
    """Gamma serializes outcomes/outcomePrices as JSON strings inside the JSON."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, list) else None


def is_politics(market):
    labels = [market.get("category") or ""]
    for tag in market.get("tags") or []:
        labels += [tag.get("slug") or "", tag.get("label") or ""]
    return any(word in label.lower() for label in labels for word in POLITICS_WORDS)


def market_entry(market):
    prices = parse_list(market.get("outcomePrices"))
    payouts = None
    if market.get("closed") and prices:
        values = [float(p) for p in prices]
        settled = market.get("umaResolutionStatus") == "resolved" or max(values) >= 0.99
        payouts = values if settled and sum(values) > 0 else None
    # Outcome labels in payout order. /v2/trades reports outcome_index wrong for about 0.1% of
    # tokens (seen on "will X say <word>" and temperature markets), which silently flips a loss
    # into a win, so anything scoring a fill resolves its index by label instead of trusting it.
    return {"question": market.get("question"), "payouts": payouts, "politics": is_politics(market),
            "outcomes": parse_list(market.get("outcomes")),
            "resolved_at": market.get("closedTime") or market.get("endDate"), "closed": bool(market.get("closed")),
            # category + tag slugs: Stage C's cross-market features group a wallet's trades by category
            "category": market.get("category"), "tags": [t.get("slug") for t in market.get("tags") or [] if t.get("slug")]}


def fetch_batch(batch, closed):
    body = gamma_get("/markets", {"condition_ids": batch, "closed": str(closed).lower(), "include_tag": "true",
                                  "limit": len(batch)})
    rows = body if isinstance(body, list) else body.get("data") or []
    return {m["conditionId"]: market_entry(m) for m in rows if m.get("conditionId")}


class MarketCache:
    def __init__(self):
        self.path = pm.DATA_DIR / "markets.json.gz"
        self.closed = pm.read_json(self.path) if self.path.exists() else {}
        self.session = {}  # open or unknown markets: this run only
        self.lock = threading.Lock()
        self.dirty_since = None

    def ensure(self, condition_ids):
        """Look up any markets not seen yet. Safe to call from worker threads."""
        with self.lock:
            todo = sorted(set(condition_ids) - self.closed.keys() - self.session.keys())
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            for batch, found in zip(batches, pool.map(self._lookup, batches)):
                with self.lock:
                    for cid in batch:
                        entry = found.get(cid)
                        if entry and entry["closed"]:
                            self.closed[cid] = entry
                            self.dirty_since = self.dirty_since or time.time()
                        else:
                            self.session[cid] = entry  # None = Gamma does not know it (e.g. archived)

    @staticmethod
    def _lookup(batch):
        found = fetch_batch(batch, closed=True)
        still_open = [cid for cid in batch if cid not in found]
        if still_open:
            found.update(fetch_batch(still_open, closed=False))
        return found

    def get(self, condition_id):
        return self.closed.get(condition_id) or self.session.get(condition_id)

    def save(self, min_interval_s=0):
        """Persist closed markets; throttled because the file grows large."""
        with self.lock:
            if not self.dirty_since or time.time() - self.dirty_since < min_interval_s:
                return
            snapshot, self.dirty_since = dict(self.closed), None
        pm.write_json(self.path, snapshot)

    def backfill(self, field, condition_ids, log_every=200):
        """Re-fetch cached entries that predate `field` (e.g. "outcomes" added later)."""
        todo = sorted(cid for cid in condition_ids
                      if cid in self.closed and self.closed[cid].get(field) is None)
        if not todo:
            return 0
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        print(f"backfilling {field} for {len(todo):,} markets ({len(batches)} requests)", flush=True)
        filled = 0
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            for done, (batch, found) in enumerate(zip(batches, pool.map(self._lookup, batches)), 1):
                with self.lock:
                    for cid in batch:
                        entry = found.get(cid)
                        if entry and entry.get(field) is not None:
                            self.closed[cid] = entry
                            filled += 1
                    self.dirty_since = self.dirty_since or time.time()
                if done % log_every == 0:
                    print(f"  {done}/{len(batches)} requests, {filled:,} filled", flush=True)
        self.save()
        print(f"backfilled {filled:,} markets", flush=True)
        return filled
