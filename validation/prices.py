"""Historical outcome-token prices from the CLOB, cached on disk.

`/prices-history` has two traps, both found by probing:
  * `interval=max` returns an EMPTY history for resolved markets, which is most of what a
    backtest needs. Explicit `startTs`/`endTs` works, so every request here is a window.
  * windows longer than ~14 days are rejected ("interval is too long"), whatever the fidelity.

`fidelity=1` gives one-minute bars. The endpoint tolerates ~67 req/s at 8 threads; the gate
below keeps well under that because the same Cloudflare in front of Gamma answers bursts
with error 1015.

    cache = PriceCache()
    cache.ensure([(token_id, ts), ...])      # one pass, fetches only uncovered windows
    cache.at(token_id, ts)                   # price at or just after ts, or None

Stored as <data>/prices/<first 2 hex>/<token>.json.gz = {"points": [[t, p], ...],
"ranges": [[start, end], ...]}, so a re-run never refetches a covered window.
"""
import bisect
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pm

ENDPOINT = "https://clob.polymarket.com/prices-history"
WINDOW_S = 14 * 86400  # hard API limit sits between 14 and 20 days
FIDELITY = 1  # minutes per bar
PAD_BEFORE_S = 600  # a little history before the first trigger
PAD_AFTER_S = 26 * 3600  # far enough past it for the +24h measurement
MAX_ATTEMPTS = 4
CONCURRENCY = 8
MIN_GAP_S = 0.02
_slots = threading.Semaphore(CONCURRENCY)
_lock = threading.Lock()
_next_start = 0.0


def _get(token, start, end):
    global _next_start
    url = f"{ENDPOINT}?market={token}&startTs={int(start)}&endTs={int(end)}&fidelity={FIDELITY}"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        with _slots:
            with _lock:
                now = time.monotonic()
                start_at = max(now, _next_start)
                _next_start = start_at + MIN_GAP_S
            if start_at > now:
                time.sleep(start_at - now)
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.loads(response.read()).get("history") or []
            except urllib.error.HTTPError as err:
                if err.code == 400:  # bad window: nothing to retry
                    return []
                if err.code not in (429, 500, 502, 503, 504) or attempt == MAX_ATTEMPTS:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == MAX_ATTEMPTS:
                    raise
        time.sleep(min(2 ** attempt, 20))
    return []


def merge(ranges):
    # ranges arrive as tuples from a fetch and as lists from the JSON cache; sorting a
    # mix of the two raises TypeError, so normalise before comparing.
    out = []
    for start, end in sorted([list(r) for r in ranges]):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


MEM_TOKENS = 1500  # series held in RAM; 15k tokens x ~8k points each does not fit


class PriceCache:
    def __init__(self, root=None, mem_tokens=MEM_TOKENS):
        self.root = (root or pm.DATA_DIR / "prices")
        self.root.mkdir(parents=True, exist_ok=True)
        # Bounded LRU: every series stays on disk, so evicting one only costs a re-read.
        self.mem = OrderedDict()
        self.mem_tokens = mem_tokens
        self.lock = threading.Lock()
        self.fetched = self.skipped = self.empty = 0

    def path(self, token):
        bucket = self.root / token[:2]
        bucket.mkdir(parents=True, exist_ok=True)
        return bucket / f"{token}.json.gz"

    def remember(self, token, series):
        with self.lock:
            self.mem[token] = series
            self.mem.move_to_end(token)
            while len(self.mem) > self.mem_tokens:
                self.mem.popitem(last=False)

    def load(self, token):
        with self.lock:
            series = self.mem.get(token)
            if series is not None:
                self.mem.move_to_end(token)
        if series is None:
            path = self.path(token)
            series = pm.read_json(path) if path.exists() else {"points": [], "ranges": []}
            self.remember(token, series)
        return series

    def covered(self, series, start, end):
        return any(s <= start and end <= e for s, e in series["ranges"])

    def _fetch_token(self, token, stamps):
        """Fetch every window this token still needs, then merge and persist once."""
        series = self.load(token)
        wanted = merge([[ts - PAD_BEFORE_S, ts + PAD_AFTER_S] for ts in sorted(stamps)])
        todo = []
        for start, end in wanted:
            while start < end:
                stop = min(end, start + WINDOW_S)
                if self.covered(series, start, stop):
                    self.skipped += 1
                else:
                    todo.append((start, stop))
                start = stop
        if not todo:
            return 0
        points = list(series["points"])
        for start, stop in todo:
            history = _get(token, start, stop)
            self.fetched += 1
            if not history:
                self.empty += 1
            points += [[int(h["t"]), float(h["p"])] for h in history if h.get("t") is not None]
        seen, deduped = set(), []
        for t, p in sorted(points):
            if t not in seen:
                seen.add(t)
                deduped.append([t, p])
        series = {"points": deduped, "ranges": merge(series["ranges"] + todo)}
        pm.write_json(self.path(token), series)
        self.remember(token, series)
        return len(todo)

    def ensure(self, pairs, workers=CONCURRENCY, log_every=500):
        """pairs = iterable of (token_id, timestamp). Fetches every uncovered window."""
        by_token = {}
        for token, ts in pairs:
            by_token.setdefault(token, []).append(ts)
        print(f"price cache: {len(by_token):,} tokens, {sum(map(len, by_token.values())):,} timestamps", flush=True)
        t0, done, failed = time.time(), 0, 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._fetch_token, tok, ts): tok for tok, ts in by_token.items()}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as err:
                    failed += 1
                    if failed <= 5:
                        print(f"  FAIL {futures[future][:16]}…: {err!r}", flush=True)
                done += 1
                if done % log_every == 0:
                    rate = done / max(1e-9, time.time() - t0)
                    print(f"  {done:,}/{len(by_token):,} tokens  {self.fetched:,} windows  "
                          f"{rate:.0f} tok/s", flush=True)
        print(f"price cache done: {self.fetched:,} windows fetched, {self.skipped:,} already cached, "
              f"{self.empty:,} empty, {failed:,} tokens failed, {(time.time()-t0)/60:.1f} min", flush=True)

    def at(self, token, ts, max_wait_s=1800):
        """First quoted price at or after ts (how a delayed entry actually fills).

        Returns None when the book has no print within max_wait_s, which is the honest
        answer for an illiquid market: there was nothing to trade against.
        """
        series = self.load(token)
        points = series["points"]
        if not points:
            return None
        i = bisect.bisect_left(points, [ts, -1])
        if i >= len(points) or points[i][0] - ts > max_wait_s:
            return None
        return points[i][1]

    def before(self, token, ts, max_age_s=1800):
        """Last quoted price at or before ts (the price the source wallet saw)."""
        series = self.load(token)
        points = series["points"]
        i = bisect.bisect_right(points, [ts, float("inf")]) - 1
        if i < 0 or ts - points[i][0] > max_age_s:
            return None
        return points[i][1]


class Snapshot:
    """Every price a simulation will ask for, resolved up front.

    Thirteen wallet groups per fold all trade overlapping triggers, so looking prices up
    lazily made each group re-read the same gzipped series from disk (the LRU cannot hold
    15k tokens). Here each series is opened exactly once, the handful of instants the
    simulation needs are read off it, and the series is dropped. Lookups then cost nothing
    and RAM stays flat.
    """

    def __init__(self, cache, pairs, offsets, max_wait_s=1800):
        self.prices, self.max_wait_s = {}, max_wait_s
        by_token = {}
        for token, ts in pairs:
            by_token.setdefault(token, []).append(ts)
        for token, stamps in by_token.items():
            points = cache.load(token)["points"]
            for ts in stamps:
                for offset in offsets:
                    want = ts + offset
                    i = bisect.bisect_left(points, [want, -1])
                    hit = points[i] if i < len(points) else None
                    self.prices[(token, want)] = hit[1] if hit and hit[0] - want <= max_wait_s else None
            with cache.lock:
                cache.mem.pop(token, None)

    def at(self, token, ts, max_wait_s=None):
        return self.prices.get((token, ts))
