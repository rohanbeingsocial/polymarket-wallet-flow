"""Stage B engine: watch live taker fills on a set of markets, read each one through the wallet table.

No computing at read time: every wallet's persona, directional habit and size profile come from
the wallet_current view, loaded into a dict once at start (and reloaded every few minutes).
Each new fill is a lookup plus a few multiplications.

Why polling and not the WebSocket: the CLOB market channel reports trades without wallet
addresses. /v2/trades?condition_id=...&taker_only=true does carry them, newest first, so a
2-second poll sees a fill within seconds, well inside the 60 s reaction window the backtest used.
The endpoint takes up to 20 comma-separated condition ids and merges them newest first, so the
whole board is a couple of requests per poll. The lean reads taker fills only: a maker fill is a
resting order someone else chose to hit.

Liquidity is tracked beside the lean, never inside it. Each poll also reads ALL fills (taker_only=false)
before the taker poll; a fill that is not among the taker fills is a maker fill, i.e. liquidity someone
provided. Rows carry no maker flag, and reading all fills first means every taker fill in that read is
also in the taker poll that follows, so nothing is misfiled. Per market and window the board reports
maker $ and how much of it came from wallets labelled market_maker. The YES token's order book is read
every BOOK_EVERY_S for the spread and the resting $ near the mid (the NO book is its mirror).

Which markets: GROUPS below, each a question pattern over the markets table. A market needs
MIN_TAKER_7D of taker money in the last week to earn a place (the rest are dead), and the list is
re-read every MARKETS_RELOAD_S, so markets that close or pass their end date drop off and newly
pulled ones join without a restart. New markets reach the table via stage_a/finance_markets.py.

Per fill:
  direction  +1 if it pushes the market toward YES (buy YES, sell NO), -1 toward NO
  bucket     informed | noise (noise, favorite_farmer, longshot_gambler, thin history)
             | habit (one_way_macro) | dropped (market_maker, hedger_arbitrageur)
  surprise   on Fed markets, a trade against the wallet's fed_lean weighs up to 1.5x, one that
             matches its habit down to 0.5x (a hawk buying "cut" is news; a dove doing it is not)
  weight     usd * surprise, and for Jev labels, * the probability of the assigned persona

Price history for the chart comes from the same taker prints: every one the database holds for
these markets, then a catch-up page walk over the gap since the last pull, then the live polls.

Serves the board itself (board.py) and pushes each change to the page as it happens.

    python live.py [--interval 2] [--port 8765] [--min-usd 5000]
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_a"))
import pm  # noqa: E402
from build_snapshots import fed_direction  # noqa: E402

import db  # noqa: E402
from board import Hub, serve  # noqa: E402

GROUPS = [  # (key, title, short tag, question pattern); the board shows them in this order
    ("fed-oct", "Fed · October meeting", "Fed Oct", "%Fed%October 2026 meeting%"),
    ("fed-dec", "Fed · December meeting", "Fed Dec", "%Fed%December 2026 meeting%"),
    ("cuts", "Fed cuts in 2026", "Cuts", "Will % Fed rate cut% happen in 2026?"),
    ("recession", "US recession", "Recession", "US recession by end of 2026%"),
    ("oil", "Crude oil", "Oil", "%Crude Oil%"),
]
MIN_TAKER_7D = 5000  # $ of taker money in the last week below which a market counts as dead
MARKETS_RELOAD_S = 600
BATCH = 20  # the trades endpoint accepts at most 20 condition ids per request
BUCKET = {"informed": "informed", "insider_like": "informed",
          "noise": "noise", "favorite_farmer": "noise", "longshot_gambler": "noise",
          "thin_history": "noise", "no_resolved_bets": "noise",
          "one_way_macro": "habit",
          "market_maker": "dropped", "hedger_arbitrageur": "dropped"}
BUCKETS = ("informed", "habit", "noise", "unlabelled", "dropped")
LEAN = BUCKETS[:4]  # the classes that count toward the lean; market makers are shown but left out
WINDOWS = {"1h": 3600, "24h": 86400}
DRIVERS = 5  # heaviest trades per market per window, for the page's "why" panel
RELOAD_TABLE_S = 300
STATE_EVERY_S = 30  # push the full state at least this often, so the windows roll forward on a quiet market
TICKER = 150
BOOKS_URL = "https://clob.polymarket.com/books"
BOOK_EVERY_S = 30
DEPTH = (0.02, 0.05)  # resting $ within this distance of the mid, each side
MM = "market_maker"  # the persona whose maker fills count as market-maker liquidity
TICKER_MIN_USD = 1
SPARK_POINTS = 48  # 24 h of half-hour closes per card


def load_table():
    with db.connect() as c, c.cursor() as cur:
        cur.execute("SELECT wallet, persona, probs, prior, size_profile, model FROM wallet_current")
        return {w: {"persona": p, "p": (probs or {}).get(p), "prior": prior or {}, "size": size or {}, "model": m}
                for w, p, probs, prior, size, m in cur.fetchall()}


def label(q):
    """Short card name; the group title carries the context ("Fed · October meeting" + "Hike 25 bps")."""
    if re.search(r"no change", q, re.I):
        return "No change"
    if m := re.search(r"(increase|decrease) interest rates by (\d+\+?) bps", q, re.I):
        return f'{"Hike" if m[1].lower() == "increase" else "Cut"} {m[2]} bps'
    if re.search(r"Will no Fed rate cuts", q, re.I):
        return "No cuts"
    if m := re.search(r"Will (\d+(?: or more)?) Fed rate cuts? happen", q, re.I):
        return f'{m[1]} cut{"" if m[1] == "1" else "s"}'
    if m := re.search(r"hit \((HIGH|LOW)\) \$(\d+) (?:in (\w+)|week of (\w+) (\d+))", q, re.I):
        when = f"in {m[3][:3]}" if m[3] else f"wk of {m[4][:3]} {m[5]}"
        return f'{"Hits" if m[1].upper() == "HIGH" else "Dips to"} ${m[2]} {when}'
    if m := re.search(r"new all-time high by (.+?)\?", q, re.I):
        return f"New all-time high by {m[1]}"
    if m := re.search(r"recession by end of (\d{4})", q, re.I):
        return f"Recession by end of {m[1]}"
    return re.sub(r"^Will (the )?|\?$", "", q)


def load_markets(min_usd=MIN_TAKER_7D):
    """Open, unexpired markets matching GROUPS with at least `min_usd` of taker money in the last 7 days."""
    out, taken = [], set()
    with db.connect() as c, c.cursor() as cur:
        for key, _, _, pattern in GROUPS:
            cur.execute("""SELECT m.id, m.condition_id, m.question, m.outcomes, m.token_ids, m.end_at,
                                  coalesce((SELECT sum(f.price * f.size) FROM fills f
                                            WHERE f.market_id = m.id AND f.is_taker AND f.ts > now() - interval '7 days'), 0)
                           FROM markets m
                           WHERE m.question ILIKE %s AND NOT m.closed
                             AND (m.end_at IS NULL OR m.end_at > now() - interval '1 day')""", (pattern,))
            for i, cid, q, o, t, end, usd7 in cur.fetchall():
                if i in taken or usd7 < min_usd:  # a market matching two patterns belongs to the first group
                    continue
                taken.add(i)
                out.append({"id": i, "cid": cid, "question": q, "outcomes": o or [], "tokens": t or [],
                            "fed_dir": fed_direction(q), "group": key, "label": label(q),
                            "end": end.isoformat() if end else None, "usd_7d": round(usd7)})
    return out


def surprise(label_, market, direction):
    """Up to 1.5x against the wallet's Fed habit, down to 0.5x with it; 1.0 when unknown."""
    lean = (label_ or {}).get("prior", {}).get("fed_lean")
    n = (label_ or {}).get("prior", {}).get("fed_markets") or 0
    if lean is None or n < 3 or not market["fed_dir"]:
        return 1.0
    policy = direction * market["fed_dir"]  # +1 = this trade bets on easier policy
    return 1.0 - 0.5 * policy * lean


def fill_key(r):
    """Float-formatted, so a database row and the same fill from the API produce one key."""
    return (f'{(r.get("transaction_hash") or "").lower()}|{(r.get("proxy_wallet") or "").lower()}|{r.get("token_id")}'
            f'|{r.get("side")}|{float(r.get("size") or 0):.6f}|{float(r.get("price") or 0):.6f}')


def read_fill(r, market, table):
    """One taker fill -> a classified event, or None for rows we cannot place."""
    wallet = (r.get("proxy_wallet") or "").lower()
    try:
        idx = market["tokens"].index(r.get("token_id"))
    except ValueError:
        return None
    yes_idx = 0 if [str(o).lower() for o in market["outcomes"]][:1] == ["yes"] else None
    if yes_idx is None:
        return None
    buy = r.get("side") == "BUY"
    direction = (1 if idx == yes_idx else -1) * (1 if buy else -1)
    lab = table.get(wallet)
    persona = lab["persona"] if lab else "unknown"
    bucket = BUCKET.get(persona, "unlabelled")
    price, size = float(r.get("price") or 0), float(r.get("size") or 0)
    usd = size * price
    s = surprise(lab, market, direction)
    conf = lab["p"] if lab and lab.get("p") is not None and lab["model"] != "code" else 1.0
    return {"ts": int(r.get("timestamp") or 0), "market": market["id"], "wallet": wallet,
            "name": r.get("name") or r.get("pseudonym"),
            "persona": persona, "bucket": bucket, "side": r.get("side"), "outcome": r.get("outcome"),
            "price": price, "p_yes": price if idx == yes_idx else 1 - price,
            "usd": round(usd, 2), "direction": direction, "surprise": round(s, 2), "weight": round(usd * s * conf, 2),
            "key": fill_key(r)}


def read_maker(r, market, table):
    """One maker fill -> a liquidity event: who provided it and how many $."""
    wallet = (r.get("proxy_wallet") or "").lower()
    lab = table.get(wallet)
    return {"ts": int(r.get("timestamp") or 0), "market": market["id"], "wallet": wallet,
            "persona": lab["persona"] if lab else "unknown",
            "usd": round(float(r.get("size") or 0) * float(r.get("price") or 0), 2), "key": fill_key(r)}


def read_book(book):
    """Spread and resting $ near the mid of one token's book."""
    bids = sorted(((float(x["price"]), float(x["size"])) for x in book.get("bids") or []), reverse=True)
    asks = sorted((float(x["price"]), float(x["size"])) for x in book.get("asks") or [])
    out = {"at": int(time.time()), "bid": bids[0][0] if bids else None, "ask": asks[0][0] if asks else None}
    if bids and asks:
        mid = (bids[0][0] + asks[0][0]) / 2
        out["spread"] = round(asks[0][0] - bids[0][0], 4)
        for d in DEPTH:
            c = round(d * 100)
            out[f"bid_usd_{c}c"] = round(sum(p * q for p, q in bids if p >= mid - d - 1e-9))
            out[f"ask_usd_{c}c"] = round(sum(p * q for p, q in asks if p <= mid + d + 1e-9))
    return out


def post_books(tokens):
    """CLOB /books for up to 100 tokens (spreads.py has the same call; it imports this module, so not shared)."""
    body = json.dumps([{"token_id": t} for t in tokens]).encode()
    req = urllib.request.Request(BOOKS_URL, data=body, headers={"Content-Type": "application/json",
                                                                "User-Agent": "pmwi-board/0.3"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


class Board:
    def __init__(self, markets):
        self.markets, self.by_cid = {}, {}
        self.events = deque()  # last 24 h of classified taker fills
        self.seen = set()  # every print ever ingested, so database rows, catch-up and polls never double count
        self.makers = deque()  # last 24 h of maker fills (liquidity provided); never part of the lean
        self.maker_seen = set()
        self.maker_from = {}  # market -> time from which its maker record is complete
        self.books = {}  # market -> read_book of its YES token
        self.last_price = {}
        self.last_ts = {}
        self.last_dir = {}
        self.fresh = defaultdict(list)  # prints not yet pushed to the page
        self.hist = defaultdict(list)  # (ts, p_yes) of every print, for the cards' sparkline and 24 h change
        self.set_markets(markets)

    def set_markets(self, markets):
        self.markets = {m["id"]: m for m in markets}
        self.by_cid = {m["cid"]: m for m in markets}

    def add(self, e):
        if e["key"] in self.seen:
            return False
        self.seen.add(e["key"])
        mid = e["market"]
        self.fresh[mid].append([e["ts"] * 1000, round(e["p_yes"] * 100, 2), e["usd"], e["direction"], e["bucket"],
                                e["weight"]])
        self.hist[mid].append((e["ts"], e["p_yes"]))
        if e["ts"] >= self.last_ts.get(mid, 0):
            self.last_ts[mid], self.last_price[mid], self.last_dir[mid] = e["ts"], round(e["p_yes"], 4), e["direction"]
        if time.time() - e["ts"] <= WINDOWS["24h"]:
            self.events.append(e)
        return True

    def add_maker(self, e):
        if e["key"] in self.maker_seen or e["key"] in self.seen:
            return False
        self.maker_seen.add(e["key"])
        if time.time() - e["ts"] <= WINDOWS["24h"]:
            self.makers.append(e)
        return True

    @staticmethod
    def liquidity(sel):
        mm = [e for e in sel if e["persona"] == MM]
        return {"maker_usd": round(sum(e["usd"] for e in sel)), "fills": len(sel),
                "wallets": len({e["wallet"] for e in sel}), "mm_usd": round(sum(e["usd"] for e in mm)),
                "mm_wallets": len({e["wallet"] for e in mm})}

    def take_fresh(self):
        fresh, self.fresh = dict(self.fresh), defaultdict(list)
        return fresh

    def spark(self, mid, now):
        """Half-hour closing P(YES) over the last 24 h, carried forward through quiet stretches, and the 24 h change."""
        start, step = now - WINDOWS["24h"], WINDOWS["24h"] / SPARK_POINTS
        before, closes = None, [None] * SPARK_POINTS
        for ts, p in reversed(self.hist[mid]):  # newest first; stops at the first print older than the window
            if ts < start:
                before = p
                break
            i = min(SPARK_POINTS - 1, int((ts - start) // step))
            if closes[i] is None:
                closes[i] = p
        out, last = [], before
        for c in closes:
            last = c if c is not None else last
            out.append(None if last is None else round(last, 4))
        now_p = self.last_price.get(mid)
        return {"spark": out, "change_24h": None if before is None or now_p is None else round(now_p - before, 4)}

    def activity(self, now):
        """Taker $ per minute over the last hour across every market, split by direction and class (no market makers)."""
        start = int(now // 60) * 60 - 59 * 60
        side = {1: [[0.0] * 60 for _ in LEAN], -1: [[0.0] * 60 for _ in LEAN]}
        for e in self.events:
            if e["ts"] >= start and e["bucket"] in LEAN and e["market"] in self.markets:
                side[e["direction"]][LEAN.index(e["bucket"])][min(59, int((e["ts"] - start) // 60))] += e["usd"]
        return {"start": start, "classes": list(LEAN),
                "yes": [[round(v) for v in row] for row in side[1]], "no": [[round(v) for v in row] for row in side[-1]]}

    def snapshot(self, table_size):
        now = time.time()
        while self.events and now - self.events[0]["ts"] > WINDOWS["24h"]:
            self.events.popleft()
        by_market = defaultdict(list)
        for e in self.events:
            by_market[e["market"]].append(e)
        while self.makers and now - self.makers[0]["ts"] > WINDOWS["24h"]:
            self.makers.popleft()
        makers_by = defaultdict(list)
        for e in self.makers:
            makers_by[e["market"]].append(e)
        cards = []
        for mid, m in self.markets.items():
            card = {"id": mid, "question": m["question"], "label": m["label"], "group": m["group"], "end": m["end"],
                    "price_yes": self.last_price.get(mid), "last_trade": self.last_ts.get(mid),
                    "last_dir": self.last_dir.get(mid), "flows": {}, "drivers": {}, "liquidity": {},
                    "liquidity_from": self.maker_from.get(mid), "book": self.books.get(mid)} | self.spark(mid, now)
            for name, span in WINDOWS.items():
                recent = [e for e in by_market[mid] if now - e["ts"] <= span]
                flows = {}
                for b in BUCKETS:
                    sel = [e for e in recent if e["bucket"] == b]
                    flows[b] = {"net_usd": round(sum(e["usd"] * e["direction"] for e in sel)),
                                "net_weighted": round(sum(e["weight"] * e["direction"] for e in sel)),
                                "gross_weighted": round(sum(e["weight"] for e in sel)),
                                "gross_usd": round(sum(e["usd"] for e in sel)), "fills": len(sel)}
                card["flows"][name] = flows
                card["liquidity"][name] = self.liquidity([e for e in makers_by[mid] if now - e["ts"] <= span])
                heavy = sorted((e for e in recent if e["bucket"] in LEAN), key=lambda e: -e["weight"])[:DRIVERS]
                card["drivers"][name] = [{k: e[k] for k in ("ts", "wallet", "name", "persona", "bucket", "usd",
                                                            "direction", "surprise")} for e in heavy]
            cards.append(card)
        # sub-dollar prints (dust bots) still count in the flows but would bury the ticker. The newest TICKER rows
        # of each feed filter (all / no market makers / informed) go out, so a filter is never empty just because
        # noise crowded its trades out of the newest overall.
        pool = sorted((e for e in self.events if e["usd"] >= TICKER_MIN_USD and e["market"] in self.markets),
                      key=lambda e: e["ts"], reverse=True)
        keep = {id(e) for sel in (pool, [e for e in pool if e["bucket"] != "dropped"],
                                  [e for e in pool if e["bucket"] == "informed"]) for e in sel[:TICKER]}
        ticker = [e for e in pool if id(e) in keep]
        active = {w: len({e["wallet"] for e in self.events if e["usd"] >= TICKER_MIN_USD and now - e["ts"] <= span})
                  for w, span in WINDOWS.items()}
        return {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "wallets_in_table": table_size,
                "active_wallets": active, "activity": self.activity(now),
                "liquidity": {name: self.liquidity([e for e in self.makers
                                                    if now - e["ts"] <= span and e["market"] in self.markets])
                              for name, span in WINDOWS.items()},
                "groups": [{"key": k, "title": t, "short": s} for k, t, s, _ in GROUPS],
                "markets": cards,
                "ticker": [{k: v for k, v in e.items() if k not in ("key", "outcome", "side", "price")}
                           | {"label": self.markets[e["market"]]["label"], "group": self.markets[e["market"]]["group"]}
                           for e in ticker]}


def backfill(board, table, ids):
    """Every taker print Postgres holds for these markets: the chart's history and the flow windows' seed.

    Returns the newest print time per market, which is how far back the catch-up walk has to reach.
    """
    with db.connect() as c, c.cursor() as cur:
        cur.execute("""SELECT f.market_id, w.wallet, f.outcome_idx, f.is_buy, f.price, f.size,
                              extract(epoch FROM f.ts)::bigint, '0x' || encode(f.tx_hash, 'hex'), w.name
                       FROM fills f JOIN wallets w ON w.id = f.wallet_id
                       WHERE f.market_id = ANY(%s) AND f.is_taker ORDER BY f.ts""", (list(ids),))
        newest = {}
        for mid, wallet, idx, is_buy, price, size, ts, tx, name in cur.fetchall():
            m = board.markets[mid]
            r = {"proxy_wallet": wallet, "token_id": m["tokens"][idx] if idx < len(m["tokens"]) else None,
                 "side": "BUY" if is_buy else "SELL", "price": price, "size": size, "timestamp": ts,
                 "transaction_hash": tx, "outcome": m["outcomes"][idx] if idx < len(m["outcomes"]) else None,
                 "name": name}
            e = read_fill(r, m, table)
            if e:
                board.add(e)
            newest[mid] = ts
        cur.execute("""SELECT f.market_id, w.wallet, f.price, f.size, f.outcome_idx, f.is_buy,
                              extract(epoch FROM f.ts)::bigint, '0x' || encode(f.tx_hash, 'hex')
                       FROM fills f JOIN wallets w ON w.id = f.wallet_id
                       WHERE f.market_id = ANY(%s) AND NOT f.is_taker AND f.ts > now() - interval '24 hours'""",
                    (list(ids),))
        for mid, wallet, price, size, idx, is_buy, ts, tx in cur.fetchall():
            m = board.markets[mid]
            board.add_maker(read_maker({"proxy_wallet": wallet, "price": price, "size": size, "timestamp": ts,
                                        "token_id": m["tokens"][idx] if idx < len(m["tokens"]) else None,
                                        "side": "BUY" if is_buy else "SELL", "transaction_hash": tx}, m, table))
    return newest


def catch_up(market, since, max_pages=30, taker_only=True):
    """Rows back to `since` (for taker rows, the last database pull), newest first, walked page by page.

    Returns (rows, cut): cut is 0 when the walk reached `since`, else the oldest row read (it hit
    max_pages, so nothing before `cut` was read)."""
    out = []
    params = {"condition_id": market["cid"], "limit": 500, "taker_only": str(taker_only).lower()}
    for n, (rows, _) in enumerate(pm.pages("/v2/trades", params)):
        out += rows
        oldest = min((int(r.get("timestamp") or 0) for r in rows), default=0)
        if not rows or oldest < since:
            break
        if n + 1 >= max_pages:
            return out, oldest
    return out, 0


def fetch_batch(cids, seen, max_pages=5, taker_only=True):
    """Newest rows across up to BATCH markets, paging back until a page reaches rows already ingested
    (`seen`: one set, or a tuple of sets)."""
    seen = seen if isinstance(seen, tuple) else (seen,)
    out = []
    params = {"condition_id": ",".join(cids), "limit": 200, "taker_only": str(taker_only).lower()}
    for n, (rows, _) in enumerate(pm.pages("/v2/trades", params)):
        out += rows
        if not rows or any(fill_key(r) in s for r in rows for s in seen) or n + 1 >= max_pages:
            break
    return out


def safe(what, fn, *args):
    try:
        return fn(*args)
    except Exception as err:  # a failed poll must not stop the board
        print(f"  {what}: {err!r}"[:160], flush=True)
        return []


def ingest(board, table, rows):
    """Newest-first API rows -> board, oldest first so the ticker and the chart stay in order."""
    new = 0
    for r in reversed(rows):
        m = board.by_cid.get(r.get("condition_id"))
        e = m and read_fill(r, m, table)
        if e and board.add(e):
            new += 1
    return new


def ingest_makers(board, table, rows):
    """All-fill rows -> maker events: every row that is not a taker fill already on the board."""
    new = 0
    for r in reversed(rows):
        m = board.by_cid.get(r.get("condition_id"))
        if m and fill_key(r) not in board.seen and board.add_maker(read_maker(r, m, table)):
            new += 1
    return new


def join_markets(board, table, pool, markets):
    """Seed newly added markets from the database, then walk the API back over the gap since their last pull.

    Maker fills are walked after the taker fills, and only back to where the taker record is complete
    (all of the database, unless the taker catch-up hit its page cap): an older all-fill row could be a
    taker fill the board never saw, and would be misfiled as liquidity."""
    newest = backfill(board, table, [m["id"] for m in markets])
    now = int(time.time())
    failed = ([], now)  # a failed walk: nothing is known complete, so no maker fills are read before now
    taker = list(pool.map(lambda m: safe(f"catch_up {m['label']}", catch_up, m, newest.get(m["id"], 0)) or failed,
                          markets))
    caught = sum(ingest(board, table, rows) for rows, _ in taker)
    floors = {m["id"]: max(now - WINDOWS["24h"], cut) for m, (_, cut) in zip(markets, taker)}
    makers = list(pool.map(lambda m: safe(f"maker catch_up {m['label']}", catch_up, m, floors[m["id"]], 40, False)
                           or failed, markets))
    for m, (rows, cut) in zip(markets, makers):
        board.maker_from[m["id"]] = floor = max(floors[m["id"]], cut)
        ingest_makers(board, table, [r for r in rows if int(r.get("timestamp") or 0) >= floor])
    return caught


def refresh_books(board):
    yes = {m["tokens"][0]: mid for mid, m in board.markets.items() if m["tokens"]}
    tokens = list(yes)
    for i in range(0, len(tokens), 100):
        for book in post_books(tokens[i:i + 100]):
            mid = yes.get(book.get("asset_id"))
            if mid is not None:
                board.books[mid] = read_book(book)


def refresh_markets(board, table, pool, min_usd):
    """Drop markets that closed or ended; add ones that became active or were newly pulled."""
    live_ids = {m["id"] for m in load_markets(min_usd=0)}
    keep = [m for m in board.markets.values() if m["id"] in live_ids]
    added = [m for m in load_markets(min_usd) if m["id"] not in board.markets]
    gone = len(board.markets) - len(keep)
    board.set_markets(keep + added)
    if added:
        join_markets(board, table, pool, added)
    if added or gone:
        print(f"  markets: +{len(added)} -{gone}, now {len(board.markets)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--min-usd", type=float, default=MIN_TAKER_7D, help="7-day taker $ a market needs to be shown")
    ap.add_argument("--once", action="store_true", help="backfill, catch up, one poll, print the state, exit")
    args = ap.parse_args()
    markets = load_markets(args.min_usd)
    if not markets:
        sys.exit("no active markets match GROUPS")
    table = load_table()
    board = Board(markets)
    pool = ThreadPoolExecutor(8)
    caught = join_markets(board, table, pool, markets)
    safe("books", refresh_books, board)
    per_group = {k: sum(m["group"] == k for m in markets) for k, *_ in GROUPS}
    print(f"{len(markets)} markets {per_group}, {len(table):,} labelled wallets, {len(board.seen):,} prints "
          f"({caught:,} caught up since the last pull), {len(board.makers):,} maker fills in 24 h, "
          f"{len(board.books)} books", flush=True)
    hub = Hub()
    hub.publish(state=board.snapshot(len(table)), fresh=board.take_fresh())
    if not args.once:
        serve(hub, args.port)
    loaded = pushed = listed = booked = time.time()
    while True:
        started = time.time()
        cids = list(board.by_cid)
        batches = [cids[i:i + BATCH] for i in range(0, len(cids), BATCH)]
        # all fills FIRST: every taker fill in that read is then also in the taker read that follows
        every = list(pool.map(lambda b: safe(f"poll all {len(b)} markets", fetch_batch, b,
                                             (board.seen, board.maker_seen), 5, False), batches))
        results = list(pool.map(lambda b: safe(f"poll {len(b)} markets", fetch_batch, b, board.seen), batches))
        new = sum(ingest(board, table, rows) for rows in results)
        made = sum(ingest_makers(board, table, rows) for rows in every)
        now = time.time()
        if now - booked > BOOK_EVERY_S:
            safe("books", refresh_books, board)
            booked = now
        state = None
        if new or made or now - pushed > STATE_EVERY_S:
            state, pushed = board.snapshot(len(table)), now
        hub.publish(state=state, fresh=board.take_fresh(),
                    tick={"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "new": new,
                          "poll_ms": round((now - started) * 1000), "markets": len(board.markets)})
        if new:
            print(f"  {datetime.now():%H:%M:%S} +{new} fills", flush=True)
        if args.once:
            snap = board.snapshot(len(table))
            print(json.dumps([{k: c[k] for k in ("label", "price_yes", "book")} | {"liq_24h": c["liquidity"]["24h"]}
                              for c in snap["markets"]]))
            print("board liquidity:", json.dumps(snap["liquidity"]), flush=True)
            return
        if now - loaded > RELOAD_TABLE_S:
            table, loaded = load_table(), now
        if now - listed > MARKETS_RELOAD_S:
            safe("refresh markets", refresh_markets, board, table, pool, args.min_usd)
            listed = now
        time.sleep(max(0.0, args.interval - (time.time() - started)))


if __name__ == "__main__":
    main()
