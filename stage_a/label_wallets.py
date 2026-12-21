"""Label every wallet snapshot: Jev for wallets with history, code rules for the rest.

Tiers (the user asked for both; tier B is a subset of A, so nothing is paid twice):
  B  10+ resolved finance markets   -> Jev
  A  5-9 resolved finance markets   -> Jev
  -  under 5                        -> code rules (market maker / thin history); no Jev call
The tier is stored in answers.tier so the two Jev tiers can be compared afterwards.

A snapshot whose state_hash already has a label under the same model and template gets that
label copied, not re-asked: re-running after a refresh only pays for wallets that changed.

Jev needs WARP OFF (typesafe.ai fails the TLS handshake through WARP); Polymarket needs it on.
The key comes from TYPESAFE_API_KEY, or from the user environment (setx) if this process was
started before it was set. Never printed, never written.

    python label_wallets.py [--as-of 2026-09-25T00:00:00Z] [--workers 8] [--limit N]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from psycopg2.extras import Json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import jev  # noqa: E402

import db  # noqa: E402

MODEL = "jev-1.13.0"  # set per backend in main(); TypeSafe is pinned because jev-latest moves
TEMPLATE = "finance-v1"
CLASSES = {
    "market_maker": "Quotes both sides to earn the spread. Most fills are maker fills, it often holds both "
                    "outcomes of the same market, and profit is tiny next to volume traded.",
    "informed": "Bets a view and is right more often than the price implied: buys well below what outcomes "
                "turned out to be worth, over many resolved markets.",
    "noise": "Trades without an edge. Wins and losses roughly cancel, or it loses slowly.",
    "favorite_farmer": "Buys near-certain outcomes at very high prices. Wins nearly every bet while earning "
                       "almost nothing per bet.",
    "longshot_gambler": "Buys cheap unlikely outcomes. Loses most bets, hoping for rare large payoffs.",
    "one_way_macro": "Bets the same policy direction again and again (always rate cuts, or always no cuts) "
                     "whatever the price, and keeps doing it when it loses.",
    "insider_like": "Takes large positions shortly before markets resolve in its favour, with unusual accuracy.",
    "hedger_arbitrageur": "Holds offsetting positions to lock in price differences rather than to express a view.",
}
QUESTIONS = {
    "wallet_class": jev.choice(
        "The state describes one prediction-market wallet that trades finance and economics markets: its "
        "trading statistics, its directional habits, its bet sizes and a sample of its resolved bets. "
        "Which single description fits this wallet best?", CLASSES),
    "worth_following": jev.noul(
        "Do this wallet's bets look like they come from someone who knows something about the outcome, "
        "rather than from luck, gambling, or market making?",
        true_means="The sample bets show a view that was repeatedly right, and the statistics support it.",
        false_means="Any of: it provides liquidity, it gambles, it bets one direction blindly, or its "
                    "results look like chance."),
    "automated": jev.noul(
        "Does this wallet trade like an automated program rather than a person?",
        true_means="Very many fills and markets, tiny repeated sizes, mechanical and repetitive behaviour.",
        false_means="A number of positions and sizes a person could plausibly manage by hand."),
}
EXPLAIN = ("One Polymarket wallet, finance markets only. Outcomes settle at 1 (happened) or 0 (did not). "
           "'edge_per_bet' = average of (final outcome value minus the price it paid) over resolved bets; "
           "positive means it bought below fair value, and 'edge_t_stat' above 2 means that is unlikely to be "
           "luck. 'maker_fill_share' = share of its fills that were resting orders others traded against. "
           "'yes_share' = share of its money on YES in yes/no markets. 'underdog_share' = share of its money "
           "on outcomes priced below 0.5. 'fed_lean' runs from -1 (always bets on tighter Fed policy) to +1 "
           "(always bets on rate cuts); 'fed_markets' is how many Fed rate markets that is based on.")


BACKENDS = {  # name -> (key env var, model recorded in wallet_labels.model)
    "typesafe": ("TYPESAFE_API_KEY", "jev-1.13.0"),
    "jevai": ("JEV_API_KEY", "jevai:typesafe-ai/jev"),
}
JEVAI_URL = "https://www.jevai.org/api/v1/decisions"
JEVAI_MAX_BYTES = 32 * 1024


def api_key(name):
    key = os.environ.get(name)
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, name)[0]
        except OSError:
            key = None
    return key


def ask_jevai(body, questions, key, attempts=5):
    """jevai.org's general endpoint: same state + typed questions as TypeSafe, reply wrapped in
    {code, message, data}; code 0 = success."""
    import urllib.error
    import urllib.request
    payload = json.dumps({"state": body, "questions": questions}).encode()
    if len(payload) > JEVAI_MAX_BYTES:
        raise ValueError(f"request is {len(payload):,} bytes, over jevai's 32 KiB limit")
    request = urllib.request.Request(JEVAI_URL, data=payload, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "pmwi-stage-a/1"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                reply = json.loads(response.read())
            break
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:300]
            if (err.code == 429 or err.code >= 500) and attempt < attempts:
                time.sleep(float(err.headers.get("Retry-After") or 2 ** attempt))
                continue
            raise RuntimeError(f"jevai HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)
    if reply.get("code") != 0:
        raise RuntimeError(f"jevai code {reply.get('code')}: {str(reply.get('message'))[:200]}")
    data = reply.get("data") or {}
    return {"answers": data.get("answers") or data, "usage": data.get("usage") or {}, "raw": reply}


def noul_value(a):
    for k in ("noul", "probability", "value", "p"):
        if isinstance(a, dict) and isinstance(a.get(k), (int, float)):
            return float(a[k])
    return float(a) if isinstance(a, (int, float)) else None


def tier(stats):
    n = stats.get("resolved_markets") or 0
    return "B" if n >= 10 else "A" if n >= 5 else None


def code_label(stats):
    if (stats.get("maker_fill_share") or 0) >= 0.8:
        return "market_maker"
    return "thin_history" if (stats.get("resolved_markets") or 0) else "no_resolved_bets"


def state(stats, prior, size_profile, sample):
    return {"what_this_is": EXPLAIN, "statistics": stats, "directional_habits": prior,
            "bet_sizes": size_profile, "recent_resolved_bets": sample}


def ask(row, backend, key):
    wallet, as_of, stats, prior, size_profile, sample, h = row
    body = state(stats, prior, size_profile, sample)
    if backend == "jevai":
        reply = ask_jevai(body, QUESTIONS, key)
    else:
        reply = jev.ask(body, QUESTIONS, model=MODEL)
    answers = reply["answers"]
    usage = reply.get("usage") or {}
    used = usage.get("input_tokens") or usage.get("prompt_tokens") or len(json.dumps(body)) // 4  # ~4 chars/token
    pick = answers.get("wallet_class") or {}
    if pick.get("choice") not in CLASSES:  # never store a label we could not parse
        raise ValueError(f"unparseable wallet_class answer: {str(pick)[:200]}")
    return {"persona": pick["choice"], "probs": pick.get("probabilities") or {},
            "answers": {"tier": tier(stats), "confidence": pick.get("confidence"),
                        "worth_following": noul_value(answers.get("worth_following")),
                        "automated": noul_value(answers.get("automated"))},
            "tokens": used}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="snapshot as_of to label (default: the latest)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="label at most N Jev-tier wallets (a trial run)")
    ap.add_argument("--backend", choices=BACKENDS, default="jevai")
    ap.add_argument("--probe", action="store_true", help="send one wallet, print the raw reply shape, write nothing")
    args = ap.parse_args()
    global MODEL
    env_name, MODEL = BACKENDS[args.backend]
    key = api_key(env_name)
    if not key:
        sys.exit(f"{env_name} is not set. In your own terminal: setx {env_name} <key>")
    os.environ[env_name] = key  # jev.ask reads TYPESAFE_API_KEY from the environment

    c = db.connect()
    if args.probe:
        with c.cursor() as cur:
            cur.execute("""SELECT wallet, as_of, stats, prior, size_profile, sample_bets, state_hash FROM wallet_snapshots
                           WHERE (stats->>'resolved_markets')::int >= 10 ORDER BY as_of DESC, wallet LIMIT 1""")
            row = cur.fetchone()
        body = state(*row[2:6])
        reply = ask_jevai(body, QUESTIONS, key) if args.backend == "jevai" else jev.ask(body, QUESTIONS, model=MODEL)
        shape = lambda v: {k: shape(x) for k, x in v.items()} if isinstance(v, dict) else type(v).__name__
        print("reply shape:", json.dumps(shape(reply.get("raw", reply)), indent=1))
        print("parsed:", json.dumps(ask(row, args.backend, key), indent=1))
        return
    with c.cursor() as cur:
        cur.execute("SELECT coalesce(%s::timestamptz, max(as_of)) FROM wallet_snapshots", (args.as_of,))
        as_of = cur.fetchone()[0]
        cur.execute("""SELECT s.wallet, s.as_of, s.stats, s.prior, s.size_profile, s.sample_bets, s.state_hash
                       FROM wallet_snapshots s
                       WHERE s.as_of = %s AND NOT EXISTS (
                           SELECT 1 FROM wallet_labels l WHERE l.wallet = s.wallet AND l.as_of = s.as_of
                             AND l.model IN (%s, 'code'))""", (as_of, MODEL))
        todo = cur.fetchall()
        cur.execute("SELECT DISTINCT ON (state_hash) state_hash, persona, probs, answers FROM wallet_labels "
                    "WHERE model = %s AND template_ver = %s", (MODEL, TEMPLATE))
        known = {h: rest for h, *rest in cur.fetchall()}

    jev_rows, reused, coded = [], 0, 0
    with c.cursor() as cur:
        for row in todo:
            wallet, _, stats, _, _, _, h = row
            if tier(stats) is None:
                cur.execute("INSERT INTO wallet_labels (wallet, as_of, state_hash, model, template_ver, persona, "
                            "probs, answers) VALUES (%s, %s, %s, 'code', 'rules-v1', %s, '{}', %s)",
                            (wallet, as_of, h, code_label(stats), Json({"tier": None})))
                coded += 1
            elif h in known:
                persona, probs, answers = known[h]
                cur.execute("INSERT INTO wallet_labels (wallet, as_of, state_hash, model, template_ver, persona, "
                            "probs, answers, tokens) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 0)",
                            (wallet, as_of, h, MODEL, TEMPLATE, persona, Json(probs), Json(answers)))
                reused += 1
            else:
                jev_rows.append(row)
    c.commit()
    if args.limit:
        jev_rows = jev_rows[:args.limit]
    print(f"as_of {as_of:%Y-%m-%d}: {coded:,} code-labelled, {reused:,} reused, {len(jev_rows):,} to ask Jev "
          f"({sum(tier(r[2]) == 'B' for r in jev_rows):,} tier B, {sum(tier(r[2]) == 'A' for r in jev_rows):,} tier A)",
          flush=True)

    t0, done, tokens, failed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(ask, r, args.backend, key): r for r in jev_rows}
        for fut in as_completed(futures):
            wallet, as_of_row, *_, h = futures[fut]
            try:
                v = fut.result()
            except Exception as err:
                failed += 1
                print(f"  FAIL {wallet[:10]}: {err!r}"[:160], flush=True)
                continue
            with c.cursor() as cur:
                cur.execute("INSERT INTO wallet_labels (wallet, as_of, state_hash, model, template_ver, persona, "
                            "probs, answers, tokens) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                            (wallet, as_of_row, h, MODEL, TEMPLATE, v["persona"], Json(v["probs"]),
                             Json(v["answers"]), v["tokens"]))
            c.commit()
            done += 1
            tokens += v["tokens"] or 0
            if done % 100 == 0 or done == len(jev_rows):
                print(f"  {done:,}/{len(jev_rows):,} labelled  {tokens:,} tokens  ~${tokens * 0.042 / 1e6:.2f}  "
                      f"{(time.time()-t0)/60:.1f} min  {failed} failed", flush=True)
    with c.cursor() as cur:
        cur.execute("REFRESH MATERIALIZED VIEW wallet_current")
        cur.execute("""SELECT coalesce(answers->>'tier', '-') tier, persona, count(*) FROM wallet_labels
                       WHERE as_of = %s GROUP BY 1, 2 ORDER BY 1, 3 DESC""", (as_of,))
        print("\ntier  persona               wallets")
        for t, p, n in cur.fetchall():
            print(f"{t:5} {p:20} {n:>7,}")
    c.commit()


if __name__ == "__main__":
    main()
