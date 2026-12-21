"""Build dashboard.html: one self-contained page over the triage + stats + Jev results.

Reads <data>/triage_summary.csv for the funnel, <data>/stats/*.json for the numbers and
sample bets, and <data>/jev/*.json for the verdicts, then injects them into
dashboard_template.html. No server, no CDN: open the file in a browser.

Usage: python build_dashboard.py
"""
import csv
import json
import time
from pathlib import Path

import pm

HERE = Path(__file__).parent
# short keys: the page embeds ~800 wallets with their sample bets
STAT_KEYS = {"fills": "fills", "maker_fill_share": "maker", "both_sides_share": "both",
             "resolved_markets": "rm", "politics_resolved_markets": "prm", "win_rate": "wr",
             "avg_entry_price": "entry", "edge_per_bet": "edge", "edge_t_stat": "t",
             "politics_edge_per_bet": "pedge", "politics_edge_t_stat": "pt",
             "median_hold_hours": "hold", "realized_pnl_usdc": "pnl", "notional_usdc": "notional",
             "politics_share": "pshare", "first_fill": "first", "last_fill": "last"}
BET_KEYS = {"market": "m", "bought": "o", "entry_price": "p", "cost_usdc": "c", "result": "r", "edge": "e"}


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 6)


def triage_meta():
    """Funnel numbers from the cheap pass over every board wallet."""
    path = pm.DATA_DIR / "triage_summary.csv"
    total = makers = 0
    mm_fills = all_fills = 0.0
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                total += 1
                fills = number(row.get("lifetime_fills")) or 0
                all_fills += fills
                if str(row.get("likely_market_maker")).lower() == "true":
                    makers += 1
                    mm_fills += fills
    return {"triaged": total, "market_makers": makers, "mm_fills": mm_fills, "board_fills": all_fills}


def wallets():
    verdicts = {}
    for path in (pm.DATA_DIR / "jev").glob("*.json"):
        v = pm.read_json(path)
        verdicts[v["wallet"]] = v

    rows, downloaded, downloaded_fills = [], 0, 0.0
    for path in sorted((pm.DATA_DIR / "stats").glob("*.json")):
        result = pm.read_json(path)
        stats = result["stats"]
        downloaded += 1
        downloaded_fills += number(stats.get("fills")) or 0
        verdict = verdicts.get(result["wallet"])
        if not verdict:
            continue
        row = {"w": result["wallet"], "n": (result.get("leaderboard") or {}).get("user_name"),
               "c": verdict.get("jev_class"), "cp": verdict.get("class_probability"),
               "cf": verdict.get("confidence"), "wf": verdict.get("worth_following"),
               "au": verdict.get("automated"), "pa": verdict.get("partisan"),
               "probs": ((verdict.get("raw") or {}).get("wallet_class") or {}).get("probabilities") or {},
               "b": [{short: bet.get(long) for long, short in BET_KEYS.items()}
                     for bet in (result.get("sample_bets") or [])]}
        for long, short in STAT_KEYS.items():
            value = stats.get(long)
            row[short] = value if short in ("first", "last") else number(value)
        rows.append(row)
    return rows, downloaded, downloaded_fills


def main():
    meta = triage_meta()
    rows, downloaded, downloaded_fills = wallets()
    meta.update({"downloaded": downloaded, "downloaded_fills": downloaded_fills, "classified": len(rows),
                 "generated": time.strftime("%Y-%m-%d %H:%M")})
    payload = json.dumps({"meta": meta, "wallets": rows}, separators=(",", ":"), allow_nan=False)
    html = (HERE / "dashboard_template.html").read_text(encoding="utf-8").replace("/*__DATA__*/", payload)
    out = HERE / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"{len(rows)} wallets, {downloaded} histories -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
