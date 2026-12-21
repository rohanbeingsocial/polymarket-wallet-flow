"""Build polymarket_wallets_colab.ipynb from the scripts in this folder.

Polymarket is ISP-blocked from India, so the scrape runs on Colab. The notebook
embeds the .py files via %%writefile; re-run this after editing any script so the
notebook never drifts from the code.

Usage: python make_colab.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = ("pm.py", "fetch_leaderboard.py", "markets.py", "compute_stats.py", "fetch_wallets.py", "live_sheet.py",
           "triage.py")

INTRO = """# Polymarket wallets: triage, then full raw history

1. **Triage** (~15 min): a cheap pass over every board wallet. Lifetime fill count, profile stats, a
   1,000-fill maker sample and every finished position give edge, win rate, maker share, both-sides share
   and a politics split. Obvious market makers get flagged.
2. **Full history** only for wallets that are not market makers, smallest first. Every position and every
   fill since their first trade, each fill tagged maker/taker.

Both stream live into one Google Sheet (tabs `triage`, `wallets`, `progress`).

**Run:** Runtime → Run all. Approve the Google Drive and Google Sheets prompts.

**Colab does not keep itself alive.** Free Colab stops after about 90 min without interaction and after
about 12 h in total. Keep this tab open. If it disconnects, do Runtime → Run all again: finished wallets
are skipped and downloads resume at the exact page.

If a cell errors, copy the output of the **Probe** cell back to Claude."""

CONFIG = """CATEGORY = "politics"   # leaderboard category: politics, finance, economics, crypto, sports, ...
TOP = 1000              # wallets per board; PnL board + volume board are merged
WORKERS = 8             # wallets downloaded in parallel (full-history step)
LIVE_SHEET = True       # stream rows into a Google Sheet
USE_DRIVE = True        # False: data stays on this Colab machine only and is LOST on disconnect
SHEET_TITLE = f"Polymarket wallets - {CATEGORY}"

import os, sys, shutil, importlib
from pathlib import Path
data_root = "/content/pm_data"
if USE_DRIVE:
    # "mount failed" usually means the Drive permission box was left unticked in the popup:
    # Runtime > Disconnect and delete runtime, Run all again, and tick every checkbox.
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except ValueError:
        drive.mount("/content/drive", force_remount=True)
    data_root = "/content/drive/MyDrive/polymarket_wallets"
os.environ["PM_DATA_DIR"] = f"{data_root}/{CATEGORY}"
os.makedirs("/content/pmv", exist_ok=True)
os.makedirs(os.environ["PM_DATA_DIR"], exist_ok=True)
%cd /content/pmv
BOARD = f"{os.environ['PM_DATA_DIR']}/leaderboard_{CATEGORY}_all.json"
print("data dir:", os.environ["PM_DATA_DIR"])

gc = None
if LIVE_SHEET:
    from google.colab import auth
    auth.authenticate_user()
    import gspread
    from google.auth import default
    gc = gspread.authorize(default()[0])"""

LOAD = """sys.path.insert(0, "/content/pmv")
import pm, fetch_leaderboard, markets, compute_stats, fetch_wallets, live_sheet, triage
for module in (pm, fetch_leaderboard, markets, compute_stats, fetch_wallets, live_sheet, triage):
    importlib.reload(module)"""

PROBE = """# Probe: one raw response from every endpoint the scripts use. Paste this output to Claude if anything breaks.
import json

def show(path, params, base=None):
    body = pm.get(path, params, base=base)
    print(f"== {path} {params}\\n{json.dumps(body, indent=1)[:1200]}\\n")
    return body

board = show("/v2/leaderboard", {"category": CATEGORY, "time_period": "all", "sort_by": "PNL", "limit": 2})
wallet = board["data"][0]["user_id"]
show("/v2/user-volume", {"user": wallet})
show("/v2/user-stats", {"user": wallet})
closed = show("/v2/positions", {"user": wallet, "status": "CLOSED", "limit": 1})
show("/v2/positions", {"user": wallet, "status": "REDEEMABLE_LOST", "include_archived": "true", "limit": 1})
show("/v2/trades", {"user": wallet, "taker_only": "false", "start": 1, "limit": 2})
if closed.get("data"):
    show("/markets", {"condition_ids": [closed["data"][0]["condition_id"]], "closed": "true", "include_tag": "true"},
         base=pm.GAMMA_URL)"""

LEADERBOARD = """# Fetched once, then reused, so a resumed run keeps the same wallet list.
if not os.path.exists(BOARD):
    fetch_leaderboard.fetch(CATEGORY, "all", TOP)
print(len(pm.read_json(Path(BOARD))["wallets"]), "wallets on the board")
wallets_dir = pm.DATA_DIR / "wallets"
print(len(list(wallets_dir.iterdir())) if wallets_dir.exists() else 0, "wallets already downloaded in", pm.DATA_DIR)"""

TRIAGE = """# Cheap pass over every wallet; rows appear live in the sheet's "triage" tab. Resumable.
import pandas as pd
tsheet = live_sheet.LiveSheet(gc, SHEET_TITLE, "triage", triage.COLUMNS) if LIVE_SHEET else None
triage.run(BOARD, limit=5, sheet=tsheet)  # first 5 wallets: surfaces any API mismatch within seconds
smoke = pd.read_csv(pm.DATA_DIR / "triage_summary.csv")
if smoke.empty:
    raise RuntimeError("all 5 smoke-test wallets failed: paste the FAIL lines above to Claude")
display(smoke.T)
triage.run(BOARD, workers=12, sheet=tsheet)"""

TRIAGE_SUMMARY = """t = pd.read_csv(pm.DATA_DIR / "triage_summary.csv")
print(len(t), "wallets triaged;", int(t["likely_market_maker"].sum()), "flagged as likely market makers")
print(f"fills held by market makers: {t.loc[t.likely_market_maker, 'lifetime_fills'].sum():,.0f} "
      f"of {t['lifetime_fills'].sum():,.0f}")
cols = ["user_name", "likely_market_maker", "lifetime_fills", "maker_share_sample", "both_sides_share", "pnl_margin",
        "resolved_markets", "win_rate", "edge_per_bet", "edge_t_stat", "politics_share", "politics_edge_per_bet"]
display(t[t["enough_sample"]].sort_values("edge_t_stat", ascending=False)[cols].head(15).round(3))
display(t[t["likely_market_maker"]].sort_values("lifetime_fills", ascending=False)[cols].head(15).round(3))
queue = triage.deep_queue(BOARD)"""

RECOMPUTE = """# Recompute stats for wallets already fully downloaded (their first stats had the outcome bug).
compute_stats.recompute(BOARD)"""

DEEP = """# Full raw history for the non-market-maker queue, smallest first. Stop any time; re-run to resume.
queue = triage.deep_queue(BOARD)
wsheet = live_sheet.LiveSheet(gc, SHEET_TITLE, "wallets", compute_stats.COLUMNS) if LIVE_SHEET else None
fetch_wallets.run(BOARD, wallets=queue, workers=WORKERS, sheet=wsheet)"""

DOWNLOAD = """# Small results zip (triage + stats + leaderboard + markets) downloads to your PC.
# Raw histories stay in Drive: MyDrive/polymarket_wallets/<category>/wallets
from google.colab import files
stage = Path("/content/results_stage")
shutil.rmtree(stage, ignore_errors=True)
shutil.copytree(pm.DATA_DIR, stage, ignore=shutil.ignore_patterns("wallets", "*.positions.jsonl.gz"))
files.download(shutil.make_archive("/content/polymarket_results", "zip", stage))"""


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def main():
    cells = [markdown(INTRO), markdown("## 1. Config, Drive, Sheets auth"), code(CONFIG),
             markdown("## 2. Write the scripts")]
    cells += [code(f"%%writefile /content/pmv/{name}\n" + (HERE / name).read_text()) for name in SCRIPTS]
    cells += [
        code(LOAD),
        markdown("## 3. Probe the API"), code(PROBE),
        markdown("## 4. Leaderboard"), code(LEADERBOARD),
        markdown("## 5. Triage every wallet (cheap)"), code(TRIAGE),
        markdown("## 6. Triage summary + deep-download queue"), code(TRIAGE_SUMMARY),
        markdown("## 7. Fix stats of wallets already downloaded"), code(RECOMPUTE),
        markdown("## 8. Full raw history for non-market-makers"), code(DEEP),
        markdown("## 9. Download results"), code(DOWNLOAD),
    ]
    notebook = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3",
                "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    out = HERE / "polymarket_wallets_colab.ipynb"
    out.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
