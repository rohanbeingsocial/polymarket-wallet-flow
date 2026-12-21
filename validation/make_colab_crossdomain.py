"""Build crossdomain_colab.ipynb: every tracked wallet's trades in ALL Polymarket categories, for
Stage C's cross-market wallet features (stage_c/reports/phase2_prereg.md SS8).

Polymarket is ISP-blocked from India, so the download runs on Colab. The notebook embeds the .py
files and the wallet list (crossdomain_wallets.json) via %%writefile; re-run this after editing any
of them so the notebook never drifts from the code.

Usage: python make_colab_crossdomain.py
"""
import json
from pathlib import Path

from make_colab import code, markdown

HERE = Path(__file__).parent
SCRIPTS = ("pm.py", "markets.py", "compute_stats.py", "fetch_wallets.py", "fetch_crossdomain.py")
WALLETS = HERE / "crossdomain_wallets.json"

INTRO = """# Polymarket wallets: every trade in every category

Downloads every trade (sports, politics, crypto, finance, everything) for the wallets in
`crossdomain_wallets.json`: the heaviest finance traders first, then the rest of the tracked 22,738.
The trades feed per-wallet "mentality" features for the Stage C models.

**Run:** Runtime → Run all. Approve the Google Drive prompt (tick every checkbox).

- Step 5 is the long one (a few hours). It prints a progress line every minute.
- **Keep this tab open.** Free Colab stops after ~90 min without interaction and ~12 h in total.
- If it disconnects: Runtime → Run all again. Finished wallets are skipped, and a half-downloaded
  wallet resumes at the exact page.
- Wallets with more than 200,000 lifetime trades (bots, market makers) are skipped on purpose.

**When step 6 finishes:** download the folder `MyDrive/polymarket_wallets/crossdomain/xd_pack` from
Google Drive (right-click → Download) and put its files in
`Project1/stage_c/data/crossdomain/` on the PC.

If a cell errors, copy its output (and the **Probe** cell's output) back to Claude."""

CONFIG = """WORKERS = 8        # wallets downloaded in parallel
USE_DRIVE = True   # False: data stays on this Colab machine only and is LOST on disconnect

import os, sys, json, importlib
from pathlib import Path
data_root = "/content/pm_data"
if USE_DRIVE:
    # "mount failed" usually means a Drive permission box was left unticked:
    # Runtime > Disconnect and delete runtime, Run all again, and tick every checkbox.
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except ValueError:
        drive.mount("/content/drive", force_remount=True)
    data_root = "/content/drive/MyDrive/polymarket_wallets"
os.environ["PM_DATA_DIR"] = f"{data_root}/crossdomain"
os.makedirs("/content/pmv", exist_ok=True)
os.makedirs(os.environ["PM_DATA_DIR"], exist_ok=True)
%cd /content/pmv
print("data dir:", os.environ["PM_DATA_DIR"])"""

LOAD = """sys.path.insert(0, "/content/pmv")
import pm, markets, compute_stats, fetch_wallets, fetch_crossdomain
for module in (pm, markets, compute_stats, fetch_wallets, fetch_crossdomain):
    importlib.reload(module)
markets.PARALLEL = 6  # Gamma lookups; every request still goes through the 20/s gate in markets.py
WALLETS = json.load(open("/content/pmv/crossdomain_wallets.json"))
done = sum((fetch_crossdomain.wallet_dir(w) / "done.json").exists() for w in WALLETS)
print(f"{len(WALLETS):,} wallets in the list, {done:,} already finished in {pm.DATA_DIR}")"""

PROBE = """# Probe: one raw response from every endpoint used. Paste this output to Claude if anything breaks.
def show(path, params, base=None):
    body = pm.get(path, params, base=base)
    print(f"== {path} {params}\\n{json.dumps(body, indent=1)[:1200]}\\n")
    return body

w = WALLETS[-1]
show("/v2/user-volume", {"user": w})
t = show("/v2/trades", {"user": w, "taker_only": "false", "start": 1, "limit": 2})
rows = t.get("data") or []
if rows:
    for closed in ("true", "false"):
        m = pm.get("/markets", {"condition_ids": [rows[0]["condition_id"]], "closed": closed, "include_tag": "true"},
                   base=pm.GAMMA_URL)
        m = m if isinstance(m, list) else m.get("data") or []
        if m:
            break
    if m:
        print("Gamma fields used:", {k: m[0].get(k) for k in ("conditionId", "category", "closed", "closedTime", "outcomes", "outcomePrices")})
        print("tags:", [t.get("slug") for t in m[0].get("tags") or []])"""

SMOKE = """# Smoke test on the 3 lightest wallets: surfaces any API mismatch within seconds.
fetch_crossdomain.run(WALLETS[-3:], workers=3, tick_s=10)
for w in WALLETS[-3:]:
    print(pm.read_json(fetch_crossdomain.wallet_dir(w) / "done.json"))"""

RUN = """# The long step. Stop any time (Runtime > Interrupt); re-run this cell to resume.
fetch_crossdomain.run(WALLETS, workers=WORKERS)"""

PACK = """# Pack everything into a few parquet files and look up every market on Gamma (category, tags,
# outcomes, results). Re-run is safe. Then download the xd_pack folder from Google Drive.
out = fetch_crossdomain.pack(WALLETS)
total = sum(f.stat().st_size for f in out.iterdir())
print(f"xd_pack: {total / 1e6:,.0f} MB in {len(list(out.iterdir()))} files -> Google Drive: "
      f"MyDrive/polymarket_wallets/crossdomain/xd_pack")"""


def main():
    wallets = json.loads(WALLETS.read_text())
    cells = [markdown(INTRO), markdown("## 1. Config and Drive"), code(CONFIG),
             markdown("## 2. Write the scripts and the wallet list")]
    cells += [code(f"%%writefile /content/pmv/{name}\n" + (HERE / name).read_text()) for name in SCRIPTS]
    cells.append(code("%%writefile /content/pmv/crossdomain_wallets.json\n" + json.dumps(wallets)))
    cells += [
        code(LOAD),
        markdown("## 3. Probe the API"), code(PROBE),
        markdown("## 4. Smoke test (3 wallets)"), code(SMOKE),
        markdown("## 5. Download every wallet (a few hours)"), code(RUN),
        markdown("## 6. Pack for download"), code(PACK),
    ]
    notebook = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3",
                "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    out = HERE / "crossdomain_colab.ipynb"
    out.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {out} ({len(wallets):,} wallets, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
