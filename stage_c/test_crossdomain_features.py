"""Check crossdomain_features.build on the fake-server pack from validation/test_crossdomain.py.

Run from validation/ (it imports the fake server): python ../stage_c/test_crossdomain_features.py
"""
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "stage_c"))
import test_crossdomain  # noqa: E402  (starts the fake server)

test_crossdomain.main()
import pm  # noqa: E402
import crossdomain_features as X  # noqa: E402

pack = pm.DATA_DIR / "xd_pack"
# fake fills: c0..c44, c0..c39 resolved YES at 2026-01-01; even ids tagged politics, odd sports.
finance = {"c1", "c3"}  # pretend two markets are Stage A finance markets
mk = X.market_table(pack / "markets.parquet", finance)
mk["yes_label"] = "Yes"  # the fake Gamma has no outcome labels; real Gamma does
print(mk.cat.value_counts().to_dict())
# a YES exists only on a real Yes / No market, never on "Team A" / "Team B"
assert X.is_yes_no(["Yes", "No"]) and X.is_yes_no(["yes", "no"]) and not X.is_yes_no(["Lakers", "Celtics"])
assert not X.is_yes_no(["No", "Yes"]) and not X.is_yes_no(None)
wmap = pd.DataFrame({"wallet": ["0xaaa", "0xbbb", "0xeee"], "wallet_id": [1, 2, 3]})
con = duckdb.connect()
cut = [date(2023, 11, 20), date(2025, 1, 6), date(2026, 3, 2)]
f = X.build(con, (pack / "fills_*.parquet").as_posix(), mk, wmap, cut)
print(f[["T", "wallet_id", "xd_fills_90d", "xd_usd_90d", "xd_share_politics_90d", "xd_share_sports_90d",
         "xd_share_finance_90d", "xd_share_unknown_90d", "xd_yes_share", "xd_maker_share",
         "xd_days_since_last_fill"]].round(3).to_string())
assert list(f.columns) == ["T", "wallet_id"] + X.XD_FEATURES, list(f.columns)
assert not {"xd_resolved_markets", "xd_win_rate", "xd_edge_per_bet"} & set(f.columns)  # no unverified results

# Hand checks against the fake data: fills start at ts 1,700,000,000 (2023-11-14 22:13 UTC), one per minute.
raw = pd.read_parquet(sorted(pack.glob("fills_*.parquet")))
a = raw[raw.wallet == "0xaaa"]
t0 = pd.Timestamp("2023-11-20")
days = pd.to_datetime(a.timestamp, unit="s").dt.normalize()
exp_n = int((days < t0).sum())
got = f[(f["T"] == t0) & (f.wallet_id == 1)]
assert got.empty or int(got.xd_fills_90d.iloc[0]) == exp_n, (got.xd_fills_90d.tolist(), exp_n)
shares = f[[c for c in X.XD_FEATURES if c.startswith("xd_share_")]]
ok = f.xd_usd_90d > 0
assert ((shares[ok].sum(axis=1) - 1).abs() < 1e-9).all(), shares[ok].sum(axis=1)  # six categories cover all $
# a market Gamma does not return falls in "unknown", not "other"; a finance market stays finance
raw_mk = pd.read_parquet(pack / "markets.parquet")
raw_mk.loc[raw_mk.condition_id.isin(["c2", "c3"]), "known"] = False
tmp = pack / "markets_unknown_test.parquet"
raw_mk.to_parquet(tmp, index=False)
cats = X.market_table(tmp, finance).set_index("condition_id").cat
tmp.unlink()
assert cats["c2"] == "unknown" and cats["c3"] == "finance" and cats["c4"] != "unknown", cats.head().to_dict()
print("hand checks OK: 90d fill count matches raw, category shares sum to 1, no results features, Yes/No-only YES share")
