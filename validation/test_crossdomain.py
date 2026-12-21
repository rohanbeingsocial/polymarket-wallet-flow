"""Offline test of fetch_crossdomain against test_offline's fake Data API + Gamma server:
skip of big wallets, stop mid-walk and resume, exact maker/taker tagging, pack() output.

Run: python test_crossdomain.py
"""
import os
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import test_offline as fake

server = ThreadingHTTPServer(("127.0.0.1", 0), fake.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["PM_DATA_API"] = os.environ["PM_GAMMA_API"] = f"http://127.0.0.1:{server.server_port}"

import pm  # noqa: E402  (after the env vars, which pm reads at import)

pm.BASE_URL = pm.GAMMA_URL = os.environ["PM_DATA_API"]
import fetch_crossdomain as xd  # noqa: E402
import fetch_wallets  # noqa: E402


def main():
    import pyarrow.parquet as pq

    tmp = Path(tempfile.mkdtemp())
    pm.DATA_DIR = tmp
    xd.MAX_FILLS = 2500  # 0xddd (3000 lifetime fills) is skipped as "big"
    wallets = ["0xaaa", "0xbbb", "0xccc", "0xddd", "0xeee"]

    # Run 1: stop once 0xaaa is a few pages into its fills walk.
    pages = {"n": 0}
    original_page = fetch_wallets.Progress.page

    def page_then_stop(self, wallet, walk, walk_rows, new_rows):
        original_page(self, wallet, walk, walk_rows, new_rows)
        if wallet == "0xaaa" and walk == "fills":
            pages["n"] += 1
            if pages["n"] >= 5:
                fetch_wallets.STOP.set()
    fetch_wallets.Progress.page = page_then_stop
    try:
        xd.run(wallets, workers=2, tick_s=0.2)
    except Exception:
        pass
    fetch_wallets.Progress.page = original_page
    assert not (xd.wallet_dir("0xaaa") / "done.json").exists(), "0xaaa should be mid-walk after the stop"

    # Run 2: resumes and finishes everything.
    xd.run(wallets, workers=2, tick_s=0.2)
    for w in wallets:
        info = pm.read_json(xd.wallet_dir(w) / "done.json")
        if w == "0xddd":
            assert info["status"] == "skipped_big" and not (xd.wallet_dir(w) / "fills.jsonl.gz").exists(), info
            continue
        assert info["status"] == "done", info
        got = list(pm.read_jsonl_gz(xd.wallet_dir(w) / "fills.jsonl.gz"))
        expected = fake.fake_fills(w)
        assert len(got) == len(expected), (w, len(got), len(expected))
        by_ts = {f["timestamp"]: f for f in expected}
        wrong = sum(g["maker"] != (not fake.is_taker(w, by_ts[g["timestamp"]])) for g in got)
        assert wrong == 0, f"{w}: {wrong} fills tagged maker/taker wrongly"
        assert not got or set(got[0]) == set(xd.FIELDS) | {"maker", "h"}, got[0].keys()
        print(f"{w}: {len(got)} fills, maker share {sum(g['maker'] for g in got) / max(len(got), 1):.2f}, tags exact")

    out = xd.pack(wallets)
    fills = pq.read_table(sorted(out.glob("fills_*.parquet"))).to_pandas()
    expected_rows = sum(len(fake.fake_fills(w)) for w in wallets if w != "0xddd")
    assert len(fills) == expected_rows, (len(fills), expected_rows)
    mk = pq.read_table(out / "markets.parquet").to_pandas()
    st = pq.read_table(out / "wallets.parquet").to_pandas()
    assert set(st.status) == {"done", "skipped_big"}
    known = mk[mk.known]
    assert len(known) == 45 and set(known.tags) == {'["politics"]', '["sports"]'}, known.tags.unique()
    assert known[known.closed].payouts.iloc[0] == "[1.0, 0.0]"
    print(f"pack: {len(fills):,} fill rows, {len(mk)} markets ({len(known)} known), statuses {dict(st.status.value_counts())}")
    print("ALL OK")


if __name__ == "__main__":
    main()
    server.shutdown()
