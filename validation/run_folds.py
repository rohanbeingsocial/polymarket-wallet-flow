"""Rebuild point-in-time wallet states for every backtest fold (loads the market cache once)."""
import time
import pit, pm

FOLDS = ("2025-10-01", "2026-01-01", "2026-04-01", "2026-07-01")

t0 = time.time()
markets = pm.read_json(pm.DATA_DIR / "markets.json.gz")
print(f"markets loaded: {len(markets):,} in {time.time()-t0:.0f}s", flush=True)
for cutoff in FOLDS:
    t1 = time.time()
    pit.run(cutoff, workers=6, markets=markets)
    print(f"fold {cutoff} done in {(time.time()-t1)/60:.1f} min\n", flush=True)
print(f"ALL FOLDS DONE in {(time.time()-t0)/60:.1f} min")
