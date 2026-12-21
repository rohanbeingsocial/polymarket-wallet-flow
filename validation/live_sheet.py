"""Live Google Sheet mirror of a run: one tab of result rows (e.g. "triage" or "wallets")
plus a shared "progress" tab (counts and the wallets being processed right now).

All runs of one category share one spreadsheet (its key is saved in <data>/live_sheet.json).
The sheet is secondary to the files on Drive: a failed write is printed and retried on
the next flush, never allowed to stop the run. Writes are throttled because the Sheets
API allows about 60 writes/minute per user.

Colab:
    from google.colab import auth; auth.authenticate_user()
    import gspread; from google.auth import default
    sheet = LiveSheet(gspread.authorize(default()[0]), "Polymarket wallets", "triage", triage.COLUMNS)
"""
import time

import pm

PROGRESS_ROWS = 60  # fixed block, overwritten each flush so stale in-flight rows disappear


class LiveSheet:
    def __init__(self, gc, title, tab, columns, min_interval_s=25):  # Sheets allows ~60 writes/min
        self.columns, self.min_interval_s = tuple(columns), min_interval_s
        self.buffer, self.last_flush = [], 0.0
        meta_path = pm.DATA_DIR / "live_sheet.json"
        self.sh = None
        if meta_path.exists():  # reuse the same spreadsheet across runs
            try:
                self.sh = gc.open_by_key(pm.read_json(meta_path)["key"])
            except Exception as err:  # deleted or no access: make a fresh one
                print(f"previous sheet unavailable ({err!r}); creating a new one")
        if self.sh is None:
            self.sh = gc.create(title)
            self.sh.sheet1.update_title(tab)
            pm.write_json(meta_path, {"key": self.sh.id, "url": self.sh.url})
        existing = {ws.title for ws in self.sh.worksheets()}
        if tab not in existing:
            self.sh.add_worksheet(title=tab, rows=2, cols=len(self.columns))
        if "progress" not in existing:
            self.sh.add_worksheet(title="progress", rows=PROGRESS_ROWS, cols=3)
        self.rows_tab = self.sh.worksheet(tab)
        self.progress = self.sh.worksheet("progress")
        print(f"LIVE SHEET ({tab} tab): {self.sh.url}", flush=True)

    def reset_rows(self, rows):
        """Replace the tab with the header plus rows (used at the start of each run)."""
        self.rows_tab.clear()
        # +2 keeps one blank row below the header: Sheets refuses to freeze every row of a sheet
        self.rows_tab.resize(rows=len(rows) + 2, cols=len(self.columns))
        self.rows_tab.update(values=[list(self.columns)] + rows, range_name="A1")
        self.rows_tab.freeze(rows=1)

    def add_rows(self, rows):
        self.buffer.extend(rows)

    def flush(self, progress_lines, force=False):
        if not force and time.time() - self.last_flush < self.min_interval_s:
            return
        self.last_flush = time.time()
        try:
            if self.buffer:
                self.rows_tab.append_rows(self.buffer, value_input_option="RAW")
                self.buffer = []
            lines = [(line + ["", "", ""])[:3] for line in progress_lines[:PROGRESS_ROWS]]
            lines += [["", "", ""]] * (PROGRESS_ROWS - len(lines))
            self.progress.update(values=lines, range_name="A1")
        except Exception as err:  # quota or network hiccup: keep the buffer, try again next flush
            print(f"sheet write failed, will retry: {err!r}", flush=True)
