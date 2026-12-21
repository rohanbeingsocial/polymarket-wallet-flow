"""Tiny Polymarket Data API v2 client plus the file helpers the scripts share.

Throwaway validation code (event rule: real project code is written at the event).
Stdlib only so it runs anywhere with Python 3.10+.
"""
import gzip
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("PM_DATA_API", "https://data-api.polymarket.com").rstrip("/")
GAMMA_URL = os.environ.get("PM_GAMMA_API", "https://gamma-api.polymarket.com").rstrip("/")
# PM_DATA_DIR lets Colab point this at Google Drive so a disconnect loses nothing.
# Read as pm.DATA_DIR at call time (never copied at import) so it can be repointed.
DATA_DIR = Path(os.environ.get("PM_DATA_DIR") or Path(__file__).parent / "data")
MAX_ATTEMPTS = 8


class ApiError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def get(path, params=None, base=None):
    """GET (base or BASE_URL)+path, returning parsed JSON. Retries 429/5xx/network errors.

    List values become repeated params (Gamma's condition_ids=a&condition_ids=b).
    """
    query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
    url = f"{base or BASE_URL}{path}" + (f"?{query}" if query else "")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "pm-validation/0.2", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", "replace")[:300]
            if (err.code == 429 or err.code >= 500) and attempt < MAX_ATTEMPTS:
                # Cloudflare's rate-limit page carries no Retry-After, so back off hard by default.
                wait = float(err.headers.get("Retry-After") or min(2 ** attempt * 2, 90))
                time.sleep(wait + random.uniform(0, 1))  # jitter: workers must not retry in lockstep
                continue
            raise ApiError(f"HTTP {err.code} for {url}: {body}", err.code) from err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if attempt == MAX_ATTEMPTS:
                raise ApiError(f"network error for {url}: {err}") from err
            time.sleep(2 ** attempt)
    raise ApiError(f"gave up after {MAX_ATTEMPTS} attempts: {url}")


def pages(path, params, cursor=None):
    """Yield (rows, next_cursor) per page. Feeds need the same filters on every page."""
    while True:
        page = get(path, {**params, "cursor": cursor})
        cursor = (page.get("pagination") or {}).get("next_cursor")
        yield page.get("data") or [], cursor
        if not cursor:
            return


def walk(path, params, max_rows):
    """All rows of a cursor walk, up to max_rows. Returns (rows, truncated)."""
    rows = []
    for page_rows, cursor in pages(path, params):
        rows.extend(page_rows)
        if cursor and len(rows) >= max_rows:
            return rows[:max_rows], True
    return rows, False


def write_json(path, obj):
    """Write JSON, gzipped when the name ends in .gz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj).encode()
    path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def append_jsonl_gz(path, rows):
    """Append rows as one gzip member; concatenated members read back as one stream."""
    lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    with open(path, "ab") as fh:
        fh.write(gzip.compress(lines.encode()))


def read_jsonl_gz(path):
    if not path.exists():
        return
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)
