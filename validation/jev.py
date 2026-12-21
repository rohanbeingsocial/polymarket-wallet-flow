"""Minimal TypeSafe (Jev) client: one POST, typed questions in, typed answers out.

The API key comes from the TYPESAFE_API_KEY environment variable and is never written
to disk. Docs: https://docs.typesafe.ai/api
"""
import json
import os
import time
import urllib.error
import urllib.request

ENDPOINT = os.environ.get("TYPESAFE_ENDPOINT", "https://api.typesafe.ai/v1/systemone")
MODEL = "jev-latest"
MAX_ATTEMPTS = 5


class JevError(Exception):
    pass


def ask(state, questions, model=MODEL, timeout=60):
    """POST state + questions; return {"answers": {...}, "usage": {...}}."""
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise JevError("TYPESAFE_API_KEY is not set")
    body = json.dumps({"state": state, "model": model, "questions": questions}).encode()
    request = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:300]
            if (err.code == 429 or err.code >= 500) and attempt < MAX_ATTEMPTS:
                time.sleep(float(err.headers.get("Retry-After") or 2 ** attempt))
                continue
            raise JevError(f"HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if attempt == MAX_ATTEMPTS:
                raise JevError(f"network error: {err}") from err
            time.sleep(2 ** attempt)
    raise JevError("gave up after retries")


def choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def noul(instructions, true_means=None, false_means=None):
    question = {"type": "noul", "instructions": instructions}
    if true_means or false_means:
        question["criteria"] = {"true": true_means, "false": false_means}
    return question


def score(instructions, levels):
    return {"type": "score", "instructions": instructions, "criteria": levels}
