"""Part A, Task 2: ingest the tickets from a paginated, rate-limited service.

fetch_all(api, per_page=50, sleep=time.sleep) returns (rows, stats).
Every wait goes through the injected `sleep` function; the batch run passes `lambda s: None`
so nothing really sleeps, and `stats["waits"]` records every wait.

Run:  python part_a_ingest.py        (writes outputs/ingest_report.json)
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


class HTTPFailure(RuntimeError):
    """A response we must not retry (400, 401, or an unexpected status)."""

    def __init__(self, status_code, message):
        super().__init__("HTTP %s: %s" % (status_code, message))
        self.status_code = status_code


def build_headers():
    # The token is read from the environment and is never printed, logged or written to a file.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def _as_number(text):
    """Retry-After arrives as text such as '2'; keep whole seconds as int."""
    value = float(text)
    return int(value) if value == int(value) else value


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None, stats=None):
    """Fetch page 1, 2, 3, ... until the first empty page. Returns (rows, stats).

    429  -> wait Retry-After (exact key, the stand-in returns a plain dict) or 1, 2, 4, ... seconds, retry the same page
    Timeout -> wait 1, 2, 4, ... seconds, retry the same page
    5 consecutive failures on one page -> RuntimeError
    400 / 401 -> HTTPFailure (a RuntimeError with the status code in the message), no retry
    """
    if headers is None:
        headers = build_headers()
    if stats is None:
        stats = {}
    stats.update(api_calls=0, pages_with_data=0, rate_limited_429=0, timeouts=0, waits=[])
    rows = []
    page = 1
    failures = 0                       # consecutive failures on the current page

    def wait_and_retry(seconds):
        stats["waits"].append(seconds)
        sleep(seconds)

    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row (timeout)" % (page, failures))
            wait_and_retry(2 ** (failures - 1))
            continue

        code = resp.status_code
        if code in (400, 401):
            raise HTTPFailure(code, "request rejected, not retried")
        if code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row (HTTP 429)" % (page, failures))
            retry_after = resp.headers.get("Retry-After")        # exactly this key
            wait_and_retry(_as_number(retry_after) if retry_after is not None else 2 ** (failures - 1))
            continue
        if code >= 500:                                          # transient server error: back off like a timeout
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row (HTTP %d)" % (page, failures, code))
            wait_and_retry(2 ** (failures - 1))
            continue
        if code != 200:
            raise HTTPFailure(code, "unexpected status, not retried")

        failures = 0
        data = resp.json()
        if not data:                                             # the empty page counts as a call and ends the loop
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1

    stats["raw_rows_fetched"] = len(rows)
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return rows, stats


def dedupe_tickets(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen, unique = set(), []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    return unique


def auth_failure_probe():
    """Call a fresh MockTicketAPI once without the Authorization header, through our own error handling.
    Returns (status_seen, retried)."""
    stats = {}
    try:
        fetch_all(MockTicketAPI(), sleep=lambda s: None, headers={}, stats=stats)
    except HTTPFailure as err:
        return err.status_code, stats["api_calls"] > 1
    return None, False


def run_ingest():
    """The batch run used by the whole pipeline: returns (unique_rows, stats)."""
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    return dedupe_tickets(rows), stats


def main():
    unique, stats = run_ingest()
    status, retried = auth_failure_probe()
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": len(unique),
        "duplicates_removed": stats["raw_rows_fetched"] - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
