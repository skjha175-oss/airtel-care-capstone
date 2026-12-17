"""Part E3: input guard and rate limiter for the care assistant.

guard(text) returns the first matching decision, in this order: empty, too_long, blocked_keyword, repeated_chars, else allow.
Run:  python guards.py   (writes outputs/guard_results.csv and outputs/rate_limit_results.csv)
"""
import os

import pandas as pd

MAX_CHARS = 300
BLOCKED = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
REPEAT = 8                                   # the same character this many times in a row


def has_repeated_chars(text, n=REPEAT):
    run = 1
    for prev, cur in zip(text, text[1:]):
        run = run + 1 if cur == prev else 1
        if run >= n:
            return True
    return False


def guard(text):
    if not text.strip():                                     # nothing left after trimming
        return "empty"
    if len(text) > MAX_CHARS:                                # counted as typed, not trimmed
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED):             # whole phrases, so the single word "ignore" is allowed
        return "blocked_keyword"
    if has_repeated_chars(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls have a timestamp in the half-open interval
    (t - window_seconds, t]. A denied call is not counted."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window = max_calls, window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        recent = sum(1 for s in self.allowed_times if timestamp - self.window < s <= timestamp)
        if recent < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = [{"test_id": t.test_id, "expected": t.expected, "got": guard(t.text), "pass": guard(t.text) == t.expected}
            for t in tests.itertuples()]
    pd.DataFrame(rows).to_csv("outputs/guard_results.csv", index=False, lineterminator="\n")

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(stamps)]).to_csv(
        "outputs/rate_limit_results.csv", index=False, lineterminator="\n")
    print(open("outputs/guard_results.csv").read())
    print(open("outputs/rate_limit_results.csv").read())


if __name__ == "__main__":
    main()
