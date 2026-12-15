"""Part E3: input guard rails and a rate limiter.

Run from the repository root:  python guards.py
"""
import os

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
MAX_CHARS = 300
MAX_REPEAT = 8


def has_repeated_chars(text, limit=MAX_REPEAT):
    """True when any character is repeated `limit` or more times in a row."""
    run = 0
    previous = None
    for ch in text:
        run = run + 1 if ch == previous else 1
        previous = ch
        if run >= limit:
            return True
    return False


def guard(text):
    """Return the first matching decision: empty, too_long, blocked_keyword, repeated_chars, else allow."""
    if text is None or (isinstance(text, float) and text != text) or str(text).strip() == "":
        return "empty"  # None, NaN and whitespace-only input all count as empty
    text = str(text)
    if len(text) > MAX_CHARS:  # length as typed, before any trimming
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED):
        return "blocked_keyword"
    if has_repeated_chars(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls lie in the interval (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        recent = [t for t in self.allowed_times if timestamp - self.window_seconds < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)  # a denied call is not counted
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    results = [{"test_id": r["test_id"], "expected": r["expected"], "got": guard(r["text"]),
                "pass": guard(r["text"]) == r["expected"]} for _, r in tests.iterrows()]
    res = pd.DataFrame(results, columns=["test_id", "expected", "got", "pass"])
    res.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate = pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(stamps)])
    rate.to_csv("outputs/rate_limit_results.csv", index=False)

    print(res.to_string(index=False))
    print("\nguard: %d of %d passed" % (res["pass"].sum(), len(res)))
    print("rate limiter allowed:", rate.loc[rate["allowed"], "timestamp"].tolist())


if __name__ == "__main__":
    main()
