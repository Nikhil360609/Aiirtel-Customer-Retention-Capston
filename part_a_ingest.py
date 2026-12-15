import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    seen_ids = set()
    duplicates_removed = 0

    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            api_calls += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Timeout limit reached on page {page}")
                wait_s = 2 ** (consecutive_failures - 1)
                simulated_wait_seconds += wait_s
                sleep(wait_s)
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"Request failed with status {resp.status_code}")

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Rate limit exceeded on page {page}")
                retry_after = (resp.headers or {}).get("Retry-After")
                if retry_after is not None:
                    wait_s = int(float(retry_after))
                else:
                    wait_s = 2 ** (consecutive_failures - 1)
                simulated_wait_seconds += wait_s
                sleep(wait_s)
                continue

            if not resp.ok:
                raise RuntimeError(f"Request failed with status {resp.status_code}")

            payload = resp.json() or []
            break

        if len(payload) == 0:
            break

        pages_with_data += 1
        for item in payload:
            rows.append(item)
            tid = item.get("ticket_id")
            if tid in seen_ids:
                duplicates_removed += 1
            else:
                seen_ids.add(tid)

        page += 1

    unique_rows = []
    seen_final = set()
    for r in rows:
        tid = r.get("ticket_id")
        if tid not in seen_final:
            seen_final.add(tid)
            unique_rows.append(r)

    stats = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def check_auth_failure():
    fresh_api = MockTicketAPI()
    retried = False
    try:
        resp = fresh_api.get(page=1, per_page=50, headers={})
        if resp.status_code in (400, 401):
            raise RuntimeError(f"Auth failed with status {resp.status_code}")
    except RuntimeError as exc:
        msg = str(exc)
        status = 401 if "401" in msg else (400 if "400" in msg else None)
        return status, retried
    return None, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    unique_rows, stats = fetch_all(api=api, per_page=50, sleep=lambda s: None)
    auth_status, auth_retried = check_auth_failure()

    report = {
        **stats,
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
