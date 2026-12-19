"""Bounded HTTP prediction workload for the team-approved application."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests

from test_integration import FEATURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Exact prediction endpoint approved by the team")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--requests-per-second", type=float, required=True)
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        parser.error("Specify an HTTP(S) endpoint without inline credentials")
    if not 1 <= args.workers <= 16 or not 1 <= args.seconds <= 900:
        parser.error("Use 1–16 workers and a duration of 1–900 seconds")
    if not 0 < args.requests_per_second <= 20:
        parser.error("Use a rate above zero and at most 20 requests per second")

    start = monotonic()
    deadline = start + args.seconds
    interval = 1 / args.requests_per_second
    next_slot = start
    lock = Lock()

    def worker():
        nonlocal next_slot
        records = []
        with requests.Session() as session:
            while True:
                with lock:
                    slot = max(next_slot, monotonic())
                    if slot >= deadline:
                        break
                    next_slot = slot + interval
                sleep(max(0, slot - monotonic()))
                before = monotonic()
                if before >= deadline:
                    break
                try:
                    response = session.post(args.url, json=FEATURES, timeout=5, allow_redirects=False)
                    status = str(response.status_code)
                    if status == "200":
                        payload = response.json()
                        if (
                            type(payload["prediction"]) is not int
                            or payload["prediction"] not in (0, 1)
                            or not 0 <= float(payload["failure_probability"]) <= 1
                        ):
                            status = "invalid_response"
                except requests.RequestException:
                    status = "transport_error"
                except (KeyError, TypeError, ValueError):
                    status = "invalid_response"
                records.append((status, 1000 * (monotonic() - before)))
        return records

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = [record for group in executor.map(lambda _: worker(), range(args.workers))
                   for record in group]
    elapsed = monotonic() - start
    counts = Counter(status for status, _ in results)
    times = sorted(ms for status, ms in results if status == "200")
    print(json.dumps({
        "configuration": vars(args), "wall_seconds": elapsed, "requests": len(results),
        "successes": counts["200"], "errors": len(results) - counts["200"],
        "status_counts": dict(counts), "successful_requests_per_second": counts["200"] / elapsed,
        "success_latency_p50_ms": times[(len(times) - 1) // 2] if times else None,
        "success_latency_p95_ms": times[((95 * len(times) + 99) // 100) - 1] if times else None,
    }, indent=2))


if __name__ == "__main__":
    main()
