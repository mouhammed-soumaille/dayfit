"""Recovery check: the search service stops while the page is open, then comes back (recorded, Dec 1).

Until now this was "checked by hand" with no record. This script does the same steps against a running API
and writes what it observed to results/recovery_check.csv. It sends requests the way the page does
(serving/ui.py: requests.post to /search, timeout 60 s); when that raises requests.RequestException, the page
shows "The search service is not reachable right now ... search again" and keeps the photo on screen.

Steps (you stop and start the API yourself when asked):
  1. API running: a search succeeds; its top 5 is the reference.
  2. API stopped: a search raises requests.RequestException (so the page shows its message, not a crash).
  3. API started again: /health answers within 120 s, and the same photo gives the same top 5 as in step 1.

Run from the repo root, with the API running in another terminal (any catalogue):
    python -m serving.recovery_check --photo <a photo of a garment>
"""
import argparse
import time
from datetime import datetime

import pandas as pd
import requests

API = "http://localhost:8000"
OUT = "results/recovery_check.csv"


def top5(body):
    r = requests.post(f"{API}/search", data=body, timeout=60)
    r.raise_for_status()
    return [x["item_id"] for x in r.json()["results"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    args = parser.parse_args()
    body = open(args.photo, "rb").read()
    rows = []

    def record(step, expected, observed, ok):
        rows.append(dict(time=datetime.now().isoformat(timespec="seconds"), step=step, expected=expected,
                         observed=observed, ok=ok))
        print(f"  {step}: {observed}  {'OK' if ok else 'FAILED'}")

    health = requests.get(f"{API}/health", timeout=10).json()
    reference = top5(body)
    record("1 running", "search succeeds", f"top 5 {reference} ({health['catalogue']}, "
           f"{health['catalogue_items']} items)", len(reference) == 5)

    input("\nStop the API now (Ctrl+C in its terminal), then press Enter here... ")
    try:
        top5(body)
        record("2 stopped", "requests.RequestException (page shows its message)", "the search still answered",
               False)
    except requests.RequestException as error:
        record("2 stopped", "requests.RequestException (page shows its message)",
               f"{type(error).__name__}", True)

    input("\nStart the API again in its terminal, then press Enter here... ")
    start, up = time.time(), False
    while time.time() - start < 120:
        try:
            up = requests.get(f"{API}/health", timeout=5).status_code == 200
        except requests.RequestException:
            pass
        if up:
            break
        time.sleep(2)
    again = top5(body) if up else []
    record("3 restarted", "health within 120 s, same top 5 as step 1",
           f"health after {time.time() - start:.0f} s; top 5 {again}", up and again == reference)

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} steps as expected; saved {OUT}")


if __name__ == "__main__":
    main()
