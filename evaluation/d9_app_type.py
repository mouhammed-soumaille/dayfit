"""D9 follow-up, computed AFTER the run (descriptive only, not a pre-registered result).

Question: how often does the app as shipped (54,178-item app catalogue, group bonus) return the photo's
exact article type? The D9 run saved the app's top-5 types for every photo in results/d9_app.csv, so this
only reads that file; no model is run.

Same photos as primary result (2): the 65 photos whose eval_type is one of the 14 evaluation types.
Score for one photo = share of its 5 results with the same article type. 95% CI from evaluation/stats.py.

    python -m evaluation.d9_app_type
"""
import csv

import numpy as np

from evaluation.stats import bootstrap_ci

FINGER_PHOTO = "IMG_4237.HEIC"   # the accidental non-garment photo (Finding 46 correction)


def score(rows):
    values = [np.mean([t == r["eval_type"] for t in r["result_types"].split("|")]) for r in rows]
    low, high = bootstrap_ci(values)
    return len(values), float(np.mean(values)), low, high


def main():
    with open("results/d9_app.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["eval_type"]]
    n, mean, low, high = score(rows)
    print(f"app type P@5, as run:         {mean:.3f} [{low:.3f}, {high:.3f}]  n = {n}")
    rows = [r for r in rows if r["file"].upper() != FINGER_PHOTO]
    n, mean, low, high = score(rows)
    print(f"app type P@5, without finger: {mean:.3f} [{low:.3f}, {high:.3f}]  n = {n}")


if __name__ == "__main__":
    main()
