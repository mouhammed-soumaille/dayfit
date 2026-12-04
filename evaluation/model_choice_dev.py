"""Finding 51: does the model choice depend on the test photos? Recomputed from saved per-photo files.

The model (finetuned_random) was chosen on all 981 LookBench photos (Finding 7) before the dev/test split
existed. This replays Finding 7's rule on the 500 DEV photos only: one 14 ms model that beats the pretrained
model on both exact-item-first (R@1) and same-type P@5, and ties the two 28 ms ensembles.
Shop items only (dedup protocol), paired cluster bootstrap (evaluation/cluster_bootstrap.py, 2,000 resamples,
seed 0), difference = finetuned_random minus the other model, in points.

Inputs (all in git):
    data/lookbench/real_streetlook/split.csv
    results/perquery/<model>_lookbench_real_streetlook_image_dedup.csv   (columns hit1 and p5)

It reads files only and writes nothing. Each dev difference is checked against the number written in
report/results_log.md (Finding 51), which is rounded to 0.1 point.

Run from the repo root:
    python -m evaluation.model_choice_dev
"""
import pandas as pd

from evaluation.cluster_bootstrap import cluster_bootstrap

SPLIT = "data/lookbench/real_streetlook/split.csv"
FILE = "results/perquery/{}_lookbench_real_streetlook_image_dedup.csv"
CHOSEN = "finetuned_random"
# Finding 51, dev half: (other model, metric) -> written difference in points
WRITTEN = {("fashion_siglip", "hit1"): 4.4, ("fashion_siglip", "p5"): 2.3,
           ("finetuned", "hit1"): -0.2, ("finetuned", "p5"): 3.3,
           ("ensemble_mv", "hit1"): 2.4, ("ensemble_mv", "p5"): 1.5,
           ("ensemble_ft_mv", "hit1"): -1.2, ("ensemble_ft_mv", "p5"): 2.0}
TOLERANCE = 0.05 + 1e-9      # points: the log rounds to 0.1 point


def main():
    split = pd.read_csv(SPLIT)
    chosen = pd.read_csv(FILE.format(CHOSEN)).set_index("query_id")
    problems = 0
    for side in ["dev", "test"]:
        part = split[split["side"] == side]
        ids, clusters = part["query_id"], part["cluster"].to_numpy()
        print(f"\n{side} half ({len(part)} photos): {CHOSEN} minus ...")
        for other in ["fashion_siglip", "finetuned", "ensemble_mv", "ensemble_ft_mv"]:
            values = pd.read_csv(FILE.format(other)).set_index("query_id")
            for metric in ["hit1", "p5"]:
                diff, low, high, p = cluster_bootstrap(chosen.loc[ids, metric], values.loc[ids, metric], clusters)
                line = (f"  {other:15s} {metric:4s} {100 * diff:+5.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
                        f"  p = {p:.3f}")
                if side == "dev":
                    ok = abs(100 * diff - WRITTEN[(other, metric)]) <= TOLERANCE
                    problems += not ok
                    line += f"   log {WRITTEN[(other, metric)]:+.1f}  {'OK' if ok else 'MISMATCH'}"
                print(line)
    print("\nRule on dev: better than the pretrained model on both metrics, tied with both ensembles on R@1.")
    print(f"{problems} mismatch(es)")


if __name__ == "__main__":
    main()
