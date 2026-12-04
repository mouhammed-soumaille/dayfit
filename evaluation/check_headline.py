"""Recompute the headline results from the saved per-query files (no data, model or GPU needed).

Why: a reviewer should be able to check the main comparison without downloading the datasets or
running the model. Every number in the report's headline tables is a mean of one 0/1 (or 0-1) value
per photo, and those per-photo values are saved in git. This script reads them, recomputes each
number on the right photos, and compares it with the number written in the report.

Inputs (all in git):
    data/lookbench/real_streetlook/split.csv            which photos are dev / test, and their cluster
    results/perquery/*_full.csv                         photo model, official 61,553-image corpus
    results/perquery/*_image_dedup.csv                  photo models, the shop's 3,278 items only
    results/perquery/finetuned_random_*_raw_image_dedup.csv  whole photo, the shop's 3,278 items (Finding 52)
    results/perquery/keyword_baseline.csv               keyword search (BM25), every photo
    results/perquery/classical_baseline.csv             classical image search, test photos
    results/perquery/{base,groupbonus}_lookbench_test.csv  group P@5 without / with the group bonus (test half)
    results/d9_app.csv, results/d9_types.csv            my own wardrobe (D9), one row per photo

Tolerance: the report rounds to 3 decimals, so a recomputed mean must be within 0.0005 of the
written number. The bootstrap uses a fixed seed, so the differences and p-values are also exactly
reproducible.

Run from the repo root (reads files only, writes nothing):
    python -m evaluation.check_headline
"""
import numpy as np
import pandas as pd

from evaluation.cluster_bootstrap import cluster_bootstrap
from evaluation.stats import bootstrap_ci

SPLIT = "data/lookbench/real_streetlook/split.csv"
FULL = "results/perquery/{}_lookbench_real_streetlook_{}_full.csv"
GALLERY = "results/perquery/{}_lookbench_real_streetlook_image_dedup.csv"
TOLERANCE = 0.0005


def column(path, name, ids):
    """One per-photo column, in the order of ids."""
    return pd.read_csv(path).set_index("query_id").loc[ids, name].to_numpy(dtype=float)


def main():
    split = pd.read_csv(SPLIT)
    test = split[split["side"] == "test"]
    ids, clusters = test["query_id"], test["cluster"].to_numpy()
    print(f"test half: {len(test)} photos in {test['cluster'].nunique()} clusters\n")

    # per-photo results on the test half: (name, values, number written in the report)
    rows = []
    photo_crop = column(FULL.format("finetuned_random", "image"), "hit1", ids)
    rows += [("Official corpus: fine-tuned, garment marked (R@1)", photo_crop, 0.499),
             ("Official corpus: fine-tuned, garment marked (R@5)",
              column(FULL.format("finetuned_random", "image"), "hit5", ids), 0.688),
             ("Official corpus: pretrained, garment marked (R@1)",
              column(FULL.format("fashion_siglip", "image"), "hit1", ids), 0.476),
             ("Official corpus: fine-tuned, whole photo (R@1)",
              column(FULL.format("finetuned_random", "raw_image"), "hit1", ids), 0.391)]
    classical = pd.read_csv("results/perquery/classical_baseline.csv").set_index("query_id").loc[ids]
    rows += [("Official corpus: classical image search (R@1)", classical["classical_hit1"].to_numpy(float), 0.123)]

    photo_gallery = column(GALLERY.format("finetuned_random"), "hit1", ids)
    pretrained_gallery = column(GALLERY.format("fashion_siglip"), "hit1", ids)
    keywords = pd.read_csv("results/perquery/keyword_baseline.csv").set_index("query_id").loc[ids]
    rows += [("Shop items only: photo, fine-tuned (R@1)", photo_gallery, 0.511),
             ("Shop items only: keyword search, short (R@1)", keywords["keywords_basic_hit1"].to_numpy(float), 0.312),
             ("Shop items only: keyword search, idealised (R@1)", keywords["keywords_detailed_hit1"].to_numpy(float), 0.486),
             ("Shop items only: photo, pretrained (R@1)", pretrained_gallery, 0.489),
             ("Shop items only: whole photo, fine-tuned (R@1)",
              column("results/perquery/finetuned_random_lookbench_real_streetlook_raw_image_dedup.csv", "hit1", ids),
              0.407)]

    problems = 0
    print(f"{'result':55s} {'n':>4s} {'value':>6s}  {'95% CI':16s} {'report':>6s}")
    for name, values, written in rows:
        low, high = bootstrap_ci(values)
        ok = abs(values.mean() - written) <= TOLERANCE
        problems += not ok
        print(f"{name:55s} {len(values):4d} {values.mean():6.3f}  [{low:.3f}, {high:.3f}]   {written:6.3f}"
              f"  {'OK' if ok else 'MISMATCH'}")

    # the comparisons (paired, resampling whole clusters of related photos)
    print("\nDifferences in R@1 (paired cluster bootstrap, test half):")
    comparisons = [("fine-tuned - pretrained (garment marked)", photo_crop, rows[2][1]),
                   ("garment marked - whole photo (fine-tuned)", photo_crop, rows[3][1]),
                   ("photo - classical image search", photo_crop, rows[4][1]),
                   ("photo - keyword search, short", photo_gallery, rows[6][1]),
                   ("photo - keyword search, idealised", photo_gallery, rows[7][1]),
                   # the pretrained model was never chosen on these photos, so these two do not depend on
                   # the model choice made before the split (report, Section 4)
                   ("pretrained - classical image search", rows[2][1], rows[4][1]),
                   ("pretrained - keyword search, short", pretrained_gallery, rows[6][1]),
                   # Finding 52: the app's default input (whole photo) against typing, same 3,278 items
                   ("whole photo - keyword search, short", rows[9][1], rows[6][1]),
                   ("whole photo - keyword search, idealised", rows[9][1], rows[7][1])]
    for name, a, b in comparisons:
        diff, low, high, p = cluster_bootstrap(a, b, clusters)
        print(f"  {name:45s} {100 * diff:+5.1f} points  [{100 * low:+.1f}, {100 * high:+.1f}]  p = {p:.3f}")

    # acceptance condition part (b): right kind of garment in the top 5 >= 0.90 (the proposal's target).
    # The number alone (0.905) is not enough: its CI resamples whole clusters, like the comparisons above.
    print("\nRight kind of garment in the top 5 (group P@5, shop items only, test half, cluster bootstrap):")
    gp5 = [("fine-tuned, plain similarity", "base", 0.871),
           ("fine-tuned + group bonus (the app's ranking)", "groupbonus", 0.905)]
    for name, run, written in gp5:
        values = column(f"results/perquery/{run}_lookbench_test.csv", "gp5", ids)
        mean, low, high, _ = cluster_bootstrap(values, np.zeros_like(values), clusters)
        ok = abs(mean - written) <= TOLERANCE
        problems += not ok
        below = "includes values below 0.90" if low < 0.90 else "entirely above 0.90"
        print(f"  {name:45s} {len(values):4d} {mean:6.3f}  [{low:.3f}, {high:.3f}]   report {written:.3f}"
              f"  {'OK' if ok else 'MISMATCH'}  (CI {below})")

    # my own wardrobe (D9)
    print("\nOwn wardrobe (D9):")
    app = pd.read_csv("results/d9_app.csv")
    types = pd.read_csv("results/d9_types.csv")
    d9 = [("app as shipped: right kind of garment in top 5", app["group_p5"].dropna().to_numpy(), 0.985),
          ("fine-tuned: same article type in top 5", types[types["method"] == "finetuned_random"]["type_p5"].to_numpy(), 0.745),
          ("pretrained: same article type in top 5", types[types["method"] == "fashion_siglip"]["type_p5"].to_numpy(), 0.711),
          ("colour histogram: same article type in top 5", types[types["method"] == "color_hist"]["type_p5"].to_numpy(), 0.092)]
    for name, values, written in d9:
        ok = abs(values.mean() - written) <= TOLERANCE
        problems += not ok
        print(f"  {name:53s} {len(values):4d} {values.mean():6.3f}   report {written:.3f}  {'OK' if ok else 'MISMATCH'}")

    print(f"\n{problems} mismatch(es)")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
