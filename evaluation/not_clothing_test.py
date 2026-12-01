"""Not-clothing test: does the app as shipped refuse photos that show no clothing, without refusing real
garments? (Pre-registered in report/results_log.md, Dec 1, BEFORE any of the new photos was taken.)

Photos:
  data/not_clothing/   NEW photos that show no clothing (git-ignored; never go to GitHub), taken in one
                       session with my phone, whole photo, no editing, subjects fixed in the pre-registration.
                       Expected: refused.
  data/real_photos/    my D9 wardrobe photos with a garment group (81: the 82 labelled garments minus
                       IMG_4237.HEIC, which is my finger). Expected: NOT refused (false refusal).
  IMG_4237.HEIC        the finger photo that motivated the check. Reported on its own; it is not
                       independent evidence, because the check was designed after seeing it.
  IMG_4301.HEIC        the wallet (D9 group "other"). Reported on its own (not clothing, but sold by shops).

The check is serving.api.search_photo itself (the function behind the web page), with the app catalogue,
so this tests the app as shipped, with tau from serving/not_clothing.json fixed before this run.

Success criterion (fixed before running): at least 80% of the new non-clothing photos refused, AND at most
1 of the 81 garments refused. Both rates with a 95% bootstrap CI over photos (evaluation/stats.py).

Run ONCE from the repo root (refuses if results/not_clothing_test.csv already exists):
    DAYFIT_CATALOG=app python -m evaluation.not_clothing_test
"""
import os
import sys

import pandas as pd
from PIL import Image, ImageOps

from evaluation.stats import bootstrap_ci

try:  # iPhone .heic photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

NOT_CLOTHING = "data/not_clothing"
D9 = "data/real_photos"
FINGER, WALLET = "IMG_4237.HEIC", "IMG_4301.HEIC"
ENDINGS = (".jpg", ".jpeg", ".png", ".heic", ".webp")
OUT = "results/not_clothing_test.csv"
MIN_REFUSED, MAX_FALSE_REFUSALS = 0.80, 1


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists: this test is run once.")
    if os.environ.get("DAYFIT_CATALOG") != "app":
        sys.exit("run with DAYFIT_CATALOG=app (the app as shipped)")
    new = sorted(f for f in os.listdir(NOT_CLOTHING) if f.lower().endswith(ENDINGS))
    labels = pd.read_csv(os.path.join(D9, "labels.csv"), dtype=str).fillna("")
    garments = sorted(set(labels.loc[labels["group"] != "other", "file"]) - {FINGER})
    if len(new) < 20 or len(garments) != 81:
        sys.exit(f"expected >= 20 new photos and 81 garments, found {len(new)} and {len(garments)}")

    from serving import api                      # loads the app (models, 54,178-item catalogue)
    assert api.engine.catalogue == "app" and api.types is not None, "not the app as shipped"
    assert api.not_clothing_tau is not None, "serving/not_clothing.json missing: run serving.not_clothing first"
    print(f"  app catalogue, {len(api.engine.item)} items, tau = {api.not_clothing_tau}")

    photos = ([("not_clothing", NOT_CLOTHING, f) for f in new] + [("garment", D9, f) for f in garments]
              + [("finger", D9, FINGER), ("wallet", D9, WALLET)])
    rows = []
    for kind, folder, name in photos:
        image = ImageOps.exif_transpose(Image.open(os.path.join(folder, name))).convert("RGB")
        answer = api.search_photo(image)
        rows.append(dict(kind=kind, file=name, refused=answer.get("refused") == "not_clothing",
                         not_clothing_prob=answer["query"]["not_clothing_prob"],
                         not_clothing_type=answer["query"]["not_clothing_type"],
                         top1=answer["results"][0]["article_type"] if answer["results"] else ""))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)

    refused = d.loc[d["kind"] == "not_clothing", "refused"].astype(float)
    false = d.loc[d["kind"] == "garment", "refused"].astype(float)
    low, high = bootstrap_ci(refused)
    flow, fhigh = bootstrap_ci(false)
    print(f"  non-clothing photos refused: {int(refused.sum())}/{len(refused)} = {refused.mean():.3f} "
          f"[{low:.3f}, {high:.3f}]")
    print(f"  garments refused (false refusal): {int(false.sum())}/{len(false)} = {false.mean():.3f} "
          f"[{flow:.3f}, {fhigh:.3f}]")
    for kind in ["finger", "wallet"]:
        r = d[d["kind"] == kind].iloc[0]
        print(f"  {kind}: refused {r['refused']} (not_clothing_prob {r['not_clothing_prob']:.3f}, "
              f"{r['not_clothing_type']})")
    print("  missed non-clothing photos:")
    print(d[(d["kind"] == "not_clothing") & ~d["refused"]][["file", "not_clothing_prob", "top1"]].to_string(index=False))
    met = refused.mean() >= MIN_REFUSED and false.sum() <= MAX_FALSE_REFUSALS
    print(f"\n  success criterion (>= {MIN_REFUSED:.0%} refused, <= {MAX_FALSE_REFUSALS} false refusal): "
          f"{'MET' if met else 'NOT MET'}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
