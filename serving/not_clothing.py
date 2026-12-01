"""Not-clothing check: threshold for refusing a photo that shows no clothing at all (pre-registered in
report/results_log.md, Dec 1, before running).

Why: in D9 an accidental photo of my finger got five garments, no "not sure" and no out-of-catalogue warning.
The out-of-catalogue warning only knows clothing the shop doesn't sell. TypePredictor.analyse (serving/badges.py)
now also gives not_clothing_prob = total zero-shot probability of 16 "not clothing" prompts (a hand, food, a
phone, a plant, ...), in one softmax with the catalogue types and the out-of-catalogue types. The app refuses
the photo when not_clothing_prob >= tau.

Threshold rule, fixed BEFORE running. Only CLOTHING photos are used, so the non-clothing test
(evaluation/not_clothing_test.py) stays untouched:
    false refusal = share of clothing photos with not_clothing_prob >= tau, on each of three sets:
      LookBench real crops (all 981; every category is something worn or carried, bags and hats included),
      LookBench whole street photos (the same 981, person and background included),
      synthetic phone photos of the evaluation catalogue (medium and strong).
    tau = the smallest value in TAUS whose false refusal is at most 1% on ALL three sets,
    separately for each catalogue's vocabulary (the softmax depends on the catalogue's type prompts).
    If no value qualifies, tau = None and the check stays off for that catalogue.

Sanity check: on 5 photos, analyse_embedding(embed(photo)) gives the same group badge as predict_group().

Outputs: serving/not_clothing.json (tau per catalogue, the rule, the table) and
results/not_clothing_calibration.csv (one row per photo and catalogue).

Run from the repo root (embeds about 2,500 photos once with the pretrained model; the first run also saves
serving/not_clothing_text.npy, the 16 prompt embeddings):
    python -m serving.not_clothing
"""
import json

import numpy as np
import pandas as pd
from PIL import Image

from serving.badges import TypePredictor

TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MAX_FALSE_REFUSAL = 0.01
LB = "data/lookbench/real_streetlook/queries.csv"
OUT_JSON = "serving/not_clothing.json"
OUT_CSV = "results/not_clothing_calibration.csv"


def main():
    app = TypePredictor("app")
    evaluation = TypePredictor("evaluation", share=app)        # same pretrained model, other vocabulary
    predictors = {"app": app, "evaluation": evaluation}

    lb = pd.read_csv(LB, dtype=str)
    synthetic = pd.read_csv("data/queries.csv")
    synthetic = synthetic[synthetic["condition"].isin(["phone_medium", "phone_strong"])]
    photos = ([("lookbench_crop", p) for p in lb["image"]] + [("lookbench_whole", p) for p in lb["raw_image"]]
              + [("synthetic", p) for p in synthetic["image_path"]])
    print(f"  clothing photos: {len(lb)} crops, {len(lb)} whole photos, {len(synthetic)} synthetic")

    # check: the refactored analyse gives the same group badge as before
    for path in lb["image"].head(5):
        image = Image.open(path)
        a = app.analyse_embedding(app.embed(image))
        g, p = app.predict_group(image)
        assert a["group"] == g and np.isclose(a["group_prob"], p, atol=1e-5), "analyse changed the group badge"
    print("  check: analyse_embedding reproduces predict_group (group badge unchanged)")

    rows = []
    for k, (source, path) in enumerate(photos):
        v = app.embed(Image.open(path))
        for catalogue, predictor in predictors.items():
            a = predictor.analyse_embedding(v)
            rows.append(dict(catalogue=catalogue, source=source, path=path,
                             not_clothing_prob=a["not_clothing_prob"], not_clothing_type=a["not_clothing_type"]))
        if (k + 1) % 500 == 0:
            print(f"  {k + 1} / {len(photos)}")
    d = pd.DataFrame(rows)
    d.to_csv(OUT_CSV, index=False)

    result = dict(rule=f"smallest tau in {TAUS} with false refusal <= {MAX_FALSE_REFUSAL} on each of "
                       "LookBench crops, LookBench whole photos and synthetic phone photos (clothing only)")
    for catalogue in predictors:
        part = d[d["catalogue"] == catalogue]
        table = pd.DataFrame([dict(tau=tau, **{f"false_refusal_{s}": float((g["not_clothing_prob"] >= tau).mean())
                                               for s, g in part.groupby("source")}) for tau in TAUS])
        ok = table[(table.drop(columns="tau") <= MAX_FALSE_REFUSAL).all(axis=1)]
        tau = float(ok["tau"].min()) if len(ok) else None
        print(f"\n  {catalogue} vocabulary:\n{table.round(4).to_string(index=False)}\n  chosen tau: {tau}")
        result[catalogue] = dict(tau=tau, table=table.to_dict(orient="records"))
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
