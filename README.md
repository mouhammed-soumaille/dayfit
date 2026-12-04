# DAYFIT: find a garment from a photo

You see a jacket on someone in the street, or a pair of jeans in a photo, and you can't describe it well
enough to search for it. DAYFIT lets you search with the photo instead: upload it, and you get the five
most similar items from a shop's catalogue. Each result is labelled with what was measured (kind of
garment, colour) so you can judge the matches yourself, and the app warns you when the photo shows something
the shop doesn't sell.

Course project for EECE 490 (Machine Learning), American University of Beirut, Fall 2026.
The full write-up is in the final report, `report/final_report.pdf`.

## Start here

**Demo video (29 s):** [demo/dayfit_demo.mp4](demo/dayfit_demo.mp4), the app running locally on the
54,178-item catalogue. 0:00 upload a phone photo of a t-shirt (from Mouhammed's wardrobe, not in the catalogue);
0:12 the top 5 for the whole photo, all t-shirts in close blues, with type and colour badges and the search time
(677 ms for this first search, which includes warm-up; the later searches in the video take 160-176 ms);
0:15 the garment marked with the crop sliders, and the results update.

- **Who has the problem:** an online shopper who saw a garment but can't describe it well enough for a shop's
  search box. DAYFIT lets them search the shop's catalogue with the photo instead.
- **Check the main result yourself (seconds, no data, model or GPU):**
  ```
  pip install numpy pandas pillow
  python -m evaluation.check_headline
  ```
  It recomputes the headline tables, their 95% CIs and the paired tests from the per-photo results saved in
  git (including the CI of the right-kind-of-garment score against the 0.90 target), and checks every number
  against the report.
- **A representative case:** a street photo of a garment, with the garment marked. *Expected:* the exact item is
  first for about half of such photos (0.50 of 481 held-out photos). *Baseline:* a short typed search finds it
  first for 0.31, a classical image search for 0.12. One example is the sweater below; more are in
  `report/figures/fig18_d9_gallery.png` (photos from Mouhammed's wardrobe, chosen by a fixed rule).
- **A difficult case:** the whole street photo instead of the marked garment (exact item first for 0.39), and a
  photo that is not clothing at all: a pre-registered check now refuses 21 of 29 such photos (target was 80%,
  not met), and still lets a finger through. See "Reliability" below.
- **The evidence behind the strongest claim** ("a photo beats the search a shopper would actually type"):
  +19.9 points exact-item-first over short keyword search (246 of 481 held-out photos for the photo, about 150
  of 481 for typing, averaged over tie orders), 95% CI +12.1 to +28.4; printed
  by the check above.
- **When it is worth using:** see "Recommendation" below.

**For reviewers: where each rubric criterion is evidenced**

| Criterion | Evidence |
|---|---|
| 1. User and problem | "Start here" and "Who it is for" below; report §1 (a real case traced through today's workflow, published evidence) |
| 2. Definition of success | Acceptance condition (a) + (b): report §1; checked in "Recommendation" below and report §5 |
| 3. Current alternative | Keyword, classical and menu baselines on the same photos: Findings 13, 41, 42; "Is the comparison fair?" below |
| 4. ML design decision | Random vs same-type batches and why (Findings 4, 7, 8); group bonus (32); re-ranker and ensembles rejected (6, 43, 44); "Why this design" below |
| 5. Data and test validity | `data/lookbench/real_streetlook/split.csv`; duplicates (F15), label groups (F19), manual check (F20), clustered photos (F21), model-choice leak replayed on dev (F51, `python -m evaluation.model_choice_dev`); whole photos as the point-of-use check (F37, F52) |
| 6. Measured user outcome | `python -m evaluation.check_headline` (recomputes every headline number, CI and paired test); Findings 48, 52 |
| 7. Failure analysis | "Where it fails" below; Findings 16, 17, 31, 49; `report/figures/fig10_*` |
| 8. Approved constraints (proposal) | Imperfect phone photos: tested with real photos under fixed damage (F40); operating limit: useful up to moderate blur and darkness, not under heavy blur ("The app's real setting" below). Response time: 301 ms median in Docker against the 500 ms budget (F45, F47) |
| 9. Responsible ML | Report §8; "Privacy" below; `tests/test_api_fresh_clone.py` |
| 10. Working application | Demo video (`demo/dayfit_demo.mp4`, top of "Start here"); "Run it" below; `report/figures/demo_*.png`, `fig12_app_screenshot.png` |
| 11. End-to-end reliability | "Reliability" below; Findings 49, 50; `serving/recovery_check.py` |
| 12. Recommendation and depth | "Recommendation" below; the trace whole photo (F37) -> crop box on the page -> conditional recommendation |
| 13. Independent reproduction | `check_headline`; "Reproduce" below; `report/results_log.md` (52 findings, plans written before runs) |

**Results at a glance**
- **On real street photos** (LookBench test half, 481 photos, 61,553 images to search), the fine-tuned photo
  model puts the exact item first for 50% of photos, 4 times as often as a classical image search (12%).
  Against the shop's 3,278 items alone it gets 51%, against 31% for a short typed search; only an idealised
  shopper who types every attribute in the shop's own words ties it (49%).
- **Photo quality matters more than the model.** Sending the whole photo instead of marking the garment drops
  this to 39%. Fine-tuning helps little on clean photos (+2 points, not significant on the test half) and more
  on blurred ones (+6 to +21 points, but measured on all 981 photos, including the ones the model was chosen
  on).
- **On Mouhammed's wardrobe** (83 garments, the final untouched test), the fine-tuned model puts the exact article
  type in the top 5 for 75% of photos (trousers often come back as track pants). The right kind of garment,
  which a menu gives for free, is in the app's top 5 for 98.5%.
- **What doesn't work:** a learned re-ranker (+2 points, not significant) and the "not sure" message, which
  fired on 47% of the wardrobe photos without telling good results from bad ones. The "is this clothing?" check
  only half-works: it refuses 21 of 29 new non-clothing photos (pre-registered target 80%, not met) and wrongly
  refuses 1 of 81 garments; objects that look like bags or accessories get through.
- The model was chosen before the test split was frozen, so one comparison is slightly optimistic. Replaying
  the same choice rule on the dev half alone picks the same model (Finding 51); details under "How these photos
  were used".

**How often it matters.** Baymard Institute's benchmark finds that 56% of shop sites do not adequately support
their users' searches, and in its usability tests participants could not find the item or gave up in 31% of search
tasks. A failed search costs the store: in a survey for Google Cloud, about half of shoppers said they abandon
their cart and go elsewhere after an unsuccessful site search (a vendor survey, so a rough indication only).
Sources are in the report, Section 1.

**Who it is for.** The user is an online shopper; the system would run as a "search by photo" feature on
one shop's site, so it can only suggest what that shop sells. **How it is done today:** on a shop's own
site, with text search and menu filters (garment type, colour), which needs the shopper to name what they
see; outside the shop, with general photo-search tools such as Google Lens, which search the whole web
rather than one shop's stock. We compare against keyword search, menu filters and a classical
(non-deep-learning) image search; we did not compare against general photo-search tools.

![The app on a photo of a sweater, whole photo](report/figures/demo_sweater_worn.png)
![The same photo with the crop box around the sweater](report/figures/demo_sweater_crop.png)
*Mouhammed's sweater, which is not in the catalogue. Top: the whole photo. Bottom: the same photo with the
garment marked (only the red box is searched). Both find similar brown knit sweaters and put the same one
first; marking the garment makes the matches tighter.*

## Results on real photos

All numbers below are on **real street photos** (LookBench `real_streetlook`): the 481 photos of the test
half of a 500 / 481 split (photos of the same street picture or item kept on one side).

**How these photos were used, honestly.** We chose the app's model (fine-tuned with random batches, rather than
same-type batches, the pretrained model or an ensemble) on **all 981** LookBench photos, *before* we froze the
split. So the test half is clean for everything decided after the split (the group bonus,
DINOv2 and colour fusion, the re-ranker, the classical and keyword baselines): each was tuned on the dev half
only and run once on the test half. It is **not** clean for the choice of the model itself, so the fine-tuned
vs pretrained comparison below is slightly optimistic. **Did that leak change the choice?** We replayed the
original rule (one fast model that beats the pretrained one on both metrics and ties the two-model ensembles
at half the latency) on the 500 dev photos alone, with the same cluster bootstrap: it picks the same model
(vs pretrained R@1 +4.4, P@5 +2.3, both p < 0.001; vs hard batches R@1 tied, P@5 +3.3; vs both ensembles no
significant R@1 difference). So the choice does not depend on the test photos; only the size of the
fine-tuning gain may be inflated (dev +4.4 against test +2.3, shop items only). Finding 51. **Point of use.** LookBench photos are hand-drawn crops, which a shopper only sends if they mark the garment,
so every main result is also reported for the whole photo (Findings 37, 52), and the own-wardrobe test used whole,
unedited phone photos, exactly what a shopper sends. The final untouched check is the set of photos from Mouhammed's wardrobe (D9), with
rules fixed before any photo was taken, run once on Nov 23 (results below the bad-photo table).

Two questions, two metrics:

- **Right kind of garment in the top 5 (group P@5)**: the main metric of the approved proposal ("show me
  things like this"), target 0.90.
- **Exact item first (R@1)**: a harder question we added, "is this the very item in the photo?".

**Why these thresholds.** At 0.90, fewer than one result in ten is the wrong kind of garment; below that a
type menu, which is always right, would clearly be the better way to browse. And since a photo costs more
effort than typing two words, it must find the exact item first more often than that typed search (with a CI
that excludes zero) to be worth the button. That second condition was added after the proposal, because the
proposal's metric alone cannot show that a photo adds anything over a menu.

We report both, but lead with R@1, because group P@5 turned out to be nearly free for the alternatives: a
typed category reaches 0.98 and a type menu 1.0 by construction (second table). So group P@5 cannot show
that a photo adds anything; R@1 can.

**Scoring note.** LookBench lists 633 of its gallery image files under several item IDs, and its official
scoring keeps whichever copy sorts first, so finding the right picture can count as a miss. We merge identical
files before ranking ("dedup"); this adds 6-7 points of R@1 for every model and does not change their order.
On the 3,278 shop items and the test half, LookBench's own scoring gives 0.445 (fine-tuned) and 0.424
(pretrained) against 0.511 and 0.489 merged. All numbers here use merged scoring.

**Against the benchmark's official corpus of 61,553 images** (the 3,278 shop items + 58,275 distractors):

| Method | Exact item first (R@1) | Exact item in top 5 (R@5) |
|---|---|---|
| Colour histogram (background masked) | 0.081 | 0.123 |
| Classical image search: colour + texture (LBP) + shape (HOG), weights tuned on the other half | 0.123 | 0.162 |
| Pretrained FashionSigLIP, no training | 0.476 | 0.663 |
| **Fine-tuned FashionSigLIP (the app's model)** | **0.499** | **0.688** |
| Fine-tuned + learned re-ranker trained on 500 real photos | 0.520 (+2.1, not significant, p = 0.12) | 0.709 |

**Against the 3,278 shop items only** (needed for anything that uses item text or type labels, which the
distractors do not have):

| Method | Exact item first (R@1) | Right kind of garment in top 5 (group P@5) |
|---|---|---|
| Classical image search + an ideal type menu | 0.237 | 1.0 (by construction) |
| Keyword search, short ("bag backpack"), BM25 | 0.312 | 0.983 |
| Keyword search, every attribute in the shop's own words (idealised shopper) | 0.486 | 0.986 |
| **Fine-tuned FashionSigLIP (photo only)** | **0.511** | **0.871** |
| Fine-tuned + an ideal type menu | 0.536 | 1.0 (by construction) |
| Fine-tuned + group bonus (the app's ranking) | 0.509 | 0.905 |

![Exact item first on the test half: photo model against every baseline, with 95% CIs](report/figures/fig15_headline_real.png)

What these show:

- **A photo beats every realistic alternative that does not need the shopper to describe the garment.** The
  photo model finds the exact item first 4 times as often as a classical image search (0.50 vs 0.12) and
  clearly more often than a short typed search (0.51 vs 0.31). Only an idealised shopper who types every
  attribute in the shop's own words ties it (0.49 vs 0.51, no significant difference); real shoppers cannot
  do that, which is the problem the app solves. The honest pitch is not "photos beat text" but "a photo
  matches a perfect description without the shopper having to write one".
- **On the proposal's metric the photo alone loses to a menu.** The photo model puts the right kind of garment
  in the top 5 for 0.87 of photos; a typed category gets 0.98 and a menu 1.0. The app's group bonus (adding
  `0.05 * P(item's group | photo)` from a zero-shot type classifier) raises this to 0.905 (95% CI 0.878 to 0.930,
  whole clusters resampled; without the bonus 0.871 [0.841, 0.897]). So on held-out photos the point estimate
  reaches the proposal's 0.90 target, but the interval includes values below it: the result is consistent with
  the target, not proof that it is exceeded. No significant cost in R@1 (0.509 vs 0.511). The bonus is
  aimed at this metric fairly directly. Photo + an ideal type menu chosen by the shopper does better on both
  (0.536 / 1.0); the app has no such menu, only a *same type only* filter based on the predicted type.
- **Fine-tuning helps a little on clean photos and a lot on blurred ones.** On clean real crops it adds +2.3
  points R@1 over the pretrained model on the test half, which is **not significant** there (p = 0.07; on all
  981 photos +2.9, p = 0.001, but those include the photos the model was chosen on). On whole photos it adds
  +2.5 points (test half, p = 0.04). Its clearest value is robustness to blur: on blurred real photos it adds
  +6 to +21 points, including motion blur, which it never saw in training (table below). For colour changes it
  never saw (black-and-white, coloured light) it adds no more than on clean photos.
- **A learned re-ranker on real photos does not help significantly yet.** Trained on 500 labelled street
  photos with 9 features (similarities of three models, small-patch matching, colour, garment-type agreement),
  it gains +2.1 points, not significant. Its learning curve is still rising at 500 photos (50 photos: worse
  than no re-ranker); adding 1,011 studio photos did not help. Most misses are the right kind of garment with
  the wrong design, and the re-ranker mostly re-weighs the two models' similarities.
- **A 19 times bigger corpus costs only about 2 points** (0.520 -> 0.501 on all 981 photos): the distractors
  rarely beat the true item.
- **Against the LookBench paper's models.** On the same corpus the paper reports R@1 of 55.2% for pretrained
  FashionSigLIP, 60.1% for its own open-source GR-Lite, 51.9% for SigLIP2-B/16 and 22.4% for CLIP-B/16. Its
  rule is looser (the first result needs the right category and all annotated attributes, not the exact
  item): the same pretrained FashionSigLIP scores 0.47 under our rule and 0.55 under the paper's. So the numbers
  are not directly comparable, and we did not run GR-Lite under our rule.

**Is the comparison fair?** Every method is scored on the same 481 test photos, with the same metric and the
same shop items. Where the alternatives differ in information, it is in their favour: the idealised typed search
gets every annotated attribute in the shop's own words (more than any shopper knows), and the menu is given the
true garment type. The photo only ties the first and loses to the second on the type question, which is why the
recommendation keeps both. General photo search on the web (Google Lens) answers a different question (it
searches the web, not one shop's stock), so it is not compared.

**Why this design and not a bigger one.** The pretrained FashionSigLIP alone already beats every alternative
(0.476 vs 0.123 classical, 0.489 vs 0.312 short typed search). Fine-tuning is kept because it costs nothing at
search time and buys robustness to blur, not clean-photo accuracy (+2.3, not significant on the test half).
The learned re-ranker (+2.1, not significant, and 9 features from three models per search) and the two-model
ensembles (no significant R@1 gain, twice the latency) were rejected because their gain did not justify their
cost. The group bonus was kept because it reaches the 0.90 target at no cost in exact-item accuracy.

### Where it fails

On the dev half, 87% of the misses (206 of 236) already have the right kind of garment first, just not the
right design: the model finds "a black leather jacket with a shearling collar", not *that* jacket.
And 97 of the 236 misses do not have the true item in the top 20 at all, so no re-ranking can fix them;
that needs a better embedding, for example training on real street-to-shop pairs, which we did not do.

![Outerwear photos whose first result is not the exact item: 6 random rows](report/figures/fig10_failures_real_outerwear.png)
*Six random outerwear photos whose first result is not the exact item (orange: right category, red: wrong
category, green: the exact item). The results are near-identical coats and jackets. Some "wrong" ones are
arguably fine (wrap coats for a cape), and one row shows the same gallery picture more than once.*

### The app's real setting: whole photos and bad photos

LookBench photos are hand-drawn crops of the garment. **The app sends the whole photo unless you mark the
garment**, and that is much harder (official corpus, test half):

| Photo sent | Exact item first (R@1) | Exact item in top 5 |
|---|---|---|
| Garment marked (crop) | 0.499 | 0.688 |
| Whole photo (person, background, other clothes) | 0.391 | 0.530 |

![Crop vs whole photo, pretrained and fine-tuned, R@1 and R@5 with 95% CIs](report/figures/fig16_crop_vs_whole.png)

Marking the garment matters more than any model change we tried, so the page now recommends it. The same holds
for the proposal's metric: on whole photos the right kind of garment is in the top 5 for only 0.68 of photos
(test half, without the group bonus; the bonus was not measured on whole photos), so the 0.905 above is a
**crop** number.

**Does the whole photo still beat typing?** (Finding 52, computed after the fact from saved per-photo files, no
tuning.) On the same 3,278 shop items and the same 481 test photos, the whole photo finds the exact item first for
0.407, against 0.312 for a short typed search: **+9.5 points, 95% CI +1.9 to +17.7** (paired cluster bootstrap).
Against the idealised typed search it loses (-7.9, CI -14.8 to -0.7). So the photo beats a short typed search
even without marking the garment, but only narrowly; marking it is what makes the gain clear (+19.9).

None of the LookBench numbers are measured on the app's own 54,178-item catalogue: LookBench's target items
are not in it, so exact-item R@1 cannot be measured there. The own-photo test (D9, below) is the check of the app
as shipped.

Bad photos (all 981 real crops, so including the dev photos and the photos the model was chosen on; fixed
filters; * = outside the training augmentation; differences Holm-corrected over the 14 filters). On the clean
test half alone the fine-tuning gain is not significant (p = 0.07), so this table is the strongest case for
fine-tuning but not a held-out one. Gaussian blur up to radius 3 was part of the training augmentation, so only
the motion-blur gains and the radius-6 blur are on damage the model never saw:

| Filter | Fine-tuned R@1 | Pretrained R@1 | Fine-tuned minus pretrained |
|---|---|---|---|
| none | 0.501 | 0.472 | +2.9 |
| blur, radius 1.5 / 3 / 6* px | 0.490 / 0.355 / 0.118 | 0.389 / 0.147 / 0.022 | +10.1 / +20.8 / +9.6 |
| motion blur 5* / 9* / 15* px | 0.501 / 0.454 / 0.368 | 0.444 / 0.368 / 0.244 | +5.6 / +8.6 / +12.4 |
| brightness x0.5 / x0.3* / x0.15* | 0.501 / 0.490 / 0.391 | 0.461 / 0.451 / 0.358 | +4.0 / +4.0 / +3.4 (last n.s.) |
| grayscale* | 0.379 | 0.388 | -0.9 (n.s.) |
| warm colour cast, mild* / strong* | 0.485 / 0.452 | 0.456 / 0.432 | +3.0 / +1.9 (n.s.) |

![Real crops with filters: R@1 per filter for the fine-tuned model, the pretrained model and a colour histogram](report/figures/robustness.png)

**Operating limit.** Compared with the short typed search (0.312), the photo stays ahead under moderate blur
(radius 3: 0.355), strong motion blur (15 px: 0.368), very dark photos (x0.15: 0.391) and black-and-white photos
(0.379), and falls far behind under heavy blur (radius 6: 0.118), where "not sure" warns for only 19%. So DAYFIT
is useful up to moderate blur and darkness; for a heavily blurred photo a typed search is better, and the shopper
should take a sharper photo. (Caveats: these are all 981 photos against the 61,553-image corpus, while the
keyword search uses the 3,278 shop items only, which makes the comparison conservative for the photo.)

### Mouhammed's wardrobe: the final untouched check (D9)

83 photos, one per garment Mouhammed owns (39 t-shirts, 9 sweaters, 2 hoodies, a shirt, 14 bottoms, 6 jackets/blazer,
4 pairs of shoes, 7 accessories, a wallet), taken in one session with one phone, whole photo, no editing. The
rules, the frozen model and our expected result (right kind of garment 0.70-0.90) were written before any photo
was taken. Each photo was labelled by hand, and a script checked that every label was a valid type before the
single run; it could not catch a wrong photo with a valid label (see below the table).

| Result | Value [95% CI] | Photos |
|---|---|---|
| **Fine-tuned model, evaluation catalogue: same article type in the top 5** | **0.745** [0.668, 0.822] | 65 |
| Pretrained FashionSigLIP, same | 0.711 | 65 |
| Colour histogram, same | 0.092 | 65 |
| The app as shipped (54,178-item catalogue + group bonus): same article type in the top 5 (*) | 0.803 [0.714, 0.883] | 65 |
| The app as shipped: right kind of garment in the top 5 | 0.985 [0.968, 0.998] | 82 |

(*) Computed after the run from the saved results (`python -m evaluation.d9_app_type`), so descriptive only.
All three jeans photos come back as trousers in the app. The right kind of garment is nearly free for a menu,
so the article type is the informative result.

One photo (a t-shirt label on something that is not a garment, taken by mistake) was noticed only after the run.
The rules say nothing is dropped after seeing results, so the table keeps it; without it the two primary numbers
are 0.756 (article type; 0.816 for the app) and 0.990 (right kind of garment).

![D9: the app's right-kind-of-garment score per group, and the fine-tuned model's article-type score per type](report/figures/fig17_d9.png)

![D9 examples: the photo and the app's top 5, for the first photo of each group and the lowest-scoring photo](report/figures/fig18_d9_gallery.png)
*Rows chosen by a fixed rule, not by looking: the first photo of each group (in file order) and the photo with
the lowest score. Green: right kind of garment, red: wrong.*

- **Higher than we expected**, because a garment laid flat or on a hanger filling the frame looks much like a
  shop's product photo. This does not contradict the low whole-street-photo numbers above: it is the easy case.
- **The type is harder than the group.** Jeans, shorts and jackets are almost always right; trousers are mostly
  matched with track pants (0.32) and casual shoes with sports shoes (0.55): right group, wrong type.
- The group badge appeared for 92% of photos and was right every time; the out-of-catalogue warning fired once,
  on the wallet, and on none of the 82 garments the shop sells. "Not sure" did not work here (see below).

## What the app shows

For each photo:

- **The 5 closest catalogue items.** The ranking comes from FashionSigLIP fine-tuned on the catalogue, plus a
  small bonus for items of the kind of garment the photo seems to show
  (`similarity + 0.05 * P(item's group | photo)`, tested on held-out real crops: same R@1, right kind of
  garment in the top 5 0.871 -> 0.905). Kids' items are hidden,
  and the same product photographed twice is shown only once.
- **A type badge** (`same type` / `different type`): which group the photo belongs to (tops, outerwear,
  bottoms, dresses, footwear, bags, accessories), guessed by the pretrained FashionSigLIP. It only appears
  when the guess is at least 90% confident; on real photos (LookBench crops) it then appears for 65% of photos and is right
  95% of the time.
- **A colour badge** and the photo's estimated colour, next to the shop's own colour name ("listed as").
  The estimate comes from the photo, so lighting moves it. When the photo has almost no colour (a
  black-and-white photo, or a black, white or grey garment) no colour badges are shown.
- **"Not sure"** when even the best match is weak, and a **shortlist size** (how many items are about as
  similar as the best one, a 90% conformal shortlist calibrated on real photos at the official-corpus scale).
  The page shows the size only when it is 50 or fewer; for a marked garment the honest 90% list is about 116
  items long, for a whole photo about 880. Both were calibrated on LookBench, not on the app's catalogue, so
  in the app the 90% is not guaranteed (the API's `note` says so). "Not sure" was calibrated on crops; on
  whole photos it fires for about half of them. On Mouhammed's wardrobe (D9) it fired for 47% of photos while the
  results were just as good with or without it (0.984 vs 0.986), so on the app catalogue it is far too cautious,
  and the shortlist (median 1,552 items) is too long to show.
- **"This looks like a skirt; our catalogue has no skirts"** when the photo shows something the shop does
  not sell at all.
- Two optional filters, *same type only* and *hide clearly different colours*. They hide results; they
  never change the order.
- A **crop box** ("Mark the garment", recommended), done in memory.

The badges describe differences we measured; they are not the model's reasons. The order comes from
overall visual similarity.

## Two catalogues

| `DAYFIT_CATALOG` | Catalogue | Used for |
|---|---|---|
| unset (default) | `data/catalog.csv`: 6,197 items, 14 types | the synthetic-photo results and the tests |
| `app` | `data/app_catalog.csv`: **54,178 items**, 68 types | the demo |

The evaluation catalogue is Kaggle's Fashion Product Images. For the demo we wanted something closer to a real
shop, so the app catalogue adds 26,944 more adult items from the same dataset and 21,037 newer H&M products
(2018-20). Each H&M product type was mapped to one of the existing types before anything was run, so the
badges and the ranking bonus did not have to be recalibrated; the page still shows H&M's own name for the
product. The app hides 809 kids' items (by the shop's gender field and by product name).
`curl -s localhost:8000/health` tells you which catalogue is running.

## Privacy

Uploaded photos are **never stored**. The API reads the photo straight into memory (FastAPI's usual
`UploadFile` would write anything over 1 MB to a temporary file) and logs nothing about it.
`tests/test_api.py` (real model) and `tests/test_api_fresh_clone.py` (tiny fake model, runs on a fresh clone
without any data) check that a search writes no file, and in Docker the API runs on a read-only file
system.

## Run it

### On your machine (Mac with Apple Silicon, or anything with Python 3.14)

```
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
DAYFIT_CATALOG=app uvicorn serving.api:app --port 8000
```

Without `DAYFIT_CATALOG=app` you get the evaluation catalogue. If the page behaves like an older version,
an old server is probably still running on port 8000: `lsof -ti :8000 | xargs kill -9`.

Then, in a second terminal:

```
source .venv/bin/activate
streamlit run serving/ui.py
```

and open http://localhost:8501. You need the catalogues and their images, the fine-tuned checkpoint
(`models/finetuned_random.pt`) and the saved indexes (`models/index/finetuned_random*`). These are
generated or downloaded, not stored in git (see "Reproduce").

### With Docker (CPU only)

```
docker compose up --build
```

The API is on http://localhost:8000/health and the page on http://localhost:8501. The image contains
both catalogues and serves the demo one (`DAYFIT_CATALOG=evaluation docker compose up` for the other).
The build stops early if the saved demo index does not match the catalogue, rather than spending a long
time re-embedding 54k images on the CPU. On a Mac without Docker Desktop, Colima works
(`brew install colima docker-compose`, then `colima start --cpu 4 --memory 8`). The image is built from
local files, so it currently needs the reproduction steps first.

### API

```
curl -X POST --data-binary @photo.jpg http://localhost:8000/search
```

returns JSON with the `results` (rank, item, score, type and colour badges, colour), the `query`
(predicted group, estimated colour or `colour_judged: false`, out-of-catalogue warning), `not_sure`,
`shortlist_size`, `latency_ms` and a `note` on the limitations.

**Response time.** Budget: at most 500 ms of server time per search on a 4-core CPU (about 1 s is the limit
for an answer to feel immediate, and the phone upload and page take roughly the other half). Measured:
301 ms median (p95 322 ms) in Docker on 4 vCPUs with the 54,178-item app catalogue, and the same top 5 as the
local app for 105/105 photos (263 ms with the earlier 33,141-item catalogue). On the Mac's CPU with 4 threads
129 ms, of which 56 ms is the second (type) model; 36 ms on the Mac GPU. For slower machines
`DAYFIT_TYPE_MODEL=off` skips the type model (no type badge, no group bonus, no out-of-catalogue warning).

## Synthetic phone photos (secondary result)

Before real photos were available we built synthetic "phone photos" of the evaluation catalogue (random
background, rotation, crop, lighting, blur, JPEG). The fine-tuned model was **trained on the same kind of
synthetic photo**, so these numbers mostly measure how well it learned that augmentation: its gain over the
pretrained model is +15.6 points here (0.949 vs 0.793 on medium photos) and about +2 to +3 on clean real
photos.

| Test (294 items, medium / strong photos) | Value |
|---|---|
| Exact item first (R@1) | 0.949 / 0.813 |
| Right article type among the other 5 (P@5) | 0.867 / 0.822 |

![Exact-item Recall@1 for each step of the pipeline on synthetic phone photos](report/figures/fig1_ladder.png)

Other first-phase findings that still hold: same-type batches during fine-tuning made the model worse at
telling types apart and random batches fixed it; the conformal shortlist only keeps its 90%
promise on real photos if it is calibrated on real photos.

## Reliability

| Input | Expected | Observed |
|---|---|---|
| Wardrobe garments, whole photo (82) | right kind of garment in the top 5 | 0.985; group badge right every time it was shown (92%) |
| Street photo, garment marked (481) | exact item often first | first for 0.50, in the top 5 for 0.69 |
| Street photo, whole (481) | worse than marked | first for 0.39; right kind in the top 5 for 0.68 |
| Blurred, radius 3 / 6 | worse; "not sure" should warn | first for 0.36 / 0.12; "not sure" on only 19% at radius 6 |
| Very dark (brightness x0.15) | worse; colour badge unreliable | first for 0.39; wrong "different colour" badge for 27-33% of true items |
| Garment the shop doesn't sell (wallet) | out-of-catalogue warning | warning shown; never shown on the 82 garments it sells |
| No clothing at all (29 new photos: hands, food, phones, plants, keys, textiles, ...) | refuse, offer "search anyway" | refused 21/29 = 0.72 [0.55, 0.86]; the 8 misses all come back as bags or accessories (pre-registered target 0.80: **not met**) |
| Wardrobe garments (81) through the same check | not refused | 1/81 wrongly refused (a t-shirt read as paper); "search anyway" searches it |
| Not a garment (finger, the case that motivated the check) | refuse | **still not refused** (0.26, threshold 0.30): five garments |
| File that is not an image | refuse with a message | HTTP 400 with a message, shown on the page (`tests/test_api.py`) |
| Photo over 10 MB | refuse with a message | HTTP 413 with a message (`tests/test_api.py`) |
| Search service stopped while the page is open | message, then recover | stopped: the request fails the way the page catches (it shows "not reachable right now ... search again"); restarted: same top 5 as before (`serving/recovery_check.py`, 3/3 steps, `results/recovery_check.csv`) |
| Repeated use (105 searches in a row, Docker: 5 warm-up + 100 timed) | same answers, inside 500 ms | same top 5 as the local app for 105/105; on the 100 timed: median 301 ms, slowest 360 ms, no failure |

**When the shopper has to step in.** When the photo is refused as not clothing, the shopper decides: take
another photo or press "search anyway". When the photo shows several garments or a busy street, the shopper
marks the garment (0.39 -> 0.50). When "we don't sell this" appears, the results are only loose suggestions.

## Recommendation

- **Who should use it:** a clothing shop with a large catalogue whose shoppers often can't name what they want,
  as a "search by photo" button next to its search box.
- **When it works:** when the garment is marked (or fills the photo). On held-out photos, (a) is met clearly:
  exact item first more often than a short typed search (+19.9 points, CI +12.1 to +28.4); (b) is met only as a
  point estimate: the right kind of garment in the top 5 for 0.905, whose CI (0.878 to 0.930) includes values
  below 0.90, so it is consistent with the target, not shown to exceed it. With the whole street photo the second part clearly
  fails (0.68), and the first holds only narrowly (+9.5 points, CI +1.9 to +17.7, Finding 52).
- **When to keep the current method:** a menu is better when the shopper already knows the type (always right
  vs 0.87-0.905), and typed search is as good when the shopper can describe the item in the shop's own words
  (0.49 vs 0.51). DAYFIT adds to text search and menus; it does not replace them.
- **When we would withdraw it:** if, on a store's own catalogue and photos, the photo stops beating a short typed
  search, or the right kind of garment drops below 0.90 with the garment marked; and "not sure" should be
  switched off unless it can be recalibrated on the store's catalogue.
- **The finding that shaped this:** the first real-photo results used marked garments; running the same photos
  whole dropped exact-item-first from 0.50 to 0.39, more than any model change. So the page now recommends
  marking the garment, and the recommendation is conditional on it.

## Limitations

- **It only partly notices when a photo shows no garment at all.** An accidental photo of a finger in D9 got
  blazers and shirts back. We added a zero-shot "not clothing" check (threshold set on clothing photos only) and
  tested it once on 29 new photos: it refuses 72% of them, below the pre-registered 80%, and still misses the
  finger. Its misses are objects that look like bags or accessories, which the app's catalogue sells. A better
  check would need a new set of test photos; we did not re-tune it on these. The D9 numbers above were measured
  before the check existed; with it, 1 of the 81 garments would have been refused (and searchable with
  "search anyway").
- The app can only return what the catalogue sells, so for many photos the best answer is "similar", not
  "the same". The exact item comes first about half the time on real crops, 39% on whole photos.
- The real-photo test is one benchmark (LookBench street photos, 981 photos, 621 independent groups); the
  95% confidence intervals are about +-4 to 5 points. The model itself was chosen on all 981 photos before the
  dev / test split existed, so the test half is only clean for what was decided afterwards (see "How these
  photos were used").
- **The app as shipped is measured only on Mouhammed's wardrobe** (D9: 83 photos, one person, one session, 61%
  tops, no dresses or bags, garments on a plain surface). Those photos are easy; a shopper's photo of a
  garment someone is wearing in the street is closer to LookBench's whole photos (0.68 right kind of garment).
- **"Similar" is only measured as "same kind of garment".** For a photo of something the shop does not sell
  (the common case), the useful answer is a similar item, but the only measure of that here is group P@5,
  which a menu gets for free. Whether the top 5 actually look alike was not judged by people.
- Very blurry photos break every model (strong blur: R@1 0.12), and "not sure" catches few of them (it fires
  on 19% of such photos). Very dark photos often get a wrong "colour different" badge (27-33% for the true
  item even after the black-and-white fix).
- The keyword-search comparison is idealised (the shopper's words are the benchmark's own annotation) and runs
  on the 3,278 shop items only; in a bigger shop many items would share the same words.
- The learned re-ranker would need the candidates' small-patch features stored with the catalogue (about
  21 GB for 54k items), so it is not in the app.
- **Catalogue coverage and bias.** The base catalogue is Fashion Product Images (Indian e-commerce, 2011-12)
  and leans towards men's and older styles (none of its jeans are wide-leg). Women's and current
  styles depend mostly on the H&M items. H&M's own type labels are noisy (parkas filed as hoodies, jumpsuits
  as trousers), and some catalogue images are fabric close-ups or show the wrong product; we could
  not remove those reliably. LookBench records nothing about the shopper (gender, size, age), so quality
  could only be measured by garment group (exact item first 0.38 for outerwear to 0.65 for dresses), not by
  who is shopping.
- Kids' items are hidden, not detected: a photo of a kids' garment gets the most similar adult items.
- The colour estimate looks at the middle of the photo, so with a whole photo it can pick up the background.
- **Licence.** Fashion Product Images, LookBench and the H&M data are for non-commercial research only.
  This is a research demo and cannot be sold with these images.

## Repository layout

```
data_prep/    build the catalogues (evaluation, app, H&M), synthetic phone photos, app clean-up
common/       shared interfaces
retrieval/    colour histogram, CLIP / FashionSigLIP retrievers, ensembles
training/     fine-tuning (contrastive, same-type or random batches)
evaluation/   metrics, bootstrap tests, LookBench (official corpus, whole photos, bad photos), baselines,
              re-ranker, conformal methods, analyses, own-photo test (D9)
serving/      search engine, calibration, badges, colour check, API, Streamlit page, latency
tests/        unit tests (metrics, statistics, conformal), API tests on the real model, and API tests with a
              fake model that run on a fresh clone (privacy, refusals)
results/      saved result tables (CSV); results/perquery/: per-photo results behind the headline numbers
report/       final report, results log (lab notebook) and figures
presentation/ final presentation (PowerPoint)
demo/         demo video
```

## Reproduce

What is in git: code, saved summary tables (`results/*.csv`), figures, the LookBench dev/test split, and the
per-photo results behind the headline numbers (`results/perquery/`: the photo models on the official corpus and
on the shop's items, the keyword and classical baselines, and the D9 rows), which
`python -m evaluation.check_headline` recomputes without any data.
What is **not** in git (too big, or licensed): the datasets, their images, the fine-tuned checkpoint and the
saved indexes. Everything below regenerates them. `tests/test_api.py` needs the evaluation catalogue, the
checkpoint and the saved synthetic results; on a fresh clone `python -m pytest` skips it and runs the other
tests, including `tests/test_api_fresh_clone.py`, which runs the same API code (upload handling, privacy,
refusals) with a tiny fake model and catalogue. On a fresh clone, install the packages first
(`pip install torch torchvision` and `pip install -r requirements.txt`, as in "Run it"): the API code imports
them even though no data or checkpoint is needed.

1. **Data.**
   - Kaggle "Fashion Product Images (Small)": unpack `styles.csv` and `images/` into `data/raw/`.
   - Kaggle "Fashion Product Images Dataset" (full, high-resolution): save the zip as
     `data/raw_full/fashion-product-images-dataset.zip`.
   - LookBench: downloaded automatically from Hugging Face (`srpone/look-bench`); needs the evaluation
     packages: `pip install -r requirements-dev.txt`.
   - H&M (demo catalogue only): accept the Kaggle competition rules, then save the zip as
     `data/hm/h-and-m-personalized-fashion-recommendations.zip`.
2. **Model, catalogues and app** (in this order):

```
python -m data_prep.build_catalog
python -m data_prep.hires_catalog --zip data/raw_full/fashion-product-images-dataset.zip
python -m data_prep.make_queries
python -m training.finetune --hard_batches 0 --out models/finetuned_random.pt --log models/finetune_random_log.csv
python -m evaluation.run_eval --method finetuned_random
python -m evaluation.run_lookbench --subset real_streetlook --method finetuned_random
python -m serving.calibrate
python -m serving.badges
python -m serving.outside_check
python -m data_prep.app_catalog
python -m serving.app_badges_check
python -m serving.type_rerank
python -m data_prep.hm_catalog --from_zip data/hm/h-and-m-personalized-fashion-recommendations.zip
python -m data_prep.app_add_hm
python -m serving.colour_check
python -m data_prep.app_cleanup
```

3. **Real-photo experiments** (each script checks itself against a saved number and stops if it does not
   match; the test half is used once per method):

```
python -m evaluation.lookbench_split
python -m evaluation.export_lookbench_features
python -m evaluation.fusion_lookbench --side dev
python -m evaluation.fusion_lookbench --side test --a 0   --w 0                 --save base
python -m evaluation.fusion_lookbench --side test --a 0   --w 0    --beta 0.02  --save colour
python -m evaluation.fusion_lookbench --side test --a 0.1 --w 0                 --save dinov2
python -m evaluation.fusion_lookbench --side test --a 0   --w 0.05              --save groupbonus
python -m evaluation.fusion_lookbench --side test --a 0.1 --w 0.05 --beta 0.02  --save combined
python -m evaluation.fusion_test_stats
python -m evaluation.run_lookbench --subset real_streetlook --method fashion_siglip
python -m evaluation.run_lookbench --subset real_streetlook --method finetuned_random --query_image raw_image
python -m evaluation.run_lookbench --subset real_streetlook --method fashion_siglip --query_image raw_image
python -m evaluation.whole_photo
python -m evaluation.lookbench_full
python -m serving.calibrate_full
python -m evaluation.robustness
python -m evaluation.keyword_baseline
python -m evaluation.classical_baseline
python -m evaluation.rerank_features
python -m evaluation.rerank_model
python -m evaluation.rerank_studio
python -m evaluation.check_headline
python -m pytest
```

4. **The batch ablation and the model choice** (the hard-batch model and the ensembles, Findings 4-7 and 51):

```
python -m training.finetune --hard_batches 1 --out models/finetuned.pt --log models/finetune_log.csv
python -m evaluation.run_lookbench --subset real_streetlook --method finetuned
python -m evaluation.run_lookbench --subset real_streetlook --method ensemble_mv
python -m evaluation.run_lookbench --subset real_streetlook --method ensemble_ft_mv
python -m evaluation.cluster_bootstrap
python -m evaluation.model_choice_dev
```

5. **App checks and the final tests** (the two marked *once* refuse to run again; they need your own photos in
   `data/real_photos/` and `data/not_clothing/`, which are never committed):

```
DAYFIT_DEVICE=cpu DAYFIT_CATALOG=app DAYFIT_TYPE_MODEL=on python -m serving.latency_cpu
python -m serving.latency                                    (with docker compose up running)
python -m evaluation.d9_own_photos --run                     (once)
python -m evaluation.d9_app_type
python -m serving.not_clothing
DAYFIT_CATALOG=app python -m evaluation.not_clothing_test    (once)
python -m serving.recovery_check --photo <a garment photo>   (with the API running)
```

The H&M items are added after the badges, the out-of-catalogue threshold and the bonus were fixed; those
are not recomputed on the merged catalogue.

Data: Kaggle "Fashion Product Images" (catalogue), LookBench (`srpone/look-bench` on Hugging Face, real
photos and the 58,275 distractor images) and Kaggle "H&M Personalized Fashion Recommendations" (demo
catalogue only). Pretrained models: Marqo FashionSigLIP, FashionCLIP and DINOv2.

## Contributions

We designed every experiment and
made every decision. Claude (an AI assistant) helped write the code, which we
reviewed and helped
format tables, find references and edit the report.

## Documents

- `report/final_report.pdf`: the final report (source: `report/final_report.tex`), with the problem, method,
  results on real photos and on Mouhammed's wardrobe, limitations and possible extensions.
