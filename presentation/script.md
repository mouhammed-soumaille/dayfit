# DAYFIT presentation script (10 minutes + 5 minutes of questions)

About 1,300 words, so roughly 130 words a minute. The times in brackets are where you should be when you
finish each slide. If you run late, shorten slides 10 and 12, not 6, 7 or 14: those carry the grade.

---

## 1. Title (0:15)

Hi, I'm Mouhammed. My project is DAYFIT: you take a photo of a garment and it finds that garment, or the
closest ones, in a shop's catalogue. The question I tried to answer is simple: does searching with a photo
actually beat what a shopper would type?

## 2. The problem (1:00)

You see a jacket on someone in the street and you want it. The shop's search box wants words. Is it khaki
or olive? A bomber or a field jacket? Baymard's benchmark of e-commerce search finds that more than half of
shop sites don't adequately support what their users search for.

I tried it myself. I searched Zara's site for my own sweater, typo included, and found similar jumpers in
about three minutes. So I want to be honest from the start: for a common item that's easy to name, today's
search works. The gap is the items that are hard to describe.

There are two users: the shopper, and the shop, whose catalogue is too big to browse. My demo catalogue has
fifty-four thousand items.

## 3. What counts as success (1:50)

I fixed two conditions on held-out real photos with the garment marked. First, the photo has to put the
exact item first more often than the short search a shopper would type, with a confidence interval that
excludes zero. Second, the right kind of garment has to be in the top five for at least ninety percent of
photos. That second one is the target from my approved proposal.

Errors don't cost the same. The right kind of garment in the wrong design is mild. The wrong kind of
garment wastes the search. The worst error is showing a wrong item as if it were *the* item, because
someone can buy it. That's why the app always says "similar items", never "your item".

The constraints were imperfect phone photos and at most half a second of server time on a normal CPU.

## 4. How it works (2:30)

The photo, optionally cropped to the garment, goes through FashionSigLIP, a fashion image model, which I
fine-tuned on the catalogue. I compare it with every catalogue item and add a small bonus for items of the
kind of garment the photo seems to show. A second, pretrained model gives the badges and two warnings:
"we don't sell this" and, new, "this isn't clothing". It runs as an API and a web page, in Docker, on a
CPU. Uploaded photos are never written to disk.

## 5. A fair test (3:25)

Every headline number is on LookBench: 981 real street photos, searched against more than sixty-one
thousand images. I split them into a development half and a test half by cluster, so copies of the same
picture never sit on both sides. Everything was tuned on development and run once on test. The baselines
are a colour histogram, a classical image search, keyword search and a type menu, all on the same photos
with the same metric.

There was one leak, and I want to point it out myself. I chose the model using all 981 photos before I
froze the split. So I checked it: I replayed the same choice rule on the development photos alone, and it
picks the same model. The choice doesn't depend on the test photos. What may be inflated is the size of the
fine-tuning gain, and I report the smaller test number.

The final untouched check is my own wardrobe, with the rules written before any photo was taken.

## 6. Headline (4:20)

Here is the main result, on the 481 held-out photos. The photo model finds the exact item first about half
the time, four times as often as a classical image search. Against the shop's items, it beats the short
search a shopper would type by almost twenty points, and the confidence interval runs from twelve to
twenty-eight. The only thing that ties it is an idealised shopper who types every attribute in the shop's
own words. Real shoppers can't do that, and that's exactly the problem. So the honest pitch is: a photo
matches a perfect description without anyone having to write one.

## 7. One decision, traced (5:25)

This slide is the decision that shaped the app. My first results used LookBench's crops, where someone has
already drawn a box around the garment. Then I noticed the app sends the whole photo. So I ran the same
test photos whole, once. Exact-item-first dropped from 0.50 to 0.39. That is a bigger effect than any
model change I tried.

What I changed: the page now has "Mark the garment, recommended", and my recommendation is conditional on
it. For the acceptance condition, the first part is clearly met. The second part comes out at 0.905, but
the confidence interval goes down to 0.878. So it sits *at* the target, not clearly above it, and I report
it that way. With the whole photo it clearly fails.

## 8. My own wardrobe (6:10)

The final test: 83 photos, one of every garment I own, taken in one session and run once. The right kind
of garment is in the top five 98.5% of the time; the exact article type 74.5%. That's higher than I
predicted, because one garment filling the frame looks a lot like a product photo, which is the easy case.
The type is harder than the group: my trousers come back as track pants. One thing that clearly didn't
work: the "not sure" message fired on almost half the photos without separating good results from bad.

## 9. Where it fails (6:55)

When the model misses, 87% of the time the first result is already the right kind of garment, just not
that design: a black leather jacket, but not *that* jacket. And for 97 of the 236 misses, the true item isn't
even in the top twenty, so no re-ranking can fix it. I tested that anyway with a learned re-ranker on 500
real photos: plus two points, not significant, so I didn't ship it. The real fix is training on real
street-to-shop pairs.

## 10. Operating limits (7:30)

Photo quality: fine-tuning's real value turned out to be blur. On blurred photos it adds six to
twenty-one points. But at heavy blur every model collapses, and very dark photos give wrong colour badges.
Speed: in Docker, on four CPU cores, with all fifty-four thousand items, a search takes 301 milliseconds,
inside the half-second budget.

## 11. Reliability (8:15)

Ordinary failures are handled. Files that aren't images or are too big are refused with a message. If the
search service stops, the page says so, and after a restart the same photo gives the same results; that's
recorded, not just checked by hand. A hundred and five searches in a row gave identical answers.

The hard case: a photo that isn't clothing at all. An accidental photo of my finger got five garments. So I
added a check, pre-registered it, and tested it once on 29 new photos. It refused 21. My target was 80%,
so it did **not** meet it, and it still misses the finger. All eight misses came back as bags or
accessories, which the shop sells thousands of. I kept the check, because it costs one wrong refusal in 81
garments and there is a "search anyway" button, but I did not re-tune it on those photos.

## 12. Responsible ML (8:50)

Three risks. Privacy is the most consequential: the person in the photo never chose to use the app. Photos
are never stored, and there's a test for that which runs on a fresh copy of the repo. Over-trust: the
wording and badges help, "not sure" doesn't. Unequal quality: dresses work much better than outerwear, and
the base catalogue leans towards men's and older styles, so a store would have to measure this on its own
catalogue.

## 13. Recommendation (9:20)

Who should use it: a shop with a large catalogue, as a "search by photo" button next to its search box,
when the garment is marked. Keep the current method when the shopper knows the type, because a menu is
always right, or can describe the item in the shop's words, because typing ties. I'd withdraw it if, on a
store's own photos, it stopped beating a short typed search, or the right kind of garment fell below 90%.

## 14. My contribution, a choice I defend, what would change my mind (9:50)

My part: the framing and the acceptance condition, the fine-tuning, every experiment and its written plan,
the baselines, the app and Docker, the wardrobe test and the report.
*(Optional, if asked about tools: "I used an AI assistant to help write code; I reviewed all of it and can
explain any part.")*

The choice I defend is random training batches. Batches of same-type items sound smarter, but they push
similar types apart. Type separation drops from 1.68 to 1.20, while random batches keep it at 1.78. On
held-out photos, random batches put the right type in the top five four points more often, with the same
exact-item accuracy.

What would change my conclusion: real shoppers typing queries that match the photo, or a store's own photos
where the right kind of garment falls below 90% even when marked. And if the fine-tuning gain disappeared
on fresh data, I'd ship the pretrained model. That gain is already not significant on clean test crops.

## 15. Check it yourself (10:00)

Every headline number can be recomputed in seconds from the per-photo results in the repo, with no data or
GPU: it's this one command. Thank you.

---

# Questions you're likely to get (short answers with evidence)

**"Your test set was used to choose the model."**
Yes, and I say so in the README. I checked it directly: replaying the choice rule on the development half
alone picks the same model (vs pretrained +4.4 R@1, +2.3 P@5, both p < 0.001). What may be inflated is the
size of the gain, +4.4 on dev versus +2.3 on test, so I quote the test number. Finding 51.

**"Did you meet your 90% target?"**
The point estimate is 0.905, but the 95% CI is 0.878 to 0.930, so it's consistent with the target, not
proven above it. Without the bonus it's 0.871, clearly below. With the whole photo it's 0.68, so marking
the garment is a condition of the recommendation.

**"Isn't the keyword baseline unrealistic?"**
It's generous to keywords: the queries use the benchmark's own words. Even so, the short version loses by
20 points. The idealised one ties, and that's the point: a photo gets you a perfect description for free.
What I didn't do, and would do next, is collect real shoppers' typed queries.

**"Why not just compare with Google Lens?"**
Lens searches the whole web, not one shop's stock, so it answers a different question. I compared against
what a shop's own site offers: text search, menus and classical image search. I say this in the report.

**"Is fine-tuning even worth it?"**
On clean test crops it's +2.3, not significant. Its real value is blur: +6 to +21 points. That was measured
on all 981 photos, though, so it's the strongest case for fine-tuning but not a held-out one. If it vanished
on fresh data I'd ship the pretrained model.

**"Why did you keep the not-clothing check if it failed?"**
It failed the 80% target I set, at 72%. But before it existed, 100% of non-clothing photos got five garments
with no warning. Its cost is 1 wrong refusal in 81, with a one-click override. I didn't tune it on the test
photos, so the 72% is honest.

**"Why is 'not sure' still in the app?"**
On my wardrobe it fired on 47% of photos without separating good from bad results, so I recommend switching
it off unless a store recalibrates it on its own catalogue. That's stated in the recommendation.

**"How do you know the photos aren't stored?"**
The API reads the upload into memory itself instead of using FastAPI's temporary file, logs nothing, and
runs on a read-only file system in Docker. A test intercepts every file write during a search, and it runs
on a fresh clone.

**"Your wardrobe test is just you."**
Yes: one person, one session, mostly tops, flat photos. That's in the limitations. It's the easy case, and
LookBench whole photos are closer to a shopper's street photo (0.68).

**"What would you do with two more weeks?"**
Automatic garment detection (marking took us from 0.39 to 0.50), training on real street-to-shop pairs (the
misses are wrong designs, often not even in the top 20), and a better not-clothing check on a fresh test set.
