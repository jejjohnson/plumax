---
title: "23.2 · How complete is it? Missed sites, calibrated scores"
subtitle: "Follow the methane · from detections to a map"
short_title: "23.2 How complete is it?"
description: "A list of sites has two faults you can't see by looking at it: finds that aren't real, and sites that nobody found. We work out the first from how rare sites are, estimate the second by comparing three lists, check both by eye, and make a score of 0.8 mean eight in ten."
label: "ftm-how-complete"
date: "2027-01-01"
keywords: ["methane", "capture-recapture", "Lincoln-Petersen", "base rate", "precision", "recall", "calibration", "well pad"]
---

+++ {"part": "abstract"}

How many well pads does our list miss? It sounds like a question without an answer, since you'd have to count what you didn't see. But if two people make a list each, the overlap tells you. Ecologists count fish this way. We try it on 30 by 15 km of the Permian with three lists, and then check by eye. It goes wrong, and in a way you can learn from. The open map and a published network together say there are 701 pads. But our three lists already hold about 764. The estimate needs lists that miss things for *different* reasons, and ours agree more often than chance would let them. On the way we meet two more traps. A detector that is right 95 % of the time can still be wrong in 95 % of its finds. And a score that is calibrated against an incomplete map tells you what the map has, not what is there.

+++

(ftm-how-complete-problem)=
## The problem

In [23.1](#ftm-one-site) we turned thousands of finds into one list of sites. Now somebody wants to use it: "So these are *all* the sites?"

No list is complete, and no list is clean. So an honest list comes with two more numbers:

- How many of its rows aren't real?
- How many real sites aren't in it?

And each row has a score. If it says 0.8, people will read that as "eight in ten". Is it?

### Running example: one field, three lists

We stay on the test ground of [23.1](#ftm-one-site), 30 by 15 km of the Permian Basin in New Mexico. Three lists say where its well pads are:

- **the map**: 583 pads that volunteers drew on OpenStreetMap;
- **our finds**: 637 pads, from our network and eight pictures;
- **the published list**: 521 pads that another network found, from a study of pads and tanks [@ramachandran2024].

Put together that makes 857 different places.

(ftm-how-complete-idea)=
## The idea

**ELI5: fish in a lake.** You want to know how many fish live in a lake. You catch 100, put a dot of paint on each, and throw them back. The next day you catch 100 again, and 20 of them have a dot. So your second net caught one dotted fish in five. If it caught one in five of the dotted ones, it probably caught one in five of *all* fish. So there are about 500.

You never saw most of them, and still you have a number. But there's a catch. Suppose some fish love the bait and others never touch it. Then you catch the same greedy fish twice, half of your second net has dots, and you think the lake is small.

If you've validated satellite winds or soil moisture, you know this from *triple collocation*: three instruments see the same ocean, and from how they disagree you work out the error of each, without knowing the truth. It has the same catch. If two of them share an error, say both trust the same model, the method can't see it.

:::{prf:algorithm} How good is a list?
:label: ftm-how-complete-alg

**Input:** two or more lists of the same ground, made separately.

1. Work out what a find is worth when sites are rare ([Step 1](#ftm-how-complete-step-1)).
2. Join the lists, and note for every place who has it ([Step 2](#ftm-how-complete-step-2)).
3. Look at some of each kind, to see how many are real ([Step 2](#ftm-how-complete-step-2)).
4. Estimate the total from the overlap ([Step 3](#ftm-how-complete-step-3)).
5. Search some random squares by eye, to check that estimate ([Step 4](#ftm-how-complete-step-4)).
6. Correct the scores on ground with an answer ([Step 5](#ftm-how-complete-step-5)).
:::

(ftm-how-complete-false)=
## What isn't real

(ftm-how-complete-step-1)=
### Step 1: Rare things and good detectors

Somebody offers you a great detector. It finds 95 % of the sites. Of the empty tiles it gets only 2 % wrong. You run it over a million tiles, of which one in a thousand holds a site. How many of its finds are real? Guess before you read on.

Let's count. There are 1,000 real sites, and it finds 950 of them. There are 999,000 empty tiles, and 2 % of those is 19,980. So it returns 20,930 finds, and only 950 are real. That's **one in 22**.

In symbols: a share $\pi_0$ of the tiles holds a site. The detector finds a share $\text{TPR}$ of them (the *true positive rate*), and wrongly calls a share $\text{FPR}$ of the empty ones a site (the *false positive rate*). Then the share of finds that are real is

:::{important} What a find is worth

$$
\text{precision} = \frac{\pi_0\, \text{TPR}}{\pi_0\, \text{TPR} + (1 - \pi_0)\, \text{FPR}}
$$ (ftm-how-complete-eq-precision)
:::

::::{figure}
:label: fig-ftm-how-complete-rates

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "rates",
  "alt": "Share of finds that are real against the share of tiles that hold a site. With 95 percent found, 2 percent false alarms and one tile in 1,000 with a site it is 4.5 percent. A second view tests the formula on real ground, where it says 47, 64 and 84 percent and we count 54, 62 and 80 percent"
}
:::

Pull the first slider to the right. The detector stays the same, and its finds get better and better.
::::

The second button is a test on real ground. We cut our field into tiles of 200 m. On the practice ground the detector finds 76 % of the tiles with a pad and wrongly calls 1.6 % of the empty ones. We keep these two numbers fixed, and go to three kinds of squares on the test ground:

| squares of 5 km | tiles with a pad | the formula says | we count |
|---|---|---|---|
| with few pads | 1.8 % | 47 % | 55 of 102 (54 %) |
| with more | 3.6 % | 64 % | 101 of 163 (62 %) |
| with most | 9.8 % | 84 % | 287 of 361 (80 %) |

Nobody changed the detector, and still its finds are right half of the time in one place and four times out of five in another. So never quote a precision without saying *where*. A detector with 80 % in the Permian may have 5 % in a region with hardly any wells.

("Right" here means "on the map". You'll see soon that this is too strict.)

(ftm-how-complete-missing)=
## What is missing

(ftm-how-complete-step-2)=
### Step 2: Who has it?

There are seven ways to be on at least one of three lists. And before we estimate anything, we have to throw out what isn't real, or we'd count lamp posts as fish. So we took places at random from each of the seven groups, 132 in all. We looked at each in the picture, without knowing which group it came from, and wrote down *pad*, *not a pad* or *can't tell*. (One pair of eyes, on pixels of 10 m. A second pair would be better.)

::::{figure}
:label: fig-ftm-how-complete-lists

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "lists",
  "alt": "The 857 places by which lists have them, and the share that are pads by eye. On all three 315, map and our finds 146, only our finds 128, only the published list 98, only the map 62, map and published list 60, our finds and published list 48. Nearly all places on two or three lists are pads, and about half of those that only the published list or only the map has"
}
:::

Point at a bar. Below it you see one place of that group that we called a pad, and one that we didn't.
::::

| who has it | places | looked at | pad | not a pad | can't tell | so pads |
|---|---|---|---|---|---|---|
| all three | 315 | 12 | 12 | 0 | 0 | 315 |
| the map and our finds | 146 | 12 | 12 | 0 | 0 | 146 |
| only our finds | 128 | 24 | 18 | 2 | 4 | 115 |
| only the published list | 98 | 24 | 10 | 8 | 6 | 54 |
| only the map | 62 | 24 | 13 | 9 | 2 | 37 |
| the map and the published list | 60 | 12 | 9 | 2 | 1 | 49 |
| our finds and the published list | 48 | 24 | 19 | 0 | 5 | 48 |

The last column is the number of places times the share of pads among those we could tell. They add up to **764 pads**. If none of the unclear ones is a pad it's 714, and if all are it's 780.

Two things surprised us. Of the 128 places that only our network has, nine in ten are pads. So most of its "false" finds aren't false: the volunteers haven't drawn them. And of the places that only the map has, four in ten aren't pads today. They were cleared, or they are something else.

(ftm-how-complete-step-3)=
### Step 3: How many did nobody see?

Now the fish. The first list has $n_1$ pads, the second $n_2$, and $n_{12}$ are on both. The second list has a share $n_{12}/n_1$ of the first list's pads. If it's just as good with all the other pads, then it has that share of the true number $N_s$ too, so $n_2 = N_s\, n_{12}/n_1$. Turn that around:

:::{important} Lincoln–Petersen: the total from two lists

$$
\hat N_s = \frac{n_1\, n_2}{n_{12}}
$$ (ftm-how-complete-eq-capture)
:::

It rests on one assumption: the two lists miss pads *independently*. That the first has missed a pad must tell you nothing about the second.

We have three lists, so we get three estimates.

::::{figure}
:label: fig-ftm-how-complete-captured

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "captured",
  "alt": "Estimates of the number of pads on the test ground. On any of the lists: 764. From the map and our finds 740, the map and the published list 701, our finds and the published list 802. From all three 975, with a range from 856 to 1,116. On a list plus what random squares add: 792"
}
:::

The bars show what you get in 9 of 10 cases if you draw the 132 looked-at places again.
::::

| from | pads in all | 9 of 10 redraws |
|---|---|---|
| the map and the published list | 701 | 666 to 733 |
| the map and our finds | 740 | 713 to 767 |
| our finds and the published list | 802 | 759 to 842 |
| *already on one of the lists* | *764* | *735 to 791* |

See the problem? The first estimate says that there are 701 pads *in all*. But we already have 764 on paper. It's not just a bit off. It can't be right.

What happened is the greedy fish. Some pads are easy for both lists, and others hard for both. So the lists agree *too often*, $n_{12}$ is too big, and the estimate is too small.

What makes a pad hard here? Our first guess was its age. In [23.3](#ftm-since-last-year) we look up when each place first looked like a pad. On the whole 40 by 15 km, 287 places came after 2018, and the published list has 7 of them. But the map has 192 of the 287 (67 %) and 470 of the 659 older ones (71 %), so it does nearly as well with new pads. And then there's no harm done. It's fine if *one* list is blind to something. The estimate only breaks if *both* are blind to the same thing. So age isn't it, and we don't know what is. That's typical. The data tell you that something is wrong, but not what.

::::{figure}
:label: fig-ftm-how-complete-hidden

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "A made-up field of 1,000 sites, some of them hard to see for both lists. With 200 hard sites that each list has with a chance of 30 percent, 100 sites are on neither list, and the estimate of 909 accounts for only 9 of them"
}
:::

A made-up field where we know the truth. Easy sites are found with a chance of 95 %, hard ones with the chance you choose. The blue line is what the two lists tell you.
::::

With the sliders as they are, 100 sites are on neither list, and the estimate admits to 9 of them. So read Lincoln–Petersen as a *lower limit* when your lists share a weakness. And they usually do, since both look at pictures.

Could the three lists together repair it? There's a formula that lets any two of them depend on each other. It says 975, and anything from 856 to 1,116. In this formula the small groups decide everything, and our small groups are the ones we know worst. So it's an answer that you can't use.

### The same with a better truth

For three regions we can check this another way. The study has pictures in which experts drew every pad they saw [@ramachandran2024]. For each of those pads we ask who has it.

::::{figure}
:label: fig-ftm-how-complete-drawn

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "drawn",
  "alt": "Pads that experts drew, by who has them. In Colorado 540 of 662 are on the map and on the published list, 6 only on the map, 95 only on the published list and 21 on neither. In the Permian 3 of 217 and 2 of 41 are on neither"
}
:::

Colorado has enough pads to see the effect. The published network learned from these same pictures, so it looks better here than it is elsewhere.
::::

In Colorado 21 of 662 pads are on neither list. Two lists that know nothing of each other would leave 5. And the 21 are small: typically 26 m wide, against 60 m for those that are on both. So in Colorado it's size.

(These shares differ a little from [22.2](#ftm-open-maps), where the map had 87 % of 807 pads in Colorado. Here it has 82 % of 662. The same pad is often drawn in several pictures, and here we count it once.)

(ftm-how-complete-step-4)=
### Step 4: Go and look

There's one method that doesn't care how lists are made. Take random squares, and search them yourself. It still trusts your eyes, and the picture.

We took 48 squares of 1 km, of the 450 on the test ground, and looked for pads on none of the lists. We saw **three** that we're sure of. Scale that up, and about 28 pads are missing from all three lists. With so few cases the range is wide, 8 to 73. So the field has about **790 pads**, and the three lists together have some 96 % of them. With the uncertain cases on both sides that could be anything from 78 to 99 %.

Twenty more spots we couldn't call: pale flecks at the end of a track. If all of them were pads, 216 would be missing. At 10 m a pixel, that's where our eyes end. An aerial photo would settle it.

It's dull work, and it's the best number on this page. And look at how it compares:

| list | pads it has | of about 790 |
|---|---|---|
| our finds | 624 | 79 % |
| the map | 547 | 69 % |
| the published list | 467 | 59 % |
| all three together | 764 | 96 % |

The map has 69 % here. In [22.4](#ftm-where) it lacked only one pad in seven. But there we trusted everything on the map, and only our own network could show what it lacks. Now we've thrown out what isn't a pad today, and two more witnesses had a say.

So one more list, even one that is worse than yours, can help more than a better network. It sees with other eyes.

(ftm-how-complete-scores)=
## What a score means

(ftm-how-complete-step-5)=
### Step 5: Make 0.8 mean eight in ten

A weather forecast that says "80 % rain" is good if it rains on eight of ten such days. We ask the same of our score. Collect all finds with a score near 0.35, and count how many are on the map.

::::{figure}
:label: fig-ftm-how-complete-calibration

:::{anywidget} figures/how_complete.mjs
:css: figures/start.css

{
  "figure": "calibration",
  "alt": "Share of finds on the map against what the score says. The raw score is too low above 0.3: where it says 35 percent, 51 percent are on the map. After a correction learned on the practice ground the points lie close to the diagonal. Checked by eye, 90 percent of the clear cases in the lowest third of our listed finds are pads, and all of the rest"
}
:::

On the dashed line a score means what it says. Press *corrected*.
::::

The raw score is too shy. Where it says 35 %, 51 % are on the map, and where it says 55 %, 87 % are. That's no wonder. The network was trained to put hills in the right places, not to give chances.

The repair is a curve with two numbers, $a$ and $b$, fitted on the practice ground:

$$
q = \sigma\big(a + b\, \text{logit}(s)\big)
$$ (ftm-how-complete-eq-curve)

Here $s$ is the old score and $q$ the new one. The logit stretches a number between 0 and 1 to the whole line, and $\sigma$ squeezes it back.

| on the test ground | mean squared error | log loss |
|---|---|---|
| the same chance for every find | 0.169 | 0.525 |
| the raw score | 0.086 | 0.292 |
| the corrected score | **0.067** | **0.229** |

Lower is better. The corrected score expects 522 right finds, and 538 are right. So now 0.8 means eight in ten.

Eight in ten *what*, though? We fitted it to the map. So it says "eight in ten that the map has it". The orange dots are what we saw with our own eyes. For the weakest third of our listed finds the corrected score says 34 %, and by eye 90 % are pads. (There are 24 places in each dot. In the weakest third we couldn't tell for 6 of them. If none of those is a pad it's 72 %, and if all are it's 92 %. Either way it's far above 34 %.)

That's the trap. The curve is perfectly calibrated, and it's calibrated to the wrong thing. If volunteers never draw new pads, the score learns that new pads are unlikely. The repair isn't a better curve. It's a few hundred labels from somebody who looked.

(ftm-how-complete-code)=
## The code

All three tools in a few lines, on fish that we made ourselves, so that we know how many there are.

:::{dropdown} Precision, two lists, and a corrected score
```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

rng = np.random.default_rng(0)


def precision(prior, found, false):
    return prior * found / (prior * found + (1 - prior) * false)


print(f"rare sites: {precision(0.001, 0.95, 0.02):.1%} of the finds are real")

N = 100_000                                                          # sites, so that chance plays no role
hard = rng.random(N) < 0.2                                           # one in five is hard to see, for everybody
for name, chance in [("independent", np.full(N, 0.82)), ("hard sites", np.where(hard, 0.30, 0.95))]:
    one, two = rng.random((2, N)) < chance
    guess = one.sum() * two.sum() / (one & two).sum()
    print(f"{name:12s} on neither list {(~one & ~two).sum():6d}, by the estimate {guess - (one | two).sum():6.0f}")

truth = rng.random(20_000) < (q := rng.beta(0.5, 0.5, 20_000))       # q is the real chance
score = expit((logit(np.clip(q, 1e-4, 1 - 1e-4)) - 1.0) / 2)         # a score that is shy
x = logit(score)
a, b = minimize(lambda p: np.logaddexp(0, -(2 * truth - 1) * (p[0] + p[1] * x)).mean(), [0.0, 1.0]).x
near = np.abs(score - 0.35) < 0.02
print(f"score 0.35: really {truth[near].mean():.2f}, corrected {expit(a + b * logit(0.35)):.2f}")
```
:::

In both fields a list finds 82 % of the sites. But with hard sites about three times as many are missing from both lists, and the estimate sees one in twelve of them.

(ftm-how-complete-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| lists miss sites independently | both look at pictures from above | an estimate below what you already have | take a list of another kind, such as permits; or call it a lower limit |
| every listed site is real | a list with many false finds | an estimate that is far too high: here 810 instead of 701 | look at a sample of each group first |
| the lists are from the same year | pads are built and cleared | "missed" pads that weren't there yet | [23.3](#ftm-since-last-year) |
| the rates of the detector stay the same | new ground, new light | the formula is off | measure them again on a small piece there |
| the map is the truth | volunteers stopped drawing | a score that is right about the map only | look yourself at a few hundred |
| our eyes are right | a pad of two pixels | many "can't tell" | give the range with and without them |

If you remember one thing: **two lists that agree don't prove that they're complete. Maybe they're blind to the same things.** So search a few random squares yourself.

Next, in [23.3](#ftm-since-last-year): the list was made in 2026. What has changed since last year?

(ftm-how-complete-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\pi_0$ | share of tiles that hold a site, the base rate | scalar | — |
| $\text{TPR}$ | share of those that are found | scalar | — |
| $\text{FPR}$ | share of empty tiles called a site | scalar | — |
| $n_1, n_2$ | length of each list | scalar | sites |
| $n_{12}$ | sites on both | scalar | sites |
| $N_s$, $\hat N_s$ | the true number of sites, and the estimate | scalar | sites |
| $s$, $q$ | a score, and the corrected score | scalar | — |
| $a, b$ | the two numbers of the correction | scalar | — |

:::

:::{dropdown} Words

- **Precision**: the share of finds that are real.
- **Recall**: the share of real sites that are found, the same as TPR.
- **Base rate**: how common a thing is before you look.
- **Capture–recapture**: estimate a total from two catches and their overlap.
- **Calibrated**: a score that means what it says.
- **Mean squared error of a chance**: the mean of (chance − outcome)², with 1 for right and 0 for wrong. Also called the Brier score.
- **Log loss**: minus the mean logarithm of the chance you gave to what happened. It punishes being sure and wrong.
:::

The code, our labels and the figures are in GeoBench, in [`reports/ftm-site-map/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-site-map). The map's pads are © OpenStreetMap contributors, from the Overture Maps Foundation, release 2026-12-16.0. The experts' and the published pads are from Ramachandran et al. (2024), CC BY 4.0. The pictures contain modified Copernicus Sentinel data, 2018 to 2026.
