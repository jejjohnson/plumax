---
title: "27.8 · Many sites: share what you know, keep them apart"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.8 Many sites"
description: "332 leak sources, one to four visits each. One look at each on its own says too much, and treating all alike says too little. We let them learn from each other, forecast the next 697 visits, and find out what happens to a top twenty list."
label: "ftm-many-sites"
date: "2027-01-02"
keywords: ["methane", "persistency", "hierarchical model", "empirical Bayes", "shrinkage", "Beta-Binomial", "ranking", "super-emitter"]
---

+++ {"part": "abstract"}

After eight days of flights over the Permian basin there are 332 leak sources on the list, with one to four visits each, and 226 of them showed a plume only once. How often does each leak, and how much? Counted on its own, a source with one plume in one visit leaks 100 % of the time. That's silly. Treat all sources alike, and the one that leaked on all four visits gets the same number as one that leaked once. That's a waste. In between, each source takes a part from the others, and the fewer visits it has, the larger the part. We test this on the 697 visits that followed. There were 352 plumes. The shared way says 355, each on its own 423 and all alike 474. For the size of the next plume it's best as well. But the ranking doesn't get better: the top twenty by either way emit about the same later on. What gets better is the *promise*. On their own, the top twenty promise 1,080 kg/h and bring 364. With the others, they promise 385 and bring 355.

+++

(ftm-many-sites-problem)=
## The problem

A repair team has time for twenty sites. You have a list of 332 and have to choose. Between one and four visits each. What do you write next to each site?

In [26.1](#ftm-seen-k-of-n) we shared shares between sites for the first time. This is the full version, and it has three parts that 26.1 didn't have: a *second number* per site (the size of its leaks), a test on visits that came *later*, and a decision at the end.

It's also the close of this chapter. Each of its tutorials needed a long record: 71 days of every minute, or 67 looks at one landfill. Most sites have two or three looks. What they don't have themselves they can only get from others.

### Running example: the Permian, cut in two

We take the aircraft campaign of [27.7](#ftm-found-leaking) [@cusworth2026], and cut it: 8 flight days to learn from, 7 to check. Looks within an hour count as one visit, since they see the same leak ([27.3](#ftm-on-and-off)). That leaves 706 visits to the 332 sources in the first part, two each on average, and 697 later visits to 246 of them.

(ftm-many-sites-idea)=
## The idea

**ELI5: a new restaurant.** It has one review, with five stars. Another one has 400 reviews and 4.6 stars. Where do you go? Most people take the second. Without thinking about it, they've mixed that one review with what they know about restaurants: most of them aren't perfect. With 400 reviews there's no need for mixing.

:::{important} A share that leans on the others

$$
\hat{\pi}_i = \frac{a + k_i}{a + b + n_i}
$$
:::

Here $k_i$ is the number of visits with a plume among the $n_i$ visits to source $i$. And $a$ and $b$ are learned from *all* sources. Read them as extra visits that every source gets as a present: $a + b$ of them, $a$ with a plume. If the sources are all alike, the data ask for a large $a + b$, and everybody gets nearly the same number. If they differ a lot, it's small, and each goes its own way. Nobody has to choose the amount of sharing.

For the *size* it's the same with logarithms. The mean $\ln Q$ of a source is pulled towards the mean of all. It's pulled harder if it has few plumes, and if plumes of one source scatter a lot.

If you've done optimal interpolation or kriging with a *nugget*, you've done this. And if you've trained a network for many buoys with one shared encoder and a small head for each, you have as well.

:::{prf:algorithm} 332 sources, a few visits each
:label: ftm-many-sites-alg

**Input:** visits $n_i$ and plumes $k_i$ of each listed source, and the rates of the plumes.

1. Learn $a$ and $b$ from all sources together. Only sources with a plume are on the list, so divide by the chance to have at least one ([27.7](#ftm-found-leaking)).
2. Learn the mean size, the spread *between* sources, and the scatter *within* a source.
3. Give each source its share and its size, both leaning on the others.
4. Multiply: share times size is its mean emission.
5. Hide the later visits until the end, and then count.
:::

(ftm-many-sites-step-0)=
### How much do they lean?

::::{figure}
:label: fig-ftm-many-sites-borrow

:::{anywidget} figures/many_sites.mjs
:css: figures/start.css

{
  "figure": "borrow",
  "alt": "A share for one source that leans on the others, for a number of visits and plumes that you choose. With 3 plumes in 3 visits it is 77 percent, from 41 to 99. With 1 plume in 1 visit 57 percent, and with 1 in 3 31 percent"
}
:::

Blue is the source's own count, orange is what we believe when the others help.
::::

For the Permian the fit says $a = 0.31$ and $b = 0.98$, so $a + b$ is 1.3. The others count only as much as **1.3 extra visits**. These sources are very different from each other. The law piles up at 0, with a long tail up to 1. Its mean is 24 %, and that includes sources that were flown over and never seen. Don't trust that mean: it's a guess about places that aren't in the data, and it changes a lot with the form of the law.

With 3 plumes in 3 visits you get 77 %. With 1 in 1 it's 57 %. Same 100 % on paper, and the second has less to show for it.

(ftm-many-sites-test)=
## Did it work?

(ftm-many-sites-step-1)=
### Step 1: The next 697 visits

Four ways to give each source a share. We add them up over the later visits, and compare with what came.

::::{figure}
:label: fig-ftm-many-sites-later

:::{anywidget} figures/many_sites.mjs
:css: figures/start.css

{
  "figure": "later",
  "alt": "Plumes in 697 later visits by four forecasts. 352 came. Each source on its own says 423, all alike 474, sharing but forgetting how the list was made also 474, and sharing 355"
}
:::

The line is what came. Two of the four ways go wrong in the same manner.
::::

| way | forecast | lost against sharing |
|---|---|---|
| each on its own | 423 | 14 nats |
| all alike | 474 | 111 nats |
| shared, list ignored | 474 | 111 nats |
| **shared** | **355** | |
| what came | 352 | |

("On its own" is kind already: we add half a plume and one visit to each source, so that nobody gets exactly 100 %. The bare counts would say 461.)

Look at the third row. It's the *same* method as the fourth, without the division in step 1 of the algorithm. It sees no source with zero plumes, and concludes that all sources are the same and leak 68 % of the time. Then it gives that number to everybody. So sharing the wrong thing is worse than not sharing. A fancy model on a list that you don't understand does more harm than a simple count.

(ftm-many-sites-step-2)=
### Step 2: How much will it be?

Now the rates. The mean source has 237 kg/h when it leaks. Between sources the logarithm spreads by 0.45, which is a factor of 2 up and down. Within *one* source it scatters by 0.77, a factor of 3.5. So two plumes of the same source differ more than two sources do!

::::{figure}
:label: fig-ftm-many-sites-sizes

:::{anywidget} figures/many_sites.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "The mean rate of each source from its own plumes on top, and with the help of the others below, joined by lines. Sources with one plume spread from about 20 to 3,360 kilograms an hour on top and from about 130 to 460 below"
}
:::

Each line is a source. With one plume it's pulled far towards the others, with three or more less.
::::

| guess for the next plume | typical error of $\ln Q$ | with one plume before |
|---|---|---|
| its own plumes | 0.84 | 0.92 |
| all alike | 0.85 | 0.88 |
| **shared** | **0.76** | **0.79** |

One example. Source 306 was visited once, and had a plume of 3,360 kg/h, the largest on the list. On its own it's the worst source on the list. With the others: 464 kg/h (245 to 880). That sounds like we ignore a monster. But a source with a scatter of 3.5 will sometimes have a day like this, and we met it *because* of that day. It was visited once more later. There was no plume.

(0.76 isn't much better than 0.84. Most of it is the scatter of single plumes, and no method can guess that.)

(ftm-many-sites-step-3)=
### Step 3: The top twenty

Now choose. Rank the sources by share times size, take the twenty best, and add up what they really gave on the later visits. (Only among those that were visited again, or we couldn't check.) Empty visits count as zero, and plumes without a rate don't count at all. Twelve sources are on both lists.

::::{figure}
:label: fig-ftm-many-sites-top

:::{anywidget} figures/many_sites.mjs
:css: figures/start.css

{
  "figure": "top",
  "alt": "Emission per visit of the top 20 sources. Ranked by their own plumes they promise 1,080 kilograms an hour and give 364. Ranked with the others they promise 385 and give 355. A usual source gives 137"
}
:::

The purple bar is what you'd have told the team. The blue one is what they found.
::::

| ranked | promised | came | |
|---|---|---|---|
| by their own plumes | 1,080 kg/h | 364 kg/h | 223 to 519 |
| with the others | 385 kg/h | 355 kg/h | 246 to 468 |
| a usual source | | 137 kg/h | |

Both lists are good: the team finds more than two and a half times as much as at a usual source. But they're *equally* good. Sharing didn't find better sites. We had hoped for that, and the two ranges overlap almost completely.

The difference is in the second column. The first list promised three times what came. Your manager sees 1,080 in the plan and 364 in the report, and asks who made a mistake. Nobody did. If you pick the largest of 332 noisy numbers, you pick the ones with the luckiest noise. It's called the *winner's curse*, and sharing is the cure, because the pull towards the others is strongest exactly where the noise is.

And one thing that never belongs into a plan: if the team repairs these twenty and the emission is two thirds lower afterwards than the list said, that's what you'd have seen without any repair.

(ftm-many-sites-step-4)=
### Step 4: Is the error bar honest?

Later visits alone can't say, as there are two or three for each source. So we make lists with a known answer: 300 sources, three visits, and only those with a plume get on the list. 300 times.

| way | typical error of the share | 90 % range holds the truth |
|---|---|---|
| each on its own | 0.219 | 88 % |
| all alike | 0.296 | – |
| shared, list ignored | 0.295 | **5 %** |
| **shared** | **0.207** | **86 %** |

Sharing is best, by a small margin over each on its own. And a shared model that forgets how its list was made is sure of itself, and wrong, 19 times out of 20. (These made lists are the best case for sharing, since their shares really come from the law that it assumes.)

(ftm-many-sites-code)=
## The code

:::{dropdown} Sources with three visits, a list, and a fair share for each
```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import beta

rng = np.random.default_rng(8)
a_true, b_true, visits = 0.31, 0.98, 3                                # like the Permian
share = rng.beta(a_true, b_true, 4000)
plumes = rng.binomial(visits, share)
listed = plumes > 0                                                   # nobody lists a quiet site
pi, k, n = share[listed], plumes[listed], visits
print(f"{listed.sum()} of 4000 sources on the list")


def learn(know_the_list):
    """The a and b that explain all sources together."""
    def cost(p):
        a, b = np.exp(p)
        none = np.exp(betaln(a, b + n) - betaln(a, b))                # the chance of no plume at all
        fit = (betaln(a + k, b + n - k) - betaln(a, b)).sum()
        return -(fit - know_the_list * len(k) * np.log1p(-none))
    return np.exp(minimize(cost, [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 2000}).x)


later = rng.binomial(2, pi)                                           # two more visits to each
print(f"plumes that came on {2 * len(k)} later visits: {later.sum()}")
print(f"  on its own:           {(2 * k / n).sum():.0f}")
for name, know in (("shared, list ignored", False), ("shared", True)):
    a, b = learn(know)
    guess = (a + k) / (a + b + n)
    inside = (beta.ppf(0.05, a + k, b + n - k) <= pi) & (pi <= beta.ppf(0.95, a + k, b + n - k))
    print(f"  {name + ':':<21} {(2 * guess).sum():.0f}   (mean share of all {a / (a + b):.0%}, the range holds the truth in {inside.mean():.0%})")
```
:::

(ftm-many-sites-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the sources are one family | tanks and compressors on one list | two humps in the shares | one family for each kind, and share between families as well |
| one visit doesn't know of the next | visits on the same day | too many "3 of 3" | join them, or [27.3](#ftm-on-and-off) |
| how often and how much are unrelated | large leaks are also seen better | a size that grows with the share | learn both together, with the detection curve ([25.1](#ftm-detection-curve)) |
| a source is listed at its first plume | listed by hand | no division fits | ask who made the list, and how |
| the later days are like the first | a storm, a repair | all ways are off in the same direction | say for which days your number holds |

If you remember one thing: **a number from three visits is mostly luck. Let it lean on the others, tell the model how the list was made, and promise only what's left.**

That was the last one on sites that remember. [Chapter 28](#ftm-ch28) goes from single sites to a whole population of leaks: when they come, how big they are, and which ones a satellite never shows you.

(ftm-many-sites-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n_i, k_i$ | visits to source $i$, and those with a plume | $(332,)$ | – |
| $\hat{\pi}_i$ | our share for source $i$ | $(332,)$ | – |
| $a, b$ | what the others are worth, in visits with and without a plume | scalar | – |
| $Q$ | rate of a plume | scalar | kg/h |

:::

:::{dropdown} Words

- **Hierarchical model**: each source has its own number, and the numbers come from a common law that is learned too.
- **Empirical Bayes**: the common law is taken at its best value, as here, and not with its own error.
- **Shrinkage**: the pull of a noisy number towards the mean of all.
- **Winner's curse**: the best of many noisy numbers is too good.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The looks over the Permian are from Cusworth et al. (2026).
