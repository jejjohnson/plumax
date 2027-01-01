---
title: "26.1 · Seen k times out of n: the detection fraction"
subtitle: "Follow the methane · how often a site leaks"
short_title: "26.1 Seen k times out of n"
description: "A satellite passed over one leaking well 121 times, and our detector called a plume on 84 of them. So it leaks 69 % of the time? We put a range around that share, try what fifteen passes would have said, check three ways to draw the range, and look at the sources that are 'always on' in an aircraft's list."
label: "ftm-seen-k-of-n"
date: "2027-01-02"
keywords: ["methane", "persistency", "detection fraction", "binomial", "Wilson interval", "Jeffreys prior", "small numbers", "Sentinel-2"]
---

+++ {"part": "abstract"}

How often does a site leak? The simplest answer is a share: seen $k$ times out of $n$. Our example is a well in Algeria that leaked for ten months while Sentinel-2 passed 121 times. Our detector called a plume on 84 passes, so 69 %, with a range from 62 to 76 %. That was a long record. With only 15 passes the same well could have said anything from 53 to 87 %. We compare three ways to draw the range. The one from school promises 90 % and keeps 78 % when the true share is 10 % and there are 15 looks. Wilson's and Bayes' do much better, for free. And then we look at a list of 497 sources in the Permian Basin. Of these, 121 were seen on every single look, and it sounds alarming until you ask how many looks they had: typically two.

+++

(ftm-seen-k-of-n-problem)=
## The problem

Until now we asked one question of one picture: is there a plume, how large is it, where does it come from? A satellite comes back. Now you have a *list* of pictures of the same place, some with a plume and some without, and a new question: **how often does this site leak?**

It matters a lot. A leak of 10 t/h that is on for one day in ten loses as much gas in a year as a leak of 1 t/h that never stops. And you'd handle the two differently. For the second one you send somebody tomorrow. For the first one you'd better know when to come.

### Running example: a well in the desert

We know this place from [11.1](#ftm-two-bands): a device beside an oil well in the Hassi Messaoud field in Algeria. @varon2021 found that it leaked from 9 October 2019 to 9 August 2020. Sentinel-2 passed 121 times in these ten months.

We made a simple detector for this chapter. On each pass it takes the log ratio of two bands, which rises where there is methane ([11.2](#ftm-reference-day)). It subtracts the clean days before the leak, and looks for a plume in 24 directions. It reads off a leak in t/h. If the reading at the well is more than twice what an ordinary empty place reads on that day, we call it a plume. The details are in [26.2](#ftm-clear-looks). Here we only need the result: **84 plumes in 121 passes**.

::::{figure}
:label: fig-ftm-seen-k-of-n-record

:::{anywidget} figures/seen_k_of_n.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "The share of passes with a plume, after each of 121 passes from October 2019 to August 2020. It starts at 100 percent, is 87 percent after 15 passes and settles near 69 percent, while the range around it gets narrower"
}
:::

The ticks at the bottom are the passes, and the line is the share so far. Move along it, and watch the band get narrower.
::::

After 15 passes the share was 87 %. At the end it's 69 %. Did the well calm down, or did we just get lucky at the start? You can't say without the band.

(ftm-seen-k-of-n-idea)=
## The idea

**ELI5: the neighbour who sings in the shower.** You walk past the house fifteen times, and you hear singing three times. So your neighbour sings a fifth of the time? Maybe. But somebody who sings twice as often would also give you three out of fifteen now and then. So would somebody who sings half as often. Your walks are a few *samples* of what goes on in that house.

If you've ever had a handful of ship profiles to say how often a front sits over a mooring, you know the feeling. The share is easy. How far you can trust it is the real question.

The share is

:::{important} The detection fraction

$$
\hat{\pi} = \frac{k}{n}
$$ (ftm-seen-k-of-n-eq-share)

with $k$ plumes in $n$ looks. If each look has the same chance $\pi$ of a plume, and the looks don't depend on each other, then $k \sim \text{Binomial}(n, \pi)$.
:::

Two words here carry all the weight, "same" and "depend". We'll come back to them.

:::{prf:algorithm} A share, with an honest range
:label: ftm-seen-k-of-n-alg

**Input:** a list of looks at one site, each with a plume or without.

1. Count the looks $n$ and the plumes $k$.
2. Write down $k$ and $n$, and not only the share. "67 %" can be 2 of 3 or 200 of 300.
3. Ask which shares $\pi$ could easily have given this $k$. That's the range.
4. Sort or compare sites by their ranges, never by the bare shares.
:::

(ftm-seen-k-of-n-range)=
## Put a range around it

(ftm-seen-k-of-n-step-1)=
### Step 1: What fifteen looks would have said

Most sites don't get 121 looks. Fifteen is more like it. So let's pretend: take 15 of our 121 passes, and count again. And again, 20,000 times.

::::{figure}
:label: fig-ftm-seen-k-of-n-short

:::{anywidget} figures/seen_k_of_n.mjs
:css: figures/start.css

{
  "figure": "short",
  "alt": "How many plumes short records of 15 passes have. Drawn at random, nine in ten have between 8 and 13 plumes, 53 to 87 percent. Fifteen passes in a row give 49 to 80 percent"
}
:::

Same well, same leak, same detector. Only the passes differ.
::::

Nine in ten of these short records say something between 53 and 87 %. The luckiest one says 100 %, and the unluckiest 27 %. So if somebody tells you that site A leaks 87 % of the time and site B 53 %, and each had 15 looks, they could be *the same site*.

The second button takes 15 passes in a row, as a real campaign would. It looks about the same here. That's good news, since it says that one pass doesn't tell much about the next. It won't always be so.

(ftm-seen-k-of-n-step-2)=
### Step 2: Three ways to draw the range

**The one from school.** The share of $n$ looks scatters by $\sqrt{\pi (1 - \pi) / n}$, so add and subtract 1.64 of these for a range of 90 %:

$$
\hat{\pi} \pm z \sqrt{\frac{\hat{\pi} (1 - \hat{\pi})}{n}}
$$ (ftm-seen-k-of-n-eq-plain)

There's a catch. The scatter should be that of the *true* share, and we put in the one we measured. See what it does with 0 out of 15: the scatter is zero, and the range is from 0 to 0. It's certain that the site never leaks.

**Wilson's.** Ask it the other way round [@wilson1927]. Which shares $\pi$ would scatter far enough to reach our $\hat{\pi}$? It's a quadratic equation, and the solution is

$$
\frac{\hat{\pi} + \dfrac{z^2}{2 n} \pm z \sqrt{\dfrac{\hat{\pi} (1 - \hat{\pi})}{n} + \dfrac{z^2}{4 n^2}}}{1 + \dfrac{z^2}{n}}
$$ (ftm-seen-k-of-n-eq-wilson)

It never leaves the scale from 0 to 1, and it's never of zero width.

**Bayes'.** Start from a law for $\pi$ before any look, and let the looks sharpen it. With Jeffreys' start, $\pi \sim \text{Beta}(\tfrac{1}{2}, \tfrac{1}{2})$, which is worth a single look, you get

$$
\pi \mid k, n \sim \text{Beta}\!\left(k + \tfrac{1}{2},\; n - k + \tfrac{1}{2}\right)
$$ (ftm-seen-k-of-n-eq-bayes)

and you read the range off this law.

::::{figure}
:label: fig-ftm-seen-k-of-n-range

:::{anywidget} figures/seen_k_of_n.mjs
:css: figures/start.css

{
  "figure": "range",
  "alt": "Sliders for the number of looks and of plumes, and the two ranges that follow. At 3 of 15 Wilson's goes from 8 to 41 percent and the one from school from 3 to 37"
}
:::

Pull the second slider to zero. The range from school vanishes, and Wilson's doesn't.
::::

For our 84 of 121 all three agree within a point: 62 to 76 %. With many looks and a share far from the ends, it doesn't matter which one you take.

(ftm-seen-k-of-n-step-3)=
### Step 3: Do they keep their promise?

A range of 90 % should hold the truth 9 times out of 10. We can check that without any satellite: choose a true share, work out the chance of every $k$, and add up the chances of those whose range holds the truth.

::::{figure}
:label: fig-ftm-seen-k-of-n-holds

:::{anywidget} figures/seen_k_of_n.mjs
:css: figures/start.css

{
  "figure": "holds",
  "alt": "How often each range holds the true share, against that share, for 5, 15, 50 and 150 looks. With 15 looks the range from school falls far below 90 percent towards both ends, while Wilson's and Bayes' stay close to it"
}
:::

The dashed line is the promise. The teeth are real: $k$ is a whole number, so the ranges jump.
::::

Look at a site that leaks a tenth of the time, with 15 looks. The range from school holds the truth in 78 % of the cases, and Wilson's and Bayes' in 94 %. Statisticians have warned about this for a long time [@brown2001]. And it's exactly our case: few looks, and sites that are mostly off.

We take Bayes' in this chapter, because in [26.2](#ftm-clear-looks) we'll need to add clouds and misses, and that's easy with a law for $\pi$.

(ftm-seen-k-of-n-step-4)=
### Step 4: What does one more look buy?

The last button of the figure above shows how wide the range is. At our well it's give or take 19 points with 15 looks, 11 with 50, and 5 with 200. Four times the looks for half the width, as always.

And what if you never saw a plume? That's not "0 %". It's "not often":

| looks, all empty | 5 | 10 | 15 | 30 | 60 | 100 |
|---|---|---|---|---|---|---|
| the share is at most | 31 % | 17 % | 12 % | 6 % | 3 % | 2 % |

So with five clean pictures you can't even rule out a site that leaks a quarter of the time.

(ftm-seen-k-of-n-list)=
## A list with many sites

(ftm-seen-k-of-n-step-5)=
### Step 5: The sources that are always on

Now a list. In the spring of 2024 an aircraft flew over the Permian Basin again and again [@cusworth2026]. That gives 497 sources with 3,048 looks. Which ones leak all the time?

::::{figure}
:label: fig-ftm-seen-k-of-n-sources

:::{anywidget} figures/seen_k_of_n.mjs
:css: figures/start.css

{
  "figure": "sources",
  "alt": "497 sources, each by its number of looks and the share of looks that saw a plume. The sources at 100 percent have mostly one or two looks. The second view shows what came later: sources that had been seen in every look so far were seen in 85 percent of the later looks"
}
:::

Each dot is a group of sources with the same $k$ and $n$. Move over the dots at the top left.
::::

There are 121 sources with a share of 100 %. Typically they had *two* looks. Two of two has a range from 43 % up to 100 %. If you sort the list by the bare share, the top is full of sites that were hardly looked at.

Do the "always on" ones stay on? We cut the record of each source in two, the first half of its days and the second. Then we take the 42 sources that were seen in *every* look of the first half. In the second half, 85 % of the looks saw a plume. That's high, but it isn't 100. And the 158 sources that were seen in some of their first looks: 34 % later.

You could go further and learn from the *other* sources what shares are common here, and pull each share towards that, as chapter 12 of the extremes series does for storms. Then you forecast the second half of each record from its first, and take the mean squared error. It's 0.205 for the bare share, 0.200 with Bayes' small start, and **0.192** if you learn from the others. It isn't much, but it's real: the gain over the bare share lies between 0.007 and 0.020.

There's a trap in it, and we stepped into it first. We only have sources whose first half saw *something*. If you forget that, the others look busier than they are, and the forecast gets worse than the bare share (0.216). So each count needs its chance *among the counts above zero*.

And for the 121 at the top of the list? Half of them had one or two looks, so nobody can ask what came later.

:::{warning} A list only has sites that were seen
A source is on this list because somebody saw it at least once. All those that were never seen are missing. So a mean share over the list is too high, and we don't give one. [20.5 of the extremes series](https://jejjohnson.github.io/pyrox/xev-is-it-on/) deals with that.
:::

(ftm-seen-k-of-n-code)=
## The code

:::{dropdown} Three ranges, and how often they hold the truth
```python
import numpy as np
from scipy.stats import beta, binom, norm


def plain(k, n, level=0.9):
    p, z = k / n, norm.ppf((1 + level) / 2)
    half = z * np.sqrt(p * (1 - p) / n)
    return p - half, p + half


def wilson(k, n, level=0.9):
    p, z = k / n, norm.ppf((1 + level) / 2)
    middle, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (middle - half) / (1 + z**2 / n), (middle + half) / (1 + z**2 / n)


def bayes(k, n, level=0.9):
    low, high = (beta.ppf(t, k + 0.5, n - k + 0.5) for t in ((1 - level) / 2, (1 + level) / 2))
    return np.where(k == 0, 0, low), np.where(k == n, 1, high)   # no plume: the range begins at 0


def holds(method, n, share):
    """How often the range of n looks holds the true share."""
    k = np.arange(n + 1)
    low, high = method(k, n)
    return binom.pmf(k, n, share)[(low <= share) & (share <= high)].sum()


for method in (plain, wilson, bayes):
    low, high = method(84, 121)
    print(f"{method.__name__:7s} 84 of 121: {low:.0%} to {high:.0%}.  15 looks at a site on 10 %: holds in {holds(method, 15, 0.1):.0%}")
```
:::

(ftm-seen-k-of-n-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| every pass is a look | clouds and dust hide the well | a share that is too low | count clear looks only: [26.2](#ftm-clear-looks) |
| a look sees every leak | small leaks, noisy ground | a share that is too low | put in your own leaks, and measure the misses: [26.2](#ftm-clear-looks) |
| a plume in the picture is a leak | something at the site fools the detector | a site that "never stops" | [26.5](#ftm-fools-back) |
| the looks don't depend on each other | leaks last longer than the time between two looks | ranges that are too narrow | count days, or model the switch: [26.3](#ftm-share-to-rate) |
| the chance stays the same | a leak is repaired, or it starts | a share that drifts with time | give the date with the share |

The first two are not small print. At this well they hide a quarter of the truth. We know from the published work that it leaked nearly all the time, and we say 69 %.

If you remember one thing: **write down $k$ and $n$, because a share without them can't be trusted or compared.**

Next, in [26.2](#ftm-clear-looks): which of the 121 passes were looks at all, and how many leaks did they miss?

(ftm-seen-k-of-n-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n$ | number of looks | scalar | – |
| $k$ | number of looks with a plume | scalar | – |
| $\pi$ | true chance that a look shows a plume | scalar | – |
| $\hat{\pi}$ | the share that we count, $k / n$ | scalar | – |
| $z$ | how many standard deviations a range of 90 % needs, 1.64 | scalar | – |

:::

:::{dropdown} Words

- **Pass**: the satellite flies over. **Look**: a pass on which you could have seen something.
- **Persistency**: how often, or how long, a site leaks.
- **Range**: here always the middle 90 %.
- **Binomial law**: the chances of $k$ heads in $n$ throws of a bent coin.
- **Prior**: what you believe before the data. Jeffreys' is a weak one.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-persistency/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-persistency). The passes contain modified Copernicus Sentinel data, 2019 to 2020. The aircraft's looks are from Cusworth et al. (2026).
