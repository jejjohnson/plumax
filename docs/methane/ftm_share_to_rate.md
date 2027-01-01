---
title: "26.3 · From a fraction to a rate: binomial to Poisson"
subtitle: "Follow the methane · how often a site leaks"
short_title: "26.3 From a fraction to a rate"
description: "A share says how much of the time a site leaks. A rate says how many leaks begin in a day. Counting what look like new leaks gives an answer that depends on how often you look, by a factor of almost 500. We show how the two laws meet, what one more number you need, and when the whole idea of a rate breaks."
label: "ftm-share-to-rate"
date: "2027-01-02"
keywords: ["methane", "persistency", "Poisson process", "binomial", "event rate", "exposure", "revisit time", "Little's law", "fit_poisson_rate"]
---

+++ {"part": "abstract"}

"This site leaks 30 % of the time" and "two leaks begin here every day" are two different statements, and people who plan repairs need the second. Can you get it by counting new leaks in your pictures? No. At our well in Algeria there was *one* leak, ten months long, and counting gives 19, or 9, or 4, depending on how many of the passes you use. Over the Permian Basin the same kind of counting gives 19 new leaks per day at a source if the looks are nine minutes apart, and 0.04 if they're six days apart. To go from a share to a rate you need to know how long a leak lasts, and a few snapshots can't tell. Give it that, and the rate is a count divided by the time that the looks really covered. For a source that was seen on 3 of 13 looks we find just under three leaks a day, between 0.7 and 5.8. It works as long as leaks are shorter than the time between two looks.

+++

(ftm-share-to-rate-problem)=
## The problem

In [26.1](#ftm-seen-k-of-n) and [26.2](#ftm-clear-looks) we found a share: how much of the time a site leaks. Now somebody asks:

- How long until the next one begins?
- Will I see one if I stay for a day?
- Did it happen less often after the repair?

A share can't answer these. A site that leaks 30 % of the time could do so in one stretch of four months a year, or in ten short puffs every day. Same share, and a completely different life. What you need is a **rate**: how many leaks begin per day. We write it $\lambda$.

### Running example: a source that comes and goes

The well in Algeria leaked nearly without a break, so it's a poor example for a rate (and a good one for what goes wrong). So we add a second place, from the list in [26.1](#ftm-seen-k-of-n). An aircraft looked at 497 methane sources in the Permian Basin in the spring of 2024 [@cusworth2026]. One of them, number 96 on the list, had 13 looks on nine days. It was seen on the first three of these days, and then never again.

(ftm-share-to-rate-idea)=
## The idea

**ELI5: the neighbour's songs.** You know by now that your neighbour sings a fifth of the time. But how many *songs* a day is that? If each song lasts three minutes, it's about a hundred. If it's opera, it's two. You can't say it from the fifth alone. You need the length of a song.

An oceanographer would ask the same of eddies at a mooring. "There's an eddy here 20 % of the time" becomes "twelve eddies a year" only if you know how long one takes to pass.

The link between the two is simple. Say $\lambda$ leaks begin per day, and each lasts $D$ days. Then the site is on for a share of the time

:::{important} Share, rate and length

$$
\pi_\text{on} = \lambda D
$$ (ftm-share-to-rate-eq-little)

Check the units: leaks per day times days per leak is a pure number. And check a value: two leaks a day, of 3.6 hours each, are 7.2 hours a day, or 30 %.
:::

People who study queues call it Little's law. It holds on average for any mix of long and short leaks, as long as two don't overlap. If leaks can begin while another is still on, $\lambda D$ is a bit more than the share, since some hours are counted twice.

:::{prf:algorithm} From looks to a rate
:label: ftm-share-to-rate-alg

**Input:** $n$ looks, $k$ of them with a plume; the chance $p_d$ to see a leak; a typical length $D$.

1. Each look sees a leak if it began within the last $D$ hours. So mark these hours before each look.
2. Add up the hours that are marked, each only once, and take off the misses. An hour that one look covers counts $p_d$. One that two looks cover counts a bit more, $1 - (1 - p_d)^2$, since the second can see what the first missed. That's the time $T$: $n \, p_d \, D$ if the looks are further apart than $D$, and less if not.
3. Count leaks, and not plumes: two plumes within $D$ can be the same leak. The rate is $k / T$, and its range comes from the Poisson law.
4. Say which $D$ you used. Half the $D$ means twice the rate.
:::

(ftm-share-to-rate-limit)=
## Why Poisson?

(ftm-share-to-rate-step-1)=
### Step 1: Many short looks

In [26.1](#ftm-seen-k-of-n) the count followed the binomial law. Each look was a throw of a bent coin. Now chop the time finer and finer. Say we expect three leaks in a month. We can look at it as 5 long pieces with a leak in 60 % of them, as 50 pieces with one in 6 %, or as 1,000 pieces with one in 0.3 %.

::::{figure}
:label: fig-ftm-share-to-rate-limit

:::{anywidget} figures/share_to_rate.mjs
:css: figures/start.css

{
  "figure": "limit",
  "alt": "The binomial law with an expected count of three, for 5, 10, 20, 50 and 200 looks, beside Poisson's law. With 5 looks 22 percent of the chance lies elsewhere, with 50 looks 1.5 percent"
}
:::

Go through the buttons from left to right. The blue bars walk into the orange ones.
::::

For many short pieces $\Delta t$ the length of a piece drops out, and only the product stays:

$$
\text{Binomial}(n, \lambda \Delta t) \;\to\; \text{Poisson}(\lambda \, n \Delta t)
$$ (ftm-share-to-rate-eq-limit)

With 5 pieces the two laws still differ by 22 %, with 20 by 4 %, and with 1,000 by less than 0.1 %. That's why a rate is a better thing to carry around than a share. It doesn't care how you cut the time. You can add a week with three looks to a week with none.

(ftm-share-to-rate-wrong)=
## How not to do it

(ftm-share-to-rate-step-2)=
### Step 2: Count the starts

It's so tempting. Go through the record, and whenever a plume follows an empty look, write down "a new leak".

::::{figure}
:label: fig-ftm-share-to-rate-starts

:::{anywidget} figures/share_to_rate.mjs
:css: figures/start.css

{
  "figure": "starts",
  "alt": "The 106 looks at the well in a row, with a mark wherever a plume follows an empty look. Every look gives 19 starts, every second one 9.5, every fourth 5.3 and every eighth 3.5, while the share stays at 79 percent"
}
:::

Pull the slider, as if the satellite came less often. The share stays where it is. The starts don't.
::::

At our well the count says 19 new leaks with all 106 looks. With every second look it's 9 or 10, with every eighth 3 or 4. In truth people speak of *one* leak. About half of the empty looks in between are misses of our detector, and the other half may be short pauses ([26.2](#ftm-clear-looks)). Nobody can tell which are which.

So these starts mostly measure how often we miss and how often we look.

(ftm-share-to-rate-step-3)=
### Step 3: The same mistake, over a whole basin

Maybe that's just our well? Take all 497 sources in the Permian. Whenever a look saw nothing, see if the next look at the same source saw a plume. Call that a new leak, and divide by the time between the two.

::::{figure}
:label: fig-ftm-share-to-rate-gaps

:::{anywidget} figures/share_to_rate.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "New leaks per day at a source against the time between two looks, both in powers of ten. It falls in a straight line from 19 per day for looks 9 minutes apart to 0.04 for looks 6 days apart"
}
:::

Both axes go in powers of ten. A true rate would be a flat line.
::::

Looks nine minutes apart give 19 new leaks per day at a source. Looks six days apart give 0.04. That's a factor of almost 500, for the same sources in the same weeks.

The reason is in the share on which the next look saw a plume. It moves by a factor of two or so: 16 % after nine minutes, 38 % after a day, 27 % after six days. If you divide that by a time that grows a thousandfold, you get a line that falls. So whenever somebody gives you a leak rate per day, ask how often they looked.

(ftm-share-to-rate-right)=
## How to do it

(ftm-share-to-rate-step-4)=
### Step 4: Count the time that you really watched

A look is a snapshot. It takes a second. But it tells you about more than this second: if a leak lasts $D$ hours, a look sees every leak that began in the last $D$ hours. So each look *covers* $D$ hours, and with misses $p_d D$.

If no two looks are closer than $D$, then $n$ looks cover the time $T = n \, p_d \, D$, and we expect $\lambda T$ plumes. The rate is

:::{important} The rate

$$
\hat{\lambda} = \frac{k}{n \, p_d \, D}
$$ (ftm-share-to-rate-eq-rate)
:::

That's the same as $\hat{\pi}_\text{on} / D$. Nothing magic. But written as "events over time watched", it gets the range from the Poisson law: with a weak start, $\lambda \sim \text{Gamma}(k, T)$. That's what `fit_poisson_rate` in `plumax.population` does. You give it the catalogue and the time.

Now our source number 96, with 3 plumes in 13 looks. We need two numbers, and we take both from [chapter 20 of the extremes series](https://jejjohnson.github.io/pyrox/xev-panel-filter/), which works with the same flights. The aircraft sees a leak again nine minutes later in 76 % of the cases, so $p_d = 0.76$. And for sources that flicker, one leak lasts about 3.3 hours.

::::{figure}
:label: fig-ftm-share-to-rate-covered

:::{anywidget} figures/share_to_rate.mjs
:css: figures/start.css

{
  "figure": "covered",
  "alt": "The 13 looks at one source over 17 days, each with the stretch of time that it covers. If a leak lasts 3.3 hours the looks cover 32 hours in all, or 26 after taking off the misses, and three plumes make 2.7 leaks a day with a range from 0.7 to 5.8"
}
:::

Press the other lengths. The longer a leak lasts, the more time each look covers, and the fewer leaks you need to explain three plumes.
::::

Thirteen times 3.3 hours are 43. But five of the looks come less than 3.3 hours after the one before, and the hours that they share count only once. That leaves 32 hours. A single look misses a quarter of the leaks, but if the misses have nothing to do with each other, two looks that share an hour both miss a leak only once in 17 ($0.24^2$). With that, $T = 26$ hours. Three plumes in 26 hours are **2.7 leaks a day**, and the range goes from 0.7 to 5.8.

| if one leak lasts | 1 hour | 3.3 hours | 10 hours | 30 hours |
|---|---|---|---|---|
| hours covered, misses taken off | 9 | 26 | 71 | 187 |
| leaks seen | 3 | 3 | 3 | 2 |
| leaks per day | 7.9 | 2.7 | 1.0 | 0.3 |
| range | 2.2 to 17 | 0.7 to 5.8 | 0.3 to 2.1 | 0.05 to 0.6 |

Look at the table for a moment. The looks are the same in all four columns. (In the last one the first two plumes are less than 30 hours apart, so they count as one leak.) The range only covers the luck of three plumes in 13 looks. It doesn't cover that we don't know $D$, and that's the larger doubt. The looks alone give you the share, 30 %, and nothing else.

(Small print: the source is on the list *because* somebody saw it, which makes every such rate a little too high.)

(ftm-share-to-rate-step-5)=
### Step 5: When it breaks

So we merged looks that are close together. What if you don't, and count every plume as a leak of its own? We make sources that are on for 30 % of the time, let leaks last from a thirtieth to ten times the gap between two looks, and take 50 looks at each.

::::{figure}
:label: fig-ftm-share-to-rate-trial

:::{anywidget} figures/share_to_rate.mjs
:css: figures/start.css

{
  "figure": "trial",
  "alt": "How often the range for the rate holds the truth, against the length of a leak. It is 93 percent for leaks much shorter than the gap between two looks, 87 when they are equal, 68 at three gaps and 41 at ten"
}
:::

The second button shows the rate itself, next to what you'd get from counting starts.
::::

For short leaks the range holds the truth in 93 % of the records, as promised and a little more. If a leak lasts three gaps it's 68 %, and at ten gaps 41 %.

The rate is right *on average* even then, since {eq}`ftm-share-to-rate-eq-little` doesn't care. But several plumes in a row are then one leak, seen again and again. You think you have eleven independent plumes, and you have two. If you've ever averaged a current meter that samples every ten minutes and got a tiny error bar, you've met this. Fifty samples of a slow thing aren't fifty samples.

And counting starts? It's wrong everywhere except by accident. For short leaks it's stuck at 0.18 per gap, however many there are.

(ftm-share-to-rate-code)=
## The code

:::{dropdown} A rate from 3 plumes in 13 looks, with plumax
```python
import numpy as np
from plumax.population import EmissionCatalog, EmissionEvent, fit_poisson_rate

gaps = np.array([23.8, 142.6, 120.8, 0.9, 21.3, 2.3, 23.8, 25.3, 44.3, 0.3, 2.0, 0.4])   # hours between the 13 looks
at = np.r_[0, gaps.cumsum()]                                          # hours since the first look. The first three saw a plume
seen_again = 0.76
one = EmissionEvent(x=0.0, y=0.0, time=0.0, emission_rate=1.0, emission_std=0.1, tier="I")
for spell in (1.0, 3.3, 10.0, 30.0):                                  # hours that a leak lasts
    edges = np.sort(np.r_[at - spell, at])                            # a leak that begins in here …
    middle = (edges[1:] + edges[:-1]) / 2
    looks = ((at[:, None] > middle) & (at[:, None] - spell < middle)).sum(0)     # … so many looks can see
    watched = ((1 - (1 - seen_again) ** looks) * np.diff(edges)).sum() / 24      # days, without what they all miss
    leaks = 2 if spell > 23.8 else 3                                  # the first two plumes can be the same leak
    catalog = EmissionCatalog.from_events([one] * int(leaks))         # only their number matters here
    fit = fit_poisson_rate(catalog, area=1.0, duration=watched)
    low, high = fit.credible_interval(0.9)
    print(f"a leak lasts {spell:4.1f} h: {24 * watched:5.1f} h watched, {fit.rate_mean:.2f} leaks a day ({low:.2f} to {high:.2f})")

# the same source, watched more and more often: starts that we'd count, and the true rate
rng = np.random.default_rng(0)
spell, share, days = 3.3 / 24, 0.3, 2000
on = []
while sum(on) < days:                                                 # off, on, off, on …
    on += [rng.exponential(spell * (1 - share) / share), rng.exponential(spell)]
edges = np.cumsum(on)
for gap in (10 / 1440, 1 / 24, 1.0, 5.0):
    t = np.arange(0, days, gap)
    state = (np.searchsorted(edges, t) % 2 == 1) & (rng.random(len(t)) < seen_again)
    starts = (state[1:] & ~state[:-1]).sum() / days
    print(f"a look every {gap * 24:6.2f} h: {starts:6.2f} starts a day counted, share {state.mean() / seen_again:.0%}.  True rate: {share / spell:.2f}")
```
:::

The last lines show Step 3 again on a source that we made. The share is right for every gap. The count of starts is right only once, by luck, where misses and missed leaks happen to cancel.

(ftm-share-to-rate-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a leak is short against the gap | a steady leak, a daily satellite | plumes in rows | count leaks, not plumes, or use the share |
| we know how long a leak lasts | nearly always | a rate that follows your guess | look twice within hours, or put a sensor on the ground |
| leaks begin at random | a tank that is emptied every morning | always the same hour | a rate that follows the clock: chapter 27 |
| the rate is the same all the time | a repair | plumes at first, then none | our source 96 looks like that. See [26.4](#ftm-next-leak) |
| one leak at a time | a large site with many parts | shares near 100 % | treat each part as a site |

If you remember one thing: **a share needs only looks, but a rate needs to know how long a leak lasts.**

Next, in [26.4](#ftm-next-leak): we have a rate. How long until the next leak?

(ftm-share-to-rate-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda$ | how many leaks begin in a day | scalar | 1/day |
| $D$ | how long one leak lasts | scalar | day |
| $\pi_\text{on}$ | share of the time that the site leaks | scalar | – |
| $n$, $k$ | looks, and looks with a plume | scalar | – |
| $p_d$ | chance to see a leak when there is one | scalar | – |
| $T$ | time that the looks cover | scalar | day |
| $\Delta t$ | a short piece of time | scalar | day |

:::

:::{dropdown} Words

- **Rate**: events per time. Here leaks that *begin*, and not kilograms per hour.
- **Exposure**: the time that you really watched.
- **Poisson law**: the chances of 0, 1, 2 … events if they come at random and at a steady rate.
- **Spell**: one stretch with the leak on.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-persistency/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-persistency). The aircraft's looks are from Cusworth et al. (2026). The passes over the well contain modified Copernicus Sentinel data, 2019 to 2020.
