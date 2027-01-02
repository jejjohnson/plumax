---
title: "34.5 · Global statistics: giants, small leaks, diffuse gas"
subtitle: "Follow the methane · the planet's plumes"
short_title: "34.5 Global statistics"
description: "How much of the world's methane comes from a few giants, how much from a million small leaks, and how much from no leak at all? We add up TROPOMI's plumes of a year, show why each satellite finds most gas just above what it can see, and use the world's budget to say how much small leaks can add at most."
label: "ftm-global-statistics"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "power law", "size distribution", "Hill estimator", "detection limit", "global budget"]
---

+++ {"part": "abstract"}

People let go of some 320 Tg of methane a year. How much of it could you stop by closing a few valves? We start with the giants. The 2,974 plumes that TROPOMI saw in 2021 add up to 11 Tg a year, and half of that comes from 40 squares of the map. With the plumes that it missed, leaks above 25 t/h carry some 16 Tg. Then we ask about the small ones. Planes, Tanager-1 and EMIT see thousands of them, but each instrument finds most gas in leaks just above its own limit, so no list shows the true mix. If leaks follow a power law, its exponent decides everything: with 1.6, small leaks add 6 Tg, and with 2.4 they add 180. The second can't be, since coal, oil, gas and waste together let go 169. So all that leaks is at most about half of what people do. The rest has no valve: cows, rice, and then the swamps.

+++

(ftm-global-statistics-problem)=
## The problem

This chapter has looked for plumes all over the planet. Now somebody asks the question that it was all for:

**How much of the world's methane comes from a few giants, how much from a million small leaks, and how much from no leak at all?**

It matters. Giants are easy: find them, call the company, close the valve. A million small leaks need a million visits. And nobody can close a swamp.

### Running example: the world

Here's what we know from others, all for a recent year:

| | Tg a year |
|---|---|
| everything that goes into the air, [31.1](#ftm-one-box) | about 610 |
| people, by the lists of EDGAR for 2021 | 321 |
| of it coal, oil and gas | 109 |
| of it waste: landfills and sewage | 60 |
| of it livestock | 124 |
| of it rice | 25 |

One Tg is a million tons. And a leak of 1 t/h that never stops makes 0.0088 Tg in a year.

From this chapter we take TROPOMI's 2,974 plumes [@schuit2023], and the number of clear looks from [34.1](#ftm-scan-the-world). From [34.4](#ftm-tip-and-cue) we take 35,000 plumes of Carbon Mapper's planes, of Tanager-1 and of EMIT [@carbonmapper2026].

(ftm-global-statistics-idea)=
## The idea

**ELI5: how much do all fish weigh?** You throw out a net with large holes and catch whales. Then one with small holes, and you catch herring. In both nets most of the catch is just a bit larger than the holes. If you only own the first net, you'd say that the sea is full of whales. To know the truth, you need to know how the number of fish grows as they get smaller. And someone should tell you how much all the fish eat, so that you don't count more of them than the sea can feed.

```
 number
 of leaks
  │█
  │█▅
  │██▃             what TROPOMI
  │███▂▁             can see
  │██████▄▃▂▁▁│▁▁▁▁▁▁▁▁▁▁▁▁
  └───────────┴───────────── size
   Q_min     Q_c         Q_max
   a million small     few giants
```

You have seen this elsewhere. Waves in the ocean have a spectrum, and an altimeter only sees the long ones. If you want the energy of all of them, you need the slope of the spectrum below what you can see.

:::{prf:algorithm} From plumes to a planet
:label: ftm-global-statistics-alg

**Input:** plumes with their size $Q_i$, the number of clear looks at each place, and the chance to see a plume of each size.

1. Add up the giants: each plume counts for the share of looks in which it was there ([Step 1](#ftm-global-statistics-step-1)).
2. Let each plume stand for those of its size that were missed ([Step 2](#ftm-global-statistics-step-2)).
3. Ask other instruments how the number of leaks falls with their size ([Step 4](#ftm-global-statistics-step-4)).
4. Draw that law on to the small leaks, for several slopes ([Step 5](#ftm-global-statistics-step-5)).
5. Throw out the slopes that give more gas than there is ([Step 6](#ftm-global-statistics-step-6)).
:::

(ftm-global-statistics-giants)=
## The giants

(ftm-global-statistics-step-1)=
### Step 1: Add them up

You can't just add up the 2,974 plumes. A plume of 30 t/h on one day isn't 30 t/h for a year. But if we looked at a place on $n$ clear days and saw it once, then it's there in about one of $n$ looks. So its share of the mean is $Q_i / n_i$, and the sum is

$$
M_\text{seen} = \sum_i \frac{Q_i}{n_i}
$$

where $n_i$ is the number of clear looks at the place of plume $i$ in 2021, typically 124. A source on the coast is seen by its land, so we take the best of the squares around it. This gives **11.4 Tg a year**, and 9.6 to 13.6 if we draw the places again and again.

| | Tg a year |
|---|---|
| landfills and cities | 3.9 |
| coal | 2.7 |
| gas | 2.5 |
| oil | 2.1 |

It sits in few places. There were plumes in 604 squares of 1°, and **40 of them hold half**. That's what makes giants such a good target. It's also why the range is so wide: change one of the forty, and the sum moves.

(ftm-global-statistics-step-2)=
### Step 2: What did it miss?

In [34.1](#ftm-scan-the-world) we put plumes of our own into real tiles. Here we only count those with clear readings near the source. Then the network saw 47 % of them at 20 to 32 t/h, and 71 % at 50 to 100. So each plume on the list stands for more than one. If a plume of this size is seen with chance $P(Q_i)$, it counts for $1/P(Q_i)$:

$$
M = \sum_i \frac{Q_i}{n_i\, P(Q_i)}
$$

Survey people know this as the Horvitz–Thompson rule. It only works as long as $P$ isn't tiny, or else one lucky plume stands for hundreds. So we stop at 25 t/h:

| Leaks above | as seen | with the missed ones |
|---|---|---|
| 100 t/h | 3.0 Tg | 4.6 Tg |
| 50 t/h | 7.0 Tg | 10 Tg |
| 25 t/h | 10 Tg | **16 Tg** |

Take the 16 with care. The chance is the one of our network, and not of the people who made the list. It's the mean over all winds, for a plume in one tile, and in a real scan a plume gets up to four. A cloudy day is already left out of $n_i$, so it mustn't count as a miss once more. And we let clear days at half past one stand for all hours. Something between 10 and 25 is what we'd defend.

The word "leak" is also generous. One of TROPOMI's pixels holds 35 to 50 km² and a plume in it may be a whole gas field or a city with five landfills.

Still, even 25 Tg is less than a tenth of what people let go. So where's the rest?

(ftm-global-statistics-small)=
## The small ones

(ftm-global-statistics-step-3)=
### Step 3: Every net has its own fish

Let's look at the other instruments. For each, we take all plumes that it has ever seen and ask how large the leaks are in which it found its gas.

::::{figure}
:label: fig-ftm-global-statistics-sizes

:::{anywidget} figures/global_statistics.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "The share of the methane that each instrument has seen, by the size of the leak. Four hills side by side: planes peak at 650 kilograms an hour, Tanager-1 at 2.7 tonnes, EMIT at 3.7 tonnes and TROPOMI at 65 tonnes an hour. They hardly overlap with TROPOMI's"
}
:::

Where each instrument finds its gas. Each bin is a third wider than the last.
::::

| | Plumes: usual size | most of the gas at | the largest tenth holds |
|---|---|---|---|
| planes | 0.25 t/h | 0.65 t/h | 43 % |
| Tanager-1 | 0.75 t/h | 2.7 t/h | 39 % |
| EMIT | 1.8 t/h | 3.7 t/h | 34 % |
| TROPOMI | 32 t/h | 65 t/h | 31 % |

Four instruments, four answers to "how large is a usual leak?". Each has its hill just above its own limit. To the left the instrument goes blind. To the right there aren't many leaks. **The hill tells you at least as much about the net as about the fish.** They also look at different places, and at pieces of different size: a valve for a plane is a whole field for TROPOMI.

"The top tenth of leaks makes 40 % of the gas" is a sentence you read a lot. Now you see what it means: the top tenth of those that this instrument could see.

(ftm-global-statistics-step-4)=
### Step 4: Is there one law for all sizes?

The usual guess is a **power law**. The number of leaks falls with their size as

$$
f(Q) \propto Q^{-a}
$$

With $a = 2$, leaks ten times smaller are a hundred times as many in each kg/h, and each factor of ten in size carries the same gas. With $a$ below 2 the giants win, with $a$ above 2 the small ones.

For plumes above a cut $Q_0$, the best $a$ has a formula. It's called Hill's estimator:

$$
\hat a = 1 + \frac{N}{\sum_i \ln (Q_i / Q_0)}
$$

If it's a true power law, then it doesn't matter where you cut. So we cut at up to four places, as long as 100 plumes are left:

::::{figure}
:label: fig-ftm-global-statistics-tail

:::{anywidget} figures/global_statistics.mjs
:css: figures/start.css

{
  "figure": "tail",
  "alt": "The exponent of the power law for each instrument, by where the tail begins. It rises with the cut everywhere: for planes from 2.20 above 270 kilograms an hour to 3.65 above 2.2 tonnes, for Tanager-1 from 2.38 to 3.56, for EMIT from 2.69 to 3.52, and for TROPOMI from 2.66 above 37 tonnes an hour to 3.52 above 73"
}
:::

The exponent, by where we begin to count. A true power law would give the same number in each row of one colour.
::::

It does matter. In every instrument the exponent climbs as we cut higher, from about 2.2 or 2.7 to 3.5. A bell curve in $\ln Q$ bends like that, and at the low cuts it fits much better. So within one instrument's view there's no power law.

We can think of two reasons, and they pull the same way. Real leaks may have a largest size: a compressor can't lose more gas than runs through it. And near its limit, an instrument misses many small leaks, so the curve is too flat there. This lowers the exponent at low cuts. So the true one just above the limit is probably steeper than what we read there.

You can't read the slope of all leaks from one list. We need another handle.

(ftm-global-statistics-all)=
## All of them

(ftm-global-statistics-step-5)=
### Step 5: Draw the line to the left

So let's turn it round. We don't know $a$, but we can say what each $a$ would mean. Call the gas in leaks from $x$ to $y$

$$
G(x, y) = \int_x^y Q\, f(Q)\, \mathrm{d}Q
$$

Our giants reach from $Q_c = 25$ to $Q_\text{max} = 477$ t/h. The small leaks begin at $Q_\text{min} = 0.1$ t/h, about what a good sharp satellite can see. Then the share of the giants is

$$
S = \frac{G(Q_c, Q_\text{max})}{G(Q_\text{min}, Q_\text{max})}
$$

and we know that $G(Q_c, Q_\text{max})$ is 16 Tg. Move the slider:

::::{figure}
:label: fig-ftm-global-statistics-budget

:::{anywidget} figures/global_statistics.mjs
:css: figures/start.css

{
  "figure": "budget",
  "alt": "Four bars in teragrams a year: giants above 25 tonnes an hour with 16, leaks from 0.1 to 25 tonnes an hour with 29 if the exponent is 2, all from coal, oil, gas and waste with 169, and all that people let go with 321. A slider changes the exponent, and the second bar grows from 4 to 300"
}
:::

How much small leaks add, for the exponent that you pick.
::::

| Exponent $a$ | Small leaks | Share of the giants |
|---|---|---|
| 1.6 | 6 Tg | 72 % |
| 1.8 | 13 Tg | 55 % |
| 2.0 | 29 Tg | 35 % |
| 2.2 | 70 Tg | 18 % |
| 2.4 | 180 Tg | 8 % |

From 1.6 to 2.4 the small leaks grow thirtyfold. So if somebody tells you that "super-emitters make up half of all leaks", ask two things: from which size on, and how do they know the slope?

(ftm-global-statistics-step-6)=
### Step 6: Let the budget have a say

Now the other end helps. A leak from a well, a mine, a pipe or a landfill is in the lists under coal, oil, gas and waste. Together they let go 169 Tg. Giants and small leaks can't be more than that:

$$
16 + M_\text{small} \le 169
$$

So small leaks are at most 153 Tg. That's a real limit on the gas, and we got it without seeing a single small leak. If one exponent held all the way from 0.1 to 477 t/h, it could be at most **2.37**. Step 4 says that it doesn't hold, so read $a$ as a mean slope. Push the slider over 2.37, and you'd have more leaks than gas. The lists have errors too, of course. If the 169 were 200, the limit would be 2.40. It hardly moves, since the curve is so steep.

From below, we have a count. GHGSat's satellites found 8.3 Tg a year at 3,114 sites of oil, gas and coal, all above 0.1 t/h [@jervis2025]. That's what they saw at places where they looked, so there's at least that much.

**So small leaks add something between about 8 and 150 Tg a year.** The 8 is soft, since a few of those sites may be giants. That's a wide range, and we won't pretend it's less. To narrow it you need sharp eyes at places that nobody has chosen for their leaks, as in [34.4](#ftm-tip-and-cue).

(ftm-global-statistics-step-7)=
### Step 7: No leak at all

| | Tg a year | Share of 610 |
|---|---|---|
| giants above 25 t/h | about 16 | 3 % |
| all else from coal, oil, gas and waste | 153 | 25 % |
| cows, sheep and rice | 149 | 24 % |
| nature: swamps, lakes, fires | about 290 | 48 % |

The last row is what's left of 610, and it's the least certain. The lists by sector don't add up to what the air tells us, and people have argued about the gap for twenty years [@saunois2025].

So here's the answer to the question of this chapter. **About 3 % of the world's methane comes from giants that a wide satellite can see in one pass. Up to a quarter comes from smaller leaks and from landfills and sewers. And at least seven tenths come from no leak at all.**

Is it worth it then, to chase plumes? Yes. We saw that 40 squares hold half of TROPOMI's gas. A few hundred fields, mines and landfills make as much methane as two thirds of the world's rice, and they're much easier to fix. But no satellite that looks for plumes will ever see most of the methane. For that you need the whole air, and [chapter 32](#ftm-ch32) turns it into maps.

(ftm-global-statistics-code)=
## The code

Both lists are open. So you can measure the exponents and do the sum with the budget yourself, in a few seconds.

:::{dropdown} The size of leaks, from two open lists
```python
import csv
import io
import urllib.request

import numpy as np

tropomi = "https://zenodo.org/records/8087134/files/Schuit_etal2023_TROPOMI_all_plume_detections_2021.csv?download=1"
mapper = "https://api.carbonmapper.org/api/v1/catalog/plume-csv?limit=10000&plume_gas=CH4&instruments=tan"


def read(urls, name, to_tons):
    """The leaks of an open list, in t/h. A plume without a rate isn't a leak of zero."""
    rows = []
    for url in urls:
        with urllib.request.urlopen(url, timeout=300) as page:
            rows += csv.DictReader(io.StringIO(page.read().decode()))
    q = np.array([float(row[name] or "nan") * to_tons for row in rows])
    return np.sort(q[q > 0])[::-1]


def exponent(q, low):
    """The a of a law Q^-a for the leaks above low, and their number."""
    q = q[q >= low]
    return 1 + len(q) / np.log(q / low).sum(), len(q)


lists = {
    "TROPOMI": (read([tropomi], "source_rate_t/h", 1), (25, 50, 100)),
    "Tanager-1": (read([f"{mapper}&offset={k}" for k in (0, 10_000, 20_000)], "emission_auto", 1e-3), (1, 2, 4)),
}
for name, (q, lows) in lists.items():
    print(f"{name}: {len(q)} plumes, the top tenth holds {q[: len(q) // 10].sum() / q.sum():.0%} of the gas")
    for low in lows:
        print("   above {} t/h: exponent {:.1f} from {} plumes".format(low, *exponent(q, low)))

# what leaks from 0.1 to 25 t/h add to giants of 15.5 Tg a year (25 to 477 t/h)
gas = lambda a, x, y: np.log(y / x) if a == 2 else (y ** (2 - a) - x ** (2 - a)) / (2 - a)
for a in (1.6, 2.0, 2.4):
    print(f"exponent {a}: small leaks {15.5 * gas(a, 0.1, 25) / gas(a, 25, 477):.0f} Tg a year")
```
:::

On 2 January 2027 it gave, for TROPOMI, exponents of 2.3, 3.0 and 4.0 above 25, 50 and 100 t/h, and for Tanager-1 2.5, 2.9 and 3.3 above 1, 2 and 4 t/h. They climb, as in Step 4. Then it prints 6, 29 and 181 Tg for the small leaks.

(ftm-global-statistics-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one plume is one leak | a gas field in one pixel | too many giants, too few small leaks | a sharp look, [34.4](#ftm-tip-and-cue) |
| clear days stand for all hours | valves that open in the morning | a sum that's too low or too high | clocks, [27.1](#ftm-same-hour) |
| the chance to see a plume is known | a list made in another way | a wrong factor of two | put plumes into *their* chain, [25.3](#ftm-metered) |
| one exponent from 0.1 to 477 t/h | a bend in between | small leaks off by several times | say the range, not the middle |
| the lists of sectors are right | oil and gas that nobody reports | a limit that's too tight | the air decides, [chapter 32](#ftm-ch32) |

If you remember one thing: **a list of plumes tells you as much about the satellite as about the leaks. Giants are few and worth the hunt, but most of the world's methane has no valve.**

This is the last tutorial of the chapter. To see what the whole air says about it, go on to [chapter 32](#ftm-ch32).

(ftm-global-statistics-words)=
## Words and symbols

:::{dropdown} Words

- **Tg**: a teragram, a million tons. A leak of 1 t/h all year makes 0.0088 Tg.
- **$Q_i$**: the size of plume $i$, in t/h.
- **$n_i$**: the number of clear looks at its place in 2021.
- **$P(Q)$**: the chance that a plume of this size is seen, from plumes that we put in.
- **$M_\text{seen}$, $M$**: the gas of the giants in a year, as seen and with the missed ones, in Tg.
- **$f(Q)$**: how the number of leaks falls with their size.
- **$a$**: the exponent of a power law.
- **$Q_0$, $N$**: where a tail begins, and how many plumes are in it.
- **$Q_\text{min}$, $Q_c$, $Q_\text{max}$**: the smallest leak that we count, what TROPOMI can see, and the largest: 0.1, 25 and 477 t/h.
- **$G(x, y)$**: the gas in leaks between two sizes.
- **$S$**: the share of the giants in all leaks.
- **Diffuse**: gas that seeps out over a wide area, without a plume.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-plumes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-plumes). The plumes of 2021 are open data of SRON (CC BY 4.0). Plumes of the planes and the sharp satellites: Carbon Mapper, data.carbonmapper.org.
