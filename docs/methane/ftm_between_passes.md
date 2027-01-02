---
title: "27.6 · The emission between overpasses: an Ornstein–Uhlenbeck process"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.6 Between overpasses"
description: "A satellite measures a landfill on Monday and comes back on Friday. What did it emit on Wednesday, and how sure can we be? We let the emission wander and come home, like a buoy on a mooring, and learn from 67 looks how fast it forgets. Then we test the error bar of a yearly mean."
label: "ftm-between-passes"
date: "2027-01-02"
keywords: ["methane", "persistency", "Ornstein-Uhlenbeck", "Kalman filter", "landfill", "yearly emission", "error bar", "satellite"]
---

+++ {"part": "abstract"}

A satellite looked at a landfill near Buenos Aires 67 times in 20 months and always saw a plume, between 9 and 77 t/h. How much did it emit on the days in between, and over the year? We let the logarithm of the emission be a wanderer that is pulled back to its mean, the Ornstein–Uhlenbeck process, and fit it with a Kalman filter. The emission itself moves by a factor of 1.5 up and down, and one look is off by a factor of 1.7. So most of the jumps in the record are the looks' and not the landfill's. It forgets in about 45 days, but anything from 6 to 512 fits. 23 other landfills together say the same. One look therefore helps little: it narrows the guess for the days after it from a factor of 1.48 to 1.37. The mean over the record is 20 t/h (19 to 22). And there's a trap. If 48 looks all fall in two months, the usual recipe for the error of a yearly mean holds the truth in 37 % of the cases in place of 90 %. An error bar that knows the memory holds it in 89 %, and says that these 48 looks are worth about as much as six that are spread out.

+++

(ftm-between-passes-problem)=
## The problem

To report a yearly emission you need a number for every day. A satellite gives you one for the days on which it passed, if it wasn't cloudy. What do you do with the others?

Most people take one of two recipes:

- **Hold the last value.** Monday said 32 t/h, so it's 32 until Friday.
- **Take the mean.** All looks together say 22 t/h, so it's 22 on every day.

Both can't be right. If an emission stays put for months, the last look knows a lot, and the mean mixes in old stories. If it jumps every hour, the last look is worth nothing on the next day. So the answer depends on *how fast the emission forgets*. And that can be learned from the looks.

You know this from sea level maps. Between two tracks of an altimeter, *optimal interpolation* leans on the nearby tracks with weights that come from a decorrelation scale, and goes back to the mean sea level far away from all of them. We do that here in time.

### Running example: Norte III

Norte III is a large landfill at the edge of Buenos Aires. The GHGSat satellites looked at it 67 times from April 2021 to December 2022 and saw a plume every time [@dogniaux2025]. So for once we don't have to worry about on and off. Each look has a rate and an error, which is mostly the wind's: typically a third of the rate.

(We had planned this one for a mine vent. But we found no open series of a vent with enough looks. Landfills are the nearest thing: large, always on, and they have looks in the table that saw nothing, too.)

(ftm-between-passes-idea)=
## The idea

**ELI5: a dog on a long leash.** The dog runs around, here and there. You can't say where it is in ten seconds. But it has a leash, and never gets further than that from the tree. If you saw it a moment ago, guess "about there". If you saw it an hour ago, guess "near the tree". How long is a *moment*? That depends on the dog.

Or in our world: a buoy on a mooring. Currents push it around, the anchor pulls it back.

:::{important} The Ornstein–Uhlenbeck process for the logarithm of the emission

Let $x(t) = \ln Q(t)$. After a time $\Delta t$:

$$
\begin{aligned}
x(t + \Delta t) &= \mu + r \, (x(t) - \mu) + \varepsilon \\
r &= e^{-\Delta t / \tau} \\
\varepsilon &\sim \mathcal{N}(0, \, (1 - r^2) \, \sigma^2)
\end{aligned}
$$
:::

$\mu$ is the tree, $\sigma$ the length of the leash, $\tau$ the moment. Right after a look $r$ is 1, and what we know is still fresh: the best guess lies between the look and the mean, nearer to whichever is more certain. Much later $r$ is 0, and the best guess is the mean, with the full spread $\sigma$ around it. We take the logarithm, since a rate can't be negative and its errors are factors.

And each look sees $x$ through its own error: $y_i = x(t_i) + e_i$ with $e_i \sim \mathcal{N}(0, s_i^2)$. That's a linear Gaussian model with one state, so a **Kalman filter** solves it exactly, in ten lines.

:::{prf:algorithm} What did it emit on Wednesday?
:label: ftm-between-passes-alg

**Input:** days, rates and errors of the looks.

1. Take logarithms: $y_i = \ln Q_i$, and $s_i$ = error over rate.
2. For a try of $\tau$, $\sigma$ and $\mu$, go from look to look: fade the belief towards $\mu$, then correct it with the look.
3. Add up how well each look was foretold. That's the likelihood.
4. Try many values, and keep each with its weight.
5. Run the filter forwards and the smoother backwards, for the curve between the looks.
6. For a mean over a year, draw many curves and average *each*. Then take the range.
:::

(ftm-between-passes-fit)=
## Norte III

(ftm-between-passes-step-1)=
### Step 1: The curve through the looks

::::{figure}
:label: fig-ftm-between-passes-curve

:::{anywidget} figures/between_passes.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "Emission of the landfill Norte III near Buenos Aires from April 2021 to December 2022. 67 looks between 9 and 77 tonnes an hour with errors of about a third, and a smooth curve with its range that stays between 15 and 29, highest at the end of July 2022"
}
:::

Dots are looks with their error, orange is what we believe about the days between them.
::::

The looks jump between 9 and 77 t/h. The curve hardly does. It stays between 15 and 29 t/h, and its highest point is at the end of July 2022, in the southern winter. The model has decided that most of the jumping belongs to the looks.

Is that right? We let the fit change the size of the reported errors, by a common factor. The best factor is 0.9 (0.8 to 1.1). So the errors in the table explain most of the jumps, and the landfill the rest.

| | Norte III |
|---|---|
| one look is off by (68 %) | 31 % (up to ×1.67 in 90 %) |
| the emission moves around its mean (68 %) | 24 % (up to ×1.48 in 90 %) |
| it forgets in | 45 days (6 to 512) |
| better than a constant emission by | 4.3 nats |

(ftm-between-passes-step-2)=
### Step 2: How long does it remember?

The third row isn't a printing error: 6 to 512 days. With 67 looks that are each off by a third, you can barely tell a landfill that forgets in a week from one that forgets in a year.

So we ask its relatives. 23 other landfills in the table have at least ten plumes each and were seen on 80 % of their looks. We let each have its own mean, and one common $\tau$ and $\sigma$.

::::{figure}
:label: fig-ftm-between-passes-memory

:::{anywidget} figures/between_passes.mjs
:css: figures/start.css

{
  "figure": "memory",
  "alt": "How many days the emission remembers, by the chance of each value. For Norte III it is broad, from 6 to 512 days, with the best value at 45. 23 other landfills together, with 472 looks, say 23 to 512 days, with the best value at 64"
}
:::

Both agree that it isn't hours or a few days. Neither says where it ends.
::::

472 more looks say: 23 to 512 days. Not hours, not days. It's weeks at least, and maybe seasons ([27.1](#ftm-same-hour) has found one). For a landfill this makes sense. Gas is made slowly in a heap of waste as large as a hill. A compressor would be another story, and we have no data to tell it.

(ftm-between-passes-step-3)=
### Step 3: What is one look worth, and for how long?

::::{figure}
:label: fig-ftm-between-passes-ahead

:::{anywidget} figures/between_passes.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "How far off the emission may be, as a factor, by the days since the last pass. Without any look 1.48. Directly after one look 1.37, after a week 1.40, after a month 1.45 and after half a year 1.48. The look alone is off by 1.67"
}
:::

Assume that we know the mean of the site. Then a single look helps a little, for a few weeks.
::::

| what we know | the emission is within a factor of |
|---|---|
| only the look itself | 1.67 |
| only the mean and the spread of the site | 1.48 |
| both, on the same day | 1.37 |
| both, a week later | 1.40 |
| both, a month later | 1.45 |

Surprised by the first two rows? If you know a site's history, you know its emission today *better than somebody who just measured it*. A look with an error of a third can't compete with a site that moves by a quarter. That's the same reason for which weather centres don't throw away their forecast when a new ship report comes in.

Turn it around for planning. If you want to know what this landfill emits *this week*, one pass isn't the way. Ten are, or a sensor at the fence. If you want its *mean*, spread out cheap looks over the year.

(ftm-between-passes-step-4)=
### Step 4: Against the two recipes

Does the filter forecast better than "hold the last value" and "take the mean"? We let all three guess each next look before it comes, 57 times (the first ten are for learning the mean).

| guess for the next look | typical error of $\ln Q$ | log score |
|---|---|---|
| hold the last value | 0.50 | −42.5 |
| the mean so far | 0.45 | −36.5 |
| **the filter** | **0.42** | **−29.5** |

The last value is the worst: it carries one look's error along as if it were news. The mean is close. The filter wins by 7 nats over 57 looks. It's real, but don't expect miracles. Even a perfect guess of the emission would miss the next look by 0.31, since that's the look's own error.

(ftm-between-passes-year)=
## The mean of a year

(ftm-between-passes-step-5)=
### Step 5: The same number of looks, two calendars

The mean over the 20 months, from the curves: **20.0 t/h (18.6 to 21.7)**. (We drew them with the best $\tau$ and $\sigma$, as if we knew those, so the range is a bit too narrow.) The plain mean of the looks is 22.0. Part of the difference is the logarithm: a look with a symmetric error in $\ln Q$ is more often far too high than far too low, and a plain mean keeps that.

And the error bar? The usual recipe is the scatter of the looks over $\sqrt{n}$. We test it with 400 made years of a landfill like this one. Once the looks are spread over the year, and once they all fall into two months. The curve gets a small gift here: it's told the true memory and spread of the made landfill. In real life it would have to learn them, and its range would be wider. That happens: a campaign, or a place with a rainy season.

::::{figure}
:label: fig-ftm-between-passes-few

:::{anywidget} figures/between_passes.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "How often a 90 percent range holds the true mean of the year. With looks in two months, the usual recipe holds it in 70 percent for 6 looks, 61 for 12, 50 for 24 and 37 for 48. The curve that forgets stays at 86 to 90 percent"
}
:::

Switch to "spread over the year": from 12 looks on the two nearly agree. The trouble comes from the calendar.
::::

| all looks in two months | the usual recipe holds the truth | its width | the curve holds it | its width |
|---|---|---|---|---|
| 6 | 70 % | 0.41 | 90 % | 0.67 |
| 12 | 61 % | 0.31 | 90 % | 0.59 |
| 24 | 50 % | 0.24 | 86 % | 0.55 |
| 48 | **37 %** | 0.17 | **89 %** | 0.52 |

(Widths are parts of the mean.) The more looks you take, the *worse* the usual recipe gets. Its range shrinks around the mean of those two months, and the year is somewhere else. The curve knows that it hasn't seen the other ten months. Its range stops shrinking at about 0.5.

Compare: six looks that are spread over the year give a range of 0.50. So 48 looks in two months are worth about as much as six in twelve. It's [27.3](#ftm-on-and-off) again, now for the *how much* instead of the *on or off*.

One thing none of this covers: if the wind data are 15 % too high at this place, then all looks are too high together, and so is every mean. An error bar made from the scatter of looks can't see what they share ([2.3](#ftm-which-wind)).

(ftm-between-passes-code)=
## The code

plumax has no such process yet. With one state you don't need a library.

:::{dropdown} A Kalman filter for the emission of a made landfill
```python
import numpy as np

rng = np.random.default_rng(6)
mean, spread, memory, error = np.log(20), 0.24, 45.0, 0.31            # like Norte III
days = np.sort(rng.choice(600, 67, replace=False)).astype(float)

x = np.zeros(601)                                                     # the truth, day by day
x[0] = mean + spread * rng.normal()
keep = np.exp(-1 / memory)
for t in range(1, 601):
    x[t] = mean + keep * (x[t - 1] - mean) + spread * np.sqrt(1 - keep**2) * rng.normal()
y = x[days.astype(int)] + error * rng.normal(size=67)


def walk(memory, spread, mean, until=None):
    """Go from look to look. The log likelihood, and the belief on the day `until`."""
    m, v, last, total = mean, spread**2, days[0], 0.0
    for day, look in zip(days, y, strict=True):
        if until is not None and day > until:
            break
        r = np.exp(-(day - last) / memory)                            # fade towards the mean
        m, v = mean + r * (m - mean), r**2 * v + (1 - r**2) * spread**2
        off = v + error**2                                            # how far off may this look be?
        total -= 0.5 * (np.log(2 * np.pi * off) + (look - m) ** 2 / off)
        gain = v / off                                                # correct with the look
        m, v, last = m + gain * (look - m), (1 - gain) * v, day
    if until is not None:
        r = np.exp(-(until - last) / memory)
        m, v = mean + r * (m - mean), r**2 * v + (1 - r**2) * spread**2
    return total, m, v


tries = [(t, s, u) for t in (3.0, 10.0, 30.0, 90.0, 270.0) for s in (0.1, 0.2, 0.3, 0.5) for u in np.log([16, 18, 20, 22, 25])]
scores = np.array([walk(*v)[0] for v in tries])
weight = np.exp(scores - scores.max())
weight /= weight.sum()
best = tries[int(scores.argmax())]
print(f"best: forgets in {best[0]:.0f} days, spread {best[1]}, mean {np.exp(best[2]):.0f} t/h")
for t in (3.0, 10.0, 30.0, 90.0, 270.0):
    print(f"  memory of {t:3.0f} days: {sum(w for w, v in zip(weight, tries, strict=True) if v[0] == t):.0%}")

day = days[30] + 3                                                    # three days after a look
_, m, v = walk(*best, until=day)
low, high = np.exp(m + np.array([-1.645, 1.645]) * np.sqrt(v))
print(f"day {day:.0f}: {np.exp(m):.0f} t/h ({low:.0f} to {high:.0f}), truth {np.exp(x[int(day)]):.0f}, last look {np.exp(y[30]):.0f}")
```
:::

Look at the chances of the memory. We made this landfill with 45 days, and 67 looks can't tell that from 3 or 270. That's why Step 2 asked the other landfills. The guess for a day, with its range, suffers little from it.

(ftm-between-passes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the emission wanders around a mean | the landfill gets a gas collection | one step, and a mean that fits neither side | two means, and a date |
| it's always on | wells, tanks | looks with no plume | a switch first ([27.3](#ftm-on-and-off)), then this for the hours when it's on |
| the looks' errors are separate | the same bad wind at this place | nothing at all | an error that all looks share |
| one memory for everything | a fast and a slow part | a best $\tau$ between the two | add a second process |
| passes don't choose their days | clouds in the wet season, and wet waste makes more gas | dry days only | say so, or use the weather |

If you remember one thing: **ask how long the thing you measure remembers. It tells you what a look is worth tomorrow, and how many of your looks are really different.**

Next, in [27.7](#ftm-found-leaking): all these sites have something in common. Somebody noticed them.

(ftm-between-passes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $Q(t)$ | emission | function | t/h |
| $x(t)$ | its logarithm | function | – |
| $\mu$ | mean of the logarithm | scalar | – |
| $\sigma$ | spread of the logarithm around it | scalar | – |
| $\tau$ | how long the emission remembers | scalar | day |
| $r$ | what's left after a time $\Delta t$ | scalar | – |
| $y_i, s_i$ | logarithm of a look's rate, and its error | $(n,)$ | – |

:::

:::{dropdown} Words

- **Ornstein–Uhlenbeck process**: a random walk with a leash. In discrete time it's the AR(1) process, or red noise.
- **Kalman filter**: a running best guess that fades with time and is corrected by each measurement.
- **Smoother**: the same, but it also uses the looks that came later.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The looks are from Dogniaux et al. (2025), [on Zenodo](https://zenodo.org/records/16641834), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The figures made from them are shared under the same licence.
