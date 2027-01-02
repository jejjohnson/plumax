---
title: "27.3 · On and off: episodes that last hours to days"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.3 On and off"
description: "Two looks a few minutes apart see the same leak twice. We measure how long a real gas site remembers that it was on, work out what twenty looks are worth, and compare three flight plans. Counting gives an error bar that is far too small, and a hidden switch repairs most of it where looks are crowded."
label: "ftm-on-and-off"
date: "2027-01-02"
keywords: ["methane", "persistency", "hidden Markov model", "two-state source", "duty cycle", "effective sample size", "revisit", "fit_persistence"]
---

+++ {"part": "abstract"}

If you look twice within a quarter of an hour, you don't have two looks. You have one, and a copy. How long do you have to wait until a look is news again? At a gas site that was watched every minute, a leak is on 39 % of the time. An hour after a look that saw one it's still on, or on again, in 68 % of the cases, after four hours in 54 %. A simple switch that turns on and off at random describes this with one time scale of two hours. With it we can say what looks are worth: twenty of them, a quarter of an hour apart, say as much as two. Then we send 200 made flight plans over the real record. If we count, the 90 % range for the share holds the truth in only 43 % of the cases, when four looks are flown within half an hour. With the switch in the model it's 86 %, at the price of an error bar that's nearly twice as wide. For the two plans that spread the looks it holds the truth in 75 to 79 %, since this site also has good and bad weeks. And with one look a day there's little left to gain from the switch. That's the real advice: spread your looks out.

+++

(ftm-on-and-off-problem)=
## The problem

An aircraft flies over a well pad, turns, and flies over it again nine minutes later. Both times there's a plume. In the log it says: 2 looks, 2 plumes. Is that more than "1 look, 1 plume"?

In [26.1](#ftm-seen-k-of-n) we counted $k$ plumes in $n$ looks, and the error bar shrank like $1/\sqrt{n}$. That's right if each look tosses its own coin. Nine minutes later it's the *same* coin, still lying on the table.

In climate data we know this as autocorrelation. Nobody would take a year of hourly sea surface temperatures and claim 8,760 independent samples. There's a *decorrelation time*, and it gives an effective number of samples. For leaks we need the same thing, for a signal that's only ever 0 or 1.

### Running example: the gas site, as one source

We use the record of [27.1](#ftm-same-hour) once more [@daniels2024]: 71 days, every minute, on or off. This time we don't care which machine leaks. From the air, the whole pad is one dot. We take the sensors' word for on and off, so a pause in the record can also be wind. That's fine here. We want to know how well *looks* recover what the record says, and the record knows its own share exactly: 39 %.

(ftm-on-and-off-idea)=
## The idea

**ELI5: is the shop open?** You call a shop and somebody picks up. You call again a minute later, and somebody picks up again. Have you learned that it's open on most days? No, you've learned that it's open *now*, twice. Call tomorrow, and next week. Those calls count.

So put a **switch** into the site. Nobody sees it. When it's off, it turns on at the rate $\alpha_\text{on}$. When it's on, it turns off at the rate $\alpha_\text{off}$.

:::{important} What a switch remembers

$$
\pi_\text{on} = \frac{\alpha_\text{on}}{\alpha_\text{on} + \alpha_\text{off}}
$$

$$
\begin{aligned}
&P(\text{on after } \Delta t \mid \text{on now}) \\
&\quad = \pi_\text{on} + (1 - \pi_\text{on}) \, e^{-(\alpha_\text{on} + \alpha_\text{off}) \Delta t}
\end{aligned}
$$
:::

Check the two ends. For $\Delta t = 0$ it's 1: it's on now. For a long $\Delta t$ it's $\pi_\text{on}$: today's look has been forgotten, and you're back at the share. In between, the memory fades with the time scale $1/(\alpha_\text{on} + \alpha_\text{off})$.

(The theory of the switch, and how to fit it by hand, is in [20.2 of the extremes series](https://jejjohnson.github.io/pyrox/xev-on-off/). We only use it here.)

:::{prf:algorithm} A share from looks that know each other
:label: ftm-on-and-off-alg

**Input:** the looks at a site, with their times, and for each the chance to see a leak and to be fooled ([26.2](#ftm-clear-looks)).

1. Take out the look that *found* the site. It says "on", because otherwise you wouldn't be here ([27.7](#ftm-found-leaking)).
2. For each step from one look to the next, use the switch to say how likely "on" is now.
3. Multiply over all looks. That's the likelihood of $\alpha_\text{on}$ and $\alpha_\text{off}$.
4. Put a wide prior on both, since a few looks can't settle two rates.
5. Sample, and give the range of $\pi_\text{on}$.
:::

(ftm-on-and-off-memory)=
## How long does a site remember?

(ftm-on-and-off-step-1)=
### Step 1: On now, on again later?

Go to every minute at which the site is on. Look again after 15 minutes, an hour, a day. How often is it on?

::::{figure}
:label: fig-ftm-on-and-off-again

:::{anywidget} figures/on_and_off.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "Chance that the site is on again, by the time since a look that saw it on. After 15 minutes 88 percent, after 1 hour 68, after 4 hours 54, after 12 hours 43, after 24 hours 52 and after 72 hours 46. The share of all time is 39 percent. The switch falls faster, to 40 percent after 8 hours"
}
:::

Move along the curve. Where it meets the grey line, the first look has been forgotten.
::::

| time since the first look | 15 min | 1 h | 4 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| on again | 88 % | 68 % | 54 % | 43 % | 52 % | 47 % |
| its range | 87 to 90 | 63 to 73 | 48 to 60 | 37 to 51 | 46 to 61 | 39 to 55 |
| the switch says | 93 % | 75 % | 46 % | 39 % | 39 % | 39 % |

One switch gets the first hours about right, with a time scale of **1.9 hours**. But look at the right half. After a day the site is on in 52 % of the cases, not in 39. Part of this is the clock: the same hour of the next day has the same air and the same habits ([27.1](#ftm-same-hour)). And even after three days it's still 46 % (38 to 54). So the site seems to have good weeks and bad weeks as well, and one switch can't say that. Keep this in mind for Step 4.

And how long is an episode? On average 2.2 hours, but half of them are over after one hour, and the longest lasted 18. "The mean" is a poor guide here.

(ftm-on-and-off-step-2)=
### Step 2: What are 20 looks worth?

If you know the time scale, you can compute how many *separate* looks would give the same error bar. For $n$ looks at a fixed gap $\Delta$, and with $r = e^{-(\alpha_\text{on} + \alpha_\text{off}) \Delta}$:

$$
n_\text{eff} = \frac{n}{1 + 2 \sum_{k=1}^{n-1} \left(1 - \frac{k}{n}\right) r^k}
$$ (ftm-on-and-off-eq-worth)

It's the same formula as for the mean of a red-noise time series in oceanography. The signal is 0 or 1, but its autocorrelation is an exponential all the same.

::::{figure}
:label: fig-ftm-on-and-off-worth

:::{anywidget} figures/on_and_off.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "How many separate looks twenty looks are worth, by the time between them. 6 minutes apart 1.4, 15 minutes apart 2.0, 1 hour apart 5.6, 4 hours apart 16 and from 16 hours on all twenty"
}
:::

For this site's switch. A site that remembers ten times as long needs ten times the gap.
::::

| twenty looks, each after | 15 min | 1 h | 2 h | 4 h | 8 h |
|---|---|---|---|---|---|
| are worth | 2.0 | 5.6 | 10 | 16 | 19 |

Twenty looks within five hours, a quarter of an hour apart: two looks. The fuel for the other eighteen was for nothing, if the share is what you wanted. (For the *rate* of the leak they're worth a lot, since their errors average out.)

(ftm-on-and-off-plans)=
## Three flight plans

(ftm-on-and-off-step-3)=
### Step 3: The same twenty looks, three ways

Now a test on the real record. We pick a random minute at which the site is on. That's the look that found it. After that we have money for twenty more, and three plans:

- **once a day**, for twenty days;
- **four a day, two hours apart**, on five days;
- **four a day within half an hour**, on five days. That's what you get when an aircraft flies back and forth.

(A "day" in the plans has 25 hours, so that the looks move through the clock. Otherwise we'd test [27.1](#ftm-same-hour) again. For the first plan that works well. The other two last five days, so their looks cover less of the clock.) We do this 200 times for each plan, and estimate the share in two ways. *Counting* treats all twenty as separate, as in 26.1. The other is plumax's `fit_persistence`, which has the switch.

::::{figure}
:label: fig-ftm-on-and-off-plans

:::{anywidget} figures/on_and_off.mjs
:css: figures/start.css

{
  "figure": "plans",
  "alt": "Six records of twenty looks for each plan, with the range for the share from counting and from the switch. With four looks within half an hour the looks come in blocks of the same colour, and the counted ranges often miss the true 39 percent"
}
:::

Blue is on. In the third plan the four looks of a day are nearly always alike.
::::

(ftm-on-and-off-step-4)=
### Step 4: Does the range hold the truth?

A 90 % range should hold the truth nine times out of ten.

::::{figure}
:label: fig-ftm-on-and-off-holds

:::{anywidget} figures/on_and_off.mjs
:css: figures/start.css

{
  "figure": "holds",
  "alt": "How often the 90 percent range holds the true share, in 200 records. Counting: 77 percent for one look a day, 56 percent for looks 2 hours apart and 43 percent for looks 9 minutes apart. With a switch: 79, 75 and 86 percent"
}
:::

Purple should reach the dashed line, and doesn't come near it for the crowded plans.
::::

| plan | counting holds the truth | its width | the switch holds it | its width |
|---|---|---|---|---|
| once a day | 77 % | 34 points | 79 % | 35 points |
| 4 a day, 2 h apart | 56 % | 31 points | 75 % | 41 points |
| 4 a day, within half an hour | **43 %** | 30 points | **86 %** | 53 points |

Read the third row first. Counting gives the *smallest* range of all, and it's wrong more often than right. The switch looks at the blocks of equal answers and says: these aren't twenty looks. It makes the range nearly twice as wide, and then it's right 86 % of the time.

Now the first row. With one look a day both do about the same, and neither reaches 90 %. Why not? It's the slow part of Step 1. Twenty days catch a good or a bad stretch of the 71, and a switch that forgets in two hours can't know it. If your site has weeks, no clever error bar replaces a second month.

And compare the widths. The crowd needs 53 points, one look a day 35, for the same twenty looks. **Here, spreading twenty looks over twenty days gave the narrower range, and made the model almost unnecessary.**

(ftm-on-and-off-code)=
## The code

:::{dropdown} A made site with a switch, and looks that come in fours
```python
import jax
import numpy as np
from plumax.population import PersistencePrior, fit_persistence
from scipy.stats import beta

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
on_rate, off_rate = 24 * 0.204, 24 * 0.319                            # per day, from the gas site
share, pace = on_rate / (on_rate + off_rate), on_rate + off_rate

day = np.arange(1, 6) * 25 / 24                                       # four looks within half an hour, on five days
times = np.r_[0.0, (day[:, None] + np.arange(4) * 0.15 / 24).ravel()]  # the first look found the site
records = 60
seen = np.ones((records, len(times)), bool)
for i in range(1, len(times)):
    fade = np.exp(-pace * (times[i] - times[i - 1]))
    seen[:, i] = rng.random(records) < share + (seen[:, i - 1] - share) * fade

k, n = seen[:, 1:].sum(1), len(times) - 1
low, high = beta.ppf(0.05, k + 0.5, n - k + 0.5), beta.ppf(0.95, k + 0.5, n - k + 0.5)
low, high = np.where(k == 0, 0, low), np.where(k == n, 1, high)

good = 0.999                                                          # the camera is (nearly) perfect
chance = np.stack([np.where(seen, 1 - good, good), np.where(seen, good, 1 - good)], -1)
fit = fit_persistence(np.tile(times, (records, 1)), chance, np.ones_like(seen), seen, np.zeros(records, int),
                      levels_kg_h=np.ones(1), prior=PersistencePrior(2.5, 1.4, 4.0, 1.4),
                      num_warmup=200, num_samples=200, key=jax.random.key(0))
for name, a, b in (("counting", low, high), ("with a switch", fit.pi_on_lo, fit.pi_on_hi)):
    print(f"{name:>13}: holds the true {share:.0%} in {np.mean((a <= share) & (share <= b)):.0%} of the records, {np.mean(b - a):.2f} wide")
```
:::

`PersistencePrior` takes the middle and the width of what you believe about the two rates, per day. We said: a site turns on about 2.5 times a day, give or take a factor of ten, and off about 4 times. With twenty looks this matters, so say what you chose.

(ftm-on-and-off-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one switch with one time scale | good weeks and bad weeks | on again after days, more often than the share | a range that's still too small; look for longer, or see [27.5](#ftm-drifting-rate) |
| episodes end at random | a tank truck comes at four | episodes of equal length | use the schedule |
| on means "can be seen" | small leaks, wind | short gaps within an episode | put the detection curve in, as in [26.2](#ftm-clear-looks) |
| the looks don't follow the leak | "we saw it, so we turned back" | many looks right after a find | keep the turn-backs apart, or [20.4](https://jejjohnson.github.io/pyrox/xev-panel-filter/) |
| the finding look is out | it's in the log like all others | a share that's too high | [27.7](#ftm-found-leaking) |

If you remember one thing: **count the episodes that your looks fell into, and not the looks.**

Next, in [27.4](#ftm-one-sets-off): what if one leak is the *reason* for the next?

(ftm-on-and-off-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\alpha_\text{on}, \alpha_\text{off}$ | how fast the switch turns on, and off | scalar | 1/hour |
| $\pi_\text{on}$ | share of the time on | scalar | – |
| $\Delta t$ | time between two looks | scalar | hour |
| $r$ | what is left of a look at the next one | scalar | – |
| $n$, $n_\text{eff}$ | looks, and the separate looks that they're worth | scalar | – |

:::

:::{dropdown} Words

- **Duty cycle**: the share of the time that something is on.
- **Hidden Markov model**: a state that nobody sees, with a memory of one step, and looks that tell something about it.
- **Decorrelation time**: how long until a new measurement is news.
- **Effective sample size**: the number of separate measurements that would give the same error bar.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence.
