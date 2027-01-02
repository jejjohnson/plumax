---
title: "27.5 · A rate that drifts: log-Gaussian Cox"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.5 A rate that drifts"
description: "The leaks of a tank battery come in bunches. Two tutorials gave two explanations. Here's a third: nothing remembers anything, and the rate itself wanders up and down for reasons nobody wrote down. We let it compete with the echo on weeks that neither has seen, and it does a bit better. Then we ask how sure that makes us."
label: "ftm-drifting-rate"
date: "2027-01-02"
keywords: ["methane", "persistency", "log-Gaussian Cox process", "overdispersion", "latent intensity", "hidden Markov model", "forecast", "Brier score"]
---

+++ {"part": "abstract"}

The tanks of our gas site had three leaks in the first week and fifteen in the sixth. In 27.2 we said that they remember their last leak. In 27.4 we said that each leak sets off others. Here's a third story: nothing remembers anything, and the rate of leaks wanders, like the strength of a current that nobody measured. We write it down as a log-Gaussian Cox process and let it compete. On hidden tenths of the record, the echo beats a steady rate by 27 nats, the drift by 34, and both together by 33. So once the rate may drift, the echo adds nothing. At the other four machines none of them helps much. Is a lead of seven nats enough? We make records in which the answer is known. Where leaks do set off leaks, the drift took the lead in 2 of 40 records, and never by as much as a nat. At the tanks it's six on the same terms, so an echo alone is hard to believe. Where the rate drifts, it takes the lead in 30 of 40, mostly by little, so a shorter lead would have said nothing. And the methods of 27.2 and 27.4, alone with a drift, report a memory (a shape of 0.70) and an echo (1.3) that aren't there. For tomorrow all this buys you little: the drift forecasts the next day's leak no better than the count of the last week, and neither beats saying fifty-fifty.

+++

(ftm-drifting-rate-problem)=
## The problem

Let's count leaks at the tanks, week by week: 3, 2, 1, 6, 10, 15, 12, 11, 6, 1. Something was different in early October. Was it warmer? Did they pump more? Was a seal worn and then replaced in the last week of October? The record doesn't say.

It's a familiar spot for an oceanographer. The eddy kinetic energy of a region goes up for two months, and you don't have the winds, the stratification or the mooring that would tell you why. You still want to describe it, and not pretend that it's a constant. So you draw a smooth curve through it, with an error bar.

For events the trouble is that you never see the curve. You see points. And we already have two other explanations for points in bunches, [a memory](#ftm-recharge) and [an echo](#ftm-one-sets-off). Which one do we believe?

### Running example: the tanks, and their four neighbours

The same gas site, 71 days, five machines [@daniels2024]. The tanks are the interesting one: 68 leaks after joining. The other four are our control group. They stand in the same weather, under the same sensors and the same plume model. If the bunches were made by the wind or by the method, they'd show up there too.

(ftm-drifting-rate-idea)=
## The idea

**ELI5: three buses at once.** Three buses come at once. One story: the first bus is late, collects all the passengers, gets slower, and the second one catches up. The buses act on each other. Another story: there was a traffic jam, and it let go. The buses don't know of each other, but the *road* changed. If you only see the times at the stop, both look the same. But a traffic jam would hold up the next ten buses too.

:::{important} A log-Gaussian Cox process

$$
\begin{aligned}
\lambda(t) &= \lambda_0 \, e^{\sigma z(t)} \\
z &\sim \text{Gaussian process, memory } \tau \\
\text{leaks} &\sim \text{Poisson process, rate } \lambda(t)
\end{aligned}
$$
:::

Here $z(t)$ is a smooth random curve with mean 0 and spread 1, that forgets with a time $\tau$. The exponential keeps the rate positive. $\sigma$ says how wildly it swings: at $\sigma = 1.4$ a good week and a bad one easily differ by a factor of 16. At $\sigma = 0$ we're back at a steady rate.

The leaks don't act on each other at all. They only *tell* us about the curve. The name has two halves: Cox processes have a random rate, and this one has a Gaussian logarithm. How such a curve is learned in general is in [17.1 of the extremes series](https://jejjohnson.github.io/pyrox/xev-cox-process/).

:::{prf:algorithm} Does the rate drift?
:label: ftm-drifting-rate-alg

**Input:** the leaks of a machine by the hour, and the part of each hour in which a new leak would be noticed.

1. Put $z$ on a grid of 101 values from −3.5 to 3.5. Write down the chance to go from each value to each other one in an hour, for a memory $\tau$.
2. Walk through the record. In each hour, move the belief about $z$ with this table, and multiply it with the Poisson chance of what the hour showed.
3. The sum of it all is the likelihood of $\lambda_0$, $\sigma$ and $\tau$. Try a grid of those.
4. Add an echo to the rate, and do it again. Then an echo without a drift.
5. Compare the four on hidden tenths of the record.
6. Try all methods on made records for which you know the answer, and count how often the right one wins.
:::

(In step 2 the grid makes it exact, up to its spacing. It's a *hidden Markov model* with 101 states, and it does for points what a Kalman filter does for Gaussian numbers.)

(ftm-drifting-rate-tanks)=
## The tanks

(ftm-drifting-rate-step-1)=
### Step 1: Is it more than chance?

Even a steady rate gives uneven counts. Three leaks in one week and seven in the next are nothing special. So compare the scatter of the counts with what a steady rate would do. For a Poisson process, the variance of a count equals its mean, and the ratio of the two is 1.

::::{figure}
:label: fig-ftm-drifting-rate-uneven

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "uneven",
  "alt": "How much the counts of leaks scatter, over what a steady rate would give, by the length of the window. At the tanks 1.2 for 6 hours, 2.1 for a day, 6.3 for a week and 10.6 for two weeks. At the other machines it stays between 0.6 and 2.3"
}
:::

The longer the window, the larger the ratio at the tanks. Blue is the tanks, the other lines are the four machines that serve as controls.
::::

At the tanks the weekly counts scatter **6.3 times** as much as chance. At the four others it's 0.6 to 1.4. And look at the *shape*: the ratio keeps growing with the window. A weak echo that fades within hours lifts it at short windows, and then it levels off. A ratio that still grows at two weeks says that something goes on for weeks. (That could still be a long and strong echo, so we're not done.)

(ftm-drifting-rate-step-2)=
### Step 2: The curve

::::{figure}
:label: fig-ftm-drifting-rate-curve

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The rate of leaks at the tanks from late August to the end of October, learned from 68 leaks. It is about half a leak a day until the middle of September, rises to about 19 a day at the start of October and falls back to less than one a day at the end. The range is a factor of two to five in both directions"
}
:::

Ticks are leaks, steps are the counts of each week. The range is wide where there are few leaks.
::::

The best curve remembers 8 days (4 to 32), and its logarithm has a spread of 1.4 (1.0 to 2.8). It goes from half a leak a day up to about 19 (6 to 51) in the first days of October, and back. Why does the highest week have 15 leaks, then, and not 100? The rate is for the hours in which a new leak would be noticed. In that week there were only 41 of those, since something was leaking for most of the rest.

Don't read much into the 8 days. Anything from 4 days up fits. Our grid ends at 32, the range touches that end, and the record has *one* rise and *one* fall. You can't measure the period of a swing that you've seen once.

(ftm-drifting-rate-step-3)=
### Step 3: The contest

Now all the explanations, on tenths of the record that they haven't seen.

::::{figure}
:label: fig-ftm-drifting-rate-rivals

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "rivals",
  "alt": "Gains over a steady rate on hidden days at five machines. At the tanks an echo gains 27 nats, a drift 34 and both together 33. At the production unit, the first wellheads and the separator all gains are between 2 and 4, and at the second wellheads they are below zero"
}
:::

If echo and drift both did something, the green bar would be the highest.
::::

| tanks, hidden tenths | gain |
|---|---|
| a steady rate | 0 |
| an echo, for the tanks alone | 27 nats |
| **a drift** | **34 nats** |
| a drift and an echo | 33 nats |

The drift leads by 7 nats, and adding the echo to it gains nothing. So whatever the echo saw at the tanks, the drift explains it at least as well: a bad stretch of two or three weeks, in which leaks were frequent, and no need for one to cause the next.

Look also at *what* the echo has to say to keep up. Each leak would set off two more (1.6 to 2.4), over a day and a half or longer. About half of those fall in hours in which nobody could tell them from other leaks. So in the list that's one child per leak, again and again: a chain that hardly ever ends. That isn't a valve that opens because another one did. It's an echo that tries to be a drift.

Does this take back [27.4](#ftm-one-sets-off)? For the tanks, mostly: "sets off" is more than the record can carry. A small echo on top of the drift isn't ruled out, it just doesn't help. For three other machines the gains are 2 to 4 nats for both stories. That's a hint of *something*, and too little to say what.

(ftm-drifting-rate-step-4)=
### Step 4: The same mistake, on purpose

To be sure that we understand it, we go the other way. We make 200 records from each of four worlds: steady, echo only, drift only, and both. Then we apply the methods of 27.2 and 27.4, as if we'd never heard of a drift.

::::{figure}
:label: fig-ftm-drifting-rate-fakes

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "fakes",
  "alt": "What the two earlier methods say about 200 made records. Shape of the pauses: 1.03 if steady, 0.71 with an echo, 0.70 with a drift. Leaks set off by one leak: 0.06 if steady, 1.75 with an echo, 1.26 with a drift"
}
:::

Look at the row with a drift. Nothing in that world has a memory.
::::

| the made world | 27.2 finds a shape of | 27.4 finds an echo of |
|---|---|---|
| steady | 1.03 (0.91 to 1.20) | 0.06 (0 to 0.65) |
| only an echo | 0.71 (0.60 to 0.84) | 1.75 (1.39 to 2.06) |
| only a drift | **0.70** (0.59 to 0.87) | **1.26** (0.54 to 1.89) |

The third row is what worries us. In a world with only a drift, both methods report a clear memory. Our real tanks have a shape of 0.61. So "0.61, and the range is far from 1" was correct as a description, and it says nothing about a *cause*.

The general lesson is an old one in statistics: **clustering and heterogeneity look alike**. Did this hurricane season have many storms because one storm prepares the sea for the next, or because the sea was warm? The dates of the storms alone rarely settle it. A second measurement, like the temperature of the sea, could.

So how good is our lead? We let both stories compete in made records too, and took only those with about as many leaks as the tanks have.

::::{figure}
:label: fig-ftm-drifting-rate-told

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "told",
  "alt": "How much better a drift fits than an echo, for 40 made records of each kind. In echo worlds from 9 nats in favour of the echo to 0.7 for the drift. In drift worlds from 4 nats for the echo to 11 for the drift. In steady worlds close to zero. The real tanks are at 6 nats for the drift"
}
:::

Each dot is a made record, the blue line is our tanks. No echo world comes near it.
::::

| the made world | the drift fits better in | by 6 nats or more, like our tanks |
|---|---|---|
| only an echo | 2 of 40 | 0 of 40 |
| only a drift | 30 of 40 | 4 of 40 |

(The lead here is six nats and not seven, since this is the fit to the whole record. Hiding tenths of 80 made records would take too long.)

So one echo, of one size and one length, doesn't make a record like ours. A drift does, now and then. That's a real answer, and it has a limit: we compared *two* stories. A third one, with a new pump for three weeks, isn't on the list. And look at the drift worlds again: in ten of 40 the wrong story wins. With a lead of one or two nats, you'd have to say "I don't know".

(ftm-drifting-rate-step-5)=
### Step 5: Does it help tomorrow?

For the crew only one thing counts: will there be a leak in the next 24 hours? We stop the record on each day, forecast, and compare with what came. For each method: the mean squared difference between the chance it gave and what happened, 0 or 1 (the *Brier score*; smaller is better).

::::{figure}
:label: fig-ftm-drifting-rate-ahead

:::{anywidget} figures/drifting_rate.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Chance of a leak at the tanks in the next day, by three forecasts, and whether one came. The drift and the count of the last week both rise to above 90 percent in October and fall again, the drift more carefully. The count of all days so far stays too low in the bad weeks and too high at the end"
}
:::

Dots on top are days with a leak. The last week's count does as well as the drift, and is bolder.
::::

| forecast for the next day | Brier score |
|---|---|
| all days so far | 0.36 |
| the count of the last 7 days | 0.27 |
| the drift | 0.27 |
| always "50 %" | 0.25 |

That's sobering, twice. First, the drift isn't better than last week's count, which takes a spreadsheet and five minutes. (Each forecast knows only the days before it. The drift learns its three numbers as it goes, and in the first weeks it has almost nothing to learn from.) And second, neither is better than somebody who says "fifty-fifty" every morning. There was a leak on 55 % of the days, and that's the hardest place for a forecast to shine.

The one clear result is the first row. The count of *all* days is the worst of the lot: it's too slow on the way up, and on the way down it still warns of October. If you believe that a rate can change, forget old days.

What do you get from the model, then? A curve for the past with an honest error bar, and a reason not to believe in aftershocks. For tomorrow you need what the record doesn't have: the pressure, the pump hours, the weather at the site.

(ftm-drifting-rate-code)=
## The code

plumax has no log-Gaussian Cox process with a clock that stops, so here it is by hand. It's short.

:::{dropdown} A drifting rate, found again with a grid of states
```python
import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

rng = np.random.default_rng(5)
days, usual, sigma, tau = 70, 2.0, 1.2, 14.0                          # a made tank battery
keep = np.exp(-1 / tau)
z = np.zeros(days)
z[0] = rng.normal()
for t in range(1, days):
    z[t] = keep * z[t - 1] + np.sqrt(1 - keep**2) * rng.normal()
leaks = rng.poisson(usual * np.exp(sigma * z))
weeks = leaks.reshape(-1, 7).sum(1)
print("leaks a week:", weeks, f"- scatter over chance: {weeks.var(ddof=1) / weeks.mean():.1f}")

grid = np.linspace(-3.5, 3.5, 41)


def filtered(usual, sigma, tau):
    """Log likelihood, and the mean rate for the next day, before each day is seen."""
    keep = np.exp(-1 / tau)
    move = norm.pdf((grid - keep * grid[:, None]) / np.sqrt(1 - keep**2))
    move /= move.sum(1, keepdims=True)
    rate = usual * np.exp(sigma * grid)
    belief, total, ahead = norm.pdf(grid) / norm.pdf(grid).sum(), 0.0, []
    for n in leaks:
        belief = belief @ move
        ahead.append(belief @ rate)
        chance = np.exp(n * np.log(rate) - rate - gammaln(n + 1))
        total += np.log(belief @ chance)
        belief = belief * chance / (belief @ chance)
    return total, np.array(ahead)


tries = [(u, s, t) for u in (0.5, 1, 2, 4) for s in (1e-9, 0.5, 1.0, 1.5, 2.0) for t in (4.0, 8.0, 16.0, 32.0)]
scores = [filtered(*v)[0] for v in tries]
best = tries[int(np.argmax(scores))]
steady = max(s for v, s in zip(tries, scores, strict=True) if v[1] < 1e-3)
print(f"best: usual rate {best[0]} a day, spread {best[1]}, memory {best[2]:.0f} days, {max(scores) - steady:.0f} nats better than steady")
print("rate for the next day, every tenth day:", filtered(*best)[1][::10].round(1))
print("its true value:                        ", (usual * np.exp(sigma * z))[::10].round(1))
```
:::

(ftm-drifting-rate-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the curve is smooth | a repair: from ten a day to none | the curve needs a week to come down | a switch or a date: [27.3](#ftm-on-and-off) |
| it has a usual level to come back to | wear that only gets worse | one long rise | add a trend |
| nobody knows the reason | someone has the pump hours | a curve that looks like the pump hours | put them in: a [rate with drivers](https://jejjohnson.github.io/pyrox/xev-drivers/) |
| the record is much longer than $\tau$ | 71 days, and a $\tau$ of 4 to 32 | a range for $\tau$ that hits your grid | say "weeks", and not a number |
| we know when a leak would be noticed | the plume model is wrong for a week | a drift of the *sensors* | look at the neighbours, as in Step 1 |

If you remember one thing: **bunches of events don't prove that one causes the next. Before you say so, let a rate that drifts have a try, and see on made records if your data could tell.**

Next, in [27.6](#ftm-between-passes): the same idea for how *much* leaks, between two passes of a satellite.

(ftm-drifting-rate-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda(t)$ | rate of leaks | function | 1/day |
| $\lambda_0$ | usual rate | scalar | 1/day |
| $z(t)$ | the curve that nobody sees | function | – |
| $\sigma$ | how wildly the logarithm of the rate swings | scalar | – |
| $\tau$ | how long the curve remembers | scalar | day |

:::

:::{dropdown} Words

- **Cox process**: events at a rate that is itself random.
- **Overdispersion**: counts that scatter more than a steady rate would make them.
- **Brier score**: mean of (chance − what happened)². Always saying 50 % gives 0.25.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence.
