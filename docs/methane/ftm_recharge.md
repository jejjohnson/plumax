---
title: "27.2 · Leaks with memory: Weibull renewal"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.2 Leaks with memory"
description: "A geyser needs time to fill up again, a baby that cried will soon cry again, and a dripping tap forgets. One number, the shape of a Weibull law, tells the three apart. We fit it to the pauses of five machines at a gas site, turn it into a wait for the repair crew, and ask how many satellite passes would show the same."
label: "ftm-recharge"
date: "2027-01-02"
keywords: ["methane", "persistency", "renewal process", "Weibull", "hazard", "age", "recharge", "WeibullRenewalIntensity"]
---

+++ {"part": "abstract"}

In chapter 26 a leak had no memory: the next hour was as dangerous as any other, whatever happened before. Here we let the site remember one thing, the time since its last leak. One number says what it does with it. Above 1 the site has to fill up again, like a geyser. Below 1 its leaks come in bunches. At 1 it forgets. We fit this number to the pauses between leaks at five machines of a gas site that was watched every minute. Four of the five are below 1. The clearest are the tanks, with 0.61 (0.55 to 0.71): right after a leak the next eight hours bring another one with a chance of 64 %, and after three quiet days with 23 %. Without a memory it would be 49 % every time. None of them clearly fills up like a geyser, which is what we had expected of the tanks, and one has too few pauses to say. Then we ask what a satellite could know about this. With one pass a day it needs over a thousand pairs of passes to see it, and with one every five days more than ten thousand.

+++

(ftm-recharge-problem)=
## The problem

A crew is at the site, the leak has just stopped, and somebody asks: *can we go home?*

With the tools of [26.4](#ftm-next-leak) the answer doesn't depend on the "just". The rate is constant, so the chance for the next shift is the same right after a leak and a week later. That's what *memoryless* means, and for many machines it's hard to believe. A tank with a relief valve needs time until the pressure is back. A worn seal that has let go once will soon let go again. In both cases the last leak says something about the next one. But the two say the opposite.

### Running example: five machines, 71 days

We stay with the gas site of [27.1](#ftm-same-hour) [@daniels2024]. For a memory we need the *pauses* between leaks, so we have to be careful with what a pause is.

- **One leak or two?** The wind turns, the gas misses all seven sensors for an hour, and one leak looks like two with a pause. The authors of the study have a model of the plumes that says when a leak of each machine could be seen. If nothing could be seen in a pause, or for five minutes at most, we join the two leaks. That leaves 257 of the 307.
- **When does the clock run?** The sensors can tell only one leak at a time. So we count the time in which no leak is on anywhere at the site, and no leak has ended in the last half hour. Hours in which the wind hides a machine still count. So our rates are a bit too low, and we compare them with each other more than we trust their size.

(ftm-recharge-idea)=
## The idea

**ELI5: a geyser, a baby and a tap.** Old Faithful has just blown. You can walk up to it now, because it needs an hour to fill. A baby has just stopped crying. Don't walk away yet: the next cry is often a minute away. And a tap that drips at random doesn't care when the last drop fell.

So ask: how does the danger change with the *age*, the time $a$ since the last leak?

:::{important} The Weibull hazard

$$
h(a) = \frac{c}{s} \left( \frac{a}{s} \right)^{c - 1}
$$

- $c > 1$: it grows. The geyser.
- $c = 1$: it stays at $1/s$. The tap.
- $c < 1$: it falls. The baby.
:::

The *hazard* $h(a)$ is the chance that the next leak begins now, per hour, if it hasn't begun yet ([26.4](#ftm-next-leak)). The scale $s$ says how long a pause is, and the shape $c$ says which of the three we have. A process in which each pause is drawn anew from the same law is called a *renewal process*: after each leak the site starts again from zero.

The mathematics of it, with the real Old Faithful, is in [15.5 of the extremes series](https://jejjohnson.github.io/pyrox/xev-renewal/). Here we ask what it's good for at a gas site.

::::{figure}
:label: fig-ftm-recharge-shapes

:::{anywidget} figures/recharge.mjs
:css: figures/start.css

{
  "figure": "shapes",
  "alt": "The chance of a leak in the next hour against the hours since the last one, for a shape that you choose, with a mean pause of one day. At a shape of 0.5 it starts high and falls, at 1 it is flat and at 3 it starts at zero and climbs"
}
:::

All shapes here have the same mean pause, a day. A mean alone can't tell them apart.
::::

:::{prf:algorithm} Does this machine remember?
:label: ftm-recharge-alg

**Input:** the begins and ends of the leaks of one machine, and when a leak could be seen.

1. Join leaks if nothing could be seen between them.
2. Write down the pauses, in hours in which a new leak would be noticed. The last one hasn't ended: keep it, and mark it.
3. Find $s$ and $c$ by the largest likelihood. A pause that ended adds $\ln h(a) - (a / s)^c$, the last one only $-(a / s)^c$.
4. Redraw the pauses, fit again, and give the range of $c$.
5. Hide a tenth of the record at a time, and see if the memory helps there.
6. Do all of it once more with made leaks that have *no* memory, seen through the same wind.
:::

(ftm-recharge-fit)=
## The five machines

(ftm-recharge-step-1)=
### Step 1: Look before you fit

Take the tanks. After each leak we follow the clock, and count: how many leaks began in the first half hour, in the second, in the next hour, and so on? Divide by the time spent at that age. It's the table that a life insurer makes, with leaks in place of deaths.

::::{figure}
:label: fig-ftm-recharge-hazard

:::{anywidget} figures/recharge.mjs
:css: figures/start.css

{
  "figure": "hazard",
  "alt": "Leaks per hour at the tanks by the time since their last leak. In the first half hour it is 0.32, from a half to one hour 0.07 with only two leaks, from 1 to 2 hours 0.31, from 2 to 4 hours 0.16, from 4 to 16 about 0.09 and later 0.02. The Weibull curve falls from 0.30 to 0.04. Without a memory it would be 0.084 at all ages"
}
:::

Move to the right. The blue steps are counted, the orange line is the fit. Both axes are logarithmic.
::::

It falls from 0.3 leaks an hour to 0.02, a factor of 15. (One step dips, from half an hour to an hour. It has two leaks, so that's chance.) There's no steady climb at any age. We had expected one here: a tank fills, the valve opens, the pressure drops, and it all starts again. Perhaps that happens, in minutes, *inside* what the sensors call one leak. In the pauses between leaks we see nothing of it.

(ftm-recharge-step-2)=
### Step 2: One number for each

::::{figure}
:label: fig-ftm-recharge-machines

:::{anywidget} figures/recharge.mjs
:css: figures/start.css

{
  "figure": "machines",
  "alt": "Shapes of the pauses at five machines. Production unit 0.80, first wellheads 0.79, second wellheads 1.15, separator 0.75 and tanks 0.61, all but the second wellheads clearly below 1. For made tanks without a memory it is 1.0, with a range from 0.8 to 1.2"
}
:::

The last row is a test of the method: made leaks that know nothing of each other.
::::

| machine | pauses | shape $c$ | range | gain on hidden days |
|---|---|---|---|---|
| production unit | 44 | 0.80 | 0.72 to 0.96 | 2 nats |
| first wellheads | 78 | 0.79 | 0.71 to 0.91 | 4 nats |
| second wellheads | 16 | 1.15 | 0.80 to 1.95 | −5 nats |
| separator | 47 | 0.75 | 0.63 to 0.90 | 3 nats |
| **tanks** | 67 | **0.61** | 0.55 to 0.71 | **24 nats** |

The gain says how much better the memory forecasts the pauses of days that it hasn't seen, compared with a constant rate. For the tanks it's large. For three others it's small but on the same side. For the second wellheads the extra number only does harm, and with 16 pauses you can't expect more.

Why the made tanks in the last row? Because there are two ways to get bunches without any memory. The wind cuts leaks in two, and each cut makes a short pause. If we hadn't joined them, the made tanks would have a shape of 0.62, *about the same as the real ones*. With the joining they're at 1.0 (0.8 to 1.2), as they should be. So what's left at the real tanks doesn't come from the cutting. Without this test, we wouldn't believe the 0.61 either.

(ftm-recharge-step-3)=
### Step 3: Can we go home?

Now back to the crew. We have the hazard of the tanks, so we can add it up over the next shift.

::::{figure}
:label: fig-ftm-recharge-quiet

:::{anywidget} figures/recharge.mjs
:css: figures/start.css

{
  "figure": "quiet",
  "alt": "Chance of a leak at the tanks in the next 8 hours. Just after a leak 64 percent, after 1 quiet hour 56, after 6 hours 44, after 24 hours 32 and after 72 hours 23. Without a memory it is 49 percent"
}
:::

The dashed line is what a constant rate says, whatever happened before.
::::

| quiet since the last leak | 0 h | 1 h | 6 h | 24 h | 72 h |
|---|---|---|---|---|---|
| a leak in the next 8 h | 64 % | 56 % | 44 % | 32 % | 23 % |
| mean wait until the next | 11 h | 14 h | 18 h | 25 h | 35 h |

(The hours here are hours without any leak at the site, as in the pauses. After a day the curve of the fit is kinder than it should be: the counts themselves, from 16 hours on, give about 15 % for the next shift and not 32.) So: *don't go home yet*. The hours after a leak are the best ones to find the cause. If it's still quiet tomorrow, the wait has more than doubled.

The geyser's crew would get the opposite advice. That's why the sign of $c - 1$ matters more than its second digit.

There's a catch, and it's an old one. A falling hazard is what you get from a *mixture*, too. If the tanks have bad weeks and good weeks, or noisy nights and quiet afternoons ([27.1](#ftm-same-hour)), then a short pause tells you that it's a bad week, and the next pause will be short as well. No leak has to remember anything. The Weibull law can't tell the two apart. We come back to this in [27.5](#ftm-drifting-rate), and it ends badly for this page's favourite machine. The *forecast* for the crew stays useful. The *reason* doesn't have to be a memory.

(ftm-recharge-space)=
## From space

(ftm-recharge-step-4)=
### Step 4: What could a satellite know of this?

A satellite doesn't see pauses. It sees on, off, off, on, at the hours when it passes. Is any of the memory left in that?

We make three sites. All leak for a sixth of the time, with leaks of 4 hours and pauses of 20 hours on average. One has bunches ($c = 0.5$), one forgets, and one fills up ($c = 3$). Then we look at them in *pairs* of passes, and compute how many pairs it takes until the right site is 20 times as likely as the one that forgets.

::::{figure}
:label: fig-ftm-recharge-looks

:::{anywidget} figures/recharge.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Pairs of looks needed to tell a site with a memory from one without, by the time between the two looks. It is lowest at 8 hours, with 275 pairs for bunches and 531 for a site that fills up. At one day it is 1,200 and more than 10,000, and at 5 days more than 10,000 for both"
}
:::

Too close together the two looks see the same leak. Too far apart the site has started anew several times.
::::

| between two looks | 1 h | 8 h | 1 day | 5 days |
|---|---|---|---|---|
| bunches, $c = 0.5$ | 2,600 | **275** | 1,200 | over 10,000 |
| fills up, $c = 3$ | over 10,000 | **530** | over 10,000 | over 10,000 |

The best gap is 8 hours: twice as long as a leak, and a third of the site's cycle of 24. Much shorter, and both looks see the same leak. Much longer, and the site has forgotten. With one pass a day, the bunches need 1,200 pairs, more than three years. With Sentinel-2, every five days at best, you'd never know. So if you only have such passes, don't fit $c$. Take it from what you know about the machine, or from a neighbour with sensors, and say that you did.

(ftm-recharge-code)=
## The code

:::{dropdown} Find the shape, and tell the crew
```python
import jax
import numpy as np
from numpyro.distributions import Weibull
from plumax.population import WeibullRenewalIntensity, conditional_occurrence_probability
from pyrox_xtreme.point_processes.operators import RenewalProcess
from scipy.optimize import minimize_scalar

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
pause = 8.0 * rng.weibull(0.61, 67)                                   # 67 made pauses like those of the tanks, hours
ended = np.r_[np.ones(66, bool), False]                               # the last one is still going on


def scale_for(c):
    """The best scale for a shape, in closed form."""
    return ((pause**c).sum() / ended.sum()) ** (1 / c)


def cost(c):
    s = scale_for(c)
    return -(ended * (np.log(c / s) + (c - 1) * np.log(pause / s)) - (pause / s) ** c).sum()


c = minimize_scalar(cost, bounds=(0.2, 6), method="bounded").x
s = scale_for(c)
print(f"shape {c:.2f}, scale {s:.1f} h: {'bunches' if c < 1 else 'fills up'}")

hazard = WeibullRenewalIntensity(scale=s, shape=c)
print("leaks per hour after 1, 8, 48 h:", np.round(np.asarray(hazard(np.array([1.0, 8.0, 48.0]))), 3))

law = RenewalProcess(Weibull(s, c), 1e6)                              # the last leak ended at time 0
for quiet in (0.0, 6.0, 24.0, 72.0):
    p = conditional_occurrence_probability(law, np.zeros(1), np.ones(1, bool), quiet, 8.0)
    print(f"{quiet:3.0f} quiet hours: a leak in the next 8 h with {float(p):.0%}")
```
:::

(ftm-recharge-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| only the last leak counts | bunches of five or six leaks | a pause says something about the one after the next | let *all* leaks count: [27.4](#ftm-one-sets-off) |
| every pause comes from the same law | good weeks and bad weeks | $c$ below 1, and short pauses next to short ones | a rate that drifts: [27.5](#ftm-drifting-rate) |
| a cut leak is one leak | the plume model is wrong about what can be seen | many pauses of minutes | test it with made leaks, as in Step 2 |
| repairs don't matter | somebody replaces the valve | the law changes at a date | fit before and after |
| we see the pauses | with satellites, never | on and off at a few moments | the hidden switch: [27.3](#ftm-on-and-off) |

If you remember one thing: **the time since the last leak is a clue, but it cuts both ways. Look at the hazard of your own machine before you decide if "it has just leaked" means danger or safety.**

Next, in [27.3](#ftm-on-and-off): we forget about single leaks, and ask if the site is *on*.

(ftm-recharge-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $a$ | age: time since the last leak ended | scalar | hour |
| $h(a)$ | hazard: leaks per hour at this age | function | 1/hour |
| $s$ | scale of the pauses | scalar | hour |
| $c$ | shape of the pauses | scalar | – |

:::

:::{dropdown} Words

- **Renewal process**: after each event the clock starts again from zero.
- **Censored**: a pause that hadn't ended when the record did. We know only that it's longer.
- **Life table**: events and time spent, by age.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence.
