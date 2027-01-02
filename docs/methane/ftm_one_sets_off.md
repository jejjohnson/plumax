---
title: "27.4 · Leaks that trigger leaks: Hawkes"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.4 Leaks that trigger leaks"
description: "After a leak, more leaks follow. Does one set off the next, like an earthquake and its aftershocks? At a gas site the answer depends on something dull: what the wind does to your list. We build sites with a known answer, and find an echo of almost one where there is none."
label: "ftm-one-sets-off"
date: "2027-01-02"
keywords: ["methane", "persistency", "Hawkes process", "self-exciting", "branching ratio", "clusters", "censoring", "ExponentialHawkes"]
---

+++ {"part": "abstract"}

Earthquakes have aftershocks. Do leaks? At a gas site with five machines that was watched for 71 days, the two hours after a leak bring two to three times as many new leaks at the same machine as usual. A model in which every leak sets off others fits this: each one brings 0.46 more (0.32 to 0.79), most of them within four hours, and it forecasts hidden weeks better by 21 nats. Most of that comes from one machine, the tanks. But we nearly got a much better story, and a wrong one. Take the list of leaks as it comes, and the model gains 61 nats. To see what that's worth we built 40 sites in which no leak knows of any other, and looked at them through the same wind. The list as it comes finds an echo of 0.81 there, out of nothing: when the wind turns, one leak becomes two. If we join the leaks that only the wind cut, the false echo is gone, and a true one of 0.5 is found as 0.39. So there's an echo at this site. Whether it's a leak that *causes* the next one is another question. In the next tutorial a rival tells the same story without any cause, and for the tanks it does better.

+++

(ftm-one-sets-off-problem)=
## The problem

A compressor trips. The pressure wave runs down the line, and two valves further on open to protect the pipe. Somebody restarts the compressor, and that vents a bit too. Four leaks in three hours, and then nothing for days.

In [27.2](#ftm-recharge) a pause knew only about the last leak. Here every leak of the past counts, and each one adds a little. Why would you care?

- **For a forecast.** If leaks set off leaks, the hours after one are the time to have the drone in the air.
- **For the repair.** If half of all leaks are echoes, then fixing the cause of the first kind removes the second kind for free.
- **For the error bar.** Ten leaks in one chain aren't ten separate pieces of evidence.

### Running example: the gas site, machine by machine

Again the five machines of [27.1](#ftm-same-hour) [@daniels2024]. The list of the study's authors has 307 leaks. In [27.2](#ftm-recharge) we joined those that only a turn of the wind had cut in two, and 257 were left. In this tutorial we carry *both* lists along, because the difference turns out to be the main result.

(ftm-one-sets-off-idea)=
## The idea

**ELI5: one cough in a concert.** Somebody coughs. A moment later there are three more coughs, and then it's quiet again. Some coughs come by themselves. Others come because somebody has just coughed, and everybody notices that their own throat is dry. If you only count the coughs per minute, you miss it. You have to look at what happens *right after* one.

:::{important} A rate that every leak lifts

$$
\lambda(t \mid \mathcal{H}_t) = \mu + \sum_{t_i < t} \kappa \, \beta \, e^{-\beta (t - t_i)}
$$
:::

$\mathcal{H}_t$ is the past: all leaks $t_i$ before $t$. Leaks come by themselves at the rate $\mu$. And each past leak adds a bump that fades with $1/\beta$ hours. The area of one bump is $\kappa$, so $\kappa$ is **the number of leaks that one leak sets off**. It's called the *branching ratio*. It works like the reproduction number in an epidemic: with $\kappa = 0.5$ a leak has on average half a child, a quarter of a grandchild, and so on, and the chain dies out after $1/(1-\kappa) = 2$ leaks in all. At 1 the mean length of a chain has no limit, and above 1 a chain may never stop.

This is a *Hawkes process*. The extremes series has a whole chapter on it, with real earthquakes: [what it is](https://jejjohnson.github.io/pyrox/xev-hawkes/) and [what $\kappa$ means](https://jejjohnson.github.io/pyrox/xev-branching/). We won't repeat that. We ask what it takes to use it on leaks.

::::{figure}
:label: fig-ftm-one-sets-off-echo

:::{anywidget} figures/one_sets_off.mjs
:css: figures/start.css

{
  "figure": "echo",
  "alt": "The rate of leaks at a made site over 60 hours with five leaks. Each leak lifts the rate, which then falls back to the usual one. Three leaks close together lift it to about five times the usual rate"
}
:::

Five leaks, always at the same hours. Change how many others each one sets off, and how fast that fades.
::::

:::{prf:algorithm} Is there an echo?
:label: ftm-one-sets-off-alg

**Input:** begins and ends of the leaks at each machine, and when a leak could be seen.

1. Join the leaks that only the wind has cut.
2. Start each echo at the *end* of a leak, since during it the sensors can't tell a second one.
3. Count only the hours in which a new leak would be noticed.
4. Find $\mu$ for each machine, and $\kappa$ and $\beta$ for all of them, by the largest likelihood.
5. Hide a tenth of the record at a time, and compare with $\kappa = 0$ there.
6. Make sites with $\kappa = 0$ and with a known $\kappa$, watch them through the same wind, and do steps 1 to 4 again.
:::

(ftm-one-sets-off-real)=
## Is there an echo?

(ftm-one-sets-off-step-1)=
### Step 1: After a leak, more leaks?

First without any model. For each machine, sort all quiet hours by the time since *its* last leak ended, and count the new leaks there. Then divide by what a steady rate would give.

::::{figure}
:label: fig-ftm-one-sets-off-after

:::{anywidget} figures/one_sets_off.mjs
:css: figures/start.css

{
  "figure": "after",
  "alt": "New leaks at a machine by the hours since its last leak ended, over what a steady rate gives. After joining, 2.5 times in the first half hour, 2.2 from a half to one hour, 2.6 from one to two hours, 1.3 up to eight hours, and below 1 after 16 hours. In the list as it comes it is 4.4, 3.7 and 3.0 in the first two hours"
}
:::

Switch between the two lists. The bars on the left shrink, but they don't go away.
::::

In the joined list there are 49 new leaks within two hours of the last one, where a steady rate would give 20. After that the rate is close to normal. After half a day it's below normal. So leaks at a machine do come in bunches.

(ftm-one-sets-off-step-2)=
### Step 2: Fit it

| | the list as it comes | joined |
|---|---|---|
| leaks | 307 | 257 |
| one leak sets off | 0.67 (0.50 to 0.79) | **0.46 (0.32 to 0.79)** |
| fades in | 2.5 h (1.5 to 3.3) | 4.2 h (2.5 to 20) |
| gain on hidden tenths | 61 nats | **21 nats** |

Both lists say yes. And the first one says it three times as loudly. Should we be glad that there are more leaks in it, or worried?

First, who says yes? Fit the tanks alone, and they get an echo of 2.1 that fades in 43 hours, with a gain of 29 nats. The other four together get 0.27 in 2.5 hours, with 7 nats. So the 0.46 is a compromise between two kinds of machines. And an echo of 2 that takes two days should make you suspicious. That's not a pressure wave. Keep it in mind until [27.5](#ftm-drifting-rate).

(ftm-one-sets-off-step-3)=
### Step 3: An echo out of nothing

This is where made sites earn their keep. We build 40 of them with the same five machines. Leaks begin at random, and **no leak knows of any other**. Then comes the real wind. We take the authors' table of when each machine could be seen, minute by minute, over the 71 days. What can't be seen is cut out, and what's left is a list like theirs. We had to assume two things: that a leak lasts for 5 hours on average, and that twice as many begin as the list has. That gives lists of about 300 leaks as they come and about 180 after joining, where the real site has 307 and 257. So take the numbers below as an example of the size of the trouble, and not as a correction for our site.

::::{figure}
:label: fig-ftm-one-sets-off-fake

:::{anywidget} figures/one_sets_off.mjs
:css: figures/start.css

{
  "figure": "fake",
  "alt": "How many leaks one leak sets off, as the fit sees it. Made sites without any echo: 0.81 in the list as it comes and 0 after joining. Made sites with a true echo of 0.5: 1.11 as it comes and 0.39 after joining. Our site: 0.67 as it comes and 0.46 after joining"
}
:::

Purple and orange are made sites, 40 for each pair of rows. Blue is the real one.
::::

| what we put in | the list as it comes | joined |
|---|---|---|
| no echo | 0.81 (0.69 to 0.96) | **0.00** (0 to 0.26) |
| an echo of 0.5 | 1.11 (0.98 to 1.28) | **0.39** (0.14 to 0.77) |

In the first column a site *without* any echo gets 0.81, and it fits better than a steady rate by 94 nats! (The real list: 56. Both on the data that the fit has seen.) It's not a small error. It's a strong, clear, reproducible discovery of something that isn't there. What happened? A leak lasts for hours. The wind turns away and comes back, and the list has a leak that ended and another that began soon after. Do this a hundred times, and every leak has an "aftershock".

Any list of events that was made from a signal with gaps has this problem. Ocean heat waves that dip under the threshold for a day. Fires under a cloud. Storms in a track that got lost for six hours. Before you look for an echo, ask what a *single long* event would look like in your list.

In the second column the false echo is gone, and a true one is found. It comes out somewhat too small, 0.39 in place of 0.5, and with a wide range. There are two reasons. The wind also *hides* leaks, and a child without a visible parent counts as one that came by itself. And if a child begins before its parent has ended, or behind the wind, the joining makes one leak of the two.

So at our site, an echo of 0.46 after joining isn't something that the wind's cuts alone would make. (Our made leaks begin at any hour with the same chance. The daily wave of [27.1](#ftm-same-hour) isn't in them, and it makes a few bunches too.)

(ftm-one-sets-off-step-4)=
### Step 4: Does it help next week?

::::{figure}
:label: fig-ftm-one-sets-off-blocks

:::{anywidget} figures/one_sets_off.mjs
:css: figures/start.css

{
  "figure": "blocks",
  "alt": "Gain of the echo over a steady rate on each tenth of the record while it was hidden from the fit. Nine of the ten are positive, between 1 and 5 nats, and the fourth is minus 7. Together they give 21 nats"
}
:::

Each bar is a week that the fit hasn't seen.
::::

In nine of ten weeks, yes. In the fourth it costs seven nats: we don't know why. One echo of one size for all machines and all weeks is a rough picture.

We also let a leak act on the *other* machines. That gains another 6 nats, on data that the fit has seen, and then a leak adds about as many leaks elsewhere (0.42 in all) as at its own machine (0.50). It fits the story of the pressure wave. But the sensors also mix up machines that stand side by side, and then a true echo at one machine looks like one at its neighbour. We can't tell these two apart with this record.

(ftm-one-sets-off-step-5)=
### Step 5: What does "sets off" mean?

Be careful with the verb. The model says: after a leak, more leaks. It doesn't say: *because of* a leak. A third thing may be behind both, like a week of bad maintenance, or a cold front.

Here's the difference in practice. If leaks cause leaks, then stopping one prevents others. If a bad week causes them all, stopping one prevents nothing. The list alone rarely decides this. What you can do is write down the rival, a rate that drifts, and let the two compete. That's [27.5](#ftm-drifting-rate). For the tanks, the rival does better.

(ftm-one-sets-off-code)=
## The code

:::{dropdown} One long leak, a turning wind, and a false echo
```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import ExponentialHawkes
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(4)
hours = 1700
begin = np.sort(rng.uniform(0, hours, 100))                           # leaks that know nothing of each other
end = begin + rng.exponential(5.0, 100)

clock = np.arange(0, hours, 1 / 60)                                   # every minute
on = np.any((clock[:, None] >= begin) & (clock[:, None] < end), axis=1)
edges = np.cumsum(rng.exponential(1.5, 3000))                         # the wind comes and goes
sees = np.searchsorted(edges, clock) % 2 == 0


def begins(signal, join):
    """When the leaks of a list begin. With `join`, a pause that nobody could see is no pause."""
    spikes = np.flatnonzero(signal)
    could = np.r_[0, np.cumsum(sees)]
    gap = (could[spikes[1:]] - could[spikes[:-1] + 1]) if join else np.diff(spikes) - 1
    return clock[spikes[np.r_[True, gap > 5]]]


def echo(t):
    """The branching ratio with the largest likelihood."""
    mask = jnp.ones(len(t), bool)

    @jax.jit
    def cost(p):
        mu, kappa, beta = jnp.exp(p)
        return -ExponentialHawkes(mu, kappa * beta, beta, hours).log_prob(jnp.asarray(t), mask)

    fit = minimize(jax.value_and_grad(cost), np.log([0.03, 0.3, 0.3]), jac=True, bounds=[(-8, 1), (-8, 0.5), (-4, 2)])
    return float(np.exp(fit.x[1]))


for name, join in (("as it comes", False), ("joined", True)):
    t = begins(on & sees, join)
    print(f"{name:>11}: {len(t)} leaks, one leak sets off {echo(t):.2f}   (truth: 0)")
```
:::

This is the short version. In the report the echo starts at the end of a leak, hours in which no new leak could be noticed don't count, and all machines are fitted together.

(ftm-one-sets-off-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pause that nobody could see is no pause | two real leaks, and a hidden pause between them | too few leaks, an echo that's too small | make sites, and correct for what you find |
| the plume model knows what can be seen | light wind, a wrong direction | false echoes that stay | ask for a longer visible pause before you believe it |
| every leak has the same echo | a big trip and a small drip | some leaks with many children | let $\kappa$ depend on the size: [16.3](https://jejjohnson.github.io/pyrox/xev-branching/) |
| the echo is at the same machine | pressure runs down the line | bunches across machines | one $\kappa$ for each pair |
| nothing else changes | good weeks and bad weeks | an echo of a day or longer | [27.5](#ftm-drifting-rate) |

If you remember one thing: **before you believe in aftershocks, feed your method a site without any.**

Next, in [27.5](#ftm-drifting-rate): the rival. No leak does anything to another, and they still come in bunches.

(ftm-one-sets-off-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda(t \mid \mathcal{H}_t)$ | rate of leaks, given the past | function | 1/hour |
| $\mathcal{H}_t$ | all leaks before $t$ | list | – |
| $\mu$ | leaks that come by themselves | scalar for each machine | 1/hour |
| $\kappa$ | leaks that one leak sets off | scalar | – |
| $\beta$ | how fast that fades | scalar | 1/hour |
| $t_i$ | when leak $i$ ended | scalar | hour |

:::

:::{dropdown} Words

- **Hawkes process**: events that raise the rate of further events.
- **Branching ratio**: the mean number of events that one event sets off directly.
- **Background rate**: events that nothing in the list explains.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence.
