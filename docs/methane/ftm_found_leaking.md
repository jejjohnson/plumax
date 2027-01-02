---
title: "27.7 · Found because it leaked: discovery bias"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.7 Found because it leaked"
description: "A site gets on the list because somebody saw it leak. Count that look, and every site on the list leaks too often. Leave it out, and sometimes you're wrong in the other direction. We play the game with 200,000 made sites, then with a real gas site and the Permian aircraft looks."
label: "ftm-found-leaking"
date: "2027-01-02"
keywords: ["methane", "persistency", "selection bias", "discovery bias", "ascertainment", "super-emitter", "log_prob_given_discovery", "regression to the mean"]
---

+++ {"part": "abstract"}

Nobody puts a site on a leak list because it was quiet. So the first look in each record is always a leak, and a count that includes it says too much. In a made field where every site leaks exactly 10 % of the time and gets ten looks, the sites on the list show leaks in 15.4 % of their looks. The quick repair, to leave out the look that found them, gives 5.9 %, which is wrong in the other direction. What works is to count only the looks *after* the find: 10.0 %. We check this on a gas site that was watched every minute, and there it isn't enough. The site is still in the same bad hours when you come back: 15 minutes after a find it leaks with a chance of 88 %, and only after about ten hours is it near the 39 % that holds for all days. Last, the aircraft of the Permian campaign. Lists made after 5, 8 and 11 days of flights promise 71, 63 and 54 %, and the days after that bring 48, 47 and 40 %. Counting after the find removes 41 % and 63 % of the gap for the first two lists, and next to nothing for the third.

+++

(ftm-found-leaking-problem)=
## The problem

Here's how a site gets a file. An aircraft flies over, sees a plume, and somebody opens a folder with its name. From then on it's visited. After ten looks with four plumes the folder says: leaks 40 % of the time.

But one of those four plumes *had* to be there. Without it there'd be no folder. And there are other sites that leak just as often, had ten empty looks by bad luck, and have no folder at all. You never see them, and they'd pull the mean down.

It's the same with heat waves. If you study places *because* they had a record last year, they look hotter than they are. Next year they'll be "better", and nobody did anything. Statisticians call it *regression to the mean*, and it's sold as success every day: we visited the worst sites, and a year later they leak less!

### Running example: a game, and two real places

First a made field, since there we know the truth. Then the gas site of [27.1](#ftm-same-hour), where the minutes of 71 days are the truth [@daniels2024]. And last the 3,048 looks of an aircraft campaign at 497 sources in the Permian basin [@cusworth2026], a list that was made in exactly this way.

(ftm-found-leaking-idea)=
## The idea

**ELI5: asking for siblings.** Ask the children in a school how many children their family has. You'll get a number that's too high. Families with five children are asked up to five times, and families with none are never asked. Nobody lied. It's *how you met them*.

So for each record write down its chance, **given that you got to see it**.

:::{important} Three ways to read a record with $k$ leaks in $n$ looks

$$
\begin{aligned}
\text{all looks:} \quad & \pi^k (1 - \pi)^{n-k} \\
\text{given a leak:} \quad & \frac{\pi^k (1 - \pi)^{n-k}}{1 - (1 - \pi)^n} \\
\text{after the find:} \quad & \pi^{k-1} (1 - \pi)^{n-d-(k-1)}
\end{aligned}
$$
:::

Here $\pi$ is the share of the time that the site leaks, and the $d$-th look found it. The second line divides by the chance to get on the list at all. The third one throws away the find *and everything before it*, and treats the rest as a fresh experiment. Both are right, for looks that are separate. The first isn't.

Why must the empty looks before the find go as well? Because they're part of how you met. A site that was found on the ninth look had eight empty ones *by the definition of "first"*. If you keep those and drop only the find, you keep the bad luck and throw away the good.

:::{prf:algorithm} What may I count?
:label: ftm-found-leaking-alg

**Input:** all looks at the sites of a list, in time.

1. Ask how a site gets onto the list. Write it down in one sentence.
2. If it's "the first leak": drop the find, and all looks before it.
3. If the next looks came within hours, drop those too. They still see the same leak.
4. Count leaks over looks in what's left.
5. If you have the sites that were looked at and never leaked, use *all* sites and all looks. That's the best of all.
:::

(ftm-found-leaking-game)=
## A game

(ftm-found-leaking-step-1)=
### Step 1: Every site is the same

200,000 sites. Each leaks 10 % of the time, each gets ten looks. About 130,000 are found.

::::{figure}
:label: fig-ftm-found-leaking-game

:::{anywidget} figures/found_leaking.mjs
:css: figures/start.css

{
  "figure": "game",
  "alt": "Share of the looks with a leak at sites that were found, for sites that leak 10 percent of the time and get ten looks. Counting all looks says 15.4 percent, leaving out only the find 5.9 percent, and counting only the looks after the find 10.0 percent, which is the truth"
}
:::

Drag both sliders. With many looks the error goes away by itself. With few, it's large.
::::

| count | share |
|---|---|
| all looks of the listed sites | 15.4 % |
| all but the find | 5.9 % |
| **only after the find** | **10.0 %** |

Move the looks to 3: now the list says 37 %. That's nearly four times the truth, and three looks is what most sites have. Move them to 40, and the find hardly matters.

The middle row is the one to remember, since it's such a natural repair. It's wrong by almost as much as the first one, in the other direction.

(ftm-found-leaking-step-2)=
### Step 2: Sites that differ

In a real field some sites never leak and some always do. We draw each site's share from a wide law with the same mean, 10 %.

::::{figure}
:label: fig-ftm-found-leaking-mixed

:::{anywidget} figures/found_leaking.mjs
:css: figures/start.css

{
  "figure": "mixed",
  "alt": "Mean shares in a made field of sites that differ. The whole field leaks 10 percent of the time. Sites that were never found leak 3.3 percent, sites on the list 18 percent. Counting after the find says 20 percent and counting all looks 22"
}
:::

The list is a different crowd from the field, and no way of counting changes that.
::::

The sites on the list leak 18 % of the time. That's *true*: a site that leaks often is found more often. Those that were missed leak 3 %. So there are two questions here, and people mix them up:

- **How often do the sites on my list leak?** 18 %. Counting after the find gives 20 %. Counting all looks gives 22 %.
- **How often does a site of this field leak?** 10 %. For that you need the sites that were never found, with their empty looks.

Why 20 and not 18? A site found on its second look has eight looks left to be counted, one found on its tenth has none. The eager leakers are found early and bring more looks. If you average over *sites* and not over looks, it's closer to fair. Small, but don't be surprised by it.

(ftm-found-leaking-real)=
## Two real places

(ftm-found-leaking-step-3)=
### Step 3: The same site an hour later

In the game the next look was news. At the gas site we can ask how long it takes until that's true.

::::{figure}
:label: fig-ftm-found-leaking-gas

:::{anywidget} figures/found_leaking.mjs
:css: figures/start.css

{
  "figure": "gas",
  "alt": "Share of the looks that see a leak at the gas site, by the time since a look that found one. After 15 minutes 88 percent, after one hour 68, after 8 hours 48, after 12 hours 43, after a day 52 and after ten days 44. Over all days it is 39 percent"
}
:::

An aircraft that turns around after a find sees the same leak again. It doesn't confirm a habit.
::::

If the aircraft turns back after a quarter of an hour, it sees a leak in 88 % of the cases. That says nothing about how often this site leaks. After 8 to 12 hours we're at 43 to 48 %. After a full day it's back at 52 %: the same hour, the same habits ([27.1](#ftm-same-hour)). And even after ten days it's 44 % and not 39. The site has good and bad weeks ([27.5](#ftm-drifting-rate)), and you're more likely to find it in a bad one.

With ten looks, 25 hours apart, as a campaign might do:

| count | share |
|---|---|
| all looks | 42 % |
| all but the find | 36 % |
| only after the find | 44 % |
| the truth, all minutes | **39 %** |

Here "only after the find" *loses*. (Two of its five points too many come from the calendar: ten such looks need ten days, so the quiet last days of the record hardly get any, and the share of all looks in this game is 41 %.) The repair assumes that the looks after the find don't know of it. At this site they do. So at a place that leaks this often, where nearly every record has a find in the first few looks, the repair does more harm than good. There's no recipe for all cases. There's the sentence in step 1 of the algorithm.

(ftm-found-leaking-step-4)=
### Step 4: A list, and what came after

The Permian campaign flew on 15 days within 18. We pretend to stop after 5, 8 or 11 flight days, make the list of all sources seen so far, and write down a share for it. Then we open the remaining days, and look at the same sources.

::::{figure}
:label: fig-ftm-found-leaking-permian

:::{anywidget} figures/found_leaking.mjs
:css: figures/start.css

{
  "figure": "permian",
  "alt": "Share of looks with a plume at the listed Permian sources. After 8 flight days all looks say 63 percent, looks after the find 53, looks on another day than the find 41, and the remaining days brought 47"
}
:::

Press the buttons for a list made earlier or later. The last row is what came.
::::

| list made after | all looks | after the find | on another day | what came |
|---|---|---|---|---|
| 5 flight days | 71 % | 62 % | 53 % | **48 %** |
| 8 flight days | 63 % | 53 % | 41 % | **47 %** |
| 11 flight days | 54 % | 54 % | 50 % | **40 %** |

All looks promise too much each time, by 14 to 24 points. Counting after the find removes 41 % and 63 % of that gap for the first two lists, and next to nothing for the third. Leaving out the whole day of the find is closest in two of three, and too low once. With these few days its range is wide (36 to 68 % for the first list).

And part of the gap isn't a bias of counting at all. The share itself went down in the last days, which no list can know. Real data are like this: the correction goes the right way, and it doesn't make the problem disappear.

The lesson for a repair programme: if you come back later to all the sites of a list, expect about **a quarter to a third fewer** leaks *without having repaired anything*. That's for all sites of a list. For the worst ones it's more ([27.8](#ftm-many-sites)). Compare with sites from the same list that you didn't visit.

(ftm-found-leaking-code)=
## The code

plumax has both right ways: `log_prob_given_discovery` starts at the find, and `log_prob_given_detected` divides by the chance to be on the list.

:::{dropdown} A field where every site leaks 10 % of the time
```python
import jax
import jax.numpy as jnp
import numpy as np
from plumax.population import log_prob_given_detected, log_prob_given_discovery
from pyrox_xtreme.point_processes.operators import OnOffRateSource

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)
truth, looks = 0.10, 10
leaks = rng.random((3000, looks)) < truth
leaks = leaks[leaks.any(1)]                                           # only sites that were found
find = leaks.argmax(1)
print(f"{len(leaks)} of 3000 sites on the list, leaks in {leaks.mean():.1%} of their looks (truth {truth:.0%})")

good = 1 - 1e-6                                                       # a perfect camera
seen = jnp.asarray(np.stack([np.where(leaks, 1 - good, good), np.where(leaks, good, 1 - good)], -1))
empty = jnp.broadcast_to(jnp.array([good, 1 - good]), seen.shape)     # what a look with no plume says
times = jnp.broadcast_to(jnp.arange(looks) * 1.0, leaks.shape)
mask = jnp.ones(leaks.shape, bool)
later = jnp.asarray(np.arange(looks) >= find[:, None])                # from the find on
fresh = jnp.where(later[..., None], seen, 1.0)                        # the empty looks before it say nothing


def source(share, fast=50.0):
    """An on-off site that forgets within minutes, so that looks on two days are separate."""
    return OnOffRateSource(fast * share, fast * (1 - share), jnp.ones(1), jnp.ones(1))


@jax.jit
def ways(share):
    site = source(share)
    from_find = jax.vmap(lambda t, p, m, d: log_prob_given_discovery(site, t, p, m, discovery_index=d))
    on_list = jax.vmap(lambda t, p, n, m: log_prob_given_detected(site, t, p, n, m))
    return (from_find(times, fresh, later, jnp.asarray(find)).sum(), on_list(times, seen, empty, mask).sum())


shares = np.linspace(0.02, 0.3, 57)
both = np.array([ways(s) for s in shares])
print(f"from the find on: {shares[both[:, 0].argmax()]:.1%}")
print(f"given a find:     {shares[both[:, 1].argmax()]:.1%}")
```
:::

Be careful with `log_prob_given_discovery`. It takes out the find, but it keeps every look that you give it. Leave the empty looks before the find in the record, and it says 6 % here: the error of the middle row in Step 1.

(ftm-found-leaking-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a site is listed at its first leak | listed after a complaint, or from a map of sites | nothing wrong with the first look | count all looks |
| the looks after the find don't know of it | they come within hours, or the site has weeks | a share that falls with the time since the find | wait, or model the memory: [27.3](#ftm-on-and-off) |
| we come back to all sites alike | the worst get more visits | many looks at few sites | average over sites, or [20.4](https://jejjohnson.github.io/pyrox/xev-panel-filter/) |
| the rate isn't selected | large leaks are found first | the first rate of a site is its largest | leave the first rate out as well ([27.8](#ftm-many-sites)) |
| nothing was repaired | the operator was told | fewer leaks after the find | that's the effect you want to measure: compare with sites that nobody told |

If you remember one thing: **before you count, say in one sentence how this site got on your list. Then start to count after that.**

Next, in [27.8](#ftm-many-sites): a list of hundreds of sites with three looks each, and what they can learn from each other.

(ftm-found-leaking-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\pi$ | share of the time that a site leaks | scalar | – |
| $n$ | looks at the site | scalar | – |
| $k$ | looks with a leak | scalar | – |
| $d$ | the look that found it | scalar | – |

:::

:::{dropdown} Words

- **Discovery bias**: the error from counting the event that made you look.
- **Conditioning**: to ask for the chance of the data given that you got to see them.
- **Regression to the mean**: what was picked for being extreme is less extreme the next time.
- **Truncated**: sites with no leak are missing from the list, and you don't know how many there are.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence. The looks over the Permian are from Cusworth et al. (2026).
