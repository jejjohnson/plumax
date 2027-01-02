---
title: "33.3 · The ensemble way: a localised filter"
subtitle: "Follow the methane · the whole globe"
short_title: "33.3 A localised filter"
description: "Invert the planet's methane without a backward model: 32 worlds run side by side, each wrong in its own way, and their spread says how sources and readings go together. We see why a small crowd invents ties across the globe, how a bell of 1,500 km cures that, and how close the filter comes to the closed answer for 2019."
label: "ftm-local-filter"
date: "2027-01-02"
keywords: ["methane", "ensemble Kalman filter", "LETKF", "localisation", "sampling error", "inflation", "smoother lag", "TROPOMI"]
---

+++ {"part": "abstract"}

[33.2](#ftm-backwards) needed a model that runs backwards, and gave us no error bars. Here we do without the first and get the second. We run 32 worlds side by side, each with its own sources, and look at which sources go together with which readings. Such a small crowd also sees ties that aren't there, such as between Europe and the other side of the world. So we only let a box listen to readings around it. For 2019, with TROPOMI alone, the filter lands within the ranges of the closed answer for all 24 sources. But for the sum of the planet its 90 % range is two and a half times as wide: 530 to 580 Tg.

+++

(ftm-local-filter-problem)=
## The problem

[33.2](#ftm-backwards) found a source for every box with a model that runs backwards. That's strong, but it has two holes. First, you need the backward model. JAX gave us ours for free, since we wrote the forward one in JAX. The big chemistry models are old Fortran, and people spend years on their adjoint. And second, in the end you have one map without error bars.

There's another way, and weather centres use it every day. You don't ask for slopes. You run a small crowd of worlds side by side, each a bit wrong in its own way, and look at how their errors go together. In [21.4](#ftm-no-slopes) we did that for one leak with three unknowns. Now we have 6,624 unknowns in every half month.

**Can 32 worlds stand in for a table with 6,624 rows and columns?**

### Running example: 2019, with 32 worlds

The same model and maps, but only the satellite this time, half month by half month. So the flasks stay hidden, and they can judge the answer. One thing we borrow. The offset between satellite and model, 4 to 12 ppb depending on latitude, comes from the closed answer with the satellite alone. The filter takes it as known, so its ranges leave that doubt out.

(ftm-local-filter-idea)=
## The idea

**ELI5: thirty friends guess the recipe.** Thirty friends bake the same cake, and each one misremembers the recipe a bit. You taste. The cakes with more sugar are also the browner ones. Now someone shows you a photo of the real cake, and it's very brown. You haven't tasted it, but you say: more sugar. You never learned any chemistry of sugar. You only saw in the crowd that the two go together.

```text
 half month w
┌──────────────────────┐
│ 32 worlds, each with │ the model,
│ its own taps and air │ 32 times ─┐
└──────────────────────┘           ▼
       ▲                 32 skies, compared
       │ next half       with the satellite
       │ month                     │
┌──────┴───────────────┐           │
│ each box: mix worlds │◄──────────┘
│ that fit the looks   │ looks far away
│ around it            │ count less
└──────────────────────┘
```

Write the worlds' sources as columns, less their mean: $\mathbf{X}'$, with $N_e$ columns. And write what each world would show the satellite, less the mean, as $\mathbf{Y}'$. Then the two tables that an inversion needs come straight from the crowd:

$$
\mathbf{B} \approx \frac{\mathbf{X}' \mathbf{X}'^\top}{N_e - 1} ,
\qquad
\mathbf{B} \mathbf{H}^\top \approx \frac{\mathbf{X}' \mathbf{Y}'^\top}{N_e - 1} .
$$

There's no $\mathbf{H}$ on the right, and no backward run. You only need the model forwards.

:::{prf:algorithm} A localised filter for sources
:label: ftm-local-filter-alg

**Input:** $N_e$ worlds with their own sources and air, a model, readings.

1. Run all worlds through the next half month, and note what the satellite would see in each.
2. For each box, take the readings around it. Trust them less the further away they are ([Step 2](#ftm-local-filter-step-2)).
3. Find the mix of worlds that fits these readings best, and mix the box's air and sources that way. Do the same with its sources of the last four half months ([Step 3](#ftm-local-filter-step-3)).
4. Shrink the spread of the box by what it has learned.
5. Let the sources drift back towards the maps a little, give them some fresh errors, and go to 1.
:::

This kind of filter is called LETKF, the local ensemble transform Kalman filter [@hunt2007]. "Local" is rule 2, and "transform" is the mixing of rule 3. Each box has a fit with only 32 unknowns, the weights of the worlds, and all boxes can be done at the same time.

(ftm-local-filter-crowd)=
## What a crowd can and can't know

(ftm-local-filter-step-1)=
### Step 1: Ties that aren't there

A small crowd has a fault. Throw 32 pairs of dice, and the two dice will seem to go together a bit, by luck alone. Now do that for thousands of boxes.

::::{figure}
:label: fig-ftm-local-filter-ties

:::{anywidget} figures/local_filter.mjs
:css: figures/start.css

{
  "figure": "ties",
  "alt": "A world map of how a source in Europe in July goes together with the gas everywhere: the exact ties sit around Europe, and with 32 worlds there are blobs all over the globe"
}
:::

How the source in Europe in July goes together with the month's gas in each box. Begin with "exact", then look at 32 worlds, and then turn on the bell.
::::

Take the source in Europe in July. Its exact ties to the gas follow from $\mathbf{B}$ and $\mathbf{H}$ of [33.1](#ftm-regions). With 8 to 64 worlds the ties are typically off by 0.1 to 0.2. With 32, single boxes on the other side of the world show 0.35, and with 16 over 0.6. So a cloud of gas over Argentina would change the source in France. With 128 worlds the error is 0.08. Each crowd here is one throw of the dice, so these numbers jump about. On average the error falls like one over the root of the number of worlds, so you would need thousands to get rid of it.

(ftm-local-filter-step-2)=
### Step 2: Trust your neighbours

The cure is blunt. We know that a reading in Argentina says little about France, whatever the crowd thinks. So we multiply the trust in a reading with a bell around the box. Ours falls to a fifth at a radius that we choose, and to nothing at twice that.

::::{figure}
:label: fig-ftm-local-filter-sweep

:::{anywidget} figures/local_filter.mjs
:css: figures/start.css

{
  "figure": "sweep",
  "alt": "The error of a year's sources against the number of worlds: without a bell, 8 worlds are off by 8.4 Tg, more than the maps, and claim 0.9; with a bell of 3,000 km and 32 worlds it is 5.0 against 4.7 for the closed answer"
}
:::

Change the bell. Orange is how far the crowd is off in a known world, blue how far it thinks it is off.
::::

We can test that in the small world of [33.1](#ftm-regions), with its 24 sources and 12 months, since there we have the closed answer. The truth is a made-up world again. The maps are typically off by 6.5 Tg a source, and the closed answer by 4.7. (To judge only the crowd, we tell everybody the first air and the offset here. That's why it does a bit better than the 5.0 of [33.2](#ftm-backwards-step-6).)

Without a bell, 8 worlds are off by 8.4 Tg. That's worse than not looking at any data! And they claim to be off by 0.9. This is the real danger of a small crowd: it's not only wrong, it's sure of itself. With 32 worlds and a bell of 3,000 km you get 5.0 and a claim of 3.5.

But a bell isn't free. With 500 km you're off by 6, no matter how many worlds you take. You threw away true ties along with the false ones, since gas travels thousands of kilometres in a month. So the bell is a trade. The more worlds you can pay for, the wider you can make it.

(ftm-local-filter-step-3)=
### Step 3: How long to wait

A filter goes forward in time. But what Siberia let out in July arrives at many looks only in August. So when the readings of August come in, we also let them correct the sources of July. How far back should that go?

::::{figure}
:label: fig-ftm-local-filter-lag

:::{anywidget} figures/local_filter.mjs
:css: figures/start.css

{
  "figure": "lag",
  "alt": "The doubt that stays about a month's source: 79 % with readings of the same month, 75 % after one more month, 74 % after two, 71 % after a whole year"
}
:::

How much each further month of readings helps.
::::

Again with the closed answer, month by month. Readings up to the end of the same month leave 79 % of the doubt about a source. One more month makes it 75 %, two make it 74 %. Then you could wait till the end of the year and only get to 71 %. It's what [33.2](#ftm-backwards-step-3) showed from the other side: after two or three months the air has forgotten where the gas came from. So we stop after two months, four of our steps.

There's a third knob, inflation. Each update makes the crowd narrower, and a crowd that's too narrow no longer listens. Weather filters blow the spread up again by some factor. We don't need a made-up factor, since the sources of each new half month get fresh errors anyway, as large as [33.1](#ftm-regions) says they are.

(ftm-local-filter-answer)=
## The answer

(ftm-local-filter-step-4)=
### Step 4: A year with 32 worlds

Now the real thing: 3,312 boxes with two kinds of sources each, 32 worlds with their own sources and first air, and a satellite pass every half month. The bell is at 1,500 km, like in @pendergrass2025. One year takes half an hour.

::::{figure}
:label: fig-ftm-local-filter-change

:::{anywidget} figures/local_filter.mjs
:css: figures/start.css

{
  "figure": "change",
  "alt": "Changes of the sources by box for 32 worlds with a bell: less over eastern China and the Congo, more over India and the Amazon; without a bell the map is speckled, with boxes of opposite sign next to each other"
}
:::

Compare the three crowds, and then the known world.
::::

With the bell the map looks like the one of [33.2](#ftm-backwards-step-5), with less over eastern China and the Congo, and more over India and the Amazon. It has seen no backward model and no flask.

Now press "no bell". The large patches stay, but the map gets speckled. Europe has one blue box among pale ones, and the west of North America has red and blue side by side. In the known world you can check it: with the bell 5 of 24 truths fall outside of the 90 % ranges, and without it 9. By luck 2 or 3 would. The ranges are a third narrower, and that's the crowd being sure of itself again.

Is the satellite fitted? Each half month we look before we update, so it's a real forecast. It misses the satellite by 9 to 11 ppb for most of the year, by 14 in October, and by 10 at the end. So it doesn't drift away.

(ftm-local-filter-step-5)=
### Step 5: Against the closed answer

[33.1](#ftm-regions) can solve nearly the same problem in closed form, with the satellite alone. That's what the filter should come out with.

::::{figure}
:label: fig-ftm-local-filter-against

:::{anywidget} figures/local_filter.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "The crowd of 32 worlds against the closed answer for 24 sources: all crowd answers lie within the closed 90 % ranges"
}
:::

Blue is the crowd with its own range, orange the closed answer from the satellite alone.
::::

All 24 sources of the filter lie within the 90 % ranges of the closed answer, and they're typically 2.5 Tg apart. East Asia is at 55 Tg, and the closed answer at 51. The filter's ranges come for free, straight from the spread of the worlds.

The sum is where you pay for the bell. The filter says 555 Tg with a range of 530 to 580, and the closed answer 573, with 563 to 583. Without the bell the filter's range is 555 to 576. The slow rise of the whole planet is in every reading, a little. But each box only hears those around it, and for each of them alone the whisper is too quiet. So the filter's range for the sum is two and a half times as wide as that of the closed answer. If you care about the total, give it one extra number for the whole world that hears everything.

In the known world it's typically off by 5.5 Tg a source. The closed answer, with the satellite alone and the offset given, is at 4.8, and the maps are at 6.5. Without the bell it's 5.8. The crowd of 12 worlds got 5.2, a bit better than 32, and that's luck. Our small world in [Step 2](#ftm-local-filter-step-2) ran each crowd eight times, and a single year can't show a difference that small.

And the flasks, which neither of them has seen? The filter misses them by 21 ppb, and the closed answer by 20. The plain maps miss them by 17. So at the ground both are *worse* than no inversion at all, as we saw in [33.1](#ftm-regions-step-2). A satellite alone isn't enough here, whichever way you solve it.

(ftm-local-filter-code)=
## The code

Here's a coast with 120 boxes in a row, a wind along it, and a satellite that sees every second box. `LETKF` from [filterax](https://github.com/jejjohnson/filterax) does the update.

:::{dropdown} 24 worlds, three bells
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from filterax import gaspari_cohn
from filterax.filters import LETKF

jax.config.update("jax_enable_x64", True)
BOXES, WORLDS = 120, 24
place = jnp.arange(BOXES, dtype=float)                    # a coast, boxes in a row
close = jnp.exp(-0.5 * ((place[:, None] - place) / 4.0) ** 2)   # errors of the maps
root = jnp.linalg.cholesky(close + 1e-6 * jnp.eye(BOXES))
smear = jnp.exp(-jnp.abs(place[:, None] - place - 1.0) / 2.0)   # a source and its gas


def gas(source):
    """What a satellite reads over every second box   [ppb]."""
    return (smear @ source)[::2]


rng = np.random.default_rng(1)
truth = root @ rng.normal(size=BOXES)
seen = gas(truth) + 1.0 * rng.normal(size=BOXES // 2)
noise = lx.DiagonalLinearOperator(jnp.ones(BOXES // 2))
worlds = jnp.asarray(rng.normal(size=(WORLDS, BOXES))) @ root.T

for words, reach in {"6 boxes": 6.0, "15 boxes": 15.0, "everywhere": 1e9}.items():
    answer = LETKF(radius=reach, taper_fn=gaspari_cohn).analysis(
        worlds, seen, gas, noise, state_coords=place[:, None], obs_coords=place[::2, None]
    ).particles
    miss = jnp.sqrt(jnp.mean((answer.mean(0) - truth) ** 2))
    claim = jnp.sqrt(jnp.mean(answer.var(0, ddof=1)))
    print(f"{words:10s}: off by {miss:.2f}, claims {claim:.2f}")
print(f"the maps are off by {jnp.sqrt(jnp.mean(truth**2)):.2f}")
```
:::

It prints:

```text
6 boxes   : off by 0.26, claims 0.27
15 boxes  : off by 0.23, claims 0.24
everywhere: off by 0.34, claims 0.19
the maps are off by 0.63
```

The same story in a small world. The maps are off by 0.63. With a bell of 15 boxes the filter is off by 0.23 and knows it. Without a bell it's off by 0.34 and claims 0.19. You only give it the places of the sources and of the readings, `state_coords` and `obs_coords`, and a radius.

(ftm-local-filter-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| far ties are luck | the far gas is real, like the slow rise of the whole world | single regions are right and the sum drifts | one number for the whole world that sees everything |
| the crowd is wrong in the way we are | the winds or OH are off, and all worlds share them | a narrow crowd next to the truth | give the worlds other winds and OH |
| the spread stays wide enough | many updates in a row without fresh errors | the filter stops listening | inflation, or fresh errors |
| errors are bells around a mean | a box can't emit less than nothing | negative sources in some worlds | the worlds as factors, on a log scale |

If you remember one thing: **a crowd of worlds replaces the backward model and brings error bars, but it invents ties, so let each box listen to its surroundings only.**

Next: all three ways took one thing for granted, the fire that burns methane. [33.4](#ftm-sources-and-oh) lets it go.

(ftm-local-filter-words)=
## Words and symbols

:::{dropdown} Words

- **$N_e$**: the number of worlds in the crowd.
- **$\mathbf{X}'$, $\mathbf{Y}'$**: what each world has more or less than the mean, in its sources and in what the satellite would see.
- **Localisation**: to let a box listen only to readings around it.
- **Bell**: here the function of Gaspari and Cohn. It looks like a Gaussian, but it ends.
- **Lag**: how far back in time new readings may still correct a source.
- **Inflation**: to make the crowd's spread wider by hand, after updates made it too narrow.
- **LETKF**: local ensemble transform Kalman filter.
:::

The filter is that of @hunt2007. An inversion of 2019 to 2023 with TROPOMI and such a filter is in @pendergrass2025: they take 32 worlds, too, with a bell of 1,500 km. The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks are from NOAA GML. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
