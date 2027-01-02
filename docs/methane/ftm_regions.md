---
title: "33.1 · Regions and responses: the analytical inversion"
subtitle: "Follow the methane · the whole globe"
short_title: "33.1 Regions and responses"
description: "Which sources explain the methane of 2019? We cut the world into fourteen regions, ask a transport model what each one does to the air, and solve for all of them at once in closed form. TROPOMI and flasks say 580 Tg, with a 90 % range of 572 to 587. Then a made-up world shows that the ranges of single regions are too narrow, and why."
label: "ftm-regions"
date: "2027-01-02"
keywords: ["methane", "atmospheric inversion", "response functions", "TROPOMI", "Bayesian linear regression", "aggregation error", "averaging kernel"]
---

+++ {"part": "abstract"}

We have a model that turns sources into gas ([chapter 32](#ftm-ch32)). Now we go the other way: we have the gas, and we want the sources. Gas adds up. So we can ask the model what one million tonnes from each region does to every measurement, and write the answers in a table. Then finding the sources is a weighted fit with a closed form. With a year of TROPOMI and flasks from 49 stations it says 580 Tg for 2019, with a 90 % range of 572 to 587. The maps said 592, give or take 55. It takes a third off East Asia. But we also try it on a made-up world where we know the truth. The sum comes out right. For 8 of 24 single sources the truth falls outside the claimed range. We show where that comes from, and what you can do about it.

+++

(ftm-regions-problem)=
## The problem

In [chapter 32](#ftm-ch32) we put public maps of all sources into a model with real winds, and compared its gas with what was measured in 2019. Model and satellite didn't agree, and neither did model and flasks. Part of that was our stratosphere. The rest could be the sources. So which ones would we have to change, and by how much?

You could try by hand. Take 10 % off China, run a year, look, put 5 % on the Amazon, run a year again. But there are many regions, everything mixes, and one run takes minutes.

You may know this problem from the ocean. You see the surface height, and you want the currents below. Or you see a tracer, and you ask where the water came from. You measure the effect, and you want the cause.

**Given the gas, which sources fit it best, and how sure can we be?**

### Running example: 2019

We use the whole year, with two sets of eyes: TROPOMI's columns, corrected with GOSAT [@balasus2023], and NOAA's flasks. The satellite gives 14,469 monthly means of boxes, 4 by 5 degrees each, between 60° S and 60° N. The flasks give 568 monthly means at 49 stations. We leave out four more stations that sit right next to big sources, for the reason in [32.5](#ftm-what-it-sees-step-4). And as we learned there, the satellite's own guess stands in for the top of our model.

(ftm-regions-idea)=
## The idea

**ELI5: who left the taps on?** A house has fourteen taps and one big tub. You can't look into the bathrooms, but you can sniff and measure the water in the tub at many spots. So on a quiet day you open one tap at a time, a little, and write down what changes at each spot. Now you have a table. When the tub is a mess later, you look for the mix of taps that explains all your spots together.

```text
 open one tap at a time    2019
 ┌────────────────────┐    ┌──────────┐
 │ 1 Tg from region u │    │ measured │
 │ in month m         │    │ gas  y   │
 └─────────┬──────────┘    └────┬─────┘
           ▼ model              ▼
 ┌────────────────────┐   ┌───────────┐
 │ one column of H    │──►│ weighted  │
 └────────────────────┘   │ fit       │
   maps q_a, how wrong ──►│           │
   they may be: B         └────┬──────┘
                               ▼
                        q̂  and its range
```

This works because methane adds up. Twice the source gives twice the gas, and the gas of two regions is the sum of the two. Strictly that's only true if methane doesn't change the OH that burns it. It does, a little, and we hold OH fixed here. [33.4](#ftm-sources-and-oh) lets it go.

:::{prf:algorithm} The closed answer
:label: ftm-regions-alg

**Input:** measurements $\mathbf{y}$, maps of the sources $\mathbf{q}_a$, a model.

1. Cut the sources into pieces that you want to know: a region, a kind, a month.
2. Run the model once for each piece, with 1 Tg of it and nothing else. What the instruments would read is one column of $\mathbf{H}$ ([Step 1](#ftm-regions-step-1)).
3. Say how wrong the maps may be, $\mathbf{B}$, and how wrong the readings and the model may be, $\mathbf{R}$ ([Step 2](#ftm-regions-step-2)).
4. Solve ([Step 3](#ftm-regions-step-3)).
5. Do it again with made-up measurements of a world you know ([Step 4](#ftm-regions-step-4)).
:::

(ftm-regions-build)=
## Build it

(ftm-regions-step-1)=
### Step 1: One million tonnes at a time

We cut the land into fourteen regions, and the gas of each into two kinds: wetlands, and everything else that lets methane out (cows, rice, waste, coal, oil and gas, fires and so on). Four regions have next to no wetlands, so that makes 24 sources. Each has twelve months. So that's 288 small runs: 1 Tg from one source in one month, spread over its boxes as the maps say, and then carried along until December.

::::{figure}
:label: fig-ftm-regions-puffs

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "puffs",
  "alt": "A million tonnes of gas from one region in January on a map: bright over the region in January, spread over its half of the globe by March, and everywhere by autumn"
}
:::

Pick a source and press play. Colours show the change of the column, from 0.1 ppb up.
::::

Look at January for East Asia: 12 ppb more in the best box. In February it's 2, and in March 0.7. By then the gas has gone round the whole north. At the end of the year 91 % of it is still in the air, but it's the same small number everywhere, a third of a ppb.

So there's a sharp part and a flat part. For a month or so you can tell where the gas came from. After that it only counts for the sum. Keep that in mind, because it explains most of what follows: **the sum of all sources is easy, and who did it is hard.**

Each of these runs gives one column of the table $\mathbf{H}$: what every measurement gets from 1 Tg. We also add seven columns for the air on 1 January, which we don't know perfectly, and five for an offset between satellite and model that may change with latitude. That makes 300 unknowns.

(ftm-regions-step-2)=
### Step 2: How wrong may everybody be?

The maps first. We say that a box of the map may be wrong by half of what it lets out (one sigma), and that boxes within some 500 km are wrong together, because they come from the same statistics. For wetlands we allow 100 % and 1,000 km. For East Asia without wetlands that gives 84 Tg, give or take 16 (again one sigma). Our ranges later on are 90 % ranges, 1.6 times as wide.

Now the measurements, and here's a trap. The satellite gives us 14,469 numbers. If they were all independent, we could pin down nearly everything. But they aren't. Most of the difference between model and satellite doesn't come from the instrument. It comes from our winds, our mixing and our 400 km boxes, and those are wrong in the same way for a whole neighbourhood.

So we measured it. Fit once, look at what's left, and compare neighbours. What's left in two boxes some 500 km apart, which are next to each other on our grid, has a correlation of about 0.6. At 600 to 1,000 km it's still 0.4, and from one month to the next it's 0.5. If you add all of that up, each reading has company that says the same thing: about 12 in space, and 3 in time. So roughly 40 readings count as one. We typically miss a reading by 8 ppb, and so we give each one an error of $8 \times \sqrt{40} = 50$ ppb.

It's what you do with a mooring that samples every ten minutes when the eddies last for a week. You don't get to count each sample.

::::{figure}
:label: fig-ftm-regions-trust

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "The sum of all sources against the number of boxes that share one error: 565 Tg with a tiny range if every box counts on its own, 580 if 40 share one, 587 if 640 do"
}
:::

Press the second button. The satellite's answer never saw the flasks, so they can judge it.
::::

If you ignore this and let every box count, you get 565 Tg with a range of only 3 Tg on each side. It looks great. But flasks that the satellite's fit never saw are then missed by 46 ppb. With 40 it's 20. That's still no better than the plain maps, which miss them by 17, probably because the satellite alone doesn't know its own offset. With both in the fit the flasks are missed by 11.7 ppb, but then they're no longer a fair judge.

(ftm-regions-step-3)=
### Step 3: Solve

Now it's the same weighted fit as in [chapter 15](#ftm-ch15), only larger:

$$
\hat{\mathbf{q}} = \mathbf{q}_a + \mathbf{G} (\mathbf{y} - \mathbf{H} \mathbf{q}_a),
$$

$$
\mathbf{G} = (\mathbf{H}^\top \mathbf{R}^{-1} \mathbf{H} + \mathbf{B}^{-1})^{-1} \mathbf{H}^\top \mathbf{R}^{-1} .
$$

In words: take what the maps can't explain, and share it out over the sources. A source gets more of it if the instruments see it well, and if we weren't sure about it. The matrix in the brackets, inverted, is the covariance of the answer. So the error bars come for free. With 300 unknowns it takes well under a second.

::::{figure}
:label: fig-ftm-regions-real

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "Fourteen regions with what the maps say as a grey bar and the answer as a dot with its range: East Asia falls from 84 to 52, South Asia rises from 50 to 60, most others stay near the maps"
}
:::

Switch between both eyes, the satellite alone and the flasks alone, and press "wetlands" too.
::::

Our 24 sources add up to 580 Tg for 2019, with a 90 % range of 572 to 587. The maps said 592, and allowed for 55 more or less. Another 4 Tg come from small wetlands and islands that we didn't give a knob. They stay as the maps have them, and we leave them out of all sums here.

The largest change is in East Asia without its wetlands: from 84 Tg down to 52 (46 to 59). Both eyes want that, each on its own. The satellite says 51 and the flasks 63. South Asia goes up, from 50 to 60. The wetlands of tropical America go up, from 49 to 63, and those of tropical Africa go down, from 31 to 19.

How does that compare with other people? The group behind CarbonTracker Europe-CH4 did 2019 with flasks and towers, another model and other maps [@tsuruta2017; @erkkila2023]. Their sum is 538 Tg after the soils took their share, and ours is 550 in the same count. That's close. But region by region it's another story. They have 69 Tg for all of East Asia, ours is 53. They have 67 for tropical America, and ours is 97. On average over the regions we end up *farther* from them than the maps were where we started.

So are we wrong, or are they? We can't tell from here. But we can test our own machine.

(ftm-regions-step-4)=
### Step 4: Ask a world where you know the truth

Let's make up a world. It has the same winds, but other maps: coal, oil, gas and rice from rival inventories, and wetlands from another model. We run it, put in noise, an offset and a different 1 January, and read it where the real instruments did. Then our machine gets these readings, and the usual maps to start from.

::::{figure}
:label: fig-ftm-regions-known

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "The same rows with the truth as a black tick: for most regions the tick lies in the range of the answer, but East Asia's answer is 85 and the truth 72, and the wetlands of South Asia are at 3 where the truth is 11"
}
:::

The ticks are the truth. Look at East Asia, and at the wetlands of South Asia.
::::

The sum is fine: 593 Tg (586 to 600), and the truth is 590. But look at the rows. A 90 % range should miss about 2 times in 24. Here it misses 8 times. For East Asia we say 85 (79 to 92), and the truth is 72. We didn't move at all from our own map.

Is the maths wrong? No. We drew 200 worlds that are wrong in just the way we said they may be, and then the ranges hold the truth 89 % of the time. So the formula does what it promises. It's our *beliefs* that don't fit this world, in two ways.

The first is easy. In the made-up world the wetlands of South Asia let out 11 Tg. Our map has 2, and we said it's 2 give or take 1 (one sigma). The data barely see that source (1 % of a change gets through). So we stay where we started and feel sure. **A source that's nearly missing in your maps can hardly come back.**

The second is more interesting, and it deserves its own step.

(ftm-regions-step-5)=
### Step 5: Too few knobs

The rival coal map doesn't just have less coal in China. It has it in *other boxes*. But our knob for East Asia can only turn the whole map up or down, with the pattern fixed. The satellite says "less here, more there". The knob can't do that, and so it does something else that helps a bit, and is still sure of itself. People call this the aggregation error [@kaminski2001].

How much does it do? We can make the world step by step. With the truth in our own pattern and no noise, 5 of the 24 ranges miss. With the rival pattern it's 10. For East Asia the pattern makes about 4 of the 13 Tg. The rest is the pull of our map, and noise, offset and the first air.

You can see it best if you go to the extreme. What if we had one single knob for the whole world?

::::{figure}
:label: fig-ftm-regions-lumped

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "lumped",
  "alt": "The sum of all sources in the made-up world by the number of knobs: one knob says 612 and claims 607 to 616, one knob for each source 599, one for each source and month 593, and the truth is 590"
}
:::

All of these have the same data. Only the number of knobs changes.
::::

With one knob we get 612 Tg and claim 607 to 616. The truth is 590. It's among the worst answers, with one of the *tightest* ranges. Give it a knob for each source and it's 599. With a knob for each month too, it's 593, and for the first time the range holds the truth. Its range is also the widest. It admits more.

A regression on too few variables does the same: what you leave out leaks into what you keep. So when somebody shows you a tight error bar on a continent, ask how many knobs there were inside.

(ftm-regions-step-6)=
### Step 6: Who hears whom?

One more thing comes out of the same matrices, and you should always look at it. Give a source 1 Tg more in the real world. What happens to *all* the answers?

::::{figure}
:label: fig-ftm-regions-kernel

:::{anywidget} figures/regions.mjs
:css: figures/start.css

{
  "figure": "kernel",
  "alt": "A square table of 24 sources against 24 answers: strong on the diagonal for East Asia, South Asia and Europe, and with side lines where wetlands and other sources of one region are mixed up"
}
:::

Tap a square. A perfect inversion would have ones on the diagonal and nothing else.
::::

It's the averaging kernel again, as for the satellite in [32.5](#ftm-what-it-sees-step-1), but now for sources. On the diagonal East Asia has 0.94, Europe 0.84 and South Asia 0.83. So there the answer comes from the data. Cows and coal in Russia have 0.31, and there two thirds of the answer is still our map.

Then look at the two side lines. If cattle in tropical Africa let out 1 Tg more, our answer for the *wetlands* of tropical Africa goes up by 0.37. Both sit in the same place, and the gas doesn't say who made it. Press the second button, and you'll see the other side of this: the errors of the two hang together, with a correlation of −0.61. Our 19 Tg for those wetlands has to be read with that. Their sum is known better than either of them.

(ftm-regions-code)=
## The code

Here's the whole method on one circle of latitude: four regions, a wind, and a satellite that looks at every third box. The solve is one call in [gaussx](https://github.com/jejjohnson/gaussx).

:::{dropdown} Four regions, one wind, and the closed answer
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from gaussx_infer import linear_gaussian_update
from gaussx_linalg import diag

jax.config.update("jax_enable_x64", True)
BOXES, DAYS = 72, 30                                      # round one circle of latitude
region = jnp.repeat(jnp.arange(4), BOXES // 4)            # four regions of 18 boxes


@jax.vmap
def response(one):
    """Run the model once for one region: 1 Tg a month -> its gas in every box   [ppb]."""
    source = (region == one) * 20.0 / DAYS                # ppb a day where it comes out

    def day(gas, _):
        gas = 0.6 * jnp.roll(gas, 1) + 0.4 * gas          # the wind
        return gas + source, None

    return jax.lax.scan(day, jnp.zeros(BOXES), None, DAYS)[0]


looks = jnp.arange(0, BOXES, 3)                           # where a satellite looked
H = lx.MatrixLinearOperator(response(jnp.arange(4))[:, looks].T)
maps = jnp.array([5.0, 2.0, 8.0, 1.0])                    # Tg a month, what we believed
B = lx.DiagonalLinearOperator((0.5 * maps) ** 2)
R = lx.DiagonalLinearOperator(jnp.full(len(looks), 15.0**2))
truth = jnp.array([6.0, 2.2, 5.0, 1.1])
seen = H.mv(truth) + 15.0 * np.random.default_rng(0).normal(size=len(looks))

answer = linear_gaussian_update(maps, B, H, R, seen)
sd = jnp.sqrt(diag(answer.cov))
for name, v in dict(maps=maps, truth=truth, answer=answer.mean, sigma=sd).items():
    print(f"{name:7s}", np.asarray(v).round(2))
```
:::

It prints:

```text
maps    [5. 2. 8. 1.]
truth   [6.  2.2 5.  1.1]
answer  [6.4  1.23 5.26 1.1 ]
sigma   [0.4  0.38 0.4  0.32]
```

`response` runs the model with one region on, and `jax.vmap` does that for all four at once. That's $\mathbf{H}$. The maps were wrong by 3 Tg for the third region, and the answer gets it to 0.26. The second region comes out at 1.23, and the truth is 2.2: two and a half sigma off. That's bad luck with the noise, and a good reminder that it happens.

(ftm-regions-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the pattern inside a region is right | mines open and close, maps are old | tight ranges that don't hold the truth | a knob for each box, [33.2](#ftm-backwards) |
| misses are independent once 40 count as one | a whole season has wrong mixing | the answer depends on how you weigh the eyes | try several weights, as in [Step 2](#ftm-regions-step-2) |
| OH is known | always, to some per cent | a sum that's far too sure of itself | [33.4](#ftm-sources-and-oh) |
| the satellite's error has no map | bright deserts, snow | sources where there are none | [33.5](#ftm-bright-deserts) |
| sources can't be negative, so they won't be | winter in the north | small negative sources | read seasons, not single months |

If you remember one thing: **the sum of the sources is easy to get and the shares are not, and a tight range may only tell you that there were few knobs, or that you counted each reading as if it were alone.**

Next: [33.2](#ftm-backwards) gives every box and every month a knob of its own. That's 79,488 knobs, and we can't run the model once for each. So we'll run it backwards.

(ftm-regions-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{q}$, $\mathbf{q}_a$**: the sources, and what the maps say about them, in Tg (a million tonnes).
- **$\mathbf{y}$**: what was measured, in ppb.
- **$\mathbf{H}$**: the responses. Entry $(i, u)$ says how many ppb reading $i$ gets from 1 Tg of source $u$.
- **$\mathbf{B}$, $\mathbf{R}$**: how wrong the maps, and the readings together with the model, may be.
- **$\mathbf{G}$**: the gain. It says how far each source moves for a ppb in each reading.
- **Averaging kernel of an inversion**: $\mathbf{G}\mathbf{H}$, what the answer does for a real change in each source.
- **Aggregation error**: what goes wrong because sources that could differ have to move together.
:::

For reviews of how this is done for real, see @houweling2017 and the 4D-Var study of @yu2023. The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks are from NOAA GML. The sources to compare with are from CarbonTracker Europe-CH4 [@erkkila2023], CC BY-SA 4.0. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
