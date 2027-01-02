---
title: "33.2 · Global 4D-Var: a flux for every cell"
subtitle: "Follow the methane · the whole globe"
short_title: "33.2 Global 4D-Var"
description: "Can an inversion find a methane flux for every box of the globe? With 79,488 unknowns you can't run the model once for each. So we run it backwards. We draw footprints of single readings on the globe, check the backward model to five digits, and solve for 2019 in twelve rounds of conjugate gradients."
label: "ftm-backwards"
date: "2027-01-02"
keywords: ["methane", "4D-Var", "adjoint model", "footprint", "conjugate gradients", "atmospheric inversion", "JAX", "TROPOMI"]
---

+++ {"part": "abstract"}

In [33.1](#ftm-regions) each region had one knob a month, and the pattern inside was fixed. Now each box gets its own: 79,488 knobs. We can't run the model once for each any more. But we can run it backwards, and one run backwards says what *all* boxes do to the misfit. We look at single readings first, and see how far back in time they can tell where gas came from: two or three months. Then we go down the hill for twelve rounds. For 2019 we get 581 Tg, next to 580 by region, and a map that shows where in each region the changes sit. In a made-up world it's about as close to the truth as the regions were. What it doesn't give us is a range.

+++

(ftm-backwards-problem)=
## The problem

In [33.1](#ftm-regions) we had one knob for each region, kind and month. That gave tight ranges, and some of them were wrong, because the pattern inside a region was fixed. The cure is easy to say: give each box its own knob. With 46 by 72 boxes, two kinds of sources and twelve months, that's 79,488 knobs.

But [33.1](#ftm-regions) needed one run of the model for each knob. Our 288 runs took more than an hour on four cores. For 79,488 it would be about two weeks, and the table $\mathbf{H}$ alone would fill ten gigabytes.

If you've worked with an ocean state estimate like ECCO, you know the way out. There you have winds and heat for every cell and every day, millions of knobs, and nobody runs the model once for each. They run it backwards.

**How do you find eighty thousand numbers with a few dozen runs?**

### Running example: 2019, box by box

The same year, the same satellite and flasks, the same errors as in [33.1](#ftm-regions). Only the knobs are new. A box may be wrong by half of what it lets out (wetlands by all of it), and neighbours are wrong together, within 500 km (wetlands 1,000).

(ftm-backwards-idea)=
## The idea

**ELI5: the smell of pancakes.** You smell pancakes in the stairwell. Who's making them? You could ask all forty neighbours to make one, in turn, and sniff each time. Or you think backwards. The air I breathe now came up from the second floor. Before that it came from the left door. One walk back, and you know it for every kitchen at once.

```text
 forwards: one source, all readings
   q ──► day 1 ──► ··· ──► day 365 ──► y

 backwards: one reading, all sources
   ∂y/∂q ◄── day 1 ◄── ··· ◄── day 365 ◄─ 1

 4D-Var: both, again and again
   q ─► forwards ─► misses ─┐
   ▲                        ▼
   └── a step ◄── slopes ◄── backwards
```

Forwards you push one source through the year, and you get what it does to *all* readings. That's a column of $\mathbf{H}$. Backwards you start at one reading, and you get what *all* sources do to it. That's a row. And you can start with all readings at once, each weighted by how badly we miss it. Then one run backwards gives the slope of the whole misfit with each of the 79,488 knobs:

$$
\nabla \mathcal{J} = \mathbf{B}^{-1} (\mathbf{q} - \mathbf{q}_a) - \mathbf{H}^\top \mathbf{R}^{-1} (\mathbf{y} - \mathbf{H} \mathbf{q}) .
$$

Here $\mathcal{J}$ is the cost. It's half of two sums of squares, each in units of its own error: how far we are from the maps, and how badly we miss the readings. (The costs that we print below are the sums without the half.) The answer of [33.1](#ftm-regions) is the lowest point of the same cost, with fewer knobs. $\mathbf{H}$ is a run forwards, and $\mathbf{H}^\top$ is a run backwards. We never write down the matrix.

People call the backward run the adjoint. You know it under another name. It's what backpropagation does in a neural net. Each day of the model is a layer, and the year is a net with 365 of them.

:::{prf:algorithm} 4D-Var with conjugate gradients
:label: ftm-backwards-alg

**Input:** readings $\mathbf{y}$, maps $\mathbf{q}_a$, $\mathbf{B}$, $\mathbf{R}$, and a model that runs both ways.

1. Start from the maps.
2. Run forwards through the year, and note what each reading misses.
3. Divide the misses by their variances, and run them backwards ([Step 1](#ftm-backwards-step-1)). Add the pull of the maps. That's the slope.
4. Take a step that's as long as the curvature allows, in a direction that doesn't undo the last ones.
5. Go to 2, until the cost stops falling ([Step 4](#ftm-backwards-step-4)).
:::

It's 4D because of time. All readings of the year speak at once, and a flask in September can say something about July.

(ftm-backwards-backwards)=
## Backwards

(ftm-backwards-step-1)=
### Step 1: Who could have made this reading?

Let's start with one single reading, and go back from there.

::::{figure}
:label: fig-ftm-backwards-feet

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "feet",
  "alt": "A world map of which boxes one flask in Ireland could have seen: the ocean to the west and Britain in the same month, all of the north a month or two before, and nearly the same over all of the north half a year before"
}
:::

Pick a reading and move the slider back in time. The colours show how many ppb a Tg from that box and month would add to the reading.
::::

It's a footprint, as in [chapter 24](#ftm-ch24), but for the globe. Take the flask in Ireland in September. For the same month it sees its own box best, and then the North Atlantic and the lands on both sides of it. A Tg from its own box would add 244 ppb. Go back one month, and the best box adds 7. Two months, and it's 2. Six months back, the footprint has spread over all of the north, with about 0.6 ppb for everyone there.

Now look at the satellite over the Sahel. It sees a whole column, so even its own box adds only 29 ppb. But it has a friendly footprint: wide, and over places where nobody takes flasks.

(ftm-backwards-step-2)=
### Step 2: Is it the same model?

A backward model is easy to get wrong. One sign, one day too many, and the fit still runs, but to a wrong place. So you test it. The number must be the same in both directions, since it's the same number: what a Tg from source $u$ does to reading $i$.

::::{figure}
:label: fig-ftm-backwards-twice

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "twice",
  "alt": "864 pairs of a source and a reading, computed with a run forwards and with a run backwards, all on the line"
}
:::

Forwards from the source, or backwards from the reading. Move through the pairs.
::::

We took three flasks, 24 sources and 12 months. That's 864 numbers. Forwards they come from the 288 runs of [33.1](#ftm-regions), and backwards from a single one. The largest is the flask in Tasmania in September, for a Tg from Australia in the same month: 4.96352 ppb forwards and 4.96352 backwards. The worst of all 864 pairs is off by 0.000009 ppb.

Where does the backward model come from? We hardly wrote any of it. The model of [32.1](#ftm-globe) is written in JAX, and JAX can run such a program backwards. Two things we did by hand. The mixing near the ground got its own backward rule: it's a symmetric solve, so going back is the same solve again. And we changed the transport. The scheme there has a limiter, a switch that keeps a sharp cloud from making ripples. With a switch in it the model isn't a straight line any more, and 2 Tg don't do twice as much as 1. So for this chapter we took the switch out. What you lose is small ripples near strong sources.

And a practical point. Backpropagation needs the state at each layer, and a year of them doesn't fit into memory. But our model is linear, so its backward run only needs the *winds* of each day, and those we have on disk.

(ftm-backwards-memory)=
## How long is the window?

(ftm-backwards-step-3)=
### Step 3: The air forgets where, but not how much

How long should such a window be? For the weather it's 6 or 12 hours. After that, small errors have grown and the fit breaks. Methane is kinder, since it only rides along.

::::{figure}
:label: fig-ftm-backwards-memory

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "memory",
  "alt": "A Tg of January from East Asia: 2.2 ppb over its own region in the same month, 0.8 in February, 0.5 in March, and from then on near the mean of the globe of a third of a ppb"
}
:::

Orange is over the source, blue the mean of the world. When they meet, the air has forgotten where the gas came from.
::::

Take a Tg from East Asia in January. In that month its own sky has 2.2 ppb more. In February it's 0.8, in March 0.5. The mean of the world is a third of a ppb from February on. So most of the shape is gone after two or three months. Over Europe it takes longer: in May there's still twice the mean. The amount stays, and after a year 91 % of it is still there.

That makes two rules. To know *where* gas comes from, you need readings from the same month and the one after. To know *how much*, every later reading helps. So we take the whole year as one window. It also means that the last month of any window is known worse, because nobody has looked at its gas yet. In real life people let the window run some months past the period they care about, and throw the end away.

The other end has a trap as well. What was in the air on 1 January stays there for years. If that's off by 10 ppb, the inversion will look for 27 Tg of sources or sinks to explain it. So the first air needs knobs, too. We have seven of them.

(ftm-backwards-step-4)=
### Step 4: Go down the hill

Now all readings at once. We start from the maps. One run forwards and one backwards make a round, and a round takes a few minutes on four cores.

::::{figure}
:label: fig-ftm-backwards-rounds

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "rounds",
  "alt": "The map of changes round by round: after one round a bit more gas over the tropics, after five a blue spot over eastern China and orange over the Amazon and India, and after that smaller changes"
}
:::

Move through the rounds and watch the map get sharper.
::::

The first round only lifts the tropics, and the sum jumps to 621 Tg. In the second the sum comes back, and eastern China turns blue. Then the map gets sharper. The cost falls from 4,492 to 2,201 after one round, 751 after five and 646 after twelve. We stop there, and that's a choice. The last two rounds still took 2 % off the cost, and moved East Asia and South Asia by 2 Tg each and all other sources by less. That's well inside what we know. A few more rounds would still polish the map a little.

Why so few rounds for 79,488 knobs? Because the data don't speak about most of them. If you count for [33.1](#ftm-regions) how many numbers the readings really settle, it's about 50 out of 300. Directions that the data don't see need no steps, as long as you count each knob in units of its own error. People call that whitening, or preconditioning. Without it, an unimportant box in the ocean and a coal field in China would be measured with the same ruler, and you'd zigzag down the hill for hundreds of rounds.

(ftm-backwards-answer)=
## The answer

(ftm-backwards-step-5)=
### Step 5: 2019, box by box

::::{figure}
:label: fig-ftm-backwards-change

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "change",
  "alt": "Changes of the year's sources for each box: less over eastern China, the Congo and the Gulf, more over the Amazon, northern India, Southeast Asia and Mexico"
}
:::

Press "satellite only" to see what the flasks add, and then the two maps of the known world.
::::

There's less gas over eastern China, as in [33.1](#ftm-regions-step-4). But now we see where: in the coal country of the north, around Shanxi. A single box there loses 10 of its 11 Tg, more than a third of the whole change. The rice lands of the south hardly move. Northern India, the Amazon and Mexico get more. The wetlands of the Congo and the oil fields around the Gulf get less.

::::{figure}
:label: fig-ftm-backwards-against

:::{anywidget} figures/backwards.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "Box by box against region by region for 24 sources: East Asia 84 Tg in the maps, 56 box by box and 52 by region"
}
:::

Add the boxes of a region up again, and hold them against 33.1.
::::

Added up, the 24 sources let out 581 Tg, and the closed answer of [33.1](#ftm-regions-step-4) had 580. 23 of the 24 lie within its 90 % ranges. That's a good check of the arithmetic. It isn't a check of the truth, since both start from the same maps and trust the same readings.

The misses are a bit smaller: 7.5 ppb for the satellite and 10.3 for the flasks, against 7.9 and 11.7. That's all you get for 276 times as many knobs. With the trust that we give the readings, more knobs can't get much closer.

(ftm-backwards-step-6)=
### Step 6: The known world again

And is it truer? The made-up world of [33.1](#ftm-regions-step-4) can tell. It has other maps, so some of its boxes are wrong in a pattern that no region's knob can repair.

Go back to the map and compare "known world: answer" with "known world: truth". The large patches are there: more over India and the Amazon, less over the Gulf, the Congo and Indonesia. Both maps have a correlation of 0.70. What you can't find are the small, sharp spots. The coal maps differ from one box to the next, and we told the inversion that neighbours within 500 km are wrong together. So it smooths.

By region it's typically off by 4.6 Tg a source. The maps are off by 6.5, and the closed answer of 33.1 by 5.0. That's 4.6 against 5.0, and it's closer for 13 of the 24. In a single made-up world that may be luck.

Does it cure the trouble with the pattern? A little. Southeast Asia comes out at 32 Tg (the truth is 32, by region it was 30). In the Middle East one knob was already as good: 28, against 29 by box, and the truth is 27. East Asia hardly moves: 84 by box and 85 by region, and the truth is 72. And where the map has nearly nothing, no box helps. The wetlands of South Asia stay at 3 Tg, and the truth is 11.

So was it worth it? For the sum, no. For single regions, hardly. But 33.1 could only tell us how much. This one also tells us where, and it doesn't ask you to draw borders first. And it scales. Halve the boxes and you have four times the knobs, and still a few dozen runs.

What you don't get is the range. The cost at the bottom tells you the best answer, but not how flat the bottom is. You can draw errors for maps and readings, and do the whole thing again for each draw. That's honest, and it's 30 times the work.

(ftm-backwards-code)=
## The code

The same on one circle of latitude. The window is `StrongFourDVar` from [vardax](https://github.com/jejjohnson/vardax), and JAX gives it the slopes.

:::{dropdown} One run backwards, and a window with 72 knobs
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
from vardax import Batch1D, MaskedIdentity, StrongFourDVar

jax.config.update("jax_enable_x64", True)
BOXES, DAYS = 72, 30


class Air:
    """Gas on a circle of latitude. The state holds the gas and the sources under it."""

    dt = 1.0  # a day

    def step(self, state, dt):
        gas, source = jnp.split(state, 2)
        gas = 0.6 * jnp.roll(gas, 1) + 0.4 * gas          # the wind, a day
        return jnp.concatenate([gas + source, source])    # the sources stay


def run(source, air=Air()):
    """The gas of each day for a source in each box   [ppb a day]."""
    state = jnp.concatenate([jnp.zeros(BOXES), source])
    return jax.lax.scan(lambda s, _: (air.step(s, 1),) * 2, state, None, DAYS)[1][:, :BOXES]


place = jnp.arange(BOXES)
truth = 2.0 * jnp.exp(-((place - 20.0) ** 2) / 30) - 1.0 * jnp.exp(-((place - 50.0) ** 2) / 30)

# who could have made this reading? One run backwards gives every box at once
_, back = jax.vjp(lambda s: run(s)[-1, 40], truth)
foot = back(1.0)[0]
print(f"backwards {foot @ truth:.6f} ppb, forwards {run(truth)[-1, 40]:.6f} ppb")

# the window: 72 sources from 30 days of looks at every third box
day0 = jnp.zeros((1, BOXES))
seen = run(truth) + 5.0 * np.random.default_rng(0).normal(size=(DAYS, BOXES))
looked = jnp.zeros((DAYS + 1, 2 * BOXES)).at[1:, : BOXES : 3].set(1)
looks = Batch1D(
    input=jnp.hstack([jnp.vstack([day0, seen]), jnp.zeros((DAYS + 1, BOXES))])[None],
    mask=looked[None],
)
far = jnp.abs(place[:, None] - place)
close = jnp.exp(-0.5 * (jnp.minimum(far, BOXES - far) / 4.0) ** 2) + 1e-4 * jnp.eye(BOXES)
before = jax.scipy.linalg.block_diag(1e-6 * jnp.eye(BOXES), close)   # no gas at first
window = StrongFourDVar(
    forward=Air(),
    obs_op=MaskedIdentity(),
    prior_mean=jnp.zeros(2 * BOXES),
    prior_cov_op=lx.MatrixLinearOperator(before, lx.positive_semidefinite_tag),
    obs_cov_op=lx.DiagonalLinearOperator(jnp.full(2 * BOXES, 25.0)),
    cov_solver=lx.Cholesky(),
    minimiser=optx.BFGS(rtol=1e-10, atol=1e-10),
    max_steps=2000,
)
found = window(looks)[0, BOXES:]
print("truth ", np.asarray(truth[::10]).round(2))
print("window", np.asarray(found[::10]).round(2))
print(f"typical miss {jnp.sqrt(jnp.mean((found - truth) ** 2)):.2f} ppb a day")
```
:::

It prints:

```text
backwards 9.538129 ppb, forwards 9.538129 ppb
truth  [ 0.    0.07  2.    0.07 -0.04 -1.   -0.04 -0.  ]
window [ 0.01  0.1   1.79 -0.27 -0.18 -1.24  0.01 -0.05]
typical miss 0.14 ppb a day
```

`jax.vjp` runs the model backwards once, and `foot` holds what each of the 72 boxes does to one reading. Multiply it with the real sources, and you get the same number as with a run forwards, to all six digits. The window then finds all 72 sources from looks at every third box. They're typically off by 0.14 ppb a day, and the largest one is 2.

One trick is in there. We made the source a part of the state, next to the gas, with a rule that it never changes. So a standard tool that looks for the best *start* finds the best *source*.

(ftm-backwards-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the model is a straight line | limiters, or OH that reacts to methane | the forward and the backward number differ | go around twice: straighten, solve, straighten again |
| the backward run fits the forward one | someone changes the model and forgets the adjoint | a cost that stops falling too early | the test of [Step 2](#ftm-backwards-step-2), after every change |
| we know how errors hang together | real errors jump at borders | smooth blobs over places with sharp sources | other $\mathbf{B}$, and look what changes |
| the best answer is enough | always, if you have to decide something | a map without error bars | [33.3](#ftm-local-filter), or many windows with drawn errors |

If you remember one thing: **one run forwards tells you what one source does to everybody, one run backwards tells you what everybody does to one reading, and a few dozen of both find a flux for every box.**

Next: [33.3](#ftm-local-filter) does it without going backwards at all. It carries a crowd of worlds instead, and the crowd brings its own error bars.

(ftm-backwards-words)=
## Words and symbols

:::{dropdown} Words

- **Adjoint, $\mathbf{H}^\top$**: the model run backwards, from weights on the readings to slopes for the sources.
- **Footprint**: a row of $\mathbf{H}$, what each box and month would add to one reading.
- **$\mathcal{J}$**: the cost, half the squared distance from the maps and from the readings, each in units of its error.
- **Window**: the time in which all readings speak about all sources at once.
- **Conjugate gradients**: a way down a bowl that never undoes an earlier step.
- **Whitening**: to count each knob in units of its own error, so that the bowl is rounder.
- **Checkpoint**: a state that you keep, so that the backward run can start from there.
:::

4D-Var for sources in the air goes back to @meirink2008 and others. For a study of this kind with TROPOMI, see @yu2023. The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks are from NOAA GML. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
