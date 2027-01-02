---
title: "3.4 · A meandering centreline"
subtitle: "Follow the methane · the gas in the wind"
short_title: "3.4 A meandering centreline"
description: "A picture of a plume is narrow and wavy, and the textbook plume is wide and straight. We show that the one is the mean of the other, learn how real plumes wave from 545 satellite pictures, and use that to guess the part of a plume that we can't see."
label: "ftm-wavy-axis"
date: "2027-01-02"
keywords: ["methane", "meandering plume", "Gaussian process", "Matérn", "centreline", "snapshot", "GHGSat"]
---

+++ {"part": "abstract"}

The Gaussian plume is the mean of many moments, and a satellite sees one. In our simulated wind one picture of a burst pipeline is 57 m wide 1 km from the leak, and the mean of 400 pictures is 222 m wide. The difference is all in how far the middle of the plume swings. So for a picture we need a narrow plume with a wavy middle, and something that says which waves are likely. That's a prior on curves. We learn it from 545 real plumes over landfills: they swing by about 220 m to either side, and keep a bend for about 400 m. Then we cover a third of a plume and let the prior guess the hidden middle. It's 81 to 84 m off, where a straight line through the plume is 88 to 109 m off. But a ruler that joins the two edges of the gap is only 72 to 75 m off, and it learned nothing. What the prior adds is an error bar that you can trust.

+++

(ftm-wavy-axis-problem)=
## The problem

In [3.1](#ftm-plume-formula) the samplers sucked air for ten minutes, and the plume was a bell. A satellite takes its picture in seconds. What it sees is a ribbon that bends left, then right, then tears.

If you've seen dye in the sea from a drone, you know this. In one frame the dye is a thin thread that follows the eddies. Lay the frames of an hour on top of each other, and there's your smooth, wide plume. Both are right. But a model of the one isn't a model of the other.

It costs something, too. In [20.1](#ftm-fit-plume) we fitted plumes to pictures. A straight plume missed the ribbon, and one with bends followed it. But a curve that can bend any way it likes will also follow noise. So we need to tell it what a normal bend is.

**How does a plume wave, and how do I put that into a model?**

### Running example: a burst pipeline

A pipeline has burst and lets out 10,000 kg/h in a wind of 3 m/s, on a sunny day. We have 400 pictures of it from a simulation: puffs of gas that drift through a field of eddies, the same kind of world as in [chapter 19](#ftm-ch19). There we know everything.

And since simulated eddies aren't the real ones, we learn the waves from real pictures too. GHGSat's satellites have looked at landfills more than 1,500 times, and the plumes are open data [@dogniaux2025].

(ftm-wavy-axis-idea)=
## The idea

**ELI5: a garden hose.** Somebody waters the lawn and swings the hose. In a photo the water is a thin, curved line. After ten minutes, the wet patch on the lawn is wide and smooth, and you can't see any line in it. If you want to know how thick the jet is, the patch is no help. But from the patch and the jet together you can tell how far the hand was swinging.

:::{prf:algorithm} A plume that may wave
:label: ftm-wavy-axis-alg

**Input:** a picture of a plume, and the place of the leak.

1. Turn the picture, so that the wind blows along $x$. In each step of $x$ take the middle of the gas, $m(x)$, and its width around that middle ([Step 2](#ftm-wavy-axis-step-2)).
2. Say how $m$ may wave: how far, $\sigma_m$, and over what distance it bends, $\ell$. At the leak it's zero ([Step 3](#ftm-wavy-axis-step-3)).
3. Learn $\sigma_m$ and $\ell$ from many plumes, by asking which values make them least surprising ([Step 4](#ftm-wavy-axis-step-4)).
4. Use the prior where the picture is poor: under a cloud, over a dark field, in the noise ([Step 5](#ftm-wavy-axis-step-5)).
5. Use the width of a *picture* in your model, and not the one from [3.2](#ftm-ground-and-lid).
:::

(ftm-wavy-axis-mean)=
## Pictures and their mean

(ftm-wavy-axis-step-1)=
### Step 1: Lay the pictures on top of each other

::::{figure}
:label: fig-ftm-wavy-axis-pictures

:::{anywidget} figures/wavy_axis.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "A simulated plume of 10,000 kilograms an hour from above, 5.7 kilometres long and 2.4 kilometres high. In one picture it is a thin ribbon that swings by some hundred metres. The mean of 400 pictures is a smooth, wide cone"
}
:::

The same leak at different moments, and means of 4, 16 and 400. The leak is at the left edge.
::::

Each picture has all the gas. In none of them does it look like a bell. In the mean of 400 it does.

Note how slowly the mean gets there. With 16 pictures you still see single ribbons. If you've averaged tracks of an altimeter to get a smooth map, you know how many passes that takes.

(ftm-wavy-axis-step-2)=
### Step 2: Two widths make the third

Call $w$ the width of the gas in one picture, around its own middle $m$. Over many pictures the middle itself swings, with a scatter of $\text{sd}[m]$. Then the width of the mean plume is

$$
\sigma_y^2 = \mathbb{E}\big[w^2\big] + \text{Var}[m]
$$

It isn't a model. It's the law of total variance: the scatter of everything is the scatter within the groups, plus the scatter of the groups. (If the amount of gas differs between the pictures, each of them counts as much as it has gas.)

::::{figure}
:label: fig-ftm-wavy-axis-adding

:::{anywidget} figures/wavy_axis.mjs
:css: figures/start.css

{
  "figure": "adding",
  "alt": "Three widths against the distance. One kilometre downwind a single picture is 57 metres wide, its middle swings by 215 metres, and the mean of 400 pictures is 222 metres wide. At five kilometres the picture has grown to about 240 metres and the swing stays near 400"
}
:::

How wide one picture is, how far its middle goes, and how wide the mean is.
::::

At 1 km one picture is 57 m wide, and its middle swings by 215 m. Together that's 222 m, and it's what the mean plume measures. **So in our simulation 94 % of the mean plume's width, squared, is swinging.**

Further out it changes. The ribbon keeps growing, and the swing levels off at about 400 m. That makes sense: an eddy larger than the plume moves it, an eddy smaller than the plume tears it. As the plume grows, more and more eddies change sides. It's the dye patch of [3.1](#ftm-plume-formula-step-4) again.

And look at the thickest gas. At 1 km the strongest pixel of the mean plume has 30 % of the gas that a strong pixel in one picture has. So if you ask "could my satellite see this leak?" with a plume from the textbook, you'll say no too often.

(ftm-wavy-axis-prior)=
## A prior on curves

(ftm-wavy-axis-step-3)=
### Step 3: Say what a normal wave is

Now we need a way to say "the middle may wave, but not wildly". A **Gaussian process** does that. You've met it as kriging or optimal interpolation: two values are alike when they're close together, and the kernel says how alike. Here the values are the offsets $m(x)$, and the map has one dimension, the distance from the leak.

plumax has two kernels for it. The first is a Matérn kernel with two knobs: $\sigma_m$, how far the plume waves, and $\ell$, the distance over which it forgets a bend. For $r = |x - x'|$,

$$
k(x, x') = \sigma_m^2 \Big(1 + \frac{\sqrt{3}\,r}{\ell}\Big) e^{-\sqrt{3}\,r/\ell}
$$

One more thing: at the leak the plume must be at the leak. So we condition the curve on $m(0) = 0$. The second kernel is a random walk, $k = (\sigma_m^2/\ell) \min(x, x')$. It starts at zero by itself, and it goes further and further off.

::::{figure}
:label: fig-ftm-wavy-axis-draws

:::{anywidget} figures/wavy_axis.mjs
:css: figures/start.css

{
  "figure": "draws",
  "alt": "Six curves that start at the leak and wave around the line of the wind, over 4.5 kilometres, for a wave of 200 metres that forgets its bends over 400 metres. Most of them stay within 256 metres"
}
:::

Six middles that the prior finds likely. Make the bends longer, and switch to the random walk.
::::

Play with the knobs until the curves look like the ribbons of Step 1. That's a fair way to choose a prior. But we can do better than by eye.

(ftm-wavy-axis-step-4)=
### Step 4: Learn it from real plumes

Take the plumes that GHGSat's satellites saw over landfills, where a person had pinned exactly one source, and that we can follow for at least 1 km. That's 545 plumes. For each we take the middle of the gas in steps of 50 m.

Then ask: for which $\sigma_m$ and $\ell$ are these curves least surprising? That's the **marginal likelihood**, the same thing you'd maximise for a kriging map. Two more numbers are learned along the way: how far the pin is off, and how well we know the middle in one step. The line of the wind isn't known here, so the prior also lets the whole plume turn a bit.

We learn on one half of the landfills, and test on the other. And then the other way round.

| | Learned on one half | on the other |
|---|---|---|
| how far it waves, $\sigma_m$ | 239 m | 206 m |
| how long it keeps a bend, $\ell$ | 404 m | 391 m |
| the pin is off by | 80 m | 97 m |
| better than a straight line, for plumes of the other half | in 98 % | in 98 % |

The halves agree, and nearly every new plume is better described by a curve. The simulated blowout gives 273 m and 482 m. That isn't far off, for eddies that came out of a random number generator.

A caution. These pictures come with a mask: whatever was too faint was cut off. And a landfill isn't a pipe. It leaks from an area, so some of the wave near the source may be gas from another corner. That's the topic of [3.5](#ftm-many-sources).

(ftm-wavy-axis-use)=
## What it's good for

(ftm-wavy-axis-step-5)=
### Step 5: Cover a part of the plume

Now the test that matters. Take a real plume from the other half and cover the part from 35 to 65 % of its length, as a cloud or a lake would. Where does the middle go under there?

::::{figure}
:label: fig-ftm-wavy-axis-covered

:::{anywidget} figures/wavy_axis.mjs
:css: figures/start.css

{
  "figure": "covered",
  "alt": "The middle of a real plume against the distance, 1.2 kilometres long. The part from 450 to 850 metres is covered. The prior fills the gap with a smooth curve and a bar of about 140 metres either side, and the covered dots lie inside the bar"
}
:::

Four plumes that the prior hasn't seen. Cover a gap, or the far end.
::::

The prior draws a smooth bridge, with a bar that's widest in the middle of the gap. We also try a rival that learns nothing: a ruler. It joins the two edges of the gap. At the far end it goes on from the last middle that it saw, in the direction of the seen part. Over all plumes of the test halves:

| Off by, in the middle plume | A gap | The far end |
|---|---|---|
| a straight line | 109 and 88 m | 190 and 155 m |
| the Matérn prior | 84 and 81 m | 185 and 153 m |
| the random walk | 72 and 75 m | 177 and 136 m |
| the ruler | 72 and 75 m | 187 and 149 m |

(The two numbers are the two halves. The straight line goes through everything that's seen. Each plume is turned by the part that's seen, so the covered part doesn't help.)

::::{figure}
:label: fig-ftm-wavy-axis-priors

:::{anywidget} figures/wavy_axis.mjs
:css: figures/start.css

{
  "figure": "priors",
  "alt": "How far four ways to guess a covered gap of a real plume are off: 72 metres for a ruler, 109 for a straight line, 72 for a random walk and 84 for the Matérn prior, each with a wide range from about 30 to 260 metres"
}
:::

One half of the landfills: the middle plume, and 8 of 10 plumes.
::::

Three things to take from it.

**For the middle, take the ruler.** We'd have bet on the Matérn prior, and it loses in both halves. The random walk learned to *be* the ruler: on real plumes it found no noise in the steps, and then its best guess for a gap is the line between the edges. The simulated plumes say the same, with 145 m for the ruler and 170 m for the prior. A straight line through the whole plume is the worst, since it ignores what it sees right next to the gap.

**At the far end nothing helps much.** That's the difference between filling a gap and forecasting. From the first kilometre of a ribbon you can't know where the next eddy is. The random walk is 7 to 12 % better than a straight line, and the rest are about equal. It's like the sea level of next month: after the eddies that you see have moved on, a good model has little to add.

**What the prior adds is the bar.** A ruler doesn't tell you how wrong it may be. The Matérn prior's 80 % bar holds 85 to 87 % of the real middles in a gap and 82 to 83 % at the far end, where the straight line's holds only 68 to 71 %. In a fit you need that bar. It says how far the middle may go before you should doubt the plume.

One thing the Matérn prior gets wrong. In our simulation the swing grows with the distance: 119 m at 500 m, 318 m at 2 km, 412 m at 4 km. That's what you'd expect, since a gust that turns the plume by some degrees moves the far end more. The Matérn prior reaches nearly its full $\sigma_m$ some 500 m from the leak. Far out its bars are then too narrow for the simulated plumes, and hold 66 % instead of 80.

(ftm-wavy-axis-step-6)=
### Step 6: The width on a picture

So which width goes into a model of a picture? Not the one of [3.2](#ftm-ground-and-lid-step-3). For 1 km and a sunny day the curves say about 105 m for C and 152 m for B. The mean plume of our simulation has 222 m, and one picture has 57. So our simulated wind swings more than the curves say. With the same ribbon inside the plumes of B and C, the swinging would be 86 and 70 % of the width, squared, and not 94.

With a narrow plume on a wavy middle, the model can put its gas where the picture has it. A wide, straight one has to explain thick gas on the ribbon and none beside it.

How much is that worth for the leak rate? In [20.1](#ftm-fit-plume) we tried it on 200 simulated plumes: less than you'd hope. For leaks above 4,000 kg/h the straight plume read 7 % too low, and the one with bends 4 %. The typical fit got a little better, and some went astray. The bends there had no learned prior like the one here. We haven't tried whether it would save those fits.

(ftm-wavy-axis-code)=
## The code

`CentrelinePrior` gives the covariance of the middle at a list of distances, already tied to the leak. With it, filling a gap is four lines of linear algebra.

:::{dropdown} Draw a wavy plume, cover a part, and guess it
```python
import jax
import jax.numpy as jnp
import numpy as np
from plumax.gauss_plume import CentrelinePrior, unit_column

jax.config.update("jax_enable_x64", True)
knots = jnp.arange(50.0, 2001.0, 50.0)                      # m from the leak
prior = CentrelinePrior(length_scale=400.0, amplitude=220.0)
K = prior(knots)

# a plume: one draw of the middle, and a narrow ribbon around it
middle = jnp.linalg.cholesky(K) @ jax.random.normal(jax.random.key(3), knots.shape)
y = jnp.arange(-900.0, 901.0, 30.0)
width = 20.0 + 0.04 * knots
gas = unit_column(knots[:, None], y[None, :], width[:, None], centreline=middle[:, None])

# the middle of the gas, step by step
seen = (gas * y).sum(1) / gas.sum(1)
gap = np.asarray((knots > 700) & (knots <= 1300))

# the prior knows both sides of the gap
NOISE = 30.0                                                 # m
C = K[np.ix_(~gap, ~gap)] + NOISE**2 * jnp.eye(int((~gap).sum()))
cross = K[np.ix_(gap, ~gap)]
guess = cross @ jnp.linalg.solve(C, seen[~gap])
bar = 1.28 * jnp.sqrt(jnp.diag(K[np.ix_(gap, gap)] - cross @ jnp.linalg.solve(C, cross.T)))

line = jnp.polyval(jnp.polyfit(knots[~gap], seen[~gap], 1), knots[gap])
ruler = jnp.interp(knots[gap], knots[~gap], seen[~gap])
off = lambda v: jnp.sqrt(jnp.mean((v - middle[gap]) ** 2))
for x, m, g, b in list(zip(knots[gap], middle[gap], guess, bar))[::3]:
    print(f"{x:5.0f} m: really {m:5.0f} m, guessed {g:5.0f} ± {b:.0f} m")
print(f"off by {off(guess):.0f} m with the prior, {off(ruler):.0f} m with a ruler,"
      f" {off(line):.0f} m with a straight line")
```
:::

To fit the middle and the leak at once from the pixels, hand the middle to `ColumnPlume`, and add this prior to the fit.

(ftm-wavy-axis-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the middle is a curve over $x$ | hardly any wind; a plume that turns back | two middles at one distance | a path in the plane, or puffs |
| one middle | the ribbon tears in two | a middle where there's no gas | the mass balance of [chapter 19](#ftm-ch19) |
| waves are alike everywhere | 1 m/s or 10 m/s, morning or noon | a prior that's too loose or too tight | learn it for your kind of weather |
| a plume of landfills is like yours | a small hot source, hills | other waves | learn it again, it takes a hundred plumes |
| the wave is the wind's | pixels of a dark field that look like gas | a bend that follows the field | look at the ground first, [chapter 18](#ftm-ch18) |

If you remember one thing: **a picture is narrow and wavy, and the textbook is wide and straight. Most of the textbook's width is swinging. Never put the one width where the other belongs.**

Next: what if the gas doesn't come from a point at all? That's [3.5](#ftm-many-sources).

(ftm-wavy-axis-words)=
## Words and symbols

:::{dropdown} Words

- **$m(x)$**: how far the middle of the plume is off the line of the wind, in m. Also centreline, or axis.
- **$w$**: the width of the plume in one picture, around its own middle, in m.
- **$\sigma_y$**: the width of the mean plume, in m.
- **$\sigma_m$**: how far the middle waves, one standard deviation, in m.
- **$\ell$**: the distance over which the middle forgets a bend, in m. Also length scale.
- **Gaussian process**: a prior on curves, in which every set of points is a Gaussian vector.
- **Matérn kernel**: one rule for how alike two points are; this one gives curves without kinks.
- **80 % bar**: a range that should hold the truth in 8 of 10 cases.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-plume/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-plume). The plumes over landfills are from GHGSat, published by [Dogniaux and others](https://zenodo.org/records/16641834) under CC BY-NC-SA 4.0. We show numbers worked out from their pictures, and not the pictures.
