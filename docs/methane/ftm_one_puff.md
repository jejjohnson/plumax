---
title: "4.1 · One puff, then many"
subtitle: "Follow the methane · the gas in the wind"
short_title: "4.1 One puff, then many"
description: "A puff is a small cloud of gas that drifts and grows. We let a row of them go, find out how close together they must be to make the plume of chapter 3, and what a row of puffs can do that the plume can't."
label: "ftm-one-puff"
date: "2027-01-02"
keywords: ["methane", "Gaussian puff", "release interval", "plume", "transport model", "Briggs", "AVIRIS-3"]
---

+++ {"part": "abstract"}

The plume of chapter 3 needs a leak and a wind that never change. A puff doesn't. It's a small cloud with a fixed amount of gas, and it drifts and grows by itself. In this page we let puffs go one after the other and ask when the row becomes the plume. The answer is one number: two puffs may be at most two widths apart. Then the gas swings by 1.4 % around the plume's formula if all puffs are equally wide. Real puffs grow on the way, and then it's 2 % in a clear night, 11 % on a sunny day, and 20 % on a sunny day with little wind. At three widths it's 24 % or more. For a smooth row from 100 m on, on a cloudy day with 3 m/s, that's a puff every 5 seconds. We also see what the row gives for free: the minutes in which a new leak fills the air.

+++

(ftm-one-puff-problem)=
## The problem

In [3.1](#ftm-plume-formula) we got the gas downwind of a pipe from one short formula. It has a condition that's easy to forget: the leak has always been there, and the wind has always been the same.

Real leaks begin. Valves open and shut. And the wind near the ground doesn't hold still for ten minutes, let alone forever. The formula has no place for any of that, because it has no time in it.

So we go back one step. Before there was a plume, there was a bit of gas that left the pipe in one second. We know what happens to it: the wind carries it, and eddies make it wider. **Can we build the plume from such bits? And how many do we need?**

If you've worked with the sea, you know both sides of this. The plume is a steady current on a map. The puff is a drifter with a patch of dye around it. Let one drifter go every few seconds, and you have a picture of the current, and of how it got there.

### Running example: a compressor station

The station of this series leaks 1,500 kg/h. The wind blows at 3 m/s, the sky is cloudy (letter D), and the land is flat. We use the same widths as in [3.2](#ftm-ground-and-lid), the curves of Briggs. To see if they fit a real puff, we also look at a real plume, which a plane filmed in Arizona.

(ftm-one-puff-idea)=
## The idea

**ELI5: a steam train.** A steam train doesn't make one long cloud. It makes puffs, chuff, chuff, chuff. Close to the chimney you can count them. Further back they've grown, they touch, and you see one long white band. The band is the plume. The puffs never went away. They only got so wide that you can't tell them apart.

:::{prf:algorithm} A plume made of puffs
:label: ftm-one-puff-alg

**Input:** the leak rate $Q$, the wind $U$, curves for the widths, and the distance $x_\text{near}$ from which the gas must be right.

1. Choose the time between two puffs: $\Delta t = 2\,\sigma_x(x_\text{near}) / U$ ([Step 3](#ftm-one-puff-step-3), [Step 4](#ftm-one-puff-step-4)).
2. Every $\Delta t$ let a puff go, with the gas that leaks in that time, $m = Q\,\Delta t$.
3. Move each puff with the wind, and give it the widths for the way it has gone ([Step 1](#ftm-one-puff-step-1)).
4. At the place where you want to know the gas, add up all puffs ([Step 2](#ftm-one-puff-step-2)).
:::

(ftm-one-puff-one)=
## One puff

(ftm-one-puff-step-1)=
### Step 1: Let one puff go

A puff is a bell in three directions. It holds $m$ kg, its middle is at distance $s$ from the pipe, and the ground reflects it, as in [3.2](#ftm-ground-and-lid-step-1). At the ground, on the line of the wind, the gas at distance $x$ is

$$
C(x) = \frac{2\,m}{(2\pi)^{3/2}\,\sigma_x \sigma_y \sigma_z}\; e^{-(x - s)^2 / 2\sigma_x^2}
$$

Here $\sigma_x$, $\sigma_y$ and $\sigma_z$ are the widths along the wind, across it, and upwards. We look them up at $s$, the way that the puff has gone. We take $\sigma_x = \sigma_y$, as plumax does.

::::{figure}
:label: fig-ftm-one-puff-puff

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "puff",
  "alt": "One puff of 4 kilograms from above, on a strip 1,200 metres long. One minute after it left, in a wind of 3 metres a second, it is 180 metres away, 14 metres wide and 10 metres tall, with 408 parts per million in its middle"
}
:::

Ten seconds of the leak, packed into one puff. Move the time, and change the weather.
::::

Two things happen, and they don't depend on each other. The middle moves, by wind times time. And the cloud grows. The kilograms stay the same. So while the puff gets wider, the gas in its middle gets thin very fast: it's shared out in all three directions.

Note what the puff doesn't know. It has no idea whether the leak is still on. That's the whole trick of this chapter.

(ftm-one-puff-many)=
## A row of puffs

(ftm-one-puff-step-2)=
### Step 2: Let many go

Now one puff after the other. In the figure each blue bell is one puff, and the orange line is their sum. Everything is divided by the plume's formula, so a perfect plume is the flat line at 1.

::::{figure}
:label: fig-ftm-one-puff-row

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "row",
  "alt": "The gas on the ground against the distance, divided by the plume's formula, for a puff every 60 seconds. Near the pipe the sum jumps between zero and more than three. From 600 metres on it swings less and less around one"
}
:::

A puff every 60 s. Make it 20 s, then 5, and move the row along.
::::

With one puff a minute the row is useless near the pipe. A nose at 300 m reads nothing for a while, and then three times the right value. At 1 km the swings are down to 10 %. With a puff every 20 s, the row is fine from 400 m on.

So the same row can be good and bad. What counts is the gap between two puffs compared with their width.

(ftm-one-puff-step-3)=
### Step 3: How close is close enough?

Let $g = U\,\Delta t / \sigma_x$ be the gap in widths. Suppose for a moment that the puffs are all equally wide. Then the row is a comb of bells, and a comb is a sum of waves. The mean is the plume. The first wave is what's left of the single puffs, and its size is known:

$$
\text{swing} \approx 2\,e^{-2\pi^2 / g^2}
$$

You may know this from images: a Gaussian blur wipes out small patterns, and it does so *very* suddenly.

::::{figure}
:label: fig-ftm-one-puff-gap

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "How much the gas swings around its mean, against the gap between two puffs in widths. Equal puffs swing by 0.03 percent at 1.5 widths, 1.4 percent at 2, 22 percent at 3 and 58 percent at 4. Dots for puffs that grow lie above the curve: at 2 widths 2 percent for F, 4 for D and 11 for B"
}
:::

The swing at one place while the row goes by. The line is for equal puffs, the dots are rows with real curves, at 100, 300 and 1,000 m.
::::

| Gap | Equal puffs | F, at 300 m | D | B |
|---|---|---|---|---|
| 1.5 widths | 0.03 % | 0.1 % | 0.4 % | 2.7 % |
| 2 widths | 1.4 % | 2.0 % | 3.8 % | 11 % |
| 2.5 widths | 8.5 % | 9.8 % | 13 % | 25 % |
| 3 widths | 22 % | 24 % | 28 % | 41 % |

**Two widths is the rule.** On cloudy days and at night, closer costs more puffs and gains little. Wider, and you'll soon count puffs.

The dots tell us where the formula is too kind. Real puffs grow while they pass you, so the one that's coming is thicker than the one that has left. At two widths the swing is 2 % for the letter F, 4 % for D, 11 % for B and 20 % for A, where the formula says 1.4 %. The faster the puffs grow, the worse it gets. If that's too much, go down to 1.5 widths: then B stays below 3 % and A at 7 %.

Is the row, once it's smooth, really the plume's formula? It doesn't have to be. Every puff that you smell has a slightly different width. We tried a very dense row, for all six letters, from 50 m to 5 km. It's the formula to within 0.2 %. The puffs that are ahead are wider, and the ones behind are narrower, and the two errors cancel. (When the widths grow in a straight line with the distance, they cancel completely.)

(ftm-one-puff-step-4)=
### Step 4: So how often?

Turn the rule around: $\Delta t = 2\,\sigma_x / U$. The puffs are narrowest close to the pipe, so the nearest place that you care about decides.

::::{figure}
:label: fig-ftm-one-puff-often

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "often",
  "alt": "The longest time between two puffs against the distance from which the row must be smooth, in 3 metres a second. For 100 metres it is 11 seconds with the letter B, 5 with D and 2.7 with F. The lines rise almost in proportion to the distance"
}
:::

The longest time between two puffs.
::::

For our station, from 100 m to 5 km and with 3 m/s:

| | A puff every | Puffs in the air |
|---|---|---|
| sunny, B | 10.6 s | 157 |
| cloudy, D | 5.3 s | 314 |
| clear night, F | 2.7 s | 628 |

(For B at 1.5 widths it's a puff every 8 s, and 209 puffs.)

More wind needs more puffs per second, and a calm night needs the most puffs of all, because they stay thin.

There's waste in this. At 5 km the puffs of a D day are hundreds of metres wide, and they're still only 16 m apart. If far puffs could be merged as they grow, so that the gaps stay at two widths, 32 would do instead of 314. Large models do such things. plumax lets puffs go at one steady beat, and on a modern computer 314 bells are nothing. But if you only need the gas beyond 1 km, don't pay for the first 100 m.

(ftm-one-puff-new)=
## What the row knows

(ftm-one-puff-step-5)=
### Step 5: A leak that has just begun

So far we've worked hard to get back what one formula gave us. Now the gain. Say the leak began at noon. When does a nose downwind notice?

::::{figure}
:label: fig-ftm-one-puff-front

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "front",
  "alt": "The share of the steady gas that has arrived, against the minutes since the leak began, for a wind of 3 metres a second. At 300 metres it rises from nothing to everything around 1.7 minutes, at 1 kilometre around 5.5, and at 3 kilometres from 15 to 18 minutes"
}
:::

How the air fills after a leak begins.
::::

At 1 km the gas comes after about $1000 / 3$ seconds, and the front is soft, because puffs also spread along the wind. On a cloudy day it takes one minute, from 301 to 366 s, to go from 10 to 90 % of the steady gas. On a sunny day, B, it takes two.

Before that the plume's formula is simply wrong. It says that there's gas 3 km away one minute after the valve broke. **So before you use a steady plume, ask if the leak and the wind have been steady for the time $x / U$.** At 5 km and 3 m/s that's 28 minutes.

(ftm-one-puff-step-6)=
### Step 6: How wide is a real puff?

One question is left, and it's the weak point of every puff model. Which widths do we give to a puff? We took the curves for a plume, and a plume is a mean over minutes. A puff lives through one set of eddies. A large eddy moves it as a whole and doesn't make it any wider.

Here's a real plume to compare. On 26 January 2025 a plane with the camera AVIRIS-3 looked three times within half a minute at a pipe in Arizona that let out a metered 150 kg/h [@eastwood2025]. We'll spend the next page with this film. For now, we take the width of the ribbon in each row of pixels.

::::{figure}
:label: fig-ftm-one-puff-ribbon

:::{anywidget} figures/one_puff.mjs
:css: figures/start.css

{
  "figure": "ribbon",
  "alt": "The width of a real plume in one picture against the distance. It is 7 metres at 75 metres, 28 at 525 and 62 to 65 at 825 to 975 metres. That is below the curve for the letter D almost everywhere, but close to what the camera would show of a plume as wide as that curve"
}
:::

The width of the ribbon in three pictures, and the curves of Briggs.
::::

Up to 700 m the ribbon is narrower than the D curve nearly everywhere. It's tempting to stop there and say: real puffs are narrow. But look at the dashed line. Gas below 130 ppm·m is lost in the ground's noise and cut off, and a cut plume looks narrower than it is. We put a plume as wide as the D curve, with the same gas in each step, through the same cut. What's left is 6, 20, 36 and 55 m wide at 75, 375, 675 and 975 m. The real ribbon has 7, 17, 32 and 65 m. **So this film can't tell us if a puff is narrower than the curve.** We also don't know the letter of that morning.

A simulation has no noise, so there we can tell. In the one of [3.4](#ftm-wavy-axis-step-2) one picture was 57 m wide at 1 km, and the mean of 400 was 222 m. There a single picture is four times narrower than the mean.

So there are two honest ways to use puffs:

- **For a mean over ten minutes or more:** the widths of Briggs, and a steady wind. That's this page.
- **For one picture:** narrower puffs, and a wind that moves them about. That's [4.2](#ftm-film), with a measured wind, and [4.3](#ftm-random-paths), with a random one.

Don't mix them. Wide puffs in a gusty wind count the large eddies twice.

(ftm-one-puff-code)=
## The code

In plumax a row of puffs takes four calls: a wind, the times of the puffs, where they are now, and the gas at some places.

:::{dropdown} Build the plume from puffs
```python
import jax
import jax.numpy as jnp
import numpy as np
from plumax.gauss_plume import BRIGGS_DISPERSION_PARAMS, plume_concentration
from plumax.gauss_puff import (
    WindSchedule, evolve_puffs, get_dispersion_scheme, make_release_times,
    release_durations, simulate_puff_field,
)

jax.config.update("jax_enable_x64", True)
LEAK, WIND = 1500 / 3600, 3.0                  # kg/s, m/s
END = 1800.0                                   # s: the leak has lasted half an hour
PPM = 1e6 / 0.665                              # kg/m3 of methane in parts per million
params, widths = get_dispersion_scheme("briggs")
calm = WindSchedule.from_speed_direction([0.0, END], [WIND, WIND], [270.0, 270.0])
x = jnp.array([100.0, 300.0, 1000.0])          # noses on the ground, m downwind
nose = (x, jnp.zeros(3), jnp.zeros(3))


def row_of_puffs(every):
    born = make_release_times(0.0, END, 1 / every)
    mass = LEAK * release_durations(born, END)
    puffs = evolve_puffs(calm, born, jnp.array(END), (0.0, 0.0, 0.0), mass)
    return simulate_puff_field(nose, puffs, params["D"], widths) * PPM


_, sigma_y, sigma_z = widths(x, params["D"])
plume = LEAK / (np.pi * WIND * sigma_y * sigma_z) * PPM
print("the plume's formula  ", np.round(plume, 1), "ppm")
for every in (60, 20, 5, 1):
    print(f"a puff every {every:2d} s", np.round(row_of_puffs(every) / plume, 2), "of it")
print("needed for 100 m: a puff every", round(float(2 * sigma_y[0] / WIND), 1), "s")
```
:::

For a whole grid over time, `simulate_puff` does all of this in one call and returns an xarray dataset. The maths, with every step, is in [the derivation](../theory/gauss_puff/00_gaussian_puff_derivation.md).

(ftm-one-puff-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| gaps of two widths | you look closer to the pipe than planned, or the puffs grow fast (A, B) | gas that pulses with the beat of your puffs | a shorter $\Delta t$ |
| $\sigma_x = \sigma_y$ | the wind grows quickly with height | puffs that get sheared into a long tongue | particles, [chapter 5](#ftm-ch5) |
| the widths are for the way that's been gone | the weather changes on the way | puffs that grow too fast after sunset | widths that grow step by step |
| one wind for the whole puff | the puff is as large as a valley | a puff that splits | a grid, [chapter 6](#ftm-ch6) |
| the widths of a mean plume | you compare with one picture | a model that's too wide and too faint | [4.3](#ftm-random-paths) |

If you remember one thing: **a plume is a row of puffs that have grown together. Keep them at most two widths apart where you look first (1.5 on a sunny day), and the row is the formula. And unlike the formula, it knows what time it is.**

Next: the wind turns, and somebody opens a valve. That's [4.2](#ftm-film).

(ftm-one-puff-words)=
## Words and symbols

:::{dropdown} Words

- **Puff**: a small cloud with a fixed amount of gas, shaped like a bell in three directions.
- **$m$**: the gas in one puff, in kg.
- **$\Delta t$**: the time between two puffs, in s. Also release interval.
- **$s$**: the way that a puff has gone, in m.
- **$\sigma_x, \sigma_y, \sigma_z$**: the widths of a puff along the wind, across it and upwards, in m.
- **$g$**: the gap between two puffs, in widths.
- **Letter**: a class of weather from A (sunny, little wind) to F (clear night), which picks the curves for the widths. See [2.2](#ftm-six-letters).
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-puff/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-puff). The film of AVIRIS-3 is [open data](https://zenodo.org/records/15185461), under CC BY 4.0.
