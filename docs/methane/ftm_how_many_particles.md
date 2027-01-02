---
title: "5.3 · How many particles? Noise, kernels and cost"
subtitle: "Follow the methane · the gas in the wind"
short_title: "5.3 How many particles?"
description: "A particle model gives a cloud of points, and you want a concentration. So you count, and counting is noisy. We work out how many particles you need for a nose, for a pixel and for a whole plume, and find four ways to need fewer."
label: "ftm-how-many-particles"
date: "2027-01-02"
keywords: ["methane", "Lagrangian particles", "Monte Carlo", "residence time", "kernel density", "variance reduction", "common random numbers"]
---

+++ {"part": "abstract"}

Particles don't know concentrations. To get one, we draw a box, count the time that particles spend in it, and live with the noise. For a compressor station we know the true answer, so we can measure that noise. It falls with the root of the number of particles, and how large it is depends on how rarely a particle comes by. With the 5,000 particles that plumax takes by default, all the gas in a strip is right to 0.2 %, a satellite's pixel at 1 km to 3.4 %, and a nose at 1 km is off by 21 %. To bring the nose to 10 % you need 22,000. Or you make the box wider, and a thousand will do. What counts is how wide the box is. Whether it's a box or a smooth bell hardly matters. For the nose at 1 km, turning each particle into a small puff needs 23 times fewer particles. And two runs that you want to compare should share their random numbers: for a pixel that saves a factor of 27 to 41.

+++

(ftm-how-many-particles-problem)=
## The problem

In [5.1](#ftm-eddy-memory) and [5.2](#ftm-gusts-by-height) we taught particles how to move. At the end of a run you have thousands of places and no concentration. A sensor, and a satellite, wants kg/m³ or kg/m².

It's the same with drifters in the ocean, or with samples from a posterior. A handful tells you where the middle is. To say how much there is *in this small place*, you need far more.

**How many particles are enough, and what can you do if you can't afford them?**

### Running example: a compressor station

Our station leaks 1,500 kg/h from vents 5 m up, in a wind of 3 m/s. The gusts are those of [5.1](#ftm-eddy-memory): 0.5 m/s for 50 seconds along and across the wind, and 0.3 m/s for 20 seconds up and down. They are the same at every height. That isn't real air, as [5.2](#ftm-gusts-by-height) shows, but it has a great advantage: there's a formula for the exact answer, so we can see every error.

We look at three places:

- **a nose**, a box of 10 × 10 × 4 m on the ground;
- **a pixel** of a satellite, 30 × 30 m and all heights;
- **a strip** of 30 m across the whole plume, which gives the gas per metre, as in [chapter 19](#ftm-ch19).

(ftm-how-many-particles-idea)=
## The idea

**ELI5: a survey.** You ask 5,000 people what they had for lunch. You'll know very well how many ate a sandwich. But if only ten of them had octopus, then next time it could be seven or thirteen. To learn about octopus you must ask more people, or ask a wider question, such as "did you eat seafood?"

The nose at 1 km is the octopus. One particle in 200 ever comes by.

:::{prf:algorithm} A concentration from particles
:label: ftm-how-many-particles-alg

**Input:** $N$ particles, a leak $Q$, a box of volume $V$.

1. Follow each particle from the pipe to the far end.
2. Add up the time $T_p$ that particle $p$ spends in the box ([Step 1](#ftm-how-many-particles-step-1)).
3. The gas is $C = \dfrac{Q}{N V} \sum_p T_p$.
4. The noise is the scatter of the $T_p$, over $\sqrt{N}$ ([Step 2](#ftm-how-many-particles-step-2)).
5. Too much noise? Use a wider box ([Step 4](#ftm-how-many-particles-step-4)), puffs ([Step 5](#ftm-how-many-particles-step-5)) or shared random numbers ([Step 6](#ftm-how-many-particles-step-6)).
:::

(ftm-how-many-particles-count)=
## From points to gas

(ftm-how-many-particles-step-1)=
### Step 1: Count time, not heads

The first idea is a photo. Let the leak run, stop the clock, and count who is in the box. Each particle then counts at one place, and all the other places it went through are thrown away.

If the leak is steady, you can use the whole way. A particle that stays in the box for 3 seconds stands for 3 seconds of leak. So we add up seconds:

$$
C = \frac{Q}{N V} \sum_{p=1}^{N} T_p
$$

Check the units: kg/s over m³, times s, is kg/m³.

::::{figure}
:label: fig-ftm-how-many-particles-crowd

:::{anywidget} figures/how_many_particles.mjs
:css: figures/start.css

{
  "figure": "crowd",
  "alt": "The station from above in pixels of 30 metres. With 320 particles at one moment there are single dots with gaps between them. The same 320 particles with all their time counted give a smooth plume"
}
:::

The same particles, counted in one moment or all the way.
::::

For a pixel at 1 km and 10,000 particles, a photo is off by 22 %, and the whole way by 2.4 %. It's the same run and the same work. `simulate_lagrangian` in plumax counts the whole way.

Only do this if the leak and the wind are steady. If not, a particle's later seconds belong to another weather, and you need the photo, or the footprints of [24.1](#ftm-footprint).

(ftm-how-many-particles-step-2)=
### Step 2: How noisy is it?

Each particle gives one number, its own time in the box. For most of them it's zero. The scatter of these numbers, over their mean, is the noise of *one* particle, $s$. For $N$ of them:

$$
\text{error} = \frac{s}{\sqrt{N}}
$$

You can read $s$ off the run itself, so you get an error bar for free. And there's a shortcut. If a share $p$ of all particles ever comes into the box, then $s \approx \sqrt{1/p}$:

| The nose at | Share that comes by | $\sqrt{1/p}$ | Real scatter $s$ |
|---|---|---|---|
| 100 m | 9.4 % | 3.3 | 3.2 |
| 300 m | 2.2 % | 6.8 | 7.1 |
| 1 km | 0.5 % | 14 | 15 |

**Count particles, not steps.** With steps of 1 s, a particle is in the nose's box for three steps. If you take each step as a new hit, you think that your error is 1.7 times smaller than it is. Those three hits are one particle. It's the same trap as counting each sample of a Markov chain as a new one.

(ftm-how-many-particles-step-3)=
### Step 3: The price of a small place

::::{figure}
:label: fig-ftm-how-many-particles-price

:::{anywidget} figures/how_many_particles.mjs
:css: figures/start.css

{
  "figure": "price",
  "alt": "Counting noise against the number of particles, both in powers of ten. All three lines fall with the root of the number. At 1 kilometre with 5,000 particles the nose is off by 21 percent, the pixel by 3.4 and the strip by 0.2"
}
:::

What you get for your particles.
::::

| Particles for an error of 10 % | 100 m | 300 m | 1 km |
|---|---|---|---|
| the nose | 1,100 | 5,000 | 22,000 |
| a pixel | 46 | 220 | 590 |
| the strip | 3 | 3 | 3 |

The strip is nearly free, since every particle must cross it. The only noise left is how fast each one goes. So if you need a leak rate from the gas per metre, don't worry about particles.

The nose needs 20 to 40 times as many as a pixel, and it gets worse with distance as the cloud opens up. To halve an error you need four times as many particles, always.

Is it true? We took 20 groups of 5,000 particles and looked at how far they scatter at 1 km: 18 %. The formula promised 21 %. With 20 groups you can't ask for more.

(ftm-how-many-particles-less)=
## Four ways to need fewer

(ftm-how-many-particles-step-4)=
### Step 4: A wider box

If nobody comes into your small box, open it up. More particles come in, and the noise falls. (Our box grows upwards too. It stops at the ground, and we divide by the part above it. Forget that, and you lose up to half of the gas without any warning. We did at first.) But now you average over a place that's wider than the nose, and if the plume bends inside it, the mean is too low. That's the trade between noise and blur, the same as the length scale of a kernel, or the smoothing window on an altimeter track.

::::{figure}
:label: fig-ftm-how-many-particles-size

:::{anywidget} figures/how_many_particles.mjs
:css: figures/start.css

{
  "figure": "size",
  "alt": "Error at the nose against the width of the box. The noise falls with the width and the blur rises. At 1 kilometre with 10,000 particles the best box is 40 metres wide and has an error of 4.9 percent, against 15 for the nose's own box"
}
:::

Noise, blur and both. The best width is close to where the two lines cross.
::::

At 1 km the plume is 84 m wide, so it's flat over tens of metres, and a wide box costs little:

| The nose at 1 km | Own box, 10 m | Best box | How wide |
|---|---|---|---|
| 1,000 particles | 46 % | 10 % | 80 m |
| 10,000 | 15 % | 4.9 % | 40 m |
| 100,000 | 4.6 % | 2.2 % | 30 m |

**Make the box as wide as about half the plume, and narrower when you have more particles.** At 100 m, where the plume is only 15 m wide, a box of 10 to 15 m is all you can have.

(You know the best width here only because we know the truth. On a real run, start from the width of the plume.)

**Boxes or kernels?** Many particle models lay a smooth bell over each particle in place of a hard box. With the same widths, both do equally well: 10 % with 1,000 particles at 1 km, and 5 % with 10,000. So choose the width with care, and the shape by taste. (A bell does give you smooth slopes, if you want to differentiate.)

(ftm-how-many-particles-step-5)=
### Step 5: Let each particle be a puff

Here's a better trick. After one memory we still know the gust that a particle rides only roughly. So at every step we ask where the particle *could* be one memory from now, in 50 seconds. That's a bell of places, a puff as in [4.1](#ftm-one-puff), always of the same size and with its centre ahead of the particle. We count the puff, and the particle itself goes on. Each particle then gives a bit of gas to every nose nearby.

Nothing is blurred in this, as the bell is the exact answer to "where could it be?". Statisticians call it Rao–Blackwell: replace a random draw by its mean wherever you can.

::::{figure}
:label: fig-ftm-how-many-particles-needs

:::{anywidget} figures/how_many_particles.mjs
:css: figures/start.css

{
  "figure": "needs",
  "alt": "Particles for an error of 10 percent at the nose. At 1 kilometre 22,000 by counting in the nose's box, 1,100 in the best wider box and 920 with puffs. At 300 metres 5,000, 950 and 170"
}
:::

Three ways to count, on a scale in powers of ten.
::::

| Particles for 10 % at the nose | 300 m | 1 km |
|---|---|---|
| count in the nose's box | 5,000 | 22,000 |
| count in the best wider box | 950 | 1,100 |
| each particle a puff | 170 | 920 |

The puffs need the fewest at both distances. And they are right on average, so with more particles they go on to 1 %. A wide box is stuck with its blur.

**The trap:** a puff needs room. Our puffs start when they're one memory old, and by then the wind has carried them 150 m. For the nose at 100 m they're born too late. They give 0.7 % of the true gas there. A run with 5,000 particles would report ± 7 %, and the answer is wrong by a factor of 150. An error bar from the scatter only knows the noise.

(ftm-how-many-particles-step-6)=
### Step 6: Compare two runs with the same dice

Often you don't want one number but a difference: what happens to the pixel if the gusts are 10 % stronger? Run both, subtract, and the noise of both adds up, while the difference is small.

So give both runs the same random numbers. Particle 17 gets the same kicks in both. The two runs are then wrong in the same way, and the error cancels.

| A pixel, gusts 0.5 → 0.55 m/s | 100 m | 300 m | 1 km |
|---|---|---|---|
| the gas changes by | −6.7 % | −8.8 % | −9.1 % |
| noise of the difference, one particle, other dice | 0.98 | 2.07 | 3.38 |
| the same dice | 0.19 | 0.36 | 0.53 |
| fewer particles needed | 27 × | 33 × | 41 × |

In plumax that's the same `seed` in both calls. It's also why you can take a gradient through a particle model: with the dice held fixed, the gas in a smooth kernel is a smooth function of the gusts.

(ftm-how-many-particles-enough)=
## When is it enough?

(ftm-how-many-particles-step-7)=
### Step 7: Stop at the model's own error

Time steps first. With steps of 2 s in place of 0.5 s the nose's noise stays the same, and the run costs a quarter. With 5 s it's 1.3 times larger, as particles jump over the box. With 10 s 1.8 times. So take steps that are shorter than the way through the box: 10 m at 3 m/s is 3 seconds.

And then the number of particles. It's tempting to go on until the map is smooth. But look at [5.2](#ftm-gusts-by-height-step-5): on real releases the best recipe for gusts is off by a typical factor of 1.47. Against that, a counting error of 10 % is nothing. **Going from 10 % to 1 % costs a hundred times as much, and you won't see it in any comparison with real gas.**

Two cases are different. If you compare two runs, much of the model's error is in both and cancels, so there the noise matters, and you share the dice. And if you train a network on the runs, noise in the targets averages out over many of them. Then it's better to have many cheap runs than a few smooth ones.

(ftm-how-many-particles-code)=
## The code

Twenty runs of `simulate_lagrangian` with 5,000 particles each. The scatter between the runs is the counting noise, and joining cells is the wider box.

:::{dropdown} Measure the noise of your own run
```python
import time

import numpy as np
from plumax.lagrangian import HomogeneousTurbulence, simulate_lagrangian

air = HomogeneousTurbulence(0.5, 0.5, 0.3, 50.0, 50.0, 20.0)


def run(seed, many=5000):
    """Gas over the ground in cells of 10 x 10 x 4 m."""
    return simulate_lagrangian(
        1500 / 3600, (0.0, 0.0, 5.0), air, (0, 1200, 120), (-395, 395, 79), (0, 4, 1),
        n_particles=many, t_end=560.0, dt=1.0, wind_speed=3.0, wind_direction=270.0, seed=seed,
    )["concentration"].values[:, :, 0]


start = time.time()
runs = np.stack([run(seed) for seed in range(20)])
print(f"20 runs in {time.time() - start:.0f} s")
mid = runs.shape[2] // 2
for x in (105, 305, 1005):
    i = x // 10
    for wide in (0, 1, 2):  # a cell alone, 3 x 3 and 5 x 5 cells
        box = runs[:, i - wide : i + wide + 1, mid - wide : mid + wide + 1].mean((1, 2))
        print(f"{x:5d} m, {20 * wide + 10} m wide: {box.mean():.2e} kg/m3, off by {box.std(ddof=1) / box.mean():.1%}")
```
:::

At 1 km a cell of 10 m is off by 23 %. Nine cells together are off by 9.7 %, 25 cells by 6.7 %. At 105 m, 25 cells have little noise, but the gas is 1.95 in place of 2.71: that's the blur.

(ftm-how-many-particles-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a steady leak and wind | flares, blowdowns, a front | gas from another hour in your box | count one moment, with more particles |
| gusts are the same everywhere | near the ground | puffs with the wrong width | wider boxes in place of puffs |
| the plume is smooth over the box | close to the pipe, or at a wall | gas that's too thin | narrower boxes near the pipe |
| a smooth mean is what you want | one picture of a torn plume | a cone that no picture shows | eddies, [chapter 6](#ftm-ch6) |
| one leak, one nose | many sites and few sensors | most particles never matter | run backwards, [24.1](#ftm-footprint) |

If you remember one thing: **the noise depends on how many particles come by, not on how many you release. Ask for a wider place, and a thousand are enough. Ask for a nose, and you need tens of thousands.**

That's the end of the particles. So far each of them had its own gust. In the real air neighbours share one, and that makes the torn plumes that satellites see: [chapter 6](#ftm-ch6).

(ftm-how-many-particles-words)=
## Words and symbols

:::{dropdown} Words

- **$N$**: the number of particles.
- **$T_p$**: the time that particle $p$ spends in the box, in s.
- **$V$**: the volume of the box, in m³.
- **$Q$**: the leak, in kg/s.
- **$s$**: the scatter of one particle: the standard deviation of $T_p$ over its mean.
- **$p$** (without a letter on it): the share of particles that ever come into the box.
- **Blur**: what you get wrong because the box is wider than the place you ask about. Statisticians say bias.
- **Kernel**: a shape that spreads each particle over its neighbourhood. A box is one, a bell is another.
- **Rao–Blackwell**: replace a random draw by its mean, if you know it.
- **The same dice**: common random numbers, the same seed in two runs.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-particles/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-particles).
