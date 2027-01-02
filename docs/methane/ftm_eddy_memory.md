---
title: "5.1 · Random walk or Langevin: the memory of an eddy"
subtitle: "Follow the methane · the gas in the wind"
short_title: "5.1 The memory of an eddy"
description: "We take the plume apart into particles. Each can toss a coin at every step, or ride a gust that has a memory. Far from the leak both spread alike. Close to it the coin is wrong, and releases over a field in Nebraska show how far 'close' reaches: 172 m is how long a gust lasts by day, and 47 m at night."
label: "ftm-eddy-memory"
date: "2027-01-02"
keywords: ["methane", "Lagrangian particles", "Langevin equation", "random walk", "Taylor 1921", "Project Prairie Grass"]
---

+++ {"part": "abstract"}

A particle model follows many small bits of gas, and each needs a rule for its next step. The cheap rule is a coin: a random step to the left or right, a walk. The better rule is a gust with a memory: where you go now is much like where you went a moment ago. This is the Langevin model. We show that a walk makes a young plume too wide, 3.3 times after ten seconds in our example, and that the two meet later on. Then we ask 54 real releases from 1956 which one they follow. By day, near the pipe, the plume is as wide as the gusts at the vane say, times the distance. Further out it falls behind, as it must when gusts end, and at night it does so from the start. A gust lasts for 172 m of wind by day and 47 m at night. With that one number and a vane, the width is right to a typical factor of 1.21 by day and 1.32 at night, on releases that the fit hasn't seen. A walk with the same vane gets 1.48 and 1.41.

+++

(ftm-eddy-memory-problem)=
## The problem

In [chapter 3](#ftm-ch3) the plume was a formula, and in [chapter 4](#ftm-ch4) a row of puffs. Both need someone to tell them how wide the gas is after some distance, and we took that from curves that were drawn through old data.

Now we go one step deeper. We let single particles of gas ride in the wind, thousands of them, and the width comes out by itself. You know this from the ocean: put drifters in a current, and see where they end up. The price is that we must say how a particle moves from one second to the next.

**Does a particle toss a coin at each step, or does it remember its gust? And when does it matter?**

### Running example: a compressor station

Our station leaks 1,500 kg/h in a wind of 3 m/s. We give the air gusts across the wind of 0.5 m/s, and each lasts for about 50 seconds. For real gusts we go back to the field near O'Neill in Nebraska, where somebody let out gas 68 times in the summer of 1956 [@barad1958]. It's the plain of [3.1](#ftm-plume-formula).

(ftm-eddy-memory-idea)=
## The idea

**ELI5: two people leave a pub.** The first is very drunk, and each step goes in a new direction. The second is only lost. She walks the same way for a while, then has doubts and turns. Say that by the morning both usually get equally far. Most of his steps cancel, so he has to rush about to get there, and in the first minute he can be anywhere in the street. She's still on her first straight line, and only as far as her legs have carried her. In the morning you can't tell who was who. In the first minute you can.

Gas is like the second person. An eddy takes it along for a while, and then lets it go.

```
 a walk          a gust with a memory

  ╲╱╲  ╱╲              ___
 ╱   ╲╱  ╲         ___╱   ╲
          ╲╱     ╱         ╲___
 new step         same way for a
 every time       while, then turns
```

:::{prf:algorithm} Spread gas with particles
:label: ftm-eddy-memory-alg

**Input:** the wind $U$, the strength of the gusts $\sigma_v$, their memory $\tau$, and a time step $\Delta t$.

1. Let many particles go at the pipe, each with a gust of its own, drawn from a bell of width $\sigma_v$.
2. At each step, keep most of the old gust and add a bit of a new one ([Step 1](#ftm-eddy-memory-step-1)).
3. Move each particle with the wind and its gust.
4. The width of the plume at a distance $x$ is the spread of the particles there ([Step 2](#ftm-eddy-memory-step-2)).
:::

(ftm-eddy-memory-two)=
## Two rules for a particle

(ftm-eddy-memory-step-1)=
### Step 1: A coin, or a gust

**The walk.** In each step the particle jumps to a random place beside it. All that the walk knows is one number, the mixing $K$ in m²/s:

$$
\Delta y = \sqrt{2 K \Delta t}\;\xi, \qquad \xi \sim \mathcal{N}(0, 1)
$$

**The gust with a memory.** The particle has a velocity $v'$, and the velocity changes, not the place:

$$
\begin{aligned}
a &= e^{-\Delta t / \tau} \\
v'_{\text{new}} &= a\,v' + \sigma_v \sqrt{1 - a^2}\;\xi \\
\Delta y &= v' \Delta t
\end{aligned}
$$

It keeps a share $a$ of the old gust. This is the **Langevin** model, and $v'$ follows the same Ornstein–Uhlenbeck process as the gusts of [4.3](#ftm-random-paths-step-1). There all puffs shared one gust. Here every particle has its own.

If you have drawn samples from a posterior, you know both. The walk is the proposal step of random-walk Metropolis, without the accept or reject. The gust with a memory is Langevin dynamics with friction, where a sample has momentum.

The two belong together: a walk is what a gust looks like from far away, with $K = \sigma_v^2\,\tau$. For our station that's 0.5² × 50 = 12.5 m²/s.

::::{figure}
:label: fig-ftm-eddy-memory-paths

:::{anywidget} figures/eddy_memory.mjs
:css: figures/start.css

{
  "figure": "paths",
  "alt": "Paths of twelve particles over 400 seconds. With a memory of 50 seconds they leave smoothly, like a fan. Tossing a coin, they are jagged from the first step and already wide after a few seconds"
}
:::

Twelve particles of each kind. Look at the first 50 seconds.
::::

(ftm-eddy-memory-step-2)=
### Step 2: Early and late

How wide is a cloud of such particles after a time $t$? G. I. Taylor worked it out in 1921 [@taylor1922]:

$$
\sigma_y = \sigma_v \tau \Big[\, 2 \Big( \frac{t}{\tau} - 1 + e^{-t/\tau} \Big) \Big]^{1/2}
$$

It has two ends:

- **Early,** $t \ll \tau$: each particle still has its first gust, so $\sigma_y = \sigma_v\,t$. The plume opens as a straight cone.
- **Late,** $t \gg \tau$: each has met many gusts, so $\sigma_y = \sqrt{2 K t}$. That's the walk.

A walk uses the late law from the very first second, and there it's wrong:

::::{figure}
:label: fig-ftm-eddy-memory-early

:::{anywidget} figures/eddy_memory.mjs
:css: figures/start.css

{
  "figure": "early",
  "alt": "The width of the cloud against time on two axes in powers of ten. The gusts with a memory follow a straight line of slope one, and bend to the walk after about a hundred seconds. After 10 seconds the walk is 15.8 metres wide and the cloud with a memory 4.8"
}
:::

How wide the cloud is, for gusts of 0.5 m/s that last for 50 s.
::::

| Distance | Time | With a memory | A walk | Walk too wide by |
|---|---|---|---|---|
| 30 m | 10 s | 4.8 m | 15.8 m | 3.3 × |
| 100 m | 33 s | 15 m | 29 m | 1.9 × |
| 300 m | 100 s | 38 m | 50 m | 1.3 × |
| 1 km | 333 s | 84 m | 91 m | 1.08 × |

Too wide means too thin: the walk tells a nose near the pipe that there's less gas than there is. After ten memories the walk is only 5 % too wide, and then you may use it.

(ftm-eddy-memory-step-3)=
### Step 3: A trap in the time step

A third rule looks natural and is wrong. "Each second, draw a new gust from the bell and move with it." Halve the time step, and the plume gets thinner:

| Width after 10 minutes, law: 117 m | $\Delta t$ = 10 s | 1 s | 0.1 s |
|---|---|---|---|
| a fresh gust in each step | 39 m | 12 m | 3.8 m |
| a walk | 123 m | 124 m | 121 m |
| a gust with a memory | 118 m | 118 m | 117 m |

With a fresh gust in each step, the memory *is* the time step. So the answer depends on a number that has nothing to do with the air. The walk repairs this with $\sqrt{\Delta t}$ in place of $\Delta t$, and the memory with $a = e^{-\Delta t/\tau}$. Whenever you write a particle model, run it with half the step. The cloud must stay the same.

(ftm-eddy-memory-plain)=
## What real gusts do

(ftm-eddy-memory-step-4)=
### Step 4: How long does a gust last?

On the plain in Nebraska there was a wind vane. How much it swung in the ten minutes of a release gives the strength of the gusts, as an angle $\sigma_\theta$. If a gust lasted for ever, the plume would be a cone with just that angle, and its width would be $\sigma_\theta\,x$. So we divide the width that the samplers saw by $\sigma_\theta\,x$. Where the result is 1, the gas still rides its first gust.

We take the 54 releases with at least 2 m/s of wind: 27 by day and 27 at night.

::::{figure}
:label: fig-ftm-eddy-memory-vane

:::{anywidget} figures/eddy_memory.mjs
:css: figures/start.css

{
  "figure": "vane",
  "alt": "The measured width over gusts times distance. By day it falls from 0.98 at 50 metres to 0.60 at 800 metres, at night from 0.81 to 0.34. The law with a gust of 172 metres by day and 47 at night goes through the points. The walk starts far above 1"
}
:::

Measured plumes against the three ideas. Points at 1 follow the vane.
::::

By day the plume at 50 m is 0.98 of what the vane says: the cone is right, and the gusts haven't ended yet. At 800 m it's 0.60. At night the gusts end much earlier, and at 800 m only 0.34 is left.

We fit the one number that's missing, the memory as a way $L = U\tau$:

| | Gust lasts for | 90 % range | Fitted as a time |
|---|---|---|---|
| by day | 172 m | 140 to 223 m | 30 s |
| at night | 47 m | 37 to 60 m | 12 s |

In [4.3](#ftm-random-paths-step-1) the gusts in Colorado lasted for 4.8 minutes. Why so much longer? That was a record of hours with one value a minute, so it can't see a gust of 30 seconds. Here the releases took ten minutes, and the slow swings of an hour aren't in them. There's an effect the other way, too. Gas travels with its gust and a mast doesn't, so for gas a gust should last longer. So the time over which we look has to explain the whole gap and a bit more. We haven't tested that. **But never take a memory from a record without asking how long the record is.** In the ocean it's the same: a drifter's memory in a bay isn't its memory in the Gulf Stream.

(ftm-eddy-memory-step-5)=
### Step 5: Which rule knows the width?

Now a fair test. We learn the free numbers of every rule from all releases but one, by day and at night apart, and say the width of that one. Then the next.

::::{figure}
:label: fig-ftm-eddy-memory-judged

:::{anywidget} figures/eddy_memory.mjs
:css: figures/start.css

{
  "figure": "judged",
  "alt": "The typical factor between said and measured width, on releases that the fit has not seen. By day the gust with a memory has 1.21, one gust for ever 1.41, the walk 1.48 and the letters 1.60. At night 1.32, 2.01, 1.41 and 1.67"
}
:::

How far each rule is off on a release that it hasn't seen. 1 is perfect.
::::

| Typical factor | By day | At night |
|---|---|---|
| vane, and a gust that lasts for $L$ metres | 1.21 | 1.32 |
| vane, and a gust that lasts for $\tau$ seconds | 1.20 | 1.35 |
| vane × a power of the distance | 1.20 | 1.30 |
| vane × distance, one gust for ever | 1.41 | 2.01 |
| vane, and a walk | 1.48 | 1.41 |
| a power of the distance, no vane | 1.47 | 1.49 |
| Briggs' curves by the letter | 1.60 | 1.67 |

Three things to take away.

1. **The memory pays.** It beats the walk and the endless gust, in every one of 2,000 redraws of the releases.
2. **The vane pays as much.** Without it even the best power of the distance is at 1.47. Two afternoons with the same letter can have very different gusts.
3. **But Taylor's law isn't the only good curve.** A plain power of the distance times the vane is as good by day and a hair better at night. So the data show that gusts end. They don't prove that a gust is forgotten exactly like $e^{-t/\tau}$.

We left out six releases in winds below 2 m/s at the mast. There every rule is off by a factor of about two. When the air hardly moves, the "mean wind" turns during the release, and a plume has no clear line.

What if you have no memory in your model, and tune the walk until it fits at 400 m? Then it's 2.2 times too wide at 50 m by day, and at 800 m it has 0.84 of the width. One number can't fix both ends.

(ftm-eddy-memory-when)=
## When may you use a walk?

(ftm-eddy-memory-step-6)=
### Step 6: Count the memories

Take the distance and divide it by $L$. That's how many gusts a particle has met:

| Gusts met, $x / L$ | Walk too wide by | By day | At night |
|---|---|---|---|
| 1 | 1.65 × | 172 m | 47 m |
| 3 | 1.21 × | 520 m | 140 m |
| 10 | 1.05 × | 1.7 km | 470 m |

- **A car or a drone at 100 m:** you need the memory, day and night.
- **A satellite with pixels of 30 m:** the plume starts inside a few pixels, and by day you need the memory for the first kilometre.
- **A weather model with cells of 10 km:** a walk is fine. That's why big transport models can mix with $K$.

Up and down it's harder, because near the ground the gusts get smaller and shorter. That's [5.2](#ftm-gusts-by-height).

(ftm-eddy-memory-code)=
## The code

`simulate_lagrangian` in plumax has the gust with a memory built in. It has no switch for a walk, but you can get close to one: keep $K = \sigma_v^2\tau$ and make the memory ten times shorter. We compare the width of both clouds with Taylor's law.

:::{dropdown} Two clouds with the same mixing
```python
import numpy as np
from plumax.lagrangian import HomogeneousTurbulence, simulate_lagrangian


def taylor(t, size, memory):
    """Width of the cloud after the time t (G. I. Taylor, 1921)."""
    s = t / memory
    return size * memory * np.sqrt(2 * (s - 1 + np.exp(-s)))


wind, size, memory = 3.0, 0.5, 50.0  # m/s, m/s, s
mixing = size**2 * memory  # m2/s: all that a walk knows
# particles with a memory: the two gusts of the walk's twin last for only 5 s
for name, tau in {"memory": memory, "nearly a walk": 5.0}.items():
    s = np.sqrt(mixing / tau)
    air = HomogeneousTurbulence(0.01, s, 0.3, 50.0, tau, 20.0)
    gas = simulate_lagrangian(
        1500 / 3600, (0.0, 0.0, 5.0), air, (0, 1050, 21), (-400, 400, 160), (0, 200, 2),
        n_particles=5000, t_end=420.0, dt=0.5, wind_speed=wind, wind_direction=270.0,
    )["column_concentration"]
    for x in (75.0, 275.0, 975.0):
        row = gas.sel(x=x)
        wide = float(np.sqrt((row * row.y**2).sum() / row.sum()))
        print(f"{name:14s} {x:4.0f} m: {wide:5.1f} m wide, law {taylor(x / wind, s, tau):5.1f} m")
```
:::

At 75 m the cloud with a memory is 11.7 m wide and the other 22.4 m. The mixing $K$ is the same.

(ftm-eddy-memory-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one memory | slow turns and quick gusts at once | a plume that widens again far out | two gusts, or eddies, [chapter 6](#ftm-ch6) |
| gusts are the same everywhere | near the ground, up and down | gas that gathers in the wrong layer | [5.2](#ftm-gusts-by-height) |
| particles don't know each other | one picture, not the mean | ribbons that the model doesn't have | shared gusts, [4.3](#ftm-random-paths-step-3) |
| the wind has a direction | calm air | plumes that turn around | puffs in a measured wind, [4.2](#ftm-film) |
| the vane stands in the same air as the gas | tall stacks, hills | a width that's off from the start | a vane at the height of the gas |

If you remember one thing: **gas rides a gust for a while before it forgets it. Closer to the leak than a few gusts, a random walk makes the plume too wide and the gas too thin.**

Next, we let the gusts change with height: [5.2](#ftm-gusts-by-height).

(ftm-eddy-memory-words)=
## Words and symbols

:::{dropdown} Words

- **$v'$**: the gust that a particle rides, across the wind, in m/s.
- **$\sigma_v$**: the strength of the gusts, one standard deviation, in m/s.
- **$\tau$**: the memory of a gust as a particle feels it, in s. After this time a share of $1/e$ is left.
- **$L = U\tau$**: the same as a way, in m.
- **$K$**: the mixing, in m²/s. For a walk it's all there is.
- **$\sigma_y$**: the width of the cloud, one standard deviation, in m.
- **$\sigma_\theta$**: how much the vane swings in ten minutes, in radians.
- **Langevin model**: particles whose velocity has a memory.
- **Walk**: particles that jump to a new place at random, without a velocity.
- **Typical factor**: $e$ to the root mean square of the error in logarithms. 1.2 means that you're usually within 20 % up or down.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-particles/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-particles). Project Prairie Grass is an open record.
