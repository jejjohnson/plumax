---
title: "24.5 · Rates can't be negative"
subtitle: "Follow the methane · whose?"
short_title: "24.5 Rates can't be negative"
description: "Solve for 182 sites at once, and half of them suck in methane. Setting those to zero doubles the total. Solving for the logarithm keeps every rate above zero, if you take enough steps, but then your guess for a quiet site starts to count."
label: "ftm-positive"
date: "2027-01-01"
keywords: ["methane", "log-normal inversion", "non-negative", "Gauss-Newton", "prior", "emission inventory"]
---

+++ {"part": "abstract"}

Six sites of 182 leak. Solve for all rates at once, and 86 of the 182 come out below zero, as if they sucked in gas. That looks silly, so people set them to zero, and the total of the basin doubles. Solving for the *logarithm* of each rate keeps all of them above zero. Two things to know before you do that. One step of the solve isn't enough: for a leak ten times what you expected it says 800 times too much. And the total now leans on what you think of a quiet site.

+++

(ftm-positive-problem)=
## The problem

In [24.2](#ftm-which-step-1) we solved for the rates of all sites at once, and nearly half of them came out negative. [24.3](#ftm-prior-step-5) had switches, but with 182 sites there are a lot of switches to try. What if we want a *rate* for every site, for an inventory say, and the sum over all of them?

Chlorophyll in the ocean is the same kind of quantity. It's never below zero, mostly tiny, and now and then there's a bloom with a hundred times as much. So many people take the logarithm before they average or compare.

**What happens to the rates, and to their sum, if we tell the solve that none can be below zero?**

### Running example: six leaks at once

Six of our 182 sites leak, 300 to 8,000 kg/h each. All the others leak nothing at all. To look at one thing only, the plumes are smooth here and the wind is right. So whatever goes wrong now isn't the weather. We do it for 60 such pictures, and look at the first one in detail. Its six leaks add up to 8,180 kg/h.

(ftm-positive-idea)=
## The idea

**ELI5: splitting a bill.** Two friends ate, and the bill is 30. A solution is 40 and −10. It adds up! It's also nonsense, and the 40 is wrong *because* of the −10. If you only rub out the −10, the bill is 40.

The linear solve of [24.2](#ftm-which-idea) thinks that each rate is a bell curve around our guess. A bell curve goes as far down as up. So let's use the bell curve for the logarithm instead:

$$
q_j = q_a\, e^{\delta_j}, \qquad \delta_j \sim \mathcal{N}(0, \sigma^2)
$$

$q_a$ is our guess for any site, 20 kg/h here, and $\sigma$ = 1.5 says that we could easily be off by a factor of 5 or 20. Whatever $\delta_j$ is, $q_j$ stays above zero.

The price: the gas is no longer a straight line in what we solve for. So we draw a straight line where we are, solve, move, and draw a new one:

$$
\begin{aligned}
\mathbf{J}_k &= \mathbf{H}\, \text{diag}(\mathbf{q}_k) \\
\mathbf{y} - \mathbf{H}\mathbf{q}_k + \mathbf{J}_k \boldsymbol{\delta}_k &= \mathbf{J}_k\, \boldsymbol{\delta} + \boldsymbol{\varepsilon}
\end{aligned}
$$

:::{prf:algorithm} Rates above zero
:label: ftm-positive-alg

**Input:** a picture, the footprints $\mathbf{H}$, and a guess for any site with its spread.

1. Solve with bell curves, and look at the negatives ([Step 1](#ftm-positive-step-1)).
2. Don't set them to zero ([Step 2](#ftm-positive-step-2)).
3. Solve for the logarithms, one straight line after the other ([Step 3](#ftm-positive-step-3), [Step 4](#ftm-positive-step-4)).
4. Change the guess for a quiet site, and see what the total does ([Step 5](#ftm-positive-step-5)).
:::

(ftm-positive-negative)=
## The negatives

(ftm-positive-step-1)=
### Step 1: Half of the basin sucks in methane

First the bell curve. Our guess for it is 0 for every site, give or take 1,000 kg/h, so that it has room for large leaks. With a width that fits the small guess of the logarithms it does much worse: the error at the leaks is then 1,361 kg/h and not 265.

::::{figure}
:label: fig-ftm-positive-map

:::{anywidget} figures/positive.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "The square with a strong and some weak plumes, and a circle for the rate of each site. With bell curves 91 of 182 rates are below zero and add up to minus 14,100 kilograms per hour, and all together give 7,480. With the negatives set to zero 21,600. With logarithms 10,900. The truth is 8,180"
}
:::

Four buttons. Watch the blue circles, and the sum below the picture.
::::

With bell curves, 91 of the 182 rates are below zero. Together they take up 14,100 kg/h. It's noise: where sites stand close together, one goes up, its neighbour goes down, and the picture hardly changes.

Now the funny thing. All of it together gives 7,480 kg/h, and the truth is 8,180. The *sum* is good! The ups and the downs cancel.

(ftm-positive-step-2)=
### Step 2: Don't just cut them off

Press "negatives set to zero". It looks a lot nicer, and now there are 21,600 kg/h in the square. We removed the downs and kept the ups.

::::{figure}
:label: fig-ftm-positive-total

:::{anywidget} figures/positive.mjs
:css: figures/start.css

{
  "figure": "total",
  "alt": "The total of all sites over the true total for 60 pictures: bell curve 0.98, bell curve with the negatives set to zero 2.04, best fit without negatives 1.30, log-normal 1.17. A second view shows the error at the six leaks, 265, 264, 202 and 215 kilograms per hour"
}
:::

Over 60 pictures, each with six other leaks.
::::

Over all 60 pictures: twice the truth. If you ever see an inventory where the negatives were "cleaned up", that's the first thing to ask about.

There are better ways. You can look for the best fit among all rates that aren't negative. That's what "best fit without negatives" does, and it's 1.30 times the truth. The logarithms give 1.17.

But look who wins: the plain bell curve, with 0.98. If all you want is the *sum*, keep the negatives and add everything up. What you gain is each single site: the error at the six leaks goes from 265 to 215 kg/h with logarithms, and to 202 with the best fit without negatives. So the logarithm isn't the best at either job. It's the one in the middle, where nobody sucks in methane, and that still gives you bars.

(ftm-positive-log)=
## Solve for the logarithm

(ftm-positive-step-3)=
### Step 3: One step isn't enough

`lognormal_inversion` in `plumax` draws the straight line once, at our guess, and solves. What does that do to a leak that's larger than we guessed? Here's one site alone, seen without noise.

::::{figure}
:label: fig-ftm-positive-once

:::{anywidget} figures/positive.mjs
:css: figures/start.css

{
  "figure": "once",
  "alt": "The answer over the true leak, for leaks of 1 to 100 times our guess, on a logarithmic scale. One step is right up to about 1.5 times the guess, 11 times too high at 5 and hundreds of times at 10. Many steps are right everywhere"
}
:::

A leak of 100 kg/h is 5 times our guess of 20.
::::

At twice our guess it's still fine. At 5 times, one step says 11 times too much. At 10 times, about 800. Our leaks are 15 to 400 times the guess, so one step is hopeless here.

Why? At 20 kg/h, adding one to the logarithm adds about 20 kg/h. So to reach 200, the straight line wants to go up by 9. But $e^9$ is 8,100. A straight line through a curve that explodes.

(ftm-positive-step-4)=
### Step 4: Step after step

So we draw a new line at each new answer, and let no logarithm move by more than one in a step.

::::{figure}
:label: fig-ftm-positive-steps

:::{anywidget} figures/positive.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "The total of all sites after each step. It climbs from 5,070 to 12,200 kilograms per hour after 6 steps and settles at 10,900 after 8. The truth is 8,180"
}
:::

The same picture as in Step 1.
::::

It climbs for six steps, overshoots a bit, and after eight it stands still. It's the same solve as before, just called a few times. `solve_coupled` in `plumax.coupled` looks for the same kind of answer, but it doesn't return the steps. So we wrote the loop out in the code below.

(That's this picture. In 9 of the 60 it still moved a little after 40 steps, which is where we stop.)

It settles at 10,900 kg/h, though, and the truth is 8,180. Not enough steps? No, it has converged. That's the next step.

(ftm-positive-step-5)=
### Step 5: What do you think of a quiet site?

176 sites leak nothing. But with logarithms nothing is *impossible*: $q_a e^{\delta}$ is never zero. So each quiet site keeps a little, and there are 176 of them.

::::{figure}
:label: fig-ftm-positive-guess

:::{anywidget} figures/positive.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "The total over our guess for any site. With a guess of 2 kilograms per hour the quiet sites get 356 and the total is 7,560. With a guess of 20 they get 3,100 and the total is 10,900. With 100 they get 8,080 and the total is 15,100. The truth is 8,180"
}
:::

The picture stays the same. Only what we thought before we looked changes.
::::

With a guess of 2 kg/h the quiet sites get 356 kg/h together. With 100 kg/h, they get 8,080: as much again as the real leaks. The picture can't say no, because 20 kg/h here and there is far below what a satellite sees.

That's no fault of the method. Small leaks at many sites *are* invisible from space, and in a real basin they're there. But then the number comes from your guess and not from your satellite. So say it: how much of the total did the picture tell you, and how much did you put in?

And the bars? For 80 % bars, the logarithms hold the true rate of a leak in 57 % of the cases, and the bell curve in 75 %. We don't know how much of that is the straight line, and how much is a guess that expects 20 kg/h where the leaks have 300 and more. For one picture we also sampled, as in [20.3](#ftm-posterior). That gave 11,900 kg/h in total, 11,200 to 12,400, with the same guess of 20 kg/h. So more computing doesn't bring us to 8,180 either.

(ftm-positive-code)=
## The code

:::{dropdown} Bell curve, one step, and many steps
```python
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates
from plumax.lagrangian import HannaTurbulence, compute_footprint, linear_gaussian_inversion
from tracerax.velocity import uniform

CELL, DEPTH, NOISE, rng = 200.0, 1000.0, 93.0, np.random.default_rng(3)     # m, m, mg/m2
air = HannaTurbulence(u_star=0.25, pbl_height=DEPTH, obukhov_length=-40.0, w_star=1.0)
# the footprint of 24.1 for 3 m/s: gas above a pixel, for 1 kg/h so far upwind and aside
runs = [
    compute_footprint((0.0, 0.0, z), air, (0.0, 14000.0, 70), (-3000.0, 3000.0, 30),
                      wind=uniform([-3.0, 0.0, 0.0]), n_particles=2000, t_back=5400.0, dt=6.0,
                      pbl_height=DEPTH, pbl_fraction=0.05, seed=k)[0]
    for k, z in enumerate((np.arange(10) + 0.5) / 10 * DEPTH)
]
ground = np.mean(runs, 0) * 1.2 * DEPTH / CELL**2 / 3600 * 1e6              # mg m-2 for each kg/h

east, north = np.meshgrid((np.arange(50) + 0.5) * CELL, (np.arange(50) + 0.5) * CELL)


def picture(place, toward, wind=3.0):
    """What 1 kg/h at a place puts into every cell of the square."""
    c, s = np.cos(np.radians(toward)), np.sin(np.radians(toward))
    e, n = east - place[0], north - place[1]
    at = [(e * c + n * s) / CELL - 0.5, (n * c - e * s + 3000) / CELL - 0.5]
    return map_coordinates(ground, at, order=1, cval=0.0).ravel() * 3.0 / wind      # gas goes as 1 / wind


from plumax.lagrangian import lognormal_inversion

sites = rng.uniform(500, 9500, (60, 2))
H = np.stack([picture(s, 40.0) for s in sites], -1) / NOISE
true = np.zeros(60)
true[:3] = 3000, 1000, 400                                     # three of sixty sites leak, kg/h
y = H @ true + rng.normal(size=2500)
GUESS, SPREAD, R = 20.0, 1.5, jnp.ones(2500)                   # kg/h and of its logarithm, for any site

bell = linear_gaussian_inversion(H, y, prior_mean=jnp.zeros(60), prior_cov=jnp.eye(60) * 1000.0**2, obs_variance=R)
bell = np.asarray(bell.mean)
print(f"bell curve:  {np.sum(bell < 0)} of 60 below zero, all together {bell.sum():.0f} kg/h")
print(f"set to zero: all together {np.maximum(bell, 0).sum():.0f} kg/h, and the truth is {true.sum():.0f}")

once = lognormal_inversion(H, y, prior_mean=jnp.full(60, GUESS), prior_log_cov=jnp.eye(60) * SPREAD**2, obs_variance=R)
print("log-normal, one step, the three leaks:", np.asarray(once.mean)[:3].round())

# the same again and again, with the slopes taken at the newest answer: q = GUESS exp(d)
d = jnp.zeros(60)
for step in range(40):
    q = GUESS * jnp.exp(d)
    J = H * q
    new = linear_gaussian_inversion(J, y - H @ q + J @ d, prior_mean=jnp.zeros(60), prior_cov=jnp.eye(60) * SPREAD**2,
                                    obs_variance=R)
    move = jnp.clip(new.mean - d, -1, 1)                       # no logarithm moves by more than one
    d = d + move
    if jnp.abs(move).max() < 1e-3:
        break
q = np.asarray(GUESS * jnp.exp(d))
print(f"after {step + 1} steps: {q[:3].round()}, the other 57 get {q[3:].sum():.0f} kg/h, all together {q.sum():.0f}")
```
:::

Three of sixty sites leak 4,400 kg/h. The bell curve puts 31 sites below zero and finds 4,038 in total. Set those to zero and it's 7,962. One log-normal step says 700 million kg/h for the first leak. After 27 steps we have 2,884, 748 and 319 kg/h, for 3,000, 1,000 and 400, and 1,250 kg/h spread over the quiet ones.

(ftm-positive-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a quiet site leaks about $q_a$ | most sites leak nothing | a total that grows with the number of sites on your list | switches: [24.3](#ftm-prior-step-5) |
| the same guess for each | pads and gas plants | small sites that get too much | a guess for each kind, from [24.3](#ftm-prior-step-1) |
| enough steps | one call of `lognormal_inversion` | a leak larger than the whole country's | repeat it until it stands still |
| the wind is right | always a bit wrong | the gas that doesn't fit goes to quiet neighbours | [24.6](#ftm-winds) |

If you remember one thing: **never set the negatives to zero.** Keep them and add up, or solve for something that can't be negative.

The wind was right on this whole page. It never is, and [24.6](#ftm-winds) is about that.

(ftm-positive-words)=
## Words and symbols

:::{dropdown} Words

- **$q_j$**: the rate of site $j$. **$\mathbf{q}_k$**: all rates after step $k$.
- **$q_a$**: our guess for any site, before we look. Half of the sites leak less than that, we think.
- **$\delta_j$, $\sigma$**: the logarithm of the rate over the guess, and its spread.
- **$\mathbf{H}$**: the footprints of [24.1](#ftm-footprint). **$\mathbf{J}_k$**: how the gas changes with the logarithms, at step $k$.
- **$\mathbf{y}$, $\boldsymbol{\varepsilon}$**: the picture and its noise.
- **Log-normal**: the logarithm is a bell curve. Many small values and a few very large ones.
- **Inventory**: a list of all sites with their rates, and the sum.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
