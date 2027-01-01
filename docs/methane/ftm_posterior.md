---
title: "20.3 · Every leak that fits"
subtitle: "Follow the methane · how much?"
short_title: "20.3 Every leak that fits"
description: "One best answer isn't enough. Sample every leak, wind and direction that fit the picture, try three ideas of what an error is, let the model make up pictures to see if it could have made yours, and count how often the bars hold."
label: "ftm-posterior"
date: "2027-01-01"
keywords: ["methane", "Bayesian inference", "NUTS", "Student-t", "posterior predictive check", "calibration"]
---

+++ {"part": "abstract"}

A pipeline bursts, and a fit says 6,850 kg/h. Could it be 10,000? A **sampler** answers by walking through every leak, wind and direction that fit the picture: 8 of 10 lie between 4,850 and 9,650. But how wide that bar is depends on what you call an error. Say that single pixels may be far off, which is the usual advice for messy data, and the answer drops to 570 kg/h, because the plume itself is thrown out as a mistake. Say that the whole plume may be off by 20 %, learned from leaks we know, and bars that promise 80 % hold in 82 %.

+++

(ftm-posterior-problem)=
## The problem

In [20.1](#ftm-fit-plume) we found *the* plume that fits best, and its bar was far too small. In [20.2](#ftm-rate-or-wind) we saw that the wind decides, and that a whole line of answers fits equally well.

So one number is the wrong kind of answer. If you forecast a hurricane's track, you don't show one line either. You run an ensemble, and you show them all.

**Can we get the ensemble of all leaks that fit this picture, and can we trust its spread?**

### Running example: a pipeline blowout

The burst pipeline of [19.5](#ftm-broken-plumes): 10,000 kg/h in a wind of 3 m/s, simulated, over the real desert. We're told the wind, and that it may be off by 30 %.

(ftm-posterior-idea)=
## The idea

**ELI5: a blindfolded walk on a hill.** You want to map the top of a hill, blindfolded. You take a step. If it goes up, you stay there. If it goes down a little, you mostly stay too, and if it goes down a lot, you step back. After a thousand steps, your footprints are dense on the top and thin on the slopes. The footprints *are* the map.

The hill is how well an answer fits, times how much you believed in it before:

$$
p(\boldsymbol{\theta} \mid \mathbf{y}) \;\propto\;
p(\mathbf{y} \mid \boldsymbol{\theta})\; p(\boldsymbol{\theta})
$$

That's the **posterior**. And our walker isn't blind: JAX gives it the slope of the hill, so it can roll like a ball instead of stumbling about. That's **NUTS**, the No-U-Turn Sampler [@hoffman2014]. It lets the ball roll until it would turn back.

:::{prf:algorithm} Every leak that fits
:label: ftm-posterior-alg

**Input:** a picture, a wind with its error, and the best fit of 20.1.

1. Write down what you don't know, and what you believed about it. Sample ([Step 1](#ftm-posterior-step-1)).
2. Choose what an error is ([Step 2](#ftm-posterior-step-2)).
3. Let the model make up pictures. Do they look like yours ([Step 3](#ftm-posterior-step-3))?
4. Add what the model can't know about itself, learned from leaks that you know ([Step 4](#ftm-posterior-step-4)).
5. Count how often the bars hold ([Step 5](#ftm-posterior-step-5)).
:::

(ftm-posterior-sample)=
## Sample it

(ftm-posterior-step-1)=
### Step 1: Walk over the hill

Eight things are unknown: the leak over the wind, the direction, the place (two numbers), the width and its growth, the wind, and how far each pixel may be off. We start two walkers near the best fit, each pushed away from it a bit in its own direction, let them find their feet for 400 steps, and then write down 400 steps each.

::::{figure}
:label: fig-ftm-posterior-cloud

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "The picture of the blowout with the centre lines of 800 sampled plumes, and below the draws of leak against wind, a narrow rising band from 3,000 to 15,000 kg/h"
}
:::

Each dot is a complete answer: a leak, a wind and a plume. Touch one to see its plume in the picture.
::::

There's the ridge of [20.2](#ftm-rate-or-wind-step-2) again, this time made of footprints. In the middle we get 6,850 kg/h, and 8 of 10 answers lie between 4,850 and 9,650. The true 10,000 lies just outside.

Now press the other two buttons. Leak and direction have nothing to do with each other. Direction and place do: if you turn the plume a bit, you have to shift its start to stay on the gas.

Look at the top map too. All 800 plumes point the same way, 17° to the left, to within a degree. But the real plume *bends* back after the first kilometre. Not a single one of our 800 answers does that. They can't, since the drawing is straight. So the sampler explores every answer that the model knows. It can't tell you that the model is wrong.

How do you know that the walkers are done? Start two, and compare. If they disagree, one of them is stuck on a side hill. The usual number for this is $\hat{R}$: 1.00 means that they agree, and above 1.05 you shouldn't use them. Here it's 1.01. But if both miss the same hill, $\hat{R}$ is 1.00 all the same.

(ftm-posterior-step-2)=
### Step 2: What is an error?

We had to say how far each pixel may be off from the drawing. We said: each one by itself, with a bell curve, and the sampler finds how wide.

Any statistics course will tell you that real data have outliers, and that you should use a **heavy tail** then. That's a bell curve that isn't surprised by a few very wrong pixels (a **Student-t**). Does it help? We put a fake into the picture of the compressor station: one cell with a bright roof that the filter takes for gas.

::::{figure}
:label: fig-ftm-posterior-roof

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "roof",
  "alt": "The plume of the compressor station with one bright cell next to it. With the bell curve, 680 kg/h for each m/s of wind without the roof and 580 with it. With the heavy tail, 206 and 207"
}
:::

The cell with the roof is just below the plume.
::::

Against the roof, it does. The bell curve drops from 680 to 580 kg/h for each m/s of wind, because of one cell. The heavy tail shrugs: 206 before, 207 after.

But look at the level! The truth is 485. The bell curve reads high, as in [20.1](#ftm-fit-plume-step-4), and the roof brings it closer only by luck. The heavy tail isn't bothered by the roof, and it isn't much bothered by the *plume* either.

Now see what the two do with our blowout.

::::{figure}
:label: fig-ftm-posterior-noises

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "noises",
  "alt": "Three posteriors of a leak of 10,000 kg/h. Bell curve 6,850 kg/h, 8 of 10 between 4,850 and 9,650. Heavy tail 570, between 390 and 880. Bell curve with the plume's own error 6,950, between 4,450 and 10,550"
}
:::

The true leak is 10,000 kg/h.
::::

The heavy tail says 570 kg/h for a leak of 10,000, and it's sure that it isn't much more than 900. Nothing crashed, and its $\hat{R}$ is a perfect 1.00.

What happened? Bright clumps of gas that don't sit on the drawn plume look exactly like bright roofs. So the model calls them outliers, one by one, until the plume itself is thrown out. What's left is a faint line that offends nobody. It's the same when you clean sea level data by removing everything beyond three sigma: there go the spikes, and there goes the storm surge.

And it isn't this one picture. On 48 other leaks the heavy tail finds 0.30 of the truth in the middle, and its 80 % bars hold in 15 %. (Not all of that has to come from the tail. The bell curve also knows that the ground is wrong in patches, and our heavy tail doesn't.)

(The third bar, in green, comes in Step 4.)

(ftm-posterior-step-3)=
### Step 3: Let the model make pictures

You don't need the truth to notice this. A model that describes your picture should be able to *make* pictures like it. So take a draw, make its plume, add the errors that the model believes in, and compare. This is a **posterior predictive check**.

What do we compare? Something that matters for the leak. We add up what's left in each column of cells, across the plume, and look how much that swings along the plume. If the clumps of the plume were just noise, real and made-up leftovers would swing alike.

::::{figure}
:label: fig-ftm-posterior-check

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "check",
  "alt": "How much the leftover swings along the plume. With the bell curve the real one lies at the upper end of the made-up ones, 1.1 times their middle. With the heavy tail it's 7.5 times as large"
}
:::

Blue: leftovers that the model makes up. Orange: the one of the real picture, for the same draws.
::::

The heavy tail fails, and not by a little. The real leftover swings 7.5 times as much as anything typical that the model makes up, and not one of 400 made-up pictures comes near. So you can throw that model out *without knowing the true leak*.

The bell curve gets through. The real leftover is on the high side, but 1 in 8 of the made-up ones swings as much. Does that make it right? No. A check only finds what you look for. Average the leftover over patches of 4 × 4 cells instead, and the real one is more than twice as strong as the made-up ones. The clumps hang together, and the model thinks that they don't. (That's the check in [the code](#ftm-posterior-code) below.)

(ftm-posterior-honest)=
## Bars that hold

(ftm-posterior-step-4)=
### Step 4: What the model can't know

There's one thing that no check of this kind can find. The model thinks that the gas of a smooth chain of puffs is *the* gas, and that what's left is an error of the picture. But it's the other way round. The picture is fine, and the chain is wrong: real gas comes in clumps, and for a given leak there's sometimes more of it in the picture, sometimes less.

No amount of walking on the hill shows that. You have to learn it elsewhere, from leaks that you know. We did, in [20.1](#ftm-fit-plume-step-5): on 200 simulated leaks with the *true* wind, the fit was off by 20 % beyond its own bar. So we add that to each draw:

$$
\ln Q = \ln Q_\text{drawn} + \tau\,\varepsilon,
\quad \varepsilon \sim \mathcal{N}(0, 1)
$$

with $\tau = 0.20$.

It's like the error budget of an altimeter. On top of the noise of the instrument, you add what is still wrong after the sea-state correction. The noise doesn't tell you how much that is. You learn it by comparing.

For the blowout, the green bar goes from 4,450 to 10,550 kg/h, and the truth is just inside. That's partly luck. This plume is off by almost twice our 20 %, and only the doubt about the wind makes the bar long enough. So don't judge by one picture.

(ftm-posterior-step-5)=
### Step 5: Count

One picture proves nothing. So take the other 200 leaks, which nobody has learned from, and count: when a bar promises 80 %, does it hold the truth in 80 % of them?

Sampling 200 pictures takes a while. So for this count we use the best fit and its slopes, which give nearly the same bars. We checked that on 48 of them. In 45 the two walkers agree, and there the middle of the sampler lies within a few percent of the best fit, with a bar that is typically just as long. In the other 3 the walkers end on different hills. There the slopes only know the hill that they stand on, and their bar is too short.

::::{figure}
:label: fig-ftm-posterior-cover

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "cover",
  "alt": "With a wind that is 30 percent off, bars of 80 percent hold in 72 percent from picture and wind, in 82 with the plume's own error. With a known wind, 35 and 84"
}
:::

A bar that keeps its promise lies on the dashed line. Press the button for a known wind.
::::

With the true wind, the bar of the picture alone is a disaster: a bar that promises 80 % holds in 35 %. With a wind that's 30 % off, it looks much better, 72 %. But that's only because the wind's error is so large that it hides the other one. Get a better wind, and you're back at the disaster.

With the plume's own error, 84 % and 82 %. With a wind that's off, the bars now hold at every level. With a known wind the short ones are too careful: the one that promises 50 % holds 66 %. A few plumes are very wrong, and they stretch the bar for all. And remember that it's all one simulation.

### And real plumes?

Four of the plumes that Carbon Mapper published for this scene lie alone. We cut them out, take the wind and its error that Carbon Mapper gives, and run the whole thing.

::::{figure}
:label: fig-ftm-posterior-real

:::{anywidget} figures/posterior.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "For plume A our posterior says 506 kg/h and Carbon Mapper 446, for B 921 and 947, for D 3,090 and 3,189, for G 619 and 595"
}
:::

Left the picture, right the middle of our posterior. Press the letters.
::::

| | ours, 8 of 10 | Carbon Mapper |
|---|---|---|
| A | 506 (349 to 730) | 446 ± 86 |
| B | 921 (659 to 1,310) | 947 ± 170 |
| D | 3,090 (2,320 to 4,160) | 3,189 ± 390 |
| G | 619 (465 to 846) | 595 ± 78 |

All in kg/h. They use the same picture, the same wind and the same place of the leak, but count the gas in different ways. And they agree within 14 %. Nice!

Too nice? Look at the curves under the maps before you celebrate. Our drawing has the same gas in each step along the plume. For D, the picture has gas for about 800 m, and then it *stops*. Beyond the first kilometre it holds 3 % of what our plume has there. For A it's 13 %, for B 39 %. And for G it's 121 %, since something bright lies at the far edge. Maybe the gas is too thin to see out there, maybe the leak had only just begun. We don't know.

So the agreement rests on the first kilometre, where the gas is bright. And even there, for A the picture has only about half of what we draw, so some of it may be luck. It doesn't say that our drawing is a good plume.

And for G, $\hat{R}$ is 5.3! One walker puts the leak 90 m further downwind than the other, and gets 650 kg/h instead of 600. Here the difference is small next to the bar. But by our own rule of Step 1 you shouldn't use this one without a closer look.

(ftm-posterior-code)=
## The code

The whole model fits on a page with NumPyro. One plume that swings, two ideas of an error, and the check.

:::{dropdown} Sample a plume
```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive, init_to_median

numpyro.enable_x64()
SIZE, WIND, ERROR, NOISE = 118.0, 3.0, 0.3, 90.0          # m, m/s, of the wind, ppm m
UNIT, OWN = 6.6e-7, 0.2                                   # kg m-2 in 1 ppm m; the plume's own error
x, y = (jnp.arange(48) - 2.5) * SIZE, (jnp.arange(40)[:, None] - 20) * SIZE


def plume(leak, wind, turn, width, swing=0.0):
    """ppm m of a leak in kg/h. `swing` bends it, by so many metres."""
    along = x * jnp.cos(turn) + y * jnp.sin(turn)
    aside = y * jnp.cos(turn) - x * jnp.sin(turn) - swing * jnp.sin(along / 700)
    wide = 50 + width * (jnp.maximum(along, 1.0) / 1000) ** 0.75
    shape = jnp.exp(-0.5 * (aside / wide) ** 2) / (jnp.sqrt(2 * jnp.pi) * wide)
    return leak / 3600 / wind / UNIT * shape * (along > 0)


def model(heavy, picture=None):
    leak = numpyro.sample("leak", dist.LogNormal(jnp.log(3000), 1.5))
    wind = numpyro.sample("wind", dist.LogNormal(jnp.log(WIND), ERROR))
    turn = numpyro.sample("turn", dist.Normal(0, 0.35))
    width = numpyro.sample("width", dist.LogNormal(jnp.log(100), 0.5))
    off = numpyro.sample("off", dist.LogNormal(jnp.log(200), 1))     # what the drawing can't do
    made, off = plume(leak, wind, turn, width), jnp.hypot(off, NOISE)
    numpyro.sample("picture", dist.StudentT(3, made, off) if heavy else dist.Normal(made, off), obs=picture)


true = 10000
picture = plume(true, WIND, 0.05, 90.0, swing=150.0) + NOISE * jax.random.normal(jax.random.key(0), (40, 48))
for heavy in (False, True):
    mcmc = MCMC(NUTS(model, init_strategy=init_to_median), num_warmup=500, num_samples=1000, progress_bar=False)
    mcmc.run(jax.random.key(1), heavy, picture)
    draws = mcmc.get_samples()
    leak = np.array(draws["leak"])
    honest = leak * np.exp(OWN * np.random.default_rng(2).normal(size=len(leak)))
    again = Predictive(model, draws)(jax.random.key(3), heavy)["picture"]
    print("heavy tail" if heavy else "bell curve")
    for name, q in (("leak, kg/h", leak), ("with the plume's own error", honest), ("leak / wind", leak / np.array(draws["wind"]))):
        print(f"  {name:28s}", np.quantile(q, [0.1, 0.5, 0.9]).round(-1))
    patches = lambda p: p.reshape(-1, 10, 4, 12, 4).mean((2, 4)).std((1, 2))      # of 4 x 4 cells
    mean = again.mean(0)
    print(f"  patches left over: real {patches(picture - mean)[0]:.0f}, made up {np.median(patches(again - mean)):.0f}")
```
:::

Here both give nearly the same leak, since this plume only swings and has no clumps. The check still sees it: the leftovers come in patches, more than twice (bell curve) and three times (heavy tail) as strong as the model thinks.

`infer_emission_rate` in plumax does this for measurements along a road or from a tower, and its `noise=StudentTNoise(...)` is the heavy tail of Step 2. Before you reach for that, run the check.

(ftm-posterior-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the walkers find every hill | a second leak, a plume that forks | $\hat{R}$ above 1.05 | start at several fits, as in [20.1](#ftm-fit-plume-step-3) |
| single pixels may be very wrong | the plume has bright clumps | heavy tail, tiny leak | bell curve, and mask the roofs |
| the own error is 20 % | another camera, other weather, short plumes | bars that hold too often or not enough | learn it again for that case |
| the simulation has the right clumps | always a little | nothing, and that's the danger | compare with leaks of a known size |
| there's one leak | a gas field | a leftover that looks like a plume | [20.4](#ftm-two-leaks) |

If you remember one thing: **a sampler tells you all that your model believes, and nothing about whether your model is right.** For that, let it make pictures, and count on leaks that you know.

Next: a whole field of wells. [Which of them leak?](#ftm-two-leaks)

(ftm-posterior-words)=
## Words and symbols

:::{dropdown} Words

- **Posterior**: what you believe after the picture. Here a cloud of 800 answers.
- **Draw**: one of them. A full answer, with leak, wind, direction, place and width.
- **NUTS**: a sampler that uses the slope, and turns back in time [@hoffman2014].
- **$\hat{R}$**: do several walkers agree? 1.00 is good, above 1.05 isn't.
- **Heavy tail**: an error that is mostly small and now and then huge (Student-t).
- **Posterior predictive check**: let the model make data, and compare them with yours.
- **Coverage**: how often a bar holds the truth. It should be what the bar promises.
- **$\tau$**: the plume's own error, as a share of the leak.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-plume-inversion/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-plume-inversion). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes, with their winds and rates, are Carbon Mapper's.
