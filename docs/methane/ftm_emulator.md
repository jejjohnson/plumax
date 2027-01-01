---
title: "24.7 · A footprint while you wait"
subtitle: "Follow the methane · whose?"
short_title: "24.7 A footprint emulator"
description: "Every new wind needs a new run of the particles. Train a network on a few hundred of them, and it gives the footprint in microseconds, here in your browser. And a smoothed interpolation of the same runs? Nearly as good, and nothing to train."
label: "ftm-emulator"
date: "2027-01-01"
keywords: ["methane", "emulator", "surrogate model", "footprint", "neural network", "interpolation"]
---

+++ {"part": "abstract"}

With a wind that turns, one footprint doesn't fit all any more: every hour needs a new run of the particles. So we train a network on some 500 runs, and it gives the footprint for a new wind in microseconds. It runs in your browser below. Its error is 7 %, less than that of the runs that it learned from. Before you get excited: a smoothed interpolation of the same runs is off by 8 %, without any training. And for a wind unlike those it has seen, the network is off by 52 %, without saying so.

+++

(ftm-emulator-problem)=
## The problem

[24.6](#ftm-winds) wanted twenty winds, and ten would be the least. We got away with it, because another wind was the same map, turned. That's over as soon as the wind *changes*. Air that arrives now left its site half an hour ago, in another wind.

Then each hour and each member needs a run of its own. (If the wind also changes from place to place, so does each pixel.) One takes about a second here. A year of hourly pictures with twenty winds is 175,000 runs.

It's the story of every ocean model. Each run is fine, and the ensemble kills you. So you train something cheap on a few hundred runs and ask that.

**How good is a network in place of the particles, and is it better than just interpolating?**

### Running example: a wind that turns

The wind now has three numbers: its speed now, its speed an hour ago, and by how many degrees it turned in between. In the runs that we learn from, it blows with 2 to 7 m/s, and turns by up to 60° in an hour, to either side. An hour ago it was between 0.67 and 1.5 times as strong. The turbulence is the same in all runs, that of 3.5 m/s. We look at one pixel and at the 8 km upwind of it, in cells of 200 m.

(ftm-emulator-idea)=
## The idea

**ELI5: the cook who tasted it before.** You can cook a soup with 3 g of salt, and one with 5, and then you know what 4 tastes like. You don't have to cook it.

The network $g$ with its weights $\theta$ takes the wind $\mathbf{u}$ and gives all the cells of the footprint at once:

$$
\hat{\mathbf{h}}(\mathbf{u}) = s \cdot \text{softplus}\big(g(\mathbf{u}; \theta)\big)
$$

The softplus bends everything that's negative up to zero, since no ground can count less than nothing. $s$ is one number, the mean over all runs and all cells, so that the network only works with numbers around one. The training makes the squared error small, over the runs $\mathbf{h}_n$ with winds $\mathbf{u}_n$:

$$
\min_\theta \sum_n \big\lVert \hat{\mathbf{h}}(\mathbf{u}_n) - \mathbf{h}_n \big\rVert^2
$$

The rival has no training at all. It draws the smoothest surface through all the runs, cell by cell, and reads it off at the new wind. That's a *thin-plate spline*, the thing that you'd use to fill a map between buoys.

But a run with few particles is noisy, just like a buoy. So there's a second rival: a spline that may *miss* the runs a little. How much, we choose on runs that we keep aside. If you know kriging, that's the nugget.

:::{prf:algorithm} Train a footprint
:label: ftm-emulator-alg

**Input:** the particle model, and the range of winds that you need.

1. Draw winds, run the particles for each, and train ([Step 1](#ftm-emulator-step-1)).
2. Compare it with *more careful* runs for winds that it hasn't seen ([Step 2](#ftm-emulator-step-2)).
3. Ask how many runs it takes, and whether an interpolation does as well ([Step 3](#ftm-emulator-step-3)).
4. Test it on the job: does the right site come out? ([Step 4](#ftm-emulator-step-4))
5. Know when it pays, and where it ends ([Step 5](#ftm-emulator-step-5), [Step 6](#ftm-emulator-step-6)).
:::

(ftm-emulator-run)=
## Ask the network

(ftm-emulator-step-1)=
### Step 1: Turn the wind yourself

No picture is stored here. Each time you move a slider, the network runs on your device.

::::{figure}
:label: fig-ftm-emulator-live

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "live",
  "alt": "The footprint of one pixel for a wind that turns. With a turn of 45 degrees in an hour it is a bent cone. Sliders set the turn, the wind now and the wind an hour ago"
}
:::

The pixel is on the left, and the wind blows towards it from the right.
::::

Turn the wind, and the cone bends. Near the pixel it still points along the wind of now. Far away it follows an older wind: at 3 m/s, the edge of the map is about half an hour back. If you look straight upwind for your leak, you look past it.

(ftm-emulator-step-2)=
### Step 2: A wind that it hasn't seen

We kept 24 winds away from it, and ran the particles for those with 3,000 for each height and not 400. That's the judge.

::::{figure}
:label: fig-ftm-emulator-maps

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "The footprint of the wind that turned most among the test winds: by many particles, by the network, by two interpolations, and as if the wind had never turned, which misses the far part completely"
}
:::

The test wind that turned the most. "Less the particles" shows where each one is wrong.
::::

Here the network is off by 8 %, the plain interpolation by 13 %, and the smoothed one by 8 %. Press "the plain interpolation" and look at the far end: it's speckled. It goes exactly through all runs, so it also copies their noise.

And "as if it never turned"? That's the footprint of [24.1](#ftm-footprint), with the right wind of now. Over all 24 winds it's off by 53 %. So the turn matters a lot more than the choice between network and interpolation.

(ftm-emulator-worth)=
## Is it worth it?

(ftm-emulator-step-3)=
### Step 3: How many runs?

::::{figure}
:label: fig-ftm-emulator-runs

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "runs",
  "alt": "The error over the number of runs, 40, 160 and 640. Network 17, 10 and 7 percent. Plain interpolation 18, 13 and 12. Smoothed interpolation 18, 11 and 8. One cheap run is off by 13 percent, and the judge against itself by 7"
}
:::

The middle of 24 winds. `plumax` puts a tenth of the runs aside for a last test, so "640" means 576. The network learns from 512 and stops by the other 64. The interpolations use all 576.
::::

The blue dashed line is one run of the kind that they all learn from: 13 %. With 640 runs, the network is *better than its teachers*. Is that magic? No. Each run has its own random kicks, and the network can't follow them all, so it averages them away. The plain interpolation can't do that. It follows each run, and ends where a single run does, at 12 %.

Let the interpolation miss its runs a little, and it's at 8 %. So about three quarters of what the network gained, a bit of smoothing gives you too. It's still ahead, in 20 of 24 winds, but by one or two points.

And the black line? That's two *careful* runs against each other: 7 %. So a good part of each error here is the judge's own noise, and the network is closer to the truth than its 7 % says. The comparison is still fair, since all have the same judge.

(ftm-emulator-step-4)=
### Step 4: Does the right site come out?

An error of some percent in a map, what does it do to the answer? We made 200 pictures with the careful footprints, noise included, and ran the linear inversion of [24.2](#ftm-which-step-1) with each of them. Here the wind is right and the plumes are smooth, so that only the footprint can be wrong.

::::{figure}
:label: fig-ftm-emulator-sites

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "sites",
  "alt": "How often the right site is named in 200 pictures. With the particles themselves, the network and both interpolations 94 percent, and as if the wind never turned 93"
}
:::

How often the largest rate is at the right site.
::::

They all get 94 %. And the one that *forgets the turn* gets 93 %, with a footprint that's off by 53 %. I didn't expect that. My guess is that the gas close to the leak decides, where the plume hasn't bent much yet. We didn't test it.

So for the question "who did it?", an error of 7 % or 12 % in the footprint is nothing. The wrong wind of [24.6](#ftm-winds) and the torn plumes of [24.2](#ftm-which) cost far more.

(ftm-emulator-step-5)=
### Step 5: When does it pay?

::::{figure}
:label: fig-ftm-emulator-time

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "time",
  "alt": "The time over the number of footprints that you need. The particles grow in a straight line. The network needs its runs and its training first, and then nearly nothing"
}
:::

On one core, with the runs to learn from and the training included.
::::

One footprint takes the particles 1 s, and the network 8 µs, if you ask for a thousand at once. That's 150,000 times faster, and it's the number that you'd read in a paper. But the runs had to come from somewhere: eleven minutes, and the training another few seconds. So it pays from about 600 footprints on. For one picture with twenty winds, just run the particles. For a year of pictures, with 175,000 runs, it's eleven minutes against more than two days.

The smoothed interpolation needs the same runs, and takes 37 µs for each footprint. That's fast enough for anything here.

(ftm-emulator-step-6)=
### Step 6: Where it ends

Pull the slider in [Step 1](#ftm-emulator-step-1) to a turn of 100°. A nice, smooth map, isn't it? We never showed it such a wind.

::::{figure}
:label: fig-ftm-emulator-far

:::{anywidget} figures/emulator.mjs
:css: figures/start.css

{
  "figure": "far",
  "alt": "The middle error of 24 winds. The network 7 percent for winds like those it saw and 52 for a turn of 100 degrees, the plain interpolation 12 and 42, the smoothed one 8 and 39"
}
:::

The same 24 winds, but with a turn of 100° in an hour.
::::

Now the network is off by 52 %, and the interpolations by 42 and 39 %. None of them says a word about it. The maps look as smooth as before. So write down the range of your runs, and check each new wind against it.

(ftm-emulator-code)=
## The code

`plumax.lagrangian` has all the parts. `FootprintSimulator` is the particle model as a function of the wind, `footprint_dataset` runs and stores the cases, and `train_footprint_emulator` does the rest. To keep it short, this one has a steady wind with two numbers, and a sensor on the ground.

:::{dropdown} Simulate, train, and compare
```python
import tempfile, time
import jax
import jax.numpy as jnp
import numpy as np
from plumax.lagrangian import (FootprintSimulator, HannaTurbulence, emulated_footprint, emulator_relative_error,
                               footprint_dataset, init_footprint_emulator, train_footprint_emulator)
from scipy.interpolate import RBFInterpolator
from tracerax.velocity import uniform

air = HannaTurbulence(u_star=0.25, pbl_height=1000.0, obukhov_length=-40.0, w_star=1.0)
sensor = jnp.array([[0.0, 0.0, 10.0]])                         # on the ground, to keep this short
simulator = FootprintSimulator(
    wind_from_context=lambda u: uniform([-u[0], u[1], 0.0]),   # the context: wind along, wind across
    receptors=sensor, turbulence=air, domain_x=(0.0, 3000.0, 15), domain_y=(-1500.0, 1500.0, 15),
    n_particles=2000, t_back=1200.0, dt=5.0, pbl_height=1000.0, pbl_fraction=0.05,
)
LOW, HIGH = jnp.array([2.0, -1.5]), jnp.array([6.0, 1.5])      # m/s: the winds that we learn from
draw = lambda key: jax.random.uniform(key, (2,), minval=LOW, maxval=HIGH)

with tempfile.TemporaryDirectory() as folder:
    data = {s: footprint_dataset(simulator, draw, n_cases=200, cache_dir=folder, split=s) for s in ("train", "val", "test")}
    network = init_footprint_emulator(data["train"], sensor, width=32, depth=2, key=jax.random.key(0))
    network = train_footprint_emulator(network, data["train"], sensor, val_dataset=data["val"], max_steps=1500,
                                       learning_rate=3e-3)
    winds, maps = (np.stack(v) for v in zip(*data["train"], strict=True))
    new, truth = (np.stack(v) for v in zip(*data["test"], strict=True))

ours = jax.vmap(emulated_footprint, in_axes=(None, 0, None))(network, jnp.asarray(new), sensor)
plain = RBFInterpolator(winds, maps.reshape(len(winds), -1))(new).reshape(truth.shape)
other = np.stack([simulator.step(u + np.float32(1e-5), simulator.dt) for u in new])    # the same winds, other particles
for words, made in {"network": ours, "interpolation": plain, "particles again": other}.items():
    print(f"{words}: off by {float(emulator_relative_error(made, truth)):.1%}")

quick = jax.jit(lambda u: emulated_footprint(network, u, sensor))
quick(jnp.asarray(new[0]))
begun = time.time(); [quick(jnp.asarray(u)).block_until_ready() for u in new]; fast = (time.time() - begun) / len(new)
begun = time.time(); [np.asarray(simulator.step(u, simulator.dt)) for u in new]; slow = (time.time() - begun) / len(new)
print(f"one footprint: particles {slow * 1e3:.0f} ms, network {fast * 1e3:.2f} ms")
```
:::

This small network is off by 14.4 %, and the plain interpolation by 4.0 %. Running the particles again, with other random kicks, also gives 4.0 %. Here the wind has only two numbers and the runs are cleaner, and the interpolation wins easily. So try it first.

One footprint takes the particles about 100 ms here, and the network less than 1 ms.

(ftm-emulator-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| three numbers hold the wind | real weather, with height and place | a footprint for a wind that wasn't there | more numbers, more runs, and then a network is worth it |
| new winds are like the old ones | a front, a storm | a smooth, wrong map | check the range before you ask |
| the runs are good | few particles | a plain interpolation copies the noise | smooth it, and judge with more particles |
| the air is the same each day | night, winter | a mixed layer of the wrong depth | the depth and the turbulence are inputs too |

If you remember one thing: **before you train a network, try to interpolate, and let it smooth.** If that's good enough, you're done. And whichever you take, it knows nothing outside of its runs.

That's the chapter. We have a footprint for each pixel, a chance for each site and for nobody, rates that can't be negative, winds that are wrong, and a fast copy of all the particles. What we can't say is how many leaks we *didn't* see. That's the next part: [25](#ftm-part-9).

(ftm-emulator-words)=
## Words and symbols

:::{dropdown} Words

- **Emulator**: a cheap function that gives nearly the same answer as an expensive model.
- **$\mathbf{u}$**: the wind, as a few numbers: the speed now, the speed an hour ago and the turn.
- **$\mathbf{h}_n$, $\hat{\mathbf{h}}$**: the footprint of run $n$, one number for each cell of ground, and what the network says.
- **$g$, $\theta$**: the network and its weights.
- **$s$**: the mean of all runs and cells, one number.
- **Softplus**: $\ln(1 + e^x)$, a bend that keeps everything above zero.
- **Thin-plate spline**: the smoothest surface that goes through all given points. The smoothed one may miss them a little.
- **Error**: the square root of the sum of all squared differences, over that of the footprint itself.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
