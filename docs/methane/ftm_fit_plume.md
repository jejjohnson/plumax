---
title: "20.1 · A plume that predicts the picture"
subtitle: "Follow the methane · how much?"
short_title: "20.1 Predict the picture"
description: "A chain of puffs that draws the picture we should see for a given leak. Move its direction, width and size until the drawing matches: by hand, by computer, from good and bad starting points, and on 400 simulated leaks."
label: "ftm-fit-plume"
date: "2027-01-01"
keywords: ["methane", "plume inversion", "likelihood", "least squares", "starting points", "Gaussian puffs"]
---

+++ {"part": "abstract"}

Turn the question around. Don't measure the picture, *draw* it: take a leak, let a chain of puffs carry its gas downwind, and compute what the satellite would see. Then change the leak until the drawing matches. The fit needs no length, uses a mask only to find a start, and it gives you the direction, the width and the place of the leak as well. But it has to start with its plume pointing roughly the right way, or it gets stuck on a patch of ground. And for the size of the leak it's *not* better than [chapter 19](#ftm-ch19): 8 of 10 simulated leaks come out between 0.82 and 1.26 times the truth, against 0.81 and 1.28 with a mask. Worse, it's sure of itself. It claims 5 % and is off by 22 %.

+++

(ftm-fit-plume-problem)=
## The problem

In [chapter 19](#ftm-ch19) we went from a picture to a leak in small steps. Draw a mask, add up the gas, measure a length, multiply by a wind. Each step threw something away. The pixels outside the mask, for example, are information too: they say where the gas is *not*.

You know this from the sea. To size an eddy in a map of sea level, you can draw the outermost closed contour and measure what's inside. Or you take a Gaussian bump, and move and stretch it until it lies on the map. The second way uses every pixel, and it gives you the centre, the radius and the height in one go.

**Can we do that with a plume: draw the picture that a leak should make, and change the leak until the drawing fits?**

### Running example: a compressor station

It's the same picture as in [19.1](#ftm-mask-cost). A simulated leak of 1,500 kg/h in a wind of 3 m/s, its gas torn by eddies, on top of a real piece of the Syrian desert. Nobody tells the fit about the 1,500. Later we do the same with 400 simulated leaks.

(ftm-fit-plume-idea)=
## The idea

**ELI5: footprints on a beach.** You could measure each footprint with a ruler. Or you could imagine a person, draw the footprints that they would leave, and change the person until your drawing matches the beach. The second way even uses the places *without* footprints.

Some words first. $\mathbf{y}$ is the picture as one long list of numbers, one for each cell. $\boldsymbol{\theta}$ is what we don't know: the size of the leak, the direction, the place, the width. And $\mathbf{h}(\boldsymbol{\theta})$ is the picture that we *should* see if $\boldsymbol{\theta}$ were true. That's the drawing.

:::{prf:algorithm} Fit the plume to the picture
:label: ftm-fit-plume-alg

**Input:** a map of gas $\mathbf{y}$, the place of the leak and the direction of the wind (both roughly), and how noisy the ground is.

1. Draw: compute $\mathbf{h}(\boldsymbol{\theta})$ from a chain of puffs ([Step 1](#ftm-fit-plume-step-1)).
2. Compare: how far is the drawing from the picture, in units of the noise ([Step 2](#ftm-fit-plume-step-2))?
3. Improve $\boldsymbol{\theta}$ until it gets no better, from several starts ([Step 3](#ftm-fit-plume-step-3)).
4. Look at what is left. Is it just ground ([Step 4](#ftm-fit-plume-step-4))?
5. Multiply by the wind, and check the whole thing on leaks that you know ([Step 5](#ftm-fit-plume-step-5)).
:::

(ftm-fit-plume-draw)=
## Draw and compare

(ftm-fit-plume-step-1)=
### Step 1: A leak draws a picture

The leak lets go of a puff of gas every now and then. The wind carries it away, and it spreads. Seen from above, all the puffs together are the plume:

$$
\Omega(\mathbf{x}) = \sum_{k=1}^{110} \frac{Q}{U}\, \Delta \; \mathcal{N}(\mathbf{x};\, \mathbf{x}_k,\, w_k^2)
$$

Read it piece by piece. $Q/U$ is the leak over the wind, and that's kg of gas in each metre of way. Our puffs sit $\Delta = 75$ m apart, so each holds $Q/U$ times 75 m. $\mathcal{N}$ spreads that over a round bump with its middle at $\mathbf{x}_k$ and the width $w_k$. Puffs further out are wider: $w_k^2 = 25^2 + w^2 \, (x_k / 1\,\text{km})^{2b}$, where 25 m is the size of a new puff.

That leaves six numbers to find: $Q/U$, the direction, the place of the leak (two numbers), the width $w$ at 1 km, and how fast it grows, $b$. Then the gas goes through the curve of [13.4](#ftm-two-passes), which says what the filter reads of it, and we have a picture in ppm m.

Try it. Turn the plume until it lies on the gas.

::::{figure}
:label: fig-ftm-fit-plume-hand

:::{anywidget} figures/fit_plume.mjs
:css: figures/start.css

{
  "figure": "hand",
  "alt": "Three maps below each other: the picture with a ragged plume, the smooth plume that the sliders predict, and what is left. By hand one reaches a typical error of about 280 ppm m, and the computer 274"
}
:::

The three maps are the picture, the drawing, and the picture minus the drawing. The leak is for a wind of 3 m/s.
::::

Three things to notice. If the direction is wrong, you see two plumes in the last map: an orange one that you missed and a blue one that isn't there. If the leak is too small, orange is left everywhere. And even the best plume leaves clumps, because ours is smooth and the real one is torn.

(ftm-fit-plume-step-2)=
### Step 2: How far off is the drawing?

We need one number for "how well does it fit". The usual one: take the difference in each cell, divide by how large an error we'd *expect* there, square it, and add up.

$$
J(\boldsymbol{\theta}) = \sum_j \frac{\left( y_j - h_j(\boldsymbol{\theta}) \right)^2}{s_j^2 + \sigma^2}
$$

It's the same sum as in the full retrieval of [15.1](#ftm-optimal-estimation), where the spectrum was the data. Here the picture is. We also add a gentle pull towards sensible plumes: a direction within 20° or so of the wind, a width between 30 and 200 m. And a term that grows with $\sigma$, or else the fit would call everything an error.

The work is in the bottom of that fraction. We expect two kinds of error:

- **The ground**, $s_j$. Even clean desert doesn't read zero. And it's off in *patches*, not pixel by pixel, as you saw in [19.2](#ftm-mass-enhancement). So we cut the map into waves, long ones and short ones, and give each wave the noise that it has in clean desert. That's the trick you'd use with along-track altimetry, where you judge the error by wavelength. So $j$ counts waves here, not pixels.
- **The plume itself**, $\sigma$. The real plume is torn and ours isn't. That's an error of the *drawing*, and it's there even with a perfect camera. We don't know it beforehand, so the fit finds it along the way: the $\sigma$ that makes the leftover most likely.

Here $\sigma$ comes out at 108 ppm m for a cell of 3 × 3 pixels, more than the 87 of the ground. So the drawing is a bigger problem than the ground.

(ftm-fit-plume-fit)=
## Fit

(ftm-fit-plume-step-3)=
### Step 3: Where do you start?

The computer does what you did with the sliders. It looks which way is downhill, takes a step, and looks again (that's Levenberg and Marquardt's method, and JAX delivers the slopes). A few steps and it's there.

Unless it starts in the wrong valley.

::::{figure}
:label: fig-ftm-fit-plume-starts

:::{anywidget} figures/fit_plume.mjs
:css: figures/start.css

{
  "figure": "starts",
  "alt": "The picture with a short line for the direction in which the fit starts and a long one for where it ends. Starting at minus 90 degrees it ends at minus 52 degrees with 97 kg/h, far from the plume"
}
:::

Move the slider. The short line is the start, the long one is the end.
::::

Start anywhere from −30° to 165° and you end on the plume. Start at −45° or further left, and you end at 97 kg/h and a direction of −52°. Why? Far from the gas the picture gives no slope. If the drawn plume doesn't touch the real one, moving it a little changes nothing. The only thing that still turns it is our belief that it points roughly downwind. From one side it gets there. From the other it's caught on a patch of desert that reads a little high, and there it stays. That one side is better is luck, and you can't build on it.

Look closer and there's a second trap: most good starts end at 1,940 kg/h, some at 2,040. They're two end points right next to each other, and the rarer one even fits a bit better. Our fits below miss it. That's 5 % in the leak, more than the 3 % that the fit will claim.

So do two things. Start near the truth: the mask of [19.1](#ftm-mask-cost) gives a direction, and its mass over its length a first $Q/U$. Then run five fits, from directions up to 20° to each side, and keep the best. Here the first guess was 1,400 kg/h, and the best fit 1,940.

Hm. The true leak is 1,500.

(ftm-fit-plume-step-4)=
### Step 4: Look at what is left

Before you blame the fit, look at the leftover. The real plume swings left and right, and ours goes straight. So let's give it bends: ten more numbers, each the slope of a piece of the way, seven of them inside the picture.

::::{figure}
:label: fig-ftm-fit-plume-bends

:::{anywidget} figures/fit_plume.mjs
:css: figures/start.css

{
  "figure": "bends",
  "alt": "The straight plume leaves a typical error of 274 ppm m and says 1,940 kg/h. The plume with bends follows the gas, leaves 252 and says 1,760"
}
:::

Three maps again, for the straight plume and for one with bends. The black line is the middle of the drawn plume.
::::

Much nicer. The drawing follows the gas, and a typical pixel is off by 252 ppm m and not by 274. (Clean ground alone gives 199.) The leak comes out at 1,760 kg/h. That's closer to 1,500, but still 17 % too high.

And now the part that should worry you. Each fit also tells us how sure it is, from how steep the valley is. The straight one says: known to 3 %. The one with bends says 3 % too. They're off by 29 and 17 %.

One reason is easy to see in the last map. We let $\sigma$ jump from cell to cell, but the clumps are many cells wide. So the fit believes that it has far more independent cells than there are. We come back to that in [20.4](#ftm-two-leaks-step-4).

And there's a second warning sign. Both fits push the growth of the width to 0.99 or more, and we don't allow more than 1. The torn plume would like to spread faster than our drawing can.

(ftm-fit-plume-step-5)=
### Step 5: Check it on leaks that you know

One picture proves nothing. So we take the 400 simulated leaks of [19.4](#ftm-effective-wind), from 500 to 8,000 kg/h, each with its own wind and eddies.

First we need a wind. The fit only gives $Q/U$, and which $U$ is that? Not the wind at 10 m, since gas flies higher up too. We do what chapter 19 did, and fit a straight line on half of the plumes. For the straight plume, $U = 0.98\, U_{10} + 0.14$. Almost the wind at 10 m. Then we test on the other 200.

::::{figure}
:label: fig-ftm-fit-plume-scores

:::{anywidget} figures/fit_plume.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "Estimated leak over the true one on 200 plumes. Mass over the longest way: 0.96, 8 of 10 between 0.81 and 1.28. Straight plume: 0.97, between 0.82 and 1.26. Plume with bends: 0.97, between 0.81 and 1.17"
}
:::

The dot is the middle, and 8 of 10 answers lie in the bar. Small leaks are those under 1,000 kg/h, large ones those above 4,000.
::::

That's a bit of a let-down, isn't it? All that work, and the leak is as uncertain as before:

| | middle | 8 of 10 lie between | scatter |
|---|---|---|---|
| mass in a mask over the longest way | 0.96 | 0.81 and 1.28 | 20 % |
| straight plume | 0.97 | 0.82 and 1.26 | 22 % |
| plume with bends | 0.97 | 0.81 and 1.17 | 21 % |

Two small gains. For leaks above 4,000 kg/h the mask reads 13 % low, the straight plume 7 % and the one with bends 4 %. And bends help the typical plume. But some of those fits go astray, so the scatter stays where it was.

Why isn't it better? Probably because of what you see at the station. A smooth plume holds the same gas in each metre of way, and a torn one doesn't. Here gas has piled up in the first kilometre, and the fit matches that part, because it's the brightest. Then it draws the same amount all the way out, where the real plume has less. In the end the straight drawing holds 47 % more gas than the picture, and the one with bends 32 %. Smooth puffs can't pile up and can't thin out, so the error is in the *shape*.

So what have we won? You get a direction, a place and a width, and a drawing that you can hold against the picture. The mask no longer decides which gas counts. We only use it to find a good start. And with the drawing we can ask questions that a mask can't answer, like "could there be *two* leaks?". That's what the rest of the chapter does.

(ftm-fit-plume-code)=
## The code

plumax has the smooth plume (`ColumnPlume`, a closed form and not a chain of puffs) and a fit from several starts. This block makes a picture, and then forgets what it put in.

:::{dropdown} Fit a plume from five starts
```python
import jax
import jax.numpy as jnp
import plumax.coupled as cpl
from plumax.gauss_plume import ColumnPlume, ColumnPlumeSource, PlumeGeometry

jax.config.update("jax_enable_x64", True)
SIZE, UNIT, NOISE, WIND = 39.2, 6.6e-7, 1.3e-4, 3.0       # m, kg m-2 in 1 ppm m, kg m-2, m/s

# the middle of each pixel, in m from where we think the leak is
x, y = jnp.meshgrid((jnp.arange(150) - 8) * SIZE, (jnp.arange(70) - 30) * SIZE)
pixels = jnp.stack([x.ravel(), y.ravel()], -1)
plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0, pixel_size=SIZE)
start = PlumeGeometry(location=jnp.zeros(2), direction=0.0, reference_width=80.0, width_exponent=0.75)
camera = cpl.Instrument("camera", pixels, retrieval_variance=NOISE**2)

# a picture: 1,500 kg/h, a little off the place and the direction that we expect
truth = PlumeGeometry(location=jnp.array([10.0, 30.0]), direction=0.15, reference_width=60.0, width_exponent=0.9)
clean = 1500 / 3600 / WIND * plume(pixels, truth)
picture = clean + NOISE * jax.random.normal(jax.random.key(0), clean.shape)

prior = cpl.CoupledPrior.from_std(
    mean={"log_line_density": jnp.log(0.15), "location": jnp.zeros(2), "direction": 0.0,
          "log_reference_width": jnp.log(80.0), "width_exponent": 0.75},
    std={"log_line_density": 1.5, "location": 50.0, "direction": 2.0,
         "log_reference_width": 0.5, "width_exponent": 0.15},
)
problem = cpl.CoupledProblem(
    forward=cpl.build_coupled_forward(ColumnPlumeSource(plume=plume, geometry=start), [camera]),
    prior=prior,
    observations={"camera": picture},
)
turns = jnp.radians(jnp.array([-170.0, -110.0, -50.0, 10.0, 70.0]))
found = cpl.solve_coupled_multistart(problem, {"direction": turns})
for turn, cost, one in zip(turns, found.costs, found.map_estimates, strict=True):
    rate = jnp.exp(one["log_line_density"]) * WIND * 3600
    print(f"start {jnp.degrees(turn):4.0f}°: ends at {jnp.degrees(one['direction']):4.0f}°, {rate:6.0f} kg/h, cost {cost:.0f}")
print("best:", round(float(jnp.exp(found.best.map_estimate["log_line_density"]) * WIND * 3600)), "kg/h")
```
:::

Four starts find the plume and one ends somewhere else, with a cost that is clearly higher. Always compare the costs.

For a few receptors on the ground instead of a picture, there are [the plume notebook](../notebooks/gauss_plume/02_plume_emission_rate_estimation.ipynb) and [the puff notebook](../notebooks/gauss_puff/02_puff_emission_rate_estimation.ipynb), with `infer_emission_rate`.

(ftm-fit-plume-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know roughly where the leak is | a big field with many wells | a fit that slides along the plume | try each well, and compare the costs |
| the start points the right way | a faint plume, no mask | a tiny leak in an odd direction | many starts, all around |
| one leak | two wells in line | a clump in the leftover that won't go away | [20.4](#ftm-two-leaks) |
| a steady leak | a valve that opens and closes | a plume with a gap near the leak | [chapter 21](#ftm-ch21) |
| the bar of the fit is the error | nearly always | 3 % claimed, 20 % off | [20.3](#ftm-posterior) |

If you remember one thing: **draw the picture that your leak would make, and look at what's left.** But don't believe the fit's own error bar.

One thing we skipped. We fitted $Q/U$ and then multiplied by a wind that we knew. What if we don't know it? Could the picture tell us? That's [20.2](#ftm-rate-or-wind).

(ftm-fit-plume-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{y}$**: the picture, as one list of numbers.
- **$\boldsymbol{\theta}$**: what we don't know: the leak over the wind, the direction, the place, the width and its growth.
- **$\mathbf{h}(\boldsymbol{\theta})$**: the picture that these numbers predict. The drawing.
- **Puff**: a round bump of gas that flies with the wind and spreads.
- **Cost $J$**: how far the drawing is from the picture, in units of the expected error.
- **Likelihood**: the same thing, turned around: how likely is this picture if $\boldsymbol{\theta}$ is true?
- **Start**: the $\boldsymbol{\theta}$ where the search begins.
- **Leftover**: the picture minus the drawing.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-plume-inversion/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-plume-inversion). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. Fitting a plume to a satellite's picture is a common way to size a leak; the ways of [chapter 19](#ftm-ch19) are described in @varon2018.
