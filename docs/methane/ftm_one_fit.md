---
title: "21.1 · The plume inside the light model"
subtitle: "Follow the methane · how much?"
short_title: "21.1 Plume in the light"
description: "Skip the map of gas. Put a plume into the light model and change the leak until the light fits. What that changes for small and for large leaks, and what the leftover light says about our mistakes."
label: "ftm-one-fit"
date: "2027-01-01"
keywords: ["methane", "end-to-end inversion", "radiance", "saturation", "residuals", "one-step inversion"]
---

+++ {"part": "abstract"}

Until now we went in two steps: the light became a map of gas, and the map became a leak. Here we do it in one. A plume goes into the light model, out comes the light that the satellite should have seen, and we change the leak until it matches. Is that better? For small leaks, no. Below 2,000 kg/h both ways give the same answer, and there's a good reason for it. For large leaks it is: above 8,000 kg/h the map reads 0.82 times the truth and the light 0.93. The other thing you win is a second opinion. What's left of the light after the fit has a *colour*, and some of our mistakes show up in it. Not all of them, though.

+++

(ftm-one-fit-problem)=
## The problem

From the light to the leak we have a long chain by now. The matched filter of [chapter 12](#ftm-ch12) turns a spectrum into one number for each pixel, the gas. That's the map. Then [chapter 20](#ftm-ch20) fits a plume to the map. Each step takes what the last one says for granted. But the map isn't data. Somebody *made* it, with assumptions of its own.

If you work with satellites over the ocean, you've met this. You can assimilate a map of sea surface temperature that somebody retrieved, with their assumptions about the air baked in. Or you put the brightness temperatures themselves into your model, and let the ocean and the air explain them together. Weather centres moved from the first to the second in the 1990s, and it was worth it.

**What do we win if the plume has to explain the light, and not the map?**

### Running example: the Syrian desert

We take the desert scene of [chapter 12](#ftm-ch12), seen by Tanager-1, with real light in 56 channels between 2,112 and 2,385 nm. First we let a smooth leak of 10,000 kg/h shine through it, in a wind of 3 m/s. Then 96 torn plumes from 500 to 30,000 kg/h. And at the end four real ones. The simulated gas takes its light away with the same light model that we fit with, so in the first steps our model is *right*. In [Step 5](#ftm-one-fit-step-5) we break that on purpose.

(ftm-one-fit-idea)=
## The idea

**ELI5: whispers.** In the game of whispers, each child passes a message on, and each one changes it a little. At the end nobody knows who got it wrong. So don't ask the last child only. Ask the first one directly.

$\mathbf{h}(\boldsymbol{\theta})$ is the plume model of [20.1](#ftm-fit-plume): a leak, a direction, a width go in, and the gas above each spot comes out. $\mathbf{F}$ is the light model of [chapter 9](#ftm-ch9): gas goes in, and light comes out. Put one into the other:

$$
\mathbf{y} = \mathbf{F}(\mathbf{h}(\boldsymbol{\theta})) + \boldsymbol{\varepsilon}
$$

$\mathbf{y}$ is the logarithm of the light in each pixel and channel, less that of the clean ground. Nobody has turned it into gas yet. And $\boldsymbol{\varepsilon}$ is everything that the ground does to it. There's no map in there.

:::{prf:algorithm} Fit the leak to the light
:label: ftm-one-fit-alg

**Input:** the light of each pixel in many channels, what the ground looks like without gas, and a light model.

1. Draw a plume, and compute the gas in each part of each pixel ([Step 1](#ftm-one-fit-step-1)).
2. Send the light through it, and average it over the pixel ([Step 2](#ftm-one-fit-step-2)).
3. Compare with the measured light, in units of what the ground does ([Step 3](#ftm-one-fit-step-3)).
4. Change the plume until it fits, and check on leaks that you know ([Step 4](#ftm-one-fit-step-4)).
5. Look at the colours of what is left ([Step 5](#ftm-one-fit-step-5)).
:::

(ftm-one-fit-light)=
## From a leak to light

(ftm-one-fit-step-1)=
### Step 1: Three ideas of one pixel

Look at a single pixel in the plume. How much light is missing in it? There are three ways to say that, from crude to careful:

- **A straight line.** Twice the gas takes twice the light. That's what you get if you take the map of a matched filter at its word. ([20.1](#ftm-fit-plume) bent the plume's gas with a curve before it compared it with the map, and that repairs part of it.)
- **A curve.** The first bit of gas takes the most light, and the next bit finds less left to take ([8.2](#ftm-where-it-bends)). We put the *mean* gas of the pixel through that curve.
- **Inside the pixel.** A pixel is 39 m wide, and near the leak the plume is narrower than that. So a part of the pixel sees a lot of gas and the rest none. We cut it into 3 × 3 parts, send light through each, and average the *light*.

::::{figure}
:label: fig-ftm-one-fit-pixel

:::{anywidget} figures/one_fit.mjs
:css: figures/start.css

{
  "figure": "pixel",
  "alt": "The light that is missing in one pixel, by wavelength, as measured and for three models fitted to the whole picture. 150 m from the leak, a quarter of the light at 2,370 nm is missing, and the straight line predicts more than that"
}
:::

Press the distances. Each line is a fit to the whole picture, seen in this one pixel.
::::

Close to the leak, at 150 m, 25 % of the light at 2,370 nm is missing. The straight line wants 27 %, and the other two 24 %. Further out all three agree, and beside the plume the models say zero and the ground 0.6 %. (We moved each measured line up or down a bit, so that it agrees with the fit at the short wavelengths, where methane takes little.)

(ftm-one-fit-step-2)=
### Step 2: When does the straight line break?

So the straight line is wrong close to the leak. How much does that matter for the *rate*? Let's take the ground away for a moment and only look at the models: a smooth plume of known shape, seen without any noise.

::::{figure}
:label: fig-ftm-one-fit-handovers

:::{anywidget} figures/one_fit.mjs
:css: figures/start.css

{
  "figure": "handovers",
  "alt": "The leak that comes out over the true one, for leaks from 300 to 100,000 kilograms per hour. The straight line reads 0.95 at 10,000 and 0.74 at 100,000. The curve with the mean gas of a pixel stays above 0.99"
}
:::

Three ways, three sizes of a pixel. Nothing is random here.
::::

At 1,000 kg/h the straight line reads 0.5 % too little. At 10,000 kg/h 5 %, and at 100,000 kg/h 26 %. So a straight line fails you at a blowout, and not at a leaky valve.

And the inside of the pixel? You might expect more from it. Using the mean gas costs less than 1 % in pixels of 40 m, and 2 % in pixels of 60 m, and only for the largest leak. Our smooth plume is simply too wide for it to matter. We'll check that again on torn gas.

(ftm-one-fit-compare)=
## Fit the light

(ftm-one-fit-step-3)=
### Step 3: Compare with what the ground does

We need to say how bad a mismatch is. Clean desert isn't the same colour everywhere, and if one channel is a bit dark, its neighbours usually are too. So we collect the spectra of clean ground, take their covariance $\mathbf{S}$, and measure every mismatch in those units:

$$
J(\boldsymbol{\theta}) = \sum_{\text{pixels}} \left\Vert \mathbf{y} - \mathbf{F}(\mathbf{h}(\boldsymbol{\theta})) \right\Vert^2_{\mathbf{S}^{-1}}
$$

That's the same $\mathbf{S}$ that the matched filter uses in [12.3](#ftm-covariance). We need it here just as much. The plume's own tornness goes in as well: a pixel may hold more or less gas than the smooth drawing says, and the fit finds out how much, like the $\sigma$ of [20.1](#ftm-fit-plume-step-2).

::::{figure}
:label: fig-ftm-one-fit-maps

:::{anywidget} figures/one_fit.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Three maps at 2,370 nm: the light that is missing in the scene, the light that the fitted plume takes away, and what is left, which is only ground"
}
:::

One channel of the 56. We never make a map of gas, so this is a map of *missing light*.
::::

The straight line says 9,590 kg/h, the curve 9,970, and the light averaged inside the pixel 10,000. The truth is 10,000. It works, and the differences are the ones that Step 2 promised.

(ftm-one-fit-step-4)=
### Step 4: On torn plumes, large and small

Now 96 torn plumes, each on its own piece of desert and each fitted in all three ways. To get from gas per metre to a leak we multiply by the wind at 10 m, which we know here.

::::{figure}
:label: fig-ftm-one-fit-scores

:::{anywidget} figures/one_fit.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "The leak over the true one on 96 torn plumes, by size. Below 2,000 kilograms per hour all three ways read 0.92. Above 8,000 the straight line reads lowest, the curve more, and the light averaged inside the pixel comes closest"
}
:::

The dot is the middle, and 8 of 10 plumes lie in the bar.
::::

| leak, kg/h | straight line | curve | inside the pixel |
|---|---|---|---|
| under 2,000 (32 plumes) | 0.92 | 0.92 | 0.92 |
| 2,000 to 8,000 (30) | 0.93 | 0.94 | 0.95 |
| over 8,000 (34) | 0.82 | 0.92 | 0.93 |

For small leaks: no difference at all. That may surprise you, but it has to be like that. As long as the gas is thin, the light changes in a straight line, and then the matched filter squeezes *everything* that a spectrum knows about methane into its one number. Nothing is lost on the way to the map. Statisticians call such a number sufficient. So for the typical leak, the two steps of the last chapters were fine.

For large leaks the map loses 11 points, because torn gas piles up, and thick gas hides behind itself. This map knows nothing of that. The curve gets nearly all of that back. The inside of the pixel adds only 1 point more, so at 39 m you could leave it out, even for torn gas.

But look at the scatter in the figure: with the light, 8 of 10 of the large leaks still lie between 0.81 and 1.03. And no way reads 1.00. That's the torn shape again, and the wind, and no light model can help with those.

(ftm-one-fit-left)=
## What the leftovers say

(ftm-one-fit-step-5)=
### Step 5: The colour of a mistake

Now the best part. A fit to a map leaves one number in each pixel. A fit to the light leaves 56. So let's plant some mistakes, one at a time, and look at what's left over.

::::{figure}
:label: fig-ftm-one-fit-blame

:::{anywidget} figures/one_fit.mjs
:css: figures/start.css

{
  "figure": "blame",
  "alt": "The mean leftover in the plume by wavelength for four cases. Nothing wrong: zero. A torn plume: a leftover with the shape of methane. Wavelengths off by 0.5 nm: sharp wiggles at the edges of methane's lines. Line strength off by 10 percent: again zero"
}
:::

Each time we fit as if nothing were wrong.
::::

- **Nothing wrong.** The leftover is flat.
- **A torn plume.** What's left looks like *methane*. Of course: there's gas that the smooth drawing doesn't have. So that's a mistake of the plume, and the light model is fine.
- **The wavelengths are off by half a nanometre.** A very different picture, with sharp wiggles up and down. Methane can't do that. So it's the instrument. And the leak only moves by 2 %.
- **The line list is wrong**, and methane takes 10 % more light than we think. The leftover is flat. And the leak is off by 10 %.

Read the last one again. The worst mistake for the rate is the one that leaves *no trace*. If every line is stronger by the same factor, more gas does almost exactly the same thing. So the fit takes more gas, and is perfectly happy.

So a clean leftover means that nothing is wrong *that could show*. What is hidden behind the gas itself stays hidden: the strength of the lines, and the wind. You find those with a leak that somebody has measured on the ground.

(ftm-one-fit-real)=
### Four real leaks

At last the plumes that are really in this scene. We take the four that stand alone, and use the wind that Carbon Mapper used for them.

| plume | map, kg/h | light, kg/h | published, kg/h |
|---|---|---|---|
| A | 432 | 433 | 446 ± 86 |
| B | 833 | 838 | 947 ± 170 |
| D | 2,201 | 2,262 | 3,189 ± 390 |
| G | 678 | 678 | 595 ± 78 |

Map and light agree within 3 %, as they should for leaks of this size. Against the published rates we're close for three of them, and almost a third lower for D. We can't say who's right. Nobody weighed that gas. Our fitted plumes point where that wind blows, within 15° for A, B and D, and 28° off for G. In a light wind, a weather model can easily be that far off at one spot in a desert. (Careful: the rows of this picture are turned by 12°, as in [18.6](#ftm-wind). If you forget that, all four look wrong.)

(ftm-one-fit-code)=
## The code

`solve_coupled` in `plumax.coupled` takes the plume and a light model together. The light model can be anything with a `predict` that turns gas into light; here it's a small toy spectrum, so that the block runs in half a minute. For the real thing there's `LayeredRadianceOperator`.

:::{dropdown} Fit one leak to light in 20 channels
```python
import jax
import jax.numpy as jnp
import plumax.coupled as cpl
from plumax.gauss_plume import ColumnPlume, ColumnPlumeSource, PlumeGeometry

jax.config.update("jax_enable_x64", True)
SIZE, WIND, NOISE = 39.2, 3.0, 0.005       # m, m/s, noise of a channel as a share of the light
AIR = 0.0104                               # kg m-2 of methane that was there before the leak

# A toy spectrum: 20 channels, each with 50 wavelengths, strong lines next to gaps [m2 per kg]
strength = jnp.exp(1.5 * jax.random.normal(jax.random.key(1), (20, 50))) * jnp.linspace(1, 15, 20)[:, None]


class Light:
    """Gas in a pixel [kg m-2] in, light in each channel out (1: as much as without a plume)."""

    def predict(self, gas):                                          # (pixels,) -> (pixels, 20)
        through = lambda g: jnp.exp(-strength * g).mean(-1)          # mean over the wavelengths
        return jax.vmap(through)(AIR + gas) / through(AIR)


class StraightLine(Light):
    """The same light, but twice the gas always takes twice the light: a matched filter's view."""

    def predict(self, gas):
        slope = jax.jvp(super().predict, (jnp.zeros(1),), (jnp.ones(1),))[1]
        return 1 + gas[:, None] * slope


x, y = jnp.meshgrid((jnp.arange(100) - 5) * SIZE, (jnp.arange(40) - 20) * SIZE)
pixels = jnp.stack([x.ravel(), y.ravel()], -1)
plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0, pixel_size=SIZE)
start = PlumeGeometry(location=jnp.zeros(2), direction=0.0, reference_width=80.0, width_exponent=0.75)
truth = PlumeGeometry(location=jnp.array([10.0, 30.0]), direction=0.1, reference_width=60.0, width_exponent=0.9)
camera = cpl.Instrument("camera", pixels, retrieval_variance=1.0)    # not used: we give it light
prior = cpl.CoupledPrior.from_std(
    mean={"log_line_density": jnp.log(1.0), "location": jnp.zeros(2), "direction": 0.0,
          "log_reference_width": jnp.log(80.0), "width_exponent": 0.75},
    std={"log_line_density": 1.5, "location": 50.0, "direction": 0.3,
         "log_reference_width": 0.5, "width_exponent": 0.15},
)

for rate in (1_000, 10_000, 30_000):                                 # kg/h
    light = Light().predict(rate / 3600 / WIND * plume(pixels, truth))
    light = light + NOISE * jax.random.normal(jax.random.key(0), light.shape)
    for name, model in {"straight line": StraightLine(), "light model": Light()}.items():
        found = cpl.solve_coupled(cpl.CoupledProblem(
            forward=cpl.build_coupled_forward(ColumnPlumeSource(plume=plume, geometry=start), [camera]),
            prior=prior,
            observations={"camera": light},                          # (pixels, channels): no map
            radiance_ops={"camera": model},
            radiance_variance={"camera": NOISE**2},
        ))
        left = light - model.predict(jnp.exp(found.map_estimate["log_line_density"]) * plume(
            pixels, PlumeGeometry(found.map_estimate["location"], found.map_estimate["direction"],
                                  jnp.exp(found.map_estimate["log_reference_width"]),
                                  found.map_estimate["width_exponent"])))
        print(f"{rate:6} kg/h, {name:13}: {jnp.exp(found.map_estimate['log_line_density']) * WIND * 3600:6.0f} kg/h,"
              f" leftover {jnp.sqrt((left**2).mean()) / NOISE:.3f} times the noise")
```
:::

At 1,000 kg/h both are right. At 10,000 the straight line loses 10 %, and its leftover is 2 % larger than the noise. You'd hardly notice. At 30,000 it loses a fifth, and now the leftover is 1.4 times the noise: the light itself tells you that something's wrong. The toy lines are stronger than methane's, so it bends a bit earlier than in the figures.

(ftm-one-fit-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground is like the clean ground around it | the plume crosses a road or a field | a leftover with the colours of soil | fit the ground as well, as in [15.1](#ftm-optimal-estimation) |
| the line list is right | always a bit off | nothing, if all lines are off by the same factor | compare with measured leaks |
| the wavelengths are right | the instrument warms up | sharp wiggles in the leftover | fit the shift too |
| only methane takes light | dust or water vapour over the leak | a leftover that isn't methane's | fit them together, [15.3](#ftm-together) |
| a smooth plume | always | a leftover that looks like methane | longer bars ([20.3](#ftm-posterior)) |
| one light model for each pixel | a thousand scenes | a long wait | the map first, and the light for the large leaks only |

If you remember one thing: **for small leaks the map is as good as the light. For large ones you need the curve, and the light has it built in. And always look at what's left.**

Here the leak was steady. But valves open and close. Can we find out *when* a well let go of its gas? That's [21.2](#ftm-changing-leak).

(ftm-one-fit-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{y}$**: the logarithm of the light in each pixel and channel, less that of the clean ground.
- **$\mathbf{h}(\boldsymbol{\theta})$**: the gas of a plume with the numbers $\boldsymbol{\theta}$.
- **$\mathbf{F}$**: the light model. Gas in, light out.
- **$\mathbf{S}$**: how the light of clean ground scatters, by channel and together.
- **Radiance**: the light that arrives at the satellite, by wavelength.
- **Saturation**: thick gas takes less light per kg than thin gas.
- **Leftover**, or residual: what was measured minus what the fit says.
- **Sufficient**: a number that holds everything the data know about what you look for.
- **Line list**: the table that says how strongly each line of methane takes light.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-one-model/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-one-model). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes, with their winds and rates, are Carbon Mapper's.
