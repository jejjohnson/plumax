---
title: "14.4 · Learn it: an autoencoder and a flow"
subtitle: "Follow the methane · find the gas"
short_title: "14.4 Learn the background"
description: "An autoencoder squeezes a scene through a narrow door, and what doesn't fit through isn't ground. On real fields the door lets the methane through as well. A flow does something better: it says how likely a pixel is without gas. With one false alarm in a thousand pixels it finds 28 % of the plumes of 1,500 ppm·m, where the matched filter finds 2 %."
label: "ftm-learned-ground"
date: "2027-01-01"
keywords: ["methane", "autoencoder", "normalizing flow", "Gaussianization", "anomaly detection", "likelihood ratio", "Tanager-1", "Flevoland", "background"]
---

+++ {"part": "abstract"}

A network can learn a scene without anybody telling it about soils, roofs or the Sun. We try two kinds on the fields of Flevoland. The first is an autoencoder. It has to say a pixel in a few numbers and draw it again. The more numbers it gets, the better it draws, and the more of the methane it draws too. With sixteen, 95 % of a plume is gone. The second is a normalizing flow. It gives every pixel a likelihood, and with that we can ask a better question: is this pixel likelier with a plume or without? It knows that some grounds are wild and others quiet, and so it finds weak plumes over quiet ground that a filter with one threshold has to miss.

+++

(ftm-learned-ground-problem)=
## The problem

The backgrounds of [14.2](#ftm-other-bands) and [14.3](#ftm-simulated-ground) had a teacher. One used a straight line that we chose, the other a light model. A network needs neither. You show it pixels, and it works out by itself what pixels look like.

You know the idea from sea surface temperature. Show a network twenty years of maps, and it can fill the hole under a cloud, because it knows what eddies look like. Nobody wrote down the equations.

But our hole is special. In a cloudy map you know where the cloud is, and the pixels under it are empty. Here the pixel isn't empty. It's full of light, and a little of that light is missing. **If a network learns to draw pixels, how does it know that it mustn't draw the gas?**

### Running example: the same fields

Flevoland on 26 April 2025, as in [14.1](#ftm-four-backgrounds), with no leak that we know of. We hide two fifths of the scene, 33,224 pixels in squares of 600 m. The networks learn from the other 50,242. Every number on this page comes from the hidden part, and the maps show all of it.

(ftm-learned-ground-idea)=
## The idea

**ELI5, the door.** A friend phones you and describes a picture, and you draw it. They may only use four words. "Field, green, wet, bright." You draw a green field. It's a good drawing, and the fly on the picture isn't in it, because there was no word for the fly. Give them forty words, and they'll tell you about the fly.

**ELI5, the customs officer.** An officer has watched people at the border for years. Nobody gave them a list. But they know that a big coat is normal in January and strange in July. They don't look at the coat alone. They look at the coat *and* the month.

The autoencoder is the friend. The flow is the officer.

:::{prf:algorithm} Two ways to learn a background
:label: ftm-learned-ground-alg

**Input:** pixels without gas, and methane's fingerprint $\mathbf{t}$.

1. Train a network to draw pixels through a door of $D_z$ numbers. Measure what it lets through ([Step 1](#ftm-learned-ground-step-1)).
2. Look at the score of the matched filter where there's no gas. Is it a normal law? ([Step 2](#ftm-learned-ground-step-2))
3. Train a flow on the score *and* on what kind of ground it is ([Step 3](#ftm-learned-ground-step-3)).
4. For each pixel, ask how much likelier it gets when a plume is taken out ([Step 4](#ftm-learned-ground-step-4)).
:::

(ftm-learned-ground-door)=
## A narrow door

(ftm-learned-ground-step-1)=
### Step 1: Squeeze, and draw again

An **autoencoder** is two networks in a row. The first squeezes the 299 bands of a pixel into a code $\mathbf{z}$ of $D_z$ numbers. The second draws the pixel from the code:

:::{important} Through the door and back

$$
\begin{aligned}
\mathbf{z} &= \text{encode}(\mathbf{y}) \\
\hat{\mathbf{y}} &= \text{decode}(\mathbf{z}) \\
\text{loss} &= \mathbb{E} \left\lVert (\mathbf{y} - \hat{\mathbf{y}}) / \boldsymbol{\sigma} \right\rVert^2
\end{aligned}
$$ (ftm-learned-ground-eq-door)

$\mathbf{y}$ is the logarithm of the light in all bands, with and without methane, and $\boldsymbol{\sigma}$ is the camera's noise. $D_z$ is much smaller than the number of bands, and that's the door.
:::

If encode and decode are straight lines, this is PCA, and the code is the first $D_z$ patterns. We start there, and let two small networks add the curves. So any gain over PCA is the network's own.

Then we test it in two ways. We draw the hidden pixels, and measure the miss. And we put 1,000 ppm·m of methane over every one of them, draw them again, and see how much of it we can still read.

::::{figure}
:label: fig-ftm-learned-ground-doors

:::{anywidget} figures/learned_ground.mjs
:css: figures/start.css

{
  "figure": "doors",
  "alt": "Four scores against the width of the door, from 1 to 16 numbers. The miss falls from 17 percent to 1.4. The false gas falls from 1,020 to 105 parts per million metre. The share of a plume that is left falls from 99 percent to 5. The false gas for each unit of plume stays near 970 from a door of 2 to one of 6, and then rises to 2,330. The network is at most a bit better than plain patterns"
}
:::

Point at a width, and go through the four scores.
::::

| Door | Off by, % | False gas, ppm·m | Left of the plume, % | False gas for each unit left, ppm·m |
|--:|--:|--:|--:|--:|
| 1 | 17.4 | 1,021 | 99 | 1,032 |
| 2 | 4.6 | 914 | 95 | **958** |
| 4 | 2.2 | 778 | 80 | 971 |
| 8 | 1.6 | 453 | 34 | 1,325 |
| 16 | **1.4** | **105** | 5 | 2,326 |

If you choose the door by its miss, or by its false gas, you choose 16. And you've built a machine that removes methane. The false gas is small because *all* gas is small in it, true or false.

Only the last column sees through this. It divides the false gas by what's left of the plume, and it says 2. But look how flat it is. From 2 to 6 numbers the network changes the false gas and the plume together. Beyond that it does harm.

**What can you do?**

- **Test with a plume.** Always. It's one line of code, and no score on clean pixels can replace it.
- **Keep the gas outside the door.** Let the network see only the bands without methane, and draw the others. Then it can't know about the gas. That's [14.2](#ftm-other-bands) with a network, and [14.5](#ftm-pretrain) does it.
- **Don't ask it to draw.** That's the rest of this page.

(ftm-learned-ground-flow)=
## A likelihood for every pixel

(ftm-learned-ground-step-2)=
### Step 2: One threshold for all?

Take the background of 14.2, and give each pixel the score of the matched filter in standard deviations. Without gas it should be a standard normal number, and above 3 you'd expect 1 pixel in 740.

::::{figure}
:label: fig-ftm-learned-ground-tail

:::{anywidget} figures/learned_ground.mjs
:css: figures/start.css

{
  "figure": "tail",
  "alt": "The share of pixels without gas whose score is above 1 to 6 standard deviations, on a scale of powers of ten. A normal law falls steeply, to one in 740 at 3 and one in 30,000 at 4. Real fields fall slowly: one in 170 at 3, one in 510 at 4, and one in 2,800 at 6"
}
:::

Move the threshold.
::::

Real fields aren't like that. Above 3 there's 1 in 170, and above 5 still 1 in 1,400. Those are the false alarms that make people distrust methane maps.

And they don't fall from the sky. Look at the map below. They sit on roads, on farm buildings and on the edges of parcels. Over the middle of a field the score is quiet. So a fixed threshold is wrong twice. It's too low on a road, and too high on a meadow.

(ftm-learned-ground-step-3)=
### Step 3: A flow

So we want the whole law of the pixels: what scores are normal *on this kind of ground*? We describe a pixel by seven numbers: its score $u_0$, and the first six patterns of the bands without methane. Those six say what ground it is, and they don't know about the gas.

A **normalizing flow** learns the density of such points. It's a chain of maps, each of them bent and each of them reversible. Together they turn the cloud of pixels into a standard normal cloud:

:::{important} The density of a flow

$$
\begin{aligned}
\ln p(\mathbf{u}) &= \ln \mathcal{N}\big(\mathbf{T}(\mathbf{u});\, \mathbf{0}, \mathbf{I}\big)
\\
&\quad + \ln \left\lvert \det \nabla \mathbf{T}(\mathbf{u}) \right\rvert
\end{aligned}
$$ (ftm-learned-ground-eq-flow)

$\mathbf{T}$ is the map. The first term asks whether the pixel lands in a normal place. The second says how much the map stretched space on the way there.
:::

You can think of $\mathbf{T}$ as the change of coordinates to density in the ocean. In depth the water masses are bent and uneven. In the right coordinate they lie flat, and the Jacobian keeps count of the volume.

We train it on the 50,242 pixels, with maps from `gauss_flows` [@meng2020]. On hidden pixels it's much better than the best normal law with a full covariance. $\ln p$ is −6.1 per pixel against −10.3, so a hidden pixel is 65 times as likely.

::::{figure}
:label: fig-ftm-learned-ground-rare

:::{anywidget} figures/learned_ground.mjs
:css: figures/start.css

{
  "figure": "rare",
  "alt": "A map of the fields, 9 by 9 kilometres. The pixels that the flow finds least likely are two whole parcels, a long road, rows of farms and the edges of clouds. In the map of the filter's score, the same roads are orange and one of the parcels is dark blue"
}
:::

The strangest ground. Compare it with the filter's score.
::::

For this map we trained a second flow on the six ground numbers alone, so that it can't know the score. What it finds least likely lies on roads, on farms, at the edges of clouds and on odd parcels, and it found them without a map. Now look at the score on the strangest 1 % of the hidden pixels. It spreads 2.2 times as wide as elsewhere. And 14 % of them are among the 1 % with the largest scores, above or below zero, where chance would give 1 %. **A lot of the false methane comes from strange ground.**

(ftm-learned-ground-step-4)=
### Step 4: With a plume, or without?

Is a rare pixel a plume? No. Most rare pixels are roofs. A likelihood by itself finds what's strange, not what's methane.

But we know what a plume does to these seven numbers. It adds to the score $u_0$, and it leaves the other six alone. So we can ask a sharper question. Take a plume of strength $a$ out of the pixel. Does it become more normal?

$$
\begin{aligned}
\Lambda(\mathbf{u}) &= \max_{a > 0} \; \ln p(u_0 - a,\, \mathbf{u}_{1:6}) \\
&\quad - \ln p(u_0,\, \mathbf{u}_{1:6})
\end{aligned}
$$ (ftm-learned-ground-eq-gain)

This is a **likelihood ratio**. A score of 4 on a quiet meadow is absurd without a plume, and $\Lambda$ is large. The same 4 on a road is a normal day, and $\Lambda$ is small.

Is it fair? We set a threshold for each method, so that both give equally many false alarms on the hidden pixels. Then we put a plume over each of them.

::::{figure}
:label: fig-ftm-learned-ground-found

:::{anywidget} figures/learned_ground.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "How often a plume over a single pixel is found, against its strength. With one false alarm in 100, the flow finds 40 percent at 1,000 parts per million metre and the filter 10. At 3,000 both find nearly all. With one false alarm in 1,000, the flow finds 28 percent at 1,500 and 51 at 2,000, where the filter finds 2 and 6"
}
:::

Choose how many false alarms you accept.
::::

| Gas over one pixel | Filter, 1 false alarm in 1,000 | Flow, 1 false alarm in 1,000 |
|--:|--:|--:|
| 1,000 ppm·m | 1 % | **7 %** |
| 1,500 ppm·m | 2 % | **28 %** |
| 2,000 ppm·m | 6 % | **51 %** |
| 3,000 ppm·m | 62 % | **80 %** |

The fewer false alarms you accept, the more the flow wins. The filter has to set its threshold above the wildest road, and then it's blind everywhere. The flow is careful on the road and looks closely at the meadow.

For strong plumes and many false alarms it's the other way round, 95 % against 98 % at 3,000 ppm·m. Where the flow thinks that anything is possible, it doesn't believe a strong plume either.

(ftm-learned-ground-code)=
## The code

Two kinds of made-up ground, quiet fields and wild roads, and a flow from `gauss_flows`. It runs in less than a minute.

:::{dropdown} A flow that knows what is normal where
```python
import jax
import jax.numpy as jnp
import numpy as np
from gauss_flows_models.flows import coupling_gaussianization_flow
from gauss_flows_models.inference import fit_gaussianization_flow
from paramax import unwrap

rng = np.random.default_rng(0)


def pixels(n):
    """Two kinds of ground: quiet fields, and a few roads where the filter's score is wild."""
    road = rng.uniform(size=n) < 0.05
    where = np.where(road, 3.0, 0.0) + 0.5 * rng.normal(size=n)
    score = np.where(road, 3.0, 0.8) * rng.normal(size=n)
    return np.stack([score, where], axis=1)                                  # (n, 2)


learn, test = pixels(8000), pixels(40000)
flow = coupling_gaussianization_flow(jax.random.key(0), n_dims=2, n_layers=4, n_bins=8, nn_width=32, interval=8.0)
flow, _ = fit_gaussianization_flow(
    jax.random.key(1), flow, jnp.asarray(learn), learning_rate=2e-3, max_epochs=30, batch_size=512, show_progress=False
)
density = jax.jit(lambda v: unwrap(flow).log_prob(v))


def gain(v):
    """How much likelier a pixel gets when the best plume is taken out of it."""
    gains = [density(jnp.asarray(v - np.array([a, 0.0]))) - density(jnp.asarray(v)) for a in np.arange(0.5, 8.0, 0.5)]
    return np.max(gains, axis=0)


leaky = test + np.array([3.5, 0.0])                                          # a plume moves only the score
for name, look in {"the score alone": lambda v: v[:, 0], "the flow": gain}.items():
    limit = np.quantile(look(test), 0.99)                                    # 1 false alarm in 100
    print(f"{name}: {100 * (look(leaky) > limit).mean():.0f} % of the plumes found")
```
:::

With the same number of false alarms, the score alone finds 88 % of the plumes, and the flow 94 %.

The door of this page is in [`door.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background/door.py) of the report, and the flow in [`fit_learn.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background/fit_learn.py).

(ftm-learned-ground-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the learning pixels hold no gas | there's a plume among them | the flow finds methane normal | take suspicious pixels out, and learn again |
| the next scene is like this one | another season, another country | everything is rare | learn on each scene, or start from [14.5](#ftm-pretrain) |
| six patterns say what ground it is | a new roof with the colour of wheat | a false alarm with a good likelihood | more patterns, and more pixels to learn from |
| a pixel is judged alone | always: plumes cover many pixels | weak plumes are missed | look at the neighbours too, as in [chapter 17](#ftm-ch17) |
| a plume moves only the score | the gas is so strong that the shadow bends | strong plumes look odd | put the bend in, as in [14.1](#ftm-four-backgrounds-step-2) |

If you remember one thing: **a network that learns to draw everything will draw the gas too. Ask it what's normal, not what's there.**

Next, in [14.5](#ftm-pretrain), a network goes to school in a simulation, and then to work on real pixels.

(ftm-learned-ground-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}$, $\hat{\mathbf{y}}$ | the logarithm of a pixel's light in all bands, and the network's drawing of it | $(299,)$ | — |
| $\mathbf{z}$ | the code behind the door | $(D_z,)$ | — |
| $\boldsymbol{\sigma}$ | the camera's noise in each band | $(299,)$ | — |
| $\mathbf{u}$ | a pixel as seven numbers | $(7,)$ | — |
| $u_0$ | the matched filter's score | scalar | standard deviations |
| $\mathbf{u}_{1:6}$ | the first six patterns of the bands without methane | $(6,)$ | — |
| $\mathbf{T}$ | the map of the flow | $\mathbb{R}^7 \to \mathbb{R}^7$ | — |
| $\Lambda$ | how much likelier a pixel gets when the best plume is taken out | $\mathbb{R}$ | — |
| $a$ | the strength of that plume | scalar | standard deviations |

:::

:::{dropdown} Words

- **Autoencoder**: a network that squeezes its input through a few numbers and draws it again.
- **Code**: those few numbers.
- **PCA**: an autoencoder made of straight lines.
- **Normalizing flow**: a density made by bending a normal law with reversible maps.
- **Gaussianization**: the same, seen from the other side: bend the data until they're normal.
- **Anomaly**: something the density finds unlikely. It needn't be what you're looking for.
- **Likelihood ratio**: how much better one story explains the data than another.
- **False alarm**: a pixel without gas that is called a plume.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scene is Tanager-1 open data, © Planet Labs PBC, CC BY 4.0.
