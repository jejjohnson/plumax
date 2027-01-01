---
title: "13.6 · Heavy tails: log-normal, Student-t, ACE"
subtitle: "Follow the methane · find the gas"
short_title: "13.6 Heavy tails"
description: "The bell curve says that no pixel of a city should lie far from the average. Thousands do. Three detectors expect that, and ask how strange a pixel is before they believe its gas. The best of them finds leaks a third smaller than the matched filter does."
label: "ftm-heavy-tails"
date: "2027-01-01"
keywords: ["methane", "matched filter", "heavy tails", "Student-t", "log-normal", "ACE", "adaptive coherence estimator", "false alarms", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
  ACE: adaptive coherence estimator, a detector that measures an angle
---

+++ {"part": "abstract"}

The matched filter is the best there is if the ground is a bell curve. Over Buenos Aires the bell curve expects no pixel beyond 2.5 times the usual squared distance. There are 3,800. Such pixels make the false finds, and a filter that ignores strangeness pays for them everywhere. So ask two questions of each pixel: how much does it look like methane, and how strange is it anyway? A Student-t law answers with one extra division, and finds half of the leaks of 292 kg/h where the filter needs 449. ACE, which measures an angle, gets 339. The logarithm of the light is the first step to all of this: without it the filter needs 786. In the end the t law does the same job as the clusters of 13.1, with one number in place of four backgrounds.

+++

(ftm-heavy-tails-problem)=
## The problem

In [12.4](#ftm-smallest-plume) the clean desert had 110 pixels above 4 noises, where a bell curve expects 6. In a city it's worse. Every threshold that you compute from a bell curve is then a promise that you can't keep.

If you've worked on extremes, you've been here. Fit a normal law to daily rain, and the storm that comes every other year "can't happen". You changed the law. We do the same.

**What does a filter look like that expects strange pixels?**

### Running example: Buenos Aires

The same 97,000 clean pixels as in [13.1](#ftm-clusters), 57 channels, one background for all of them. We don't sort the ground here, on purpose: we want to see how far one background gets if its *law* is right.

(ftm-heavy-tails-idea)=
## The idea

**ELI5: the friend who always exaggerates.** Two friends tell you about a fish *this* big. One never exaggerates, so you believe it. The other does with everything: the weather was the worst ever, the bus was an hour late. The same fish means less from them. You don't need to know why they're like that. You only notice how extreme the *rest* of the story is, and turn the fish down.

A pixel has 57 channels. A few directions in them say "methane". All the others say how strange the pixel is.

:::{prf:algorithm} A filter that asks how strange a pixel is
:label: ftm-heavy-tails-alg

**Input:** ln(light) of a scene, and methane's fingerprint.

1. Take the logarithm of the light ([Step 1](#ftm-heavy-tails-step-1)).
2. Measure each pixel's distance from ordinary ground, and look at the tail ([Step 2](#ftm-heavy-tails-step-2)).
3. Divide the filter's score by something that grows with the distance ([Step 3](#ftm-heavy-tails-step-3)).
4. Set the line by counting false finds in clean ground, never by a table ([Step 4](#ftm-heavy-tails-step-4)).
:::

(ftm-heavy-tails-see)=
## See the tail

(ftm-heavy-tails-step-1)=
### Step 1: The logarithm first

Light can't be negative, and bright things vary more than dark ones. Both speak for a **log-normal** law: take the logarithm, and use the bell curve there. Schaum worked it out for gas plumes [@schaum2021], and there's a second reason, which we know from [12.2](#ftm-target). Gas multiplies the light, so in the logarithm it *adds*, and the fingerprint is the same on every ground.

On this city the logarithm takes the leak that's found half of the time from 786 to 449 kg/h. It's the largest single step on this page, and it costs one line of code. Everything below is in the logarithm.

(ftm-heavy-tails-step-2)=
### Step 2: How far is far?

Measure how far a pixel lies from the average, in units of how much the ground varies in that direction. That's the Mahalanobis distance:

:::{important} How strange is a pixel?

$$
\begin{aligned}
d_i^2 &= (\mathbf{x}_i - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}_i - \boldsymbol{\mu})
\end{aligned}
$$ (ftm-heavy-tails-eq-distance)

Over all pixels, $d_i^2$ is $D_b$ on average, one for each channel. So we look at $d_i^2 / D_b$, which is 1 on average whatever the law is.
:::

For a bell curve in 57 channels, this number hardly varies: nearly every pixel lies between 0.6 and 1.5.

::::{figure}
:label: fig-ftm-heavy-tails-tail

:::{anywidget} figures/heavy_tails.mjs
:css: figures/start.css

{
  "figure": "tail",
  "alt": "How many clean pixels lie beyond a distance, on scales of powers of ten. The bell curve falls off a cliff just after 1. The pixels of the city fall slowly: 4 percent lie beyond 2.5 and nearly 1 percent beyond 10. The t law with 3.7 degrees of freedom runs close to them as far as about 6, and below after that"
}
:::

Move to 10. The bell curve gives up long before.
::::

The city's curve has no cliff. Half of the pixels are *closer* than 0.46, and 869 are beyond 10. The average is 1 only because a few strange pixels pay for the many dull ones.

**Who are they?** Mostly the dark ones. In the darkest tenth of the city half of the pixels are beyond 1.9. In the fifth to the eighth tenth it's about 0.3. Dark ground sends little light, so the instrument's noise is a larger part of it, and in the logarithm that makes a wide cloud. A heavy tail is often just this: **many bell curves with different widths, seen as one.**

(ftm-heavy-tails-use)=
## Use it

(ftm-heavy-tails-step-3)=
### Step 3: Three ways to turn a pixel down

Take that last sentence as the model. Each pixel has a width of its own, and we don't know it. If the widths follow a certain law, the mixture of all the bell curves is a **Student-t** law, with a number $\nu$, its degrees of freedom. A small $\nu$ means wild widths. At $\nu = \infty$ it's the bell curve.

The distance $d_i$ tells us something about the width of pixel $i$. So divide the score by a guess of that width:

:::{important} Three detectors

$$
\begin{aligned}
z_i &= \frac{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}_i - \boldsymbol{\mu})}{\sqrt{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}}}
\\[6pt]
z_i^{(\nu)} &= z_i \, \sqrt{\frac{\nu - 1}{\nu - 2 + d_i^2}}
\\[6pt]
z_i^{\text{ACE}} &= \frac{z_i}{d_i}
\end{aligned}
$$ (ftm-heavy-tails-eq-three)

The first is the matched filter, in noises. The second is the filter for a $t$ law with $\nu$ degrees of freedom [@theiler2021]. The third is the *adaptive coherence estimator*, ACE [@kraut2005].
:::

**What does ACE measure?** Stretch the space so that ordinary ground becomes a round ball. In there $\mathbf{t}$ is an arrow, the pixel is another, and $z_i / d_i$ is the **cosine of the angle** between them. Long or short doesn't matter, only the direction. (ACE is often written as the square of this. We keep the sign, because gas darkens.)

Look at the middle line again. For $\nu \to \infty$ the root is the same for all pixels, and the ranking is the filter's. For $\nu \to 2$ it's $1/d_i$, and the ranking is ACE's. So $\nu$ **is a knob between size and angle.**

::::{figure}
:label: fig-ftm-heavy-tails-border

:::{anywidget} figures/heavy_tails.mjs
:css: figures/start.css

{
  "figure": "border",
  "alt": "1,500 clean pixels of the city and the same with 1,000 ppm m of methane, by their distance and their score. The gas lifts them by a little more than two noises. The filter's border is a flat line at 3.2 and 12 percent lie above it. The border of the t law starts at 1 and climbs with the distance, and 54 percent lie above it. The border of the angle is a straight line from zero, with 51 percent"
}
:::

Switch the border. Each one lets ten false finds through in the whole city.
::::

This picture is the whole page. Most pixels sit on the left, where the cloud is thin. 1,000 ppm·m lift them by about 2.3 noises, clear of the cloud, and **below** the filter's flat line. That line has to be at 3.2 because of the strange pixels on the right. A border that climbs asks 1.5 of the dull pixels and 7 of the strange ones. With 1,000 ppm·m, 54 % of the pixels are above it, against 12 %.

(ftm-heavy-tails-step-4)=
### Step 4: Ask the leaks

::::{figure}
:label: fig-ftm-heavy-tails-found

:::{anywidget} figures/heavy_tails.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "The leak that each detector finds half of the time at ten false finds. The filter on the light needs 786 kilograms an hour and on the logarithm 449. Two kinds of ground need 341, the angle 339, and the t law between 292 and 339, with its best at 30 degrees of freedom"
}
:::

Then allow only three false finds. That's where tails matter most.
::::

| Detector | 3 false finds | 10 | 30 |
|:--|--:|--:|--:|
| filter on the light | 1,000 | 786 | 538 |
| filter on the logarithm | 746 | 449 | 308 |
| two clusters, a filter for each ([13.1](#ftm-clusters)) | 409 | 341 | 279 |
| the angle, ACE | 373 | 339 | 259 |
| $t$ law, $\nu = 10$ | 357 | 319 | 242 |
| $t$ law, $\nu = 30$ | 353 | **292** | 247 |

These are the leaks in kg/h that are found half of the time, with 96 leaks of each size in clean ground. Redraws of the leaks move each number by about 20 kg/h.

**The stricter you are, the more the law matters.** With 30 false finds allowed, the filter is about a quarter behind. With three, it needs a leak twice as large.

**You don't have to choose $\nu$ well.** The $t$ law that fits the distances best has $\nu = 3.7$. With $\nu = 3$ it finds 339 kg/h, like ACE, with 5 and 10 about 320, with 30 it's 292, with 100 it's 306. We chose 30 on the same leaks that score it, so don't read much into 292 against 319. Fitting the ground and finding the gas are two questions, as we saw with BIC in [13.2](#ftm-how-many-clusters). Take something between 10 and 100, and go on.

**It does what clusters do.** A filter for each of four kinds got 313 kg/h in [13.1](#ftm-clusters). The $t$ law gets 292 with one background. Both let dark ground have its own line. Clusters say *which* ground is noisy, the $t$ law sees it pixel by pixel. We haven't tried both together.

:::{warning} These scores aren't noises
Clean pixels have a spread of 0.36 in $z^{(10)}$ and not of 1. So "above 3" means nothing here. Count false finds in clean ground, and put the line there. And take the kilograms from the plain reading $\hat\alpha_i$, as in [13.5](#ftm-sparse): these scores are for finding.
:::

(ftm-heavy-tails-code)=
## The code

The block runs as it is, on a ground with a $t$ law and $\nu = 5$.

:::{dropdown} The filter, the t law and the angle
```python
import numpy as np

rng = np.random.default_rng(0)
B, N, nu = 20, 40000, 5.0
t = np.abs(np.sin(np.linspace(0, 9, B)))                       # (B,)
t = t / np.linalg.norm(t)


def score(x):
    """The matched filter in noises, and the squared distance."""
    inverse = np.linalg.inv(np.cov(x.T))
    left = x - x.mean(0)
    return left @ inverse @ t / np.sqrt(t @ inverse @ t), np.einsum("ni,ij,nj->n", left, inverse, left)


# pixels that are louder or quieter as a whole: a t law with nu degrees of freedom
loud = np.sqrt((nu - 2) / rng.chisquare(nu, N))
ground = rng.normal(size=(N, B)) * loud[:, None]               # (N, B), variance 1
gassy = ground.copy()
gassy[:1000] += 4 * t                                          # gas of 4 noises
s, d2 = score(gassy)
for name, z in {
    "matched filter": s,
    "fat tails": s * np.sqrt((nu - 1) / (nu - 2 + d2)),
    "angle": s / np.sqrt(d2 / B),
}.items():
    line = np.quantile(z[1000:], 1 - 1e-3)                     # one clean pixel in 1,000 above it
    print(f"{name:15s} line at {line:4.1f}, finds {np.mean(z[:1000] > line):4.0%} of the gas")
```
:::

(ftm-heavy-tails-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a strange pixel is strange in all directions | a roof with its own lines at 2,300 nm | it still passes for gas | look at it in other channels, [chapter 18](#ftm-ch18) |
| the plume itself isn't strange | very strong plumes | their distance grows, and the score levels off | the plain filter finds those anyway |
| a good $\boldsymbol{\Sigma}$ | few pixels | the distance of new pixels explodes | repair it as in [12.3](#ftm-covariance) |
| light is well above zero | water, shadow | the logarithm makes tails of its own | mask the darkest pixels |
| wide and narrow clouds have one middle | two kinds of ground far apart | the distance is large for a whole kind | clusters, [13.1](#ftm-clusters) |

If you remember one thing: **before you believe a pixel's gas, ask how strange the pixel is.**

Next, in [13.7](#ftm-several-gases), there's more than one gas in the plume.

(ftm-heavy-tails-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_i$ | the logarithm of pixel $i$'s light, less its column's mean | $\mathbb{R}^{D_b}$ | — |
| $D_b$ | how many channels | 57 | — |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | the ground's mean and covariance | $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |
| $\mathbf{t}$ | methane's fingerprint | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $d_i$ | the distance of pixel $i$ from ordinary ground | $\mathbb{R}_{\geq 0}$ | — |
| $\nu$ | the degrees of freedom of the $t$ law | $(2, \infty)$ | — |
| $z_i$, $z_i^{(\nu)}$, $z_i^{\text{ACE}}$ | the scores of the three detectors | $\mathbb{R}$ | noises, —, — |

In the figure, the scores of ACE are multiplied by $\sqrt{D_b}$, so that clean pixels have a spread of about 1.

:::

:::{dropdown} Words

- **Heavy tail**: values far from the average are much more common than a bell curve says.
- **Student-t law**: a bell curve whose width is itself uncertain.
- **Log-normal law**: the logarithm follows a bell curve.
- **Mahalanobis distance**: a distance in units of the ground's own spread.
- **ACE**: the adaptive coherence estimator. A cosine.
:::

radtrax has the theory in [clutter beyond the Gaussian](https://jejjohnson.github.io/radtrax/clutter-models/) and no code for it yet, so ours is in the report and in the block above. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
