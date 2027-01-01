---
title: "12.4 · Noise, threshold, and the smallest plume you can see"
subtitle: "Follow the methane · find the gas"
short_title: "12.4 The smallest plume"
description: "A map of scores isn't a list of leaks yet. We choose a line, count how often clean desert crosses it, and put leaks of known size into real noise to see which ones are found. At a wind of 3 m/s, half of the leaks of 246 kg/h show up. The finds that aren't on the published list look like strange ground."
label: "ftm-smallest-plume"
date: "2026-12-31"
keywords: ["methane", "detection limit", "false alarms", "threshold", "probability of detection", "matched filter", "Tanager-1", "plume detection", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The filter gives every pixel a number, and somebody has to say which numbers are leaks. The bell curve offers a line: above 4 noises, clean desert should give 6 pixels in the whole scene. It gives 110. The bell curve is right about the many and wrong about the few, and a threshold is all about the few. If we ask for five touching pixels, the false finds go from 308 to 12, and the price is that a leak of 246 kg/h is found only half of the time, at a wind of 3 m/s. And the 12 aren't noise. Something other than methane is in each of them, and you can tell by what the filter leaves over.

+++

(ftm-smallest-plume-problem)=
## The problem

After [12.1](#ftm-matched-filter) to [12.3](#ftm-covariance) we have a map in ppm·m. Now somebody has to drive to a well with a wrench. They don't want a map. They want a list.

If the list is too long, they'll find nothing at most places, and stop believing you. If it's too short, leaks go on leaking. **Where do you draw the line, and which leaks fall below it?**

You know this from marine heatwaves: where does "warm" stop and "event" start? There you pick a percentile and ask for five days in a row. We'll do the same with pixels.

### Running example: a desert scene

The same oil field near Deir ez-Zor, seen by Tanager-1. We filter $\ln\mathbf{y}$ with the covariance of all clean pixels. There are 183,140 of them, or 282 km². Twelve leaks have been published by Carbon Mapper [@duren2025]. We call ground *clean* if it isn't part of the plume of one of these twelve. That isn't proof that there's no gas.

(ftm-smallest-plume-idea)=
## The idea

**ELI5: a smoke alarm.** Make it very touchy, and it goes off when you fry an egg. Make it dull, and it sleeps through a fire. There's no setting that gets both right. But you can do better than turning one knob. An egg makes smoke for a minute, a fire for longer. So ask for smoke *and* for time. We ask for a strong signal *and* for neighbours that have it too.

:::{prf:algorithm} From scores to leaks
:label: ftm-smallest-plume-alg

**Input:** the map of scores, and a mask of clean ground.

1. Measure the noise on clean ground, after giving each detector column its own zero ([Step 1](#ftm-smallest-plume-step-1)).
2. Draw a line some noises above zero, and count how often clean ground crosses it ([Step 2](#ftm-smallest-plume-step-2)).
3. Keep only groups of touching pixels ([Step 3](#ftm-smallest-plume-step-3)).
4. Put leaks of known size into clean ground, and see how many come out ([Step 4](#ftm-smallest-plume-step-4)).
5. Look at what's left over in each find ([Step 5](#ftm-smallest-plume-step-5)).
:::

(ftm-smallest-plume-noise)=
## The noise

(ftm-smallest-plume-step-1)=
### Step 1: How noisy is clean ground?

The formula of 12.1, on the logarithm of the light, says $\sigma_\alpha = 281$ ppm·m. Look at the maps there again, and you see fine stripes from top to bottom. Each detector element has a zero of its own. So take the median of each column away. The noise drops to **218**. The stripes alone had 178, and noises add in squares: $\sqrt{218^2 + 178^2} = 281$.

Of the 218, the instrument makes 203. That's for these weights. If you take the stripes out *before* you learn the covariance, the filter needn't fight them, and you get 199, with 183 from the instrument. **Then we're nearly at the bottom.** What helps after that is a better instrument, or more looks. (We go on with the 218.)

(ftm-smallest-plume-step-2)=
### Step 2: A line, and what crosses it

If clean ground were a bell curve, the line would be easy. You choose how many false alarms you can live with, and look up how many noises that is:

:::{important} The threshold

$$
\begin{aligned}
\hat\alpha &> z_\text{fa} \, \sigma_\alpha
\\
z_\text{fa} &= \Phi^{-1}(1 - p_\text{fa})
\end{aligned}
$$ (ftm-smallest-plume-eq-threshold)

Call it gas if the first line holds. $p_\text{fa}$ is the chance that a clean pixel crosses the line. $\Phi$ is the bell curve's cumulative, so $z_\text{fa}$ is how many noises the line sits above zero.
:::

**Check the number.** One in a thousand is $z_\text{fa} = 3.09$. Sounds strict? Our scene has 183,140 clean pixels, so that's 183 false alarms.

::::{figure}
:label: fig-ftm-smallest-plume-spread

:::{anywidget} figures/smallest_plume.mjs
:css: figures/start.css

{
  "figure": "spread",
  "alt": "A histogram of the scores of clean ground on a logarithmic scale, with a bell curve over it. They agree out to about 3 noises. Beyond that the bell curve drops away and the bars go on, to 8 noises and more on both sides"
}
:::

Move the line, and compare the count with the bell curve's. The scale goes in powers of ten.
::::

| Noises | Clean pixels above | The bell curve expects |
|:--|--:|--:|
| 2 | 3,888 | 4,166 |
| 3 | 468 | 247 |
| 4 | 110 | 6 |
| 5 | 43 | 0.05 |
| 6 | 23 | 0.0002 |

Up to 2 noises the bell curve is right. At 3 it's off by two, at 4 by nineteen, at 5 by eight hundred. This is an extreme-value problem: the middle of the data tells you nothing about its tail.

**Look at the left side too.** There are nearly as many clean pixels *below* −4 noises, 94 of them, as above +4. There's no such thing as minus 900 ppm·m of methane. So most of these tails can't be hidden gas. They're odd pieces of ground. That's a useful trick, by the way: **the negative side is a free, rough count of your false alarms.**

(ftm-smallest-plume-step-3)=
### Step 3: Ask for neighbours

One odd pixel is easy to get. A plume is a row of pixels. So keep only finds with several touching pixels above the line, corners included:

| Rule | Finds in clean ground, 282 km² | On the negative side |
|:--|--:|--:|
| 1 pixel above 3 noises | 308 | 223 |
| 1 pixel above 4 | 65 | 51 |
| 1 pixel above 5 | 24 | 26 |
| 5 touching pixels above 2 | 43 | 21 |
| 5 touching pixels above 2.5 | 16 | 8 |
| **5 touching pixels above 3** | **12** | **6** |

If pixels were independent, five neighbours above 3 noises would basically never happen by chance. Twelve times it does. And here the negative side is only half a guess: it says 6. We come back to the twelve.

(ftm-smallest-plume-leaks)=
## The leaks

(ftm-smallest-plume-step-4)=
### Step 4: Put leaks in, and count

Now the other side: what does a rule *miss*? We need leaks whose size we know. So we make them. Take a clean piece of the map with all its real noise, and add the plume of a leak: a cone that gets wider downwind (the Gaussian plume of [chapter 3](#ftm-ch3)). Then run the rule and see if it's there.

::::{figure}
:label: fig-ftm-smallest-plume-leak

:::{anywidget} figures/smallest_plume.mjs
:css: figures/start.css

{
  "figure": "leak",
  "alt": "A clean piece of the desert's map with its real noise, and a leak of 300 kilograms an hour put in at the circle. A short orange streak runs from it. With four sliders for the leak, the wind, the line and the number of touching pixels, the text says whether the leak is found and how many false finds there are"
}
:::

Make a leak and try to find it. Then turn up the wind.
::::

We did that at 120 clean places, for 22 leaks from 20 to 3,000 kg/h.

::::{figure}
:label: fig-ftm-smallest-plume-chance

:::{anywidget} figures/smallest_plume.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "The share of the leaks that are found against their size. Each rule gives an S-shaped curve. One pixel above 3 noises finds half of the leaks at 86 kilograms an hour, one above 4 at 167, one above 5 at 232 and five touching pixels above 3 at 246. A second view shows the last rule in winds of 1.5, 3 and 6 metres a second, with half found at 122, 246 and 494"
}
:::

Four rules at 3 m/s, then one rule at three winds.
::::

There's no smallest plume, really. There's a curve. At 200 kg/h our strict rule finds one leak in six or so, and at 300 kg/h nearly nine in ten. So always say which point of the curve you mean:

| Rule, at 3 m/s | Half are found at | 9 of 10 are found at | False finds |
|:--|--:|--:|--:|
| 1 pixel above 3 noises | 86 kg/h | 182 kg/h | 308 |
| 1 pixel above 4 | 167 | 240 | 65 |
| 1 pixel above 5 | 232 | 298 | 24 |
| 5 touching pixels above 3 | 246 | 303 | 12 |

**That's the trade, in numbers.** To find leaks that are three times smaller, you drive to 25 times as many wrong places.

**Wind matters as much as the rule.** At 1.5, 3 and 6 m/s half of the leaks are found at 122, 246 and 494 kg/h. Twice the wind, half the gas in each pixel. So a detection limit without a wind is half a number.

**Can you guess it without all this work?** [Chapter 10](#ftm-who-sees-what) had a rule for half seen, 2.89 × noise × wind × pixel size:

$$
\begin{aligned}
2.89 &\times 1.41 \times 10^{-4}\,\tfrac{\text{kg}}{\text{m}^2} \times 3\,\tfrac{\text{m}}{\text{s}} \times 39.2\,\text{m}
\\
&= 0.048\,\tfrac{\text{kg}}{\text{s}} = 172\,\text{kg/h}
\end{aligned}
$$ (ftm-smallest-plume-eq-guess)

The second number is the noise: 218 ppm·m at $6.46 \times 10^{-7}$ kg/m² each.

That's between our loose rules and our strict ones. Not bad for one line. Carbon Mapper predicts 64 to 126 kg/h for Tanager-1 at the same wind, over ground that reflects 25 % [@duren2025]. That's from a formula, too, for a plume that shows in one or two pixels, and they call it a theoretical minimum. Our counts with one pixel, 86 kg/h above 3 noises and 167 above 4, are of the same size.

(ftm-smallest-plume-step-5)=
### Step 5: What are the finds?

Run the strict rule over the whole scene, and you get 45 finds. Ten of them hold the sources of 11 of the 12 published leaks, since the plumes of E and F touch. Another 23 are torn-off pieces inside the plumes. And 12 lie in clean ground.

The rule misses L, the smallest, at 150 kg/h. L has a pixel at 8.6 noises, but not five that touch. A rule of one strong pixel would have found it.

What about the 12 in clean ground? Are they leaks that nobody has published? Ask the filter for a second number. It explains a pixel with "average ground plus gas". What's *left over*?

:::{important} The leftover

$$
\begin{aligned}
\mathbf{r} &= \mathbf{y} - \boldsymbol{\mu} - \hat\alpha \, \mathbf{t},
&\quad
q &= \frac{\mathbf{r}^\top \boldsymbol{\Sigma}^{-1} \mathbf{r}}{D_b - 1}
\end{aligned}
$$ (ftm-smallest-plume-eq-left)

Here $\mathbf{y}$ stands for the logarithm of the light. $q$ is near 1 if noise is all that's left, and large if something is in the pixel that's neither ground nor methane.
:::

::::{figure}
:label: fig-ftm-smallest-plume-finds

:::{anywidget} figures/smallest_plume.mjs
:css: figures/start.css

{
  "figure": "finds",
  "alt": "Each find as a dot, how strong it reads against how much is left over. The published plumes lie along the bottom, near 1, and out to 13 noises. The unpublished finds are all weak, 3.5 to 7 noises, and leave 2 to 245 times as much as noise would"
}
:::

Point at a find.
::::

The two kinds nearly come apart. Nine of the eleven plumes leave 0.9 to 1.6, about what clean ground leaves. The twelve leave 2 to 245, and only 1 % of the clean pixels leave more than 2. So they look like strange ground. Half of the twelve are much darker than what's around them, and seven lie together in one place of 0.5 by 1.3 km. Methane from a leak would blow away from there in a streak. This doesn't.

Be careful, though. A large leftover says that something besides methane is there. It doesn't say that no methane is. And the border isn't sharp. Plumes A and C leave 2.2 and 3.5, in the middle of the others. C is one of the six that Carbon Mapper itself marks as questionable. So the leftover is a second opinion, not a judge. What helps in the end is what helped in [9.4](#ftm-haze): put the map next to a photo, and check that the plume starts at a pipe and follows the wind.

(ftm-smallest-plume-code)=
## The code

`score_std` and `detection_threshold` give the noise and the line for a bell curve. The block makes a ground with long tails, sets the line, counts what crosses it, and then asks for neighbours.

:::{dropdown} A line, false alarms, and a leak in the noise
```python
import jax
import numpy as np
from radtrax.retrieval.matched_filter import (
    apply_image, detection_threshold, estimate_cov_empirical, estimate_mean, score_std,
)
from scipy.ndimage import label
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
H, W, B = 300, 400, 20
t = -2e-5 * np.linspace(0, 1, B) * (1 + np.sin(np.arange(B)))  # ln(light) per ppm m

# ln(light) of clean ground: brightness, the instrument, and a few odd pixels
odd = np.where(rng.random((H, W, 1)) < 0.01, 4.0, 1.0)
clean = 0.2 * rng.normal(size=(H, W, 1)) + 0.006 * odd * rng.normal(size=(H, W, B))
mu = estimate_mean(clean)
sigma = estimate_cov_empirical(clean, mu)
score = np.asarray(apply_image(clean, mu, sigma, t))           # ppm m             (H, W)
noise = float(score_std(sigma, t))
print(f"noise {noise:.0f} ppm m, measured {score.std():.0f}")

for p in (1e-2, 1e-3, 1e-5):
    line = float(detection_threshold(p, sigma, t))
    print(f"line at {line / noise:.2f} noises: {(score > line).sum():5d} clean pixels cross it, {p * H * W:7.1f} expected")


def finds(values, line, least):
    """Groups of at least so many touching pixels above a line."""
    names, n = label(values > line, np.ones((3, 3)))
    sizes = np.bincount(names.ravel(), minlength=n + 1)[1:]
    return names, 1 + np.flatnonzero(sizes >= least)


# a leak in a wind of 3 m/s, pixels of 39 m: ppm m that 1 kg/h makes
pixel, wind, unit = 39.0, 3.0, 6.46e-7                         # m, m/s, kg m⁻² per ppm m
x, y = (np.arange(40) + 0.5) * pixel, (np.arange(21) - 10) * pixel
width = 0.08 * x / np.sqrt(1 + 1e-4 * x)
share = norm.cdf((y[:, None] + pixel / 2) / width) - norm.cdf((y[:, None] - pixel / 2) / width)
plume = share / (3600 * wind * pixel * unit)                   # (21, 40)

for z, least in ((3, 1), (4, 1), (3, 5)):
    false = len(finds(score, z * noise, least)[1])
    seen = []
    for rate in (100, 200, 400, 800):
        hit = 0
        for _ in range(100):
            r, c = rng.integers(0, H - 21), rng.integers(0, W - 40)
            names, good = finds(score[r : r + 21, c : c + 40] + rate * plume, z * noise, least)
            hit += bool(np.isin(names[10, :8], good).any())          # on the axis, near the source
        seen.append(hit)
    print(f"{least} pixel(s) above {z}: {false:3d} false finds; found of 100, 200, 400, 800 kg/h: {seen} %")
```
:::

(ftm-smallest-plume-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the made-up plume looks like a real one | wind turns and gusts, and real plumes are ragged | fewer finds than we promise, or more | plumes from a turbulence model, [chapter 4](#ftm-ch4) |
| the clean ground is clean | small leaks that nobody has published | "false" finds that are true | a second pass on another day |
| the same noise everywhere | dark ground, shadow, haze | false finds on dark patches | a noise for each pixel |
| the leak is on when the satellite comes | many leaks come and go | nothing there | [more visits](#ftm-who-sees-what) |
| one scene tells you the false alarms | every desert has other odd ground | another count, by factors | count again, for each scene |

If you remember one thing: **a detection limit is a point on a curve. It needs a chance, a wind, and a number of false alarms.**

That was one ground for the whole scene. [Chapter 13](#ftm-ch13) gives each piece of ground its own.

(ftm-smallest-plume-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\hat\alpha$ | the score of a pixel | $\mathbb{R}$ | ppm·m |
| $\sigma_\alpha$ | the noise of the score | $\mathbb{R}_{>0}$ | ppm·m |
| $p_\text{fa}$ | the chance that a clean pixel crosses the line | $(0, 1)$ | — |
| $z_\text{fa}$ | how many noises the line sits above zero | $\mathbb{R}$ | — |
| $\Phi$ | the cumulative of the bell curve | $[0, 1]$ | — |
| $\mathbf{r}$ | what's left of the logarithm of the light without ground and gas | $\mathbb{R}^{D_b}$ | — |
| $q$ | the leftover, against what noise would leave | $\mathbb{R}_{\geq 0}$ | — |

:::

:::{dropdown} Words

- **False alarm**: clean ground that crosses the line.
- **Miss**: a leak that doesn't.
- **Probability of detection**: the share of leaks of one size that are found.
- **Detection limit**: the leak that's found with a certain chance, at a certain wind.
- **Stripes**: columns of a map that are too high or too low, because each detector element has its own zero.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-matched-filter/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-matched-filter). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The twelve plumes come with it, from Carbon Mapper.
