---
title: "17.2 · One threshold: fixed, percentile, Otsu"
subtitle: "Follow the methane · draw the plume"
short_title: "17.2 One threshold"
description: "Where does the plume end? The simplest answer is a line: everything above it is plume. Four rules put the line in very different places. Otsu's rule, the textbook one, marks half of a real desert, because it looks for two groups of pixels and a plume is almost never one of them."
label: "ftm-one-threshold"
date: "2027-01-01"
keywords: ["methane", "threshold", "Otsu", "percentile", "false alarms", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

One line on a smoothed map is the simplest way to draw a plume. But who sets the line? We try four rules in the Syrian desert. Otsu's rule puts it at −0.02 noises and marks 90,595 of 183,140 pixels as plume. The top 1 % gives every scene 1 % of plume, also the empty ones. Three times the noise gives 92 false pieces, where noise with a bell curve would give about 15. Only a line that is set by counting false pieces keeps its promise. It has a price, though: the line that finds a plume is twice as high as the line that draws it best.

+++

(ftm-one-threshold-problem)=
## The problem

In [17.1](#ftm-smooth) we blurred the filter's map of the desert, and the plumes stood out. Now we have to say yes or no for each pixel.

The natural way is a **threshold**: a line on the score. Above it, plume. Below it, ground. All that's left is to choose one number, and people have been choosing it for fifty years in a dozen ways. If you've ever turned a map of sea ice concentration into an ice edge at 15 %, you've done it too. And you've probably wondered who came up with 15.

### Running example: the blurred desert

It's the map of [17.1](#ftm-smooth): the Syrian desert with simulated leaks in it, blurred with a Gaussian of 1.25 pixels. All lines are in noises of the unblurred map. The blur leaves about 0.31 of a noise in the clean ground.

(ftm-one-threshold-idea)=
## The idea

**ELI5: how dark is a stain?** You squinted at the tablecloth. Now you decide how dark is dark enough. You could say "twice as dark as the cloth". You could say "the darkest hundredth of the cloth is stain". Or you could take a clean cloth first, find out how dark its pattern gets, and choose something darker than that.

The last one is work, because you need a clean cloth. It's also the only one that knows what the pattern does.

:::{prf:algorithm} One line for a map
:label: ftm-one-threshold-alg

**Input:** a smoothed map $\mathbf{s}$.

1. Look at the histogram ([Step 1](#ftm-one-threshold-step-1)).
2. Choose the line $\tau$ with a rule ([Step 2](#ftm-one-threshold-step-2), [Step 3](#ftm-one-threshold-step-3)).
3. Keep the pixels above it: $\hat{m}_i = 1$ if $s_i > \tau$.
4. Count what it draws in clean ground ([Step 4](#ftm-one-threshold-step-4)).
:::

::::{figure}
:label: fig-ftm-one-threshold-field

:::{anywidget} figures/one_threshold.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "A piece of desert, 180 by 260 pixels, with six leaks. A slider moves the line. At 1.4 noises five of six leaks of 548 kilograms an hour are found with two false pieces, and the overlap is 0.20. A lower line draws more of the plumes and adds false pieces everywhere"
}
:::

Find the line at which the plumes look right. Then count the pieces where there's no gas.
::::

(ftm-one-threshold-rules)=
## Four rules for one number

(ftm-one-threshold-step-1)=
### Step 1: Look at the histogram

Most pixels are ground, so the histogram has one big hill at zero. The plume's pixels are a small hill at its foot. Here it holds 4,000 pixels of 183,140 or 2 %, and that's with 24 leaks of 965 kg/h in one scene. It's far more than you'd ever meet.

::::{figure}
:label: fig-ftm-one-threshold-bars

:::{anywidget} figures/one_threshold.mjs
:css: figures/start.css

{
  "figure": "bars",
  "alt": "Two histograms on a scale of powers of ten: the pixels without our gas make a tall narrow hill around zero, and the pixels of plumes a low wide one between 0 and 7 noises. Otsu's line sits at minus 0.02, in the middle of the tall hill. The other lines sit at 0.93, 0.98 and 1.4"
}
:::

Press the four rules, and watch where the line lands. The ground's hill has a long right foot.
::::

(ftm-one-threshold-step-2)=
### Step 2: Three rules that only look at the map

**A multiple of the noise.** Measure the spread of the map and go up three of them. For a bell curve, one pixel in 740 is above. Here that line is at 0.93.

**A percentile.** Take the brightest 1 % and call it plume.

**Otsu's rule** [@otsu1979]. Split the pixels in two groups so that the groups differ as much as possible:

:::{important} Otsu's threshold

$$
\tau^\star = \arg\max_\tau\; \omega_0\, \omega_1\, (\mu_1 - \mu_0)^2
$$ (ftm-one-threshold-eq-otsu)

$\omega_0$ and $\omega_1$ are the shares of pixels below and above $\tau$, and $\mu_0$ and $\mu_1$ their mean scores.
:::

Look at the product $\omega_0 \omega_1$. It's largest when both groups have half of the pixels. Otsu was made for text on paper or cells on a slide, where the two groups are both large. Give it a picture that is all ground, and it cuts the ground in half.

(ftm-one-threshold-step-3)=
### Step 3: A rule that looks at clean ground

Our own rule from [17.1](#ftm-smooth-step-4) needs clean ground. Lower the line until ten false pieces of five touching pixels appear, and stop. It lands at 1.40.

And if you have no clean ground? Turn the map upside down, as in [16.2](#ftm-unet-turned). There's no gas below zero, so everything you find there is false. The line that leaves ten pieces in the upside-down map is at 1.39, if we look at the same clean ground, and at 1.54 in the whole scene, where we pretend not to know of any plume. Close enough to be useful. It's a bit of luck, though. At a line of 1.0 the clean ground has 76 false pieces, and the upside-down map only 22.

(ftm-one-threshold-step-4)=
### Step 4: What they draw when there's nothing

| Rule | line, noises | false pieces | false pixels |
|---|---:|---:|---:|
| Otsu | −0.02 | 458 | 90,595 |
| the top 5 % | 0.61 | 220 | 8,764 |
| three times the noise | 0.93 | 92 | 2,174 |
| the top 1 % | 0.98 | 84 | 1,721 |
| the top 0.1 % | 1.70 | 9 | 175 |
| upside down | 1.39 | 11 | 346 |
| ten false pieces | 1.40 | 10 | 339 |

These are the clean parts of the desert without any leak of ours.

- **Otsu** marks half of the desert.
- **A percentile** always marks its share. An empty scene gets its 1 % of plume, and a scene with a blowout gets 1 % as well.
- **Three times the noise** gives 2,174 pixels, where a bell curve promises 250. The ground isn't a bell curve, as [13.6](#ftm-heavy-tails) showed.

(ftm-one-threshold-otsu)=
## Can Otsu be saved?

Otsu needs two groups of similar size. So give it a small square with the plume in the middle.

::::{figure}
:label: fig-ftm-one-threshold-squares

:::{anywidget} figures/one_threshold.mjs
:css: figures/start.css

{
  "figure": "squares",
  "alt": "Overlap of Otsu's mask, and of a line at 0.7 noises, with the part of the plume in the square, and the plume's share of the square, against the side of the square. Up to a side of 20 pixels the plume fills a third or more and the overlap is 0.72 for both. At 100 pixels the plume fills 4 percent and the overlap is 0.47, at 300 pixels it is 0.31"
}
:::

Leaks of 965 kg/h, and only the part of each that lies in the square. The larger the square, the more odd ground is in it, and the worse both do.
::::

It works. In a square of 20 pixels the overlap is **0.72** on average. But look at the grey curve: a plain line at 0.7 noises does just as well in the same square. And a square of 20 pixels cuts off a quarter of the plume, so these overlaps are only good for comparing the two. Otsu has one advantage left: nobody had to tell it the 0.7. But somebody had to tell it where the plume is, and how large.

More contrast doesn't rescue it either. We made up maps of 400,000 pixels with a second hill far to the right, 8 noises away. With 1 % of the pixels in that hill, Otsu still cut through the ground. With 3 % it found the gap.

(ftm-one-threshold-two)=
## The line that finds isn't the line that draws

Here's the real trouble with one line.

::::{figure}
:label: fig-ftm-one-threshold-best

:::{anywidget} figures/one_threshold.mjs
:css: figures/start.css

{
  "figure": "best",
  "alt": "Overlap with the truth against the line, for leaks of 311, 965 and 3,000 kilograms an hour. The curves peak near 0.5 and 0.7 noises, far to the left of the line for ten false pieces at 1.4"
}
:::

The purple line is the one that keeps the promise. The peaks of the curves are all to its left.
::::

To draw leaks of 965 kg/h best, the line should be at 0.7 noises. There the overlap is 0.62. But at 0.7 there are 174 false pieces in the desert. The promise of ten needs 1.4, and the overlap falls to 0.53. For small leaks it's worse: 0.41 at best, 0.14 with the promise.

::::{figure}
:label: fig-ftm-one-threshold-worth

:::{anywidget} figures/one_threshold.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Overlap and share found for four rules against the size of the leak. At 548 kilograms an hour: ten false pieces 0.37, three times the noise 0.50, the top 1 percent 0.36, Otsu 0.14. Three times the noise and the top 1 percent find more leaks than ten false pieces do, Otsu fewer"
}
:::

Two of these rules are bolder than ten false pieces, so they find more. Otsu finds less, since most of its pieces were there without the leak. Only blue keeps the promise by design.
::::

So three times the noise *draws* better than our careful line, at every size. It also fills the desert with 92 pieces that aren't plumes. Percentiles have another flaw: they can't draw more than their share. With large leaks the top 1 % is full before the plumes are, and the overlap stops at 0.41.

(ftm-one-threshold-code)=
## The code

:::{dropdown} Four lines for one map
```python
import numpy as np
from geoops.segment import otsu_threshold
from plumax.geo import PlumeMask
from scipy.ndimage import gaussian_filter, label

rng = np.random.default_rng(0)


def scene(with_plume):
    """Scores of 200 x 200 pixels, blurred, with or without a plume in the middle."""
    x, y = np.arange(200), np.arange(200)[:, None] - 100
    wide = 1.5 + 0.1 * np.maximum(x - 80, 0)
    gas = np.where(x > 80, 20 * np.exp(-0.5 * (y / wide) ** 2) / wide * np.exp(-(x - 80) / 40), 0)
    return gaussian_filter(rng.normal(size=gas.shape) + with_plume * gas, 1.25), gas > 0.2


def pieces(mask):
    return label(mask, np.ones((3, 3)))[1]


empty, _ = scene(False)
lines = np.arange(1.5, 0, -0.01)                                # down until two false pieces appear
counts = [pieces(PlumeMask(threshold=z, min_area_px=5)(empty)) for z in lines]
promise = lines[next(k for k, n in enumerate(counts) if n > 1) - 1]

for with_plume in (False, True):
    m, truth = scene(with_plume)
    print("with a plume" if with_plume else "empty ground")
    rules = {"three times the noise": 3 * m[:, :70].std(), "top 1 %": np.quantile(m, 0.99),
             "Otsu": otsu_threshold(m), "counted on clean ground": promise}
    for name, z in rules.items():
        on = PlumeMask(threshold=float(z), min_area_px=5)(m) > 0
        iou = (on & truth).sum() / (on | truth).sum()
        print(f"  {name:24s} line {z:5.2f}  {pieces(on):3d} pieces  overlap {iou * with_plume:.2f}")
```
:::

On empty ground Otsu's line is at 0.00, and with a plume it jumps to 1.66. That's in the middle of the plume, so the overlap is only 0.16. Three times the noise gets 0.42 and the line counted on clean ground 0.39, and that one is at 0.75 both times.

(ftm-one-threshold-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| clean ground like the rest | the clean part is sand, the rest a town | false pieces in the town | a line per kind of ground, [13.1](#ftm-clusters) |
| the map has one noise | a noisier edge of the detector | false pieces in stripes | divide by the local noise first |
| no gas below zero | ground that looks like the opposite of methane | upside down gives too many | compare both ways |
| the line that finds also draws | always, for faint tails | masks that are too small | two lines, [17.3](#ftm-two-thresholds) |

If you remember one thing: **a threshold isn't a property of the plume. It's a promise about the ground, and you can only make it by looking at the ground.**

Next, in [17.3](#ftm-two-thresholds), we use one line to find and another to draw.

(ftm-one-threshold-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$ | the smoothed map | $\mathbb{R}^{N_y \times N_x}$ | noises |
| $\tau$ | the line | $\mathbb{R}$ | noises |
| $\hat{m}_i$ | is pixel $i$ drawn? | $\{0, 1\}$ | — |
| $\omega_0, \omega_1$ | the shares of pixels below and above the line | $[0, 1]$ | — |
| $\mu_0, \mu_1$ | their mean scores | $\mathbb{R}$ | noises |

:::

:::{dropdown} Words

- **Threshold**: a line on the score, above which a pixel counts as plume.
- **Percentile**: the line that leaves a given share of all pixels above it.
- **False piece**: a piece of five touching pixels or more where there is no gas of ours and no published plume.
:::

`PlumeMask` in `plumax.geo` cuts at a fixed line, at a percentile or with Otsu's rule, and drops small pieces. `otsu_threshold` is in `geoops.segment`.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
