---
title: "18.1 · What fools a filter"
subtitle: "Follow the methane · is it real?"
short_title: "18.1 What fools a filter"
description: "A matched filter asks one question: does this pixel look a bit like methane? Dark water, a solar park, a tired detector pixel and crushed stone all say yes. Here they are, one by one, with their light."
label: "ftm-fools"
date: "2027-01-01"
keywords: ["methane", "false positives", "matched filter", "plume vetting", "flares", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A filter that finds small plumes also finds things that aren't plumes. We lower the line until 30 false finds are left in each of three real scenes, and then we go and look at them. In the city, 19 of 30 lie on the darkest 5 % of the ground, most of it water by the look, where the sensor's own noise is as loud as a plume. In the fields we find a solar park, and a detector pixel that's a little broken. In the desert there are pads in an oil field. Flares do the opposite: they read as strongly *less* than nothing, and can hide the gas next to them.

+++

(ftm-fools-problem)=
## The problem

You've built a filter in [chapter 12](#ftm-ch12), made it better in [13](#ftm-ch13), and you have a map with 30 bright spots. You want to call somebody and say "you have a leak". Which of the 30 do you call about?

Oceanographers know this from satellite altimetry. A bump in the sea level map can be an eddy. It can also be rain under the satellite, a bit of sea ice, or an island in the footprint. You don't learn that from the map of bumps. You learn it from knowing **what else makes bumps**.

**What looks like methane to a filter, and isn't?**

### Running example: a city, fields and a desert

Three Tanager-1 scenes that we know from [13.1](#ftm-clusters): Buenos Aires with its landfill, the fields of Flevoland, and the oil fields near Deir ez-Zor in Syria. In each we lower the line until the clean ground has 30 groups of five touching pixels above it. That's 2.2 noises in the city, and 2.0 to 2.1 in the others. We call those groups **candidates**.

"Clean" means that nobody published a plume there, and that we keep away from the landfill. In the city we also drop what lies close to the landfill, since we can't say if it's gas.

(ftm-fools-idea)=
## The idea

**ELI5: the friend in the crowd.** You look for your friend in a busy station, and all you know is that they wear a red hat. So you find every red hat, a red balloon, and a fire extinguisher. Your eyes aren't bad. Your question was too short.

The filter's question is short too. It takes the light of a pixel in 56 or 57 channels, compares it with the average ground, and multiplies by one set of weights:

:::{important} What the filter asks

$$
\hat{\Delta X}_i = \mathbf{w}^\top \left( \ln \mathbf{y}_i - \boldsymbol{\mu} \right)
$$ (ftm-fools-eq-filter)

One number comes out, and there are many ways to make one number large.
:::

There are two kinds of ways. Either the pixel **really differs** from the average in a direction that overlaps with methane. Or it's just **noisy**, and among 90,000 pixels some are noisy in the wrong direction.

(ftm-fools-gallery)=
## The gallery

::::{figure}
:label: fig-ftm-fools-gallery

:::{anywidget} figures/fools.mjs
:css: figures/start.css

{
  "figure": "gallery",
  "alt": "Eight candidates, each with a piece of the filter's map, a photograph made from the same light, and the light against the wavelength next to that of the ground beside it: dark water, a bright roof, a solar park, a canal, a tired detector pixel, crushed stone, an oil pad, and a published plume"
}
:::

The black outline is the candidate. The shaded band on the right of the lower plot is where the filter looks.
::::

Go through them once, and look at the **lower plot** each time. We picked them by eye from the strongest finds, and the names are our reading of their light. Nobody went there to check.

- **Dark water and canals.** At 2,250 nm they send almost no light. We take its logarithm, and the logarithm of almost nothing jumps around a lot.
- **The solar park.** It's 152 pixels large, the biggest false find of the three scenes. The light is low up to 1,100 nm and then jumps up, which is what silicon does. It also has dips near 2,300 and 2,350 nm, like many plastics. Methane absorbs there too.
- **The tired detector pixel.** Each column of the picture comes from one column of the detector. In column 116 one channel near 2,370 nm gives too little. Four candidates lie in that column, far apart from each other.
- **Crushed stone.** Pads in the oil field have one dip near 2,345 nm. Carbonates have that dip, so limestone gravel is our guess.
- **The bright roof.** It reads 1,870 ppm·m and we can't explain it away. Keep it in mind. In [18.3](#ftm-ratio) its shape will fit methane rather well.

(ftm-fools-dark)=
## Dark pixels shout

How much of this is plain noise? We know the sensor's noise for each amount of light, because Planet publishes it. So we can work out how noisy the filter's answer must be in each pixel, from the light alone:

$$
\sigma_i^2 = \sum_b w_b^2 \, \frac{\sigma_b^2(y_{ib})}{y_{ib}^2}
$$ (ftm-fools-eq-own)

The fraction is the trick. In the logarithm, noise counts **relative to the light**. If the sensor's noise stays the same and the light is halved, the reading gets twice as noisy. The canal sends 6 % of the light of the field next to it.

::::{figure}
:label: fig-ftm-fools-loud

:::{anywidget} figures/fools.mjs
:css: figures/start.css

{
  "figure": "loud",
  "alt": "The false finds of each scene, by the noise of their own light and by how strongly they read. In the city nineteen lie on dark ground, with up to seven times the noise of the scene, and they are also the strongest. In the desert the false finds on dark ground are only a little noisier than the rest"
}
:::

Right of the dashed line, a pixel is noisier than the filter thinks.
::::

In the city the picture is clear. The strongest false finds are the darkest pixels, and their own noise is three to seven times the scene's. A reading of 15 noises is then a reading of two to five. (The very strongest one has 20, which comes down to 6.) Among 90,000 to 190,000 pixels two or three happen all the time. Five shouldn't, so noise doesn't explain the very strongest.

You can also see it in the gallery: next to the false plume on the water there are pixels that read strongly **negative**. Noise goes both ways. Gas doesn't.

If we divide each pixel by its own noise wherever that's larger than the scene's, 9 of the 30 stay above the line in the city and as many in the fields. So this is a cheap first test.

But look at the **desert**. Again half of them, 15 of 30, lie on the darkest 5 % of the ground, and this time their own noise is only 1.2 to 1.6 times the scene's. There it's the ground itself: dark pads and tracks that differ from sand in color. At least we think so. If we divide by each pixel's own noise, 19 of the 30 are still there.

(ftm-fools-library)=
## How common are such surfaces?

We can turn the question around. Take 2,671 surfaces that somebody measured in a laboratory or in the field: roofs, streets, soils, rocks and plants. Give each one to the filter as a pixel, and see what it reads, compared with the middle surface of its kind:

::::{figure}
:label: fig-ftm-fools-library

:::{anywidget} figures/fools.mjs
:css: figures/start.css

{
  "figure": "library",
  "alt": "The share of measured surfaces that read more than a given amount of false gas, for roofs and streets, soils and rocks, and plants, with the filter of each scene. In the city 7 percent of the roofs and streets read more than 900 ppm m"
}
:::

The dashed line starts at two noises of the city's filter, 900 ppm·m.
::::

With the city's filter, 7 % of the roofs and streets read more than two noises, and 3 % of the soils. One in a hundred reads more than 3,000 ppm·m, like a dense plume. Dry plants are the worst here, with 24 %. Now compare the scenes. The desert's filter has the lowest noise, so its line is low, and 24 % of the roofs get over it. Maybe it also matters that this filter never saw a roof, as it learned its background from sand. That part is a guess.

Take the numbers with some salt. These are pure surfaces, one per pixel. Real pixels of 30 m mix several, so they're less extreme.

(ftm-fools-flares)=
## Flares hide gas

Oil fields burn gas they can't sell, and a flare is a bright point at 2,300 nm even at noon. We expected flares in the list of false plumes. They aren't there, and here's why:

::::{figure}
:label: fig-ftm-fools-flares

:::{anywidget} figures/fools.mjs
:css: figures/start.css

{
  "figure": "flares",
  "alt": "Two flares in the desert and one in the city. In the filter's map each is a strongly negative spot. Its light is brighter than the ground at long wavelengths"
}
:::

Blue means less than nothing.
::::

The filter reads **minus** 16,700 ppm·m in the middle of the brightest one. We think it goes like this. Sunlight crosses the air twice before it reaches the satellite, and the air's own methane takes its share each time. Light from a flame starts at the ground and crosses the air once. So its methane lines are shallower, and to the filter that looks like *missing* gas. We haven't tested this explanation here.

It has a practical side. Flares burn methane, and bad flares let some of it escape. **If you look for the plume of a flare, don't look in the flare.** Look downwind, a few pixels away.

(ftm-fools-code)=
## The code

The block makes a small scene with a dark canal, and shows that a filter on the logarithm finds "plumes" on it without any gas in the picture.

:::{dropdown} A canal that shouts
```python
import numpy as np
from scipy.ndimage import label

rng = np.random.default_rng(1)
R, C, B = 120, 160, 12
k = np.abs(np.sin(np.linspace(0, 6, B))) * 1e-4                 # (B,), what 1 ppm m takes
ground = np.exp(rng.normal(size=(R, C, 1)) * 0.1)               # brightness of each pixel
ground[:, 70:73] *= 0.03                                        # a dark canal
sensor = 0.01                                                   # noise of the sensor
light = ground * np.exp(rng.normal(size=(R, C, 3)) @ rng.normal(size=(3, B)) * 0.01)
light = np.maximum(light + sensor * rng.normal(size=light.shape), 1e-3)

x = np.log(light).reshape(-1, B)
x = x - x.mean(0)
w = np.linalg.solve(np.cov(x.T), -k)
w = w / (w @ -k)                                                # reads ppm m
reads = (x @ w).reshape(R, C)
z = reads / np.median(np.abs(reads)) * 0.67                     # in noises of the scene

own = np.sqrt(((w * sensor / light) ** 2).sum(-1))              # eq. 2: each pixel's noise
own = own / np.median(own)


def finds(m, line=3, touch=3):
    names, _ = label(m > line, np.ones((3, 3)))
    size = np.bincount(names.ravel())[1:]
    return int((size >= touch).sum())


print("finds on the map:              ", finds(z))
print("finds in each pixel's own noise:", finds(z / np.maximum(own, 1)))
print("strongest reading, canal and elsewhere:",
      z[:, 70:73].max().round(1), np.delete(z, [70, 71, 72], 1).max().round(1))
```
:::

(ftm-fools-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pixel is as noisy as the scene | water, shadow, wet fields, low Sun | loud pixels in both colors | divide by the pixel's own noise, or leave the darkest ones out |
| all ground is a bit like the average | a solar park, a new roof, a gravel pad | a false plume with straight edges | test the **shape** of the absorption, [18.3](#ftm-ratio) |
| each detector pixel works | one channel drifts | candidates above each other in one column | count candidates per column |
| what nobody published isn't gas | almost everywhere | a "false" find that's real | look at it again on another day |
| light comes from the Sun | flares, fires, lava | strongly negative spots | look downwind of them |

If you remember one thing: **before you ask how strong a candidate is, ask what else would look like this.** Often the light outside of the methane band tells you in a second.

Next, in [18.2](#ftm-seeds), we start the real test. It needs two sets of pixels: some that have the gas, and some that don't and are otherwise the same.

(ftm-fools-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}_i$ | the light of pixel $i$ | $\mathbb{R}^{D_b}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\boldsymbol{\mu}$ | the average logarithm of the light | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{w}$ | the filter's weights | $\mathbb{R}^{D_b}$ | ppm·m |
| $\hat{\Delta X}_i$ | the gas that the filter reads | $\mathbb{R}$ | ppm·m |
| $\sigma_b(y)$ | the sensor's noise in channel $b$ at light $y$ | $\mathbb{R}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\sigma_i$ | the noise of the reading, from the pixel's own light | $\mathbb{R}$ | ppm·m |

:::

:::{dropdown} Words

- **Candidate**: five or more touching pixels above the line. Gas or not, we don't know yet.
- **False find**: a candidate in ground where nobody knows of a leak.
- **Noise (of a scene)**: the spread of the filter's readings over clean ground.
- **Vetting**: testing a candidate with a question that the filter didn't ask.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes are by Carbon Mapper and come with Planet's scenes. The measured surfaces are the ones of [14.3](#ftm-simulated-ground).
