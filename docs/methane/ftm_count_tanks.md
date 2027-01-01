---
title: "22.5 · Outlines: segment the pad, count the tanks"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.5 Outlines and tanks"
description: "A U-Net draws the outline of every well pad, and that works. Then we ask how many tanks stand on each one, though a tank is smaller than a pixel. The network's own count is poor. A ridge regression on a few numbers of the pad does better, and the numbers that help most come from radar."
label: "ftm-count-tanks"
date: "2027-01-01"
keywords: ["methane", "segmentation", "U-Net", "storage tank", "counting", "sub-pixel", "ridge regression", "geonnax"]
abbreviations:
  IoU: intersection over union, the overlap of two shapes
---

+++ {"part": "abstract"}

Boxes say where a pad is. Outlines say what shape it has, and tanks on it say something about how it may leak. We take the U-Net of [22.4](#ftm-where) and give it two more maps to draw: *is this pixel part of a pad?* and *how many tanks are in this pixel?* The outlines overlap the open map's by 0.55, and with small pads that's better than it sounds. The tanks are harder: the typical one is 4.5 m wide, and a pixel is 10 m. On 583 pads that it hasn't seen the network is off by 2.0 to 2.5 tanks a pad, no better than a straight line that only knows the size of the pad (2.3). With colours the line gets to 1.9, which is no better than saying "no tanks" for every pad. Only radar brings it down to 1.6. So we can't count tanks at 10 m. But we can tell a busy pad from an empty one.

+++

(ftm-count-tanks-problem)=
## The problem

Why would you want to know the tanks? Because tanks leak in their own way. [22.1](#ftm-from-above) named the hatches and valves. Here's how it works: gas comes out of the oil when it's filled into a tank, and it leaves through the hatch on the roof. A pad with ten tanks and a pad with a bare well head are two different suspects. [Chapter 24](#ftm-ch24) asks whose plume it is, and what stands at each site is one of its clues.

A box can't tell. So now we want two things:

1. the **outline** of each pad, pixel by pixel,
2. the **number of tanks** on it.

The first is a normal job for a network. The second is nearly unfair, and that's why it's interesting.

### Running example: the test ground of 22.4

The same 15 by 30 km in the Delaware Basin. It has 583 pads on the open map, and 1,119 tanks. They stand on only 185 of the pads. The rest have none, or nobody has drawn them.

(ftm-count-tanks-idea)=
## The idea

**ELI5: colouring in, and counting sheep from a hill.** Outlines are like a colouring book without lines: colour every spot that belongs to a pad. If two pads touch, your colours run together, so you need to know where one ends.

And tanks are like sheep on a far hill. You can't see single animals, only that some of the grass looks a bit whiter. "About a dozen," you say. You don't count, you *estimate* from how white it is.

That second trick is an old one in remote sensing. Sea ice cover works like it: no satellite radiometer sees single floes in its 25 km pixel. It sees how bright the pixel is, and somebody has worked out what that means in per cent.

:::{prf:algorithm} Outlines, then tanks
:label: ftm-count-tanks-alg

**Input:** a picture, and outlines and tanks of the open map to learn from.

1. Train the network to say for each pixel how likely it's a pad ([Step 1](#ftm-count-tanks-step-1)).
2. Cut pads that touch ([Step 2](#ftm-count-tanks-step-2)).
3. Let it also say how many tanks are in each pixel, and add up over the pad ([Step 3](#ftm-count-tanks-step-3)).
4. Compare that with a simple rule ([Step 4](#ftm-count-tanks-step-4)).
:::

(ftm-count-tanks-how)=
## Outlines

(ftm-count-tanks-step-1)=
### Step 1: Pad or not, pixel by pixel

The network is `UNet` from `geonnax`, as in [16.2](#ftm-unet). In short: it makes the picture smaller step by step to see what's around, then larger again to get the edges right, with a copy of each size handed across [@ronneberger2015].

Its map gives each pixel $i$ a chance $q_i$. With $y_i = 1$ for a pixel inside an outline and 0 outside, it learns from:

:::{important} A loss for masks

$$
\begin{aligned}
\mathcal{L} = &- \frac{1}{n} \sum_i \ln P(y_i) \\
&+ 1 - \frac{2 \sum_i q_i y_i}{\sum_i q_i + \sum_i y_i}
\end{aligned}
$$ (ftm-count-tanks-eq-dice)

$P(y_i)$ is $q_i$ on a pad and $1 - q_i$ elsewhere. The second line is called the Dice loss.
:::

The first line asks each pixel on its own. Since most pixels are desert, a network could please it with "nothing anywhere". The second line doesn't allow that: with no overlap it stays at 1, however much desert is right.

::::{figure}
:label: fig-ftm-count-tanks-masks

:::{anywidget} figures/count_tanks.mjs
:css: figures/start.css

{
  "figure": "masks",
  "alt": "Three pieces of the test ground, 1.2 km wide, with the pixels that the network calls a pad and the outlines of the open map. A slider sets how sure it must be"
}
:::

Move the slider. The edges hardly change, since most pixels are either clearly in or clearly out.
::::

On all of the test ground the mask and the outlines overlap by 0.55 (IoU). That sounds like half wrong. But remember that the pads are small. Take one that's 8 pixels wide, and draw it one pixel too large on each side: 100 pixels instead of 64. The overlap is 0.64, and nobody would call that a bad drawing.

(ftm-count-tanks-step-2)=
### Step 2: Cut what touches

Pixels have no names. If two pads share an edge, their pixels make one piece.

We know a way out from [17.6](#ftm-touching): start from a seed in each and let them grow until they meet. There the seeds were the peaks of the gas. Here they're the finds of [22.4](#ftm-where).

::::{figure}
:label: fig-ftm-count-tanks-split

:::{anywidget} figures/count_tanks.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "The mask of three pieces of the test ground, with one colour for each piece. Where two pads touch, splitting by the finds of tutorial 22.4 gives each its own colour"
}
:::

In the second place, compare the two buttons.
::::

It helps, but not by much: of the 583 pads, pieces that touch find 401 to 429 (in three trainings), and split pieces 406 to 439. Most pads in this desert stand alone. In a crowded field it would matter more.

(ftm-count-tanks-counting)=
## Tanks

(ftm-count-tanks-step-3)=
### Step 3: How many tanks are in a pixel?

First, try it yourself.

::::{figure}
:label: fig-ftm-count-tanks-tanks

:::{anywidget} figures/count_tanks.mjs
:css: figures/start.css

{
  "figure": "tanks",
  "alt": "Three pads of 400 metres around, as Sentinel-2 sees them, with the tanks of the open map as small circles that can be shown or hidden. They sit on slightly darker pixels"
}
:::

Each circle has the size of a usual tank. It takes six of them to cover the area of one pixel.
::::

You see a dark smudge. A tank is darker than the pale pad, its shadow too, and so the pixel gets a little darker. That's all there is.

So we don't ask the network "where is a tank?". We ask: how many, on average, in a pixel that looks like this? Call its answer $\lambda_i$, a number like 0.3. Then the tanks on a pad are the sum over its pixels, and the loss is the one for counts:

:::{important} A loss for counts

$$
\begin{aligned}
\mathcal{L} &= \sum_i \left( \lambda_i - k_i \ln \lambda_i \right) \\
\hat{K} &= \sum_{i \in \text{pad}} \lambda_i
\end{aligned}
$$ (ftm-count-tanks-eq-poisson)

$k_i$ is the number of tanks that the open map has in pixel $i$, and $\hat{K}$ our guess for the pad.
:::

It's the negative logarithm of a Poisson distribution, without the part that doesn't depend on $\lambda$. It's smallest for $\lambda_i = k_i$. And a nice thing about it: a network that isn't sure where in the dark smudge the tanks are can spread them over five pixels, and the sum is still right.

(ftm-count-tanks-step-4)=
### Step 4: Against a simple rule

Now a rival without a network. For each pad we write down a few numbers: its size. Then the mean and scatter of each colour inside it, and how many of its pixels are clearly darker than the rest. And in a third version, how loud it is in radar, which we explain in [22.6](#ftm-beyond-colour). From those a straight line guesses the tanks: a sum with weights, fitted to the 2,221 pads outside the test and the practice ground. (It's a ridge regression: least squares, with a small price on large weights.)

It has one advantage, which we should say aloud: it's told where the pads are. So is the network here. We add up its tanks inside the *map's* outlines, so that both answer the same question.

::::{figure}
:label: fig-ftm-count-tanks-errors

:::{anywidget} figures/count_tanks.mjs
:css: figures/start.css

{
  "figure": "errors",
  "alt": "How many tanks a pad each way of counting is off: the same number for every pad 3.0, from the size 2.3, with colour 1.9, with radar 1.6, with both 1.6, and the network's map of tanks 2.0"
}
:::

Point at a bar. "Where there are tanks" is the harder half of the question.
::::

| | tanks off, a pad | where there are tanks | tells a pad with tanks from one without |
|---|---|---|---|
| no tanks on any pad | 1.9 | 6.0 | 50 % |
| the same number for every pad | 3.0 | 3.9 | 50 % |
| size of the pad | 2.3 | 3.9 | 69 % |
| size and colour | 1.9 | 3.1 | 74 % |
| size and radar | 1.6 | 2.8 | 80 % |
| size, colour and radar | 1.6 | 2.6 | 78 % |
| the network, three trainings | 2.0 to 2.5 | 4.4 to 4.5 | 65 to 67 % |

Careful with the first column. Two pads in three have no tanks on the map, so always saying "none" is off by only 1.9. Only the two rules with radar clearly beat that. The other two columns say more, and there **the network is last**. A straight line with the same colours beats it. One reason may be that we gave it little to learn from: tanks are one job among five in the same training, and they sit in very few pixels. We didn't try to give tanks a network of their own. But a straight line costs a second, and it tells you that a better answer was there to be had.

::::{figure}
:label: fig-ftm-count-tanks-guess

:::{anywidget} figures/count_tanks.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "Tanks guessed against tanks on the open map, a point for each pad of the test ground. Large numbers are guessed too low by every rule"
}
:::

The dashed line is a perfect guess. Look at the column over zero, and at the right end.
::::

Two things to see. Pads with about twenty tanks get nine from the best rule, and fewer than four from the network: whoever is unsure pulls everything towards the middle. And over zero there's a whole column of points. Some are plain errors. But we've learned in [22.2](#ftm-open-maps) what a hole in the map looks like. Somebody may have drawn the pad and left out its tanks, and then the guess is right and the "truth" is wrong. We can't tell which from here.

**What can you do with it?** Don't write "this pad has 7 tanks" in a report. But take a pad with tanks and one without, and ask which is which. With radar the rule gets it right 80 % of the time. To decide where to fly first, that's worth a lot.

(ftm-count-tanks-code)=
## The code

Why is a sum of small numbers a good way to count? Here are made-up pads with tanks smaller than a pixel. Each tank darkens its pixel a little, and there's noise. We compare counting dark pixels with adding up rates.

:::{dropdown} Count things that are smaller than a pixel
```python
import numpy as np

rng = np.random.default_rng(0)
pads, pixels = 400, 64                                       # 8 by 8 pixels each
part = np.pi / 4 * 4.5**2 / 10**2                            # of a pixel that one tank covers


def look(tanks, noise=0.01, pad=0.46, tank=0.20):
    """What a pixel sends back, when a part of it is tank and the rest is pad."""
    return pad - (pad - tank) * part * tanks + rng.normal(0, noise, tanks.shape)


def draw(n):
    """Pads with 0 to 20 tanks, which stand in five pixels."""
    many = rng.integers(0, 21, n)
    tanks = np.zeros((n, pixels), int)
    for row, k in zip(tanks, many):
        np.add.at(row, rng.choice(pixels, 5, replace=False)[rng.integers(0, 5, k)], 1)
    return tanks, look(tanks)


tanks, light = draw(pads)
# learn the mean number of tanks in a pixel of each brightness, as a table
edges = np.quantile(light, np.linspace(0, 1, 60))
group = np.digitize(light, edges[1:-1])
rate = np.bincount(group.ravel(), tanks.ravel()) / np.bincount(group.ravel())

new, light = draw(pads)
true = new.sum(1)
dark = (light < 0.46 - 0.03).sum(1)
added = rate[np.digitize(light, edges[1:-1])].sum(1)
print(f"one tank covers {part:.0%} of a pixel")
print(f"mean error: dark pixels {abs(dark - true).mean():.1f}, rates added up {abs(added - true).mean():.1f} tanks")
for low, high in [(0, 5), (8, 13), (16, 21)]:
    some = (true >= low) & (true < high)
    print(f"{low:2d} to {high - 1:2d} tanks: dark pixels {dark[some].mean():4.1f}, rates {added[some].mean():4.1f}, true {true[some].mean():4.1f}")
```
:::

Counting dark pixels can't say more than five, since the tanks stand in five pixels. It saturates. Adding up rates goes on, because a pixel with four tanks is darker than one with two. And the pull to the middle is here too: pads with few tanks are guessed a little high, full ones a little low.

(ftm-count-tanks-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| tanks are darker than the pad | white tanks on a dark pad | the count goes *down* with more tanks | train where the tanks look like yours |
| the map has all the tanks | somebody drew the pads only | many "false" tanks on empty pads | train on pads that have at least one |
| every pad is like the ones we learned from | another basin | the total is off by a factor | check the total on a few pads that you count by hand |
| two things in one smudge are both tanks | a compressor, a truck, a shadow | tanks on pads without any | sharper pictures, radar ([22.6](#ftm-beyond-colour)) |

And if you really need the number, buy a sharper picture. At 3 m a tank fills a pixel or more, so you have a fair chance to see each one ([22.1](#ftm-from-above)). The study of well pads and tanks used such pictures [@ramachandran2024].

If you remember one thing: **before you trust a network, ask what a straight line can do with the same picture.** Here the straight line won.

Radar has just helped us without an introduction. That's next, in [22.6](#ftm-beyond-colour), with heat and light at night.

(ftm-count-tanks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $q_i$ | chance that pixel $i$ is part of a pad | scalar | — |
| $y_i$ | 1 inside an outline of the map, 0 outside | $\{0, 1\}$ | — |
| $\lambda_i$ | mean number of tanks in pixel $i$ | scalar | tanks |
| $k_i$ | tanks that the map has in pixel $i$ | $\mathbb{N}$ | tanks |
| $\hat{K}$ | our guess for a pad | scalar | tanks |
| $n$ | pixels | $\mathbb{N}$ | — |

:::

:::{dropdown} Words

- **Segmentation**: saying for each pixel what it belongs to.
- **Mask**: the map of yes and no that comes out.
- **Overlap (IoU)**: shared area over joint area.
- **Dice loss**: one minus twice the shared area over the sum of both areas.
- **Poisson distribution**: how counts scatter around a mean rate.
- **Ridge regression**: a straight-line fit that keeps its weights small.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The pictures contain modified Copernicus Sentinel data, 2026. Pads and tanks are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0.
