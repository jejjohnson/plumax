---
title: "17.14 · Excursion sets of a GP field"
subtitle: "Follow the methane · draw the plume"
short_title: "17.14 Excursion sets"
description: "Being 95 % sure of each pixel isn't being 95 % sure of the region. We put a Gaussian process under the map, draw many fields from it, and keep the pixels that are above a level together. For gas that is smooth, as the process assumes, the promise holds. For ragged plumes with sharp edges it nearly holds, if you forgive two pixels."
label: "ftm-excursion"
date: "2027-01-01"
keywords: ["methane", "Gaussian process", "excursion set", "uncertainty", "segmentation", "Matern"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

All masks of this chapter say "here is gas". None says "here I'm sure". We write the gas as a smooth random field, a Gaussian process, under noise that hangs together as the desert's does. Then we look for the largest region where the gas is above half a noise *everywhere at once*, with 95 % probability. If the truth is such a field, 96 % of our regions are right everywhere. Under real, ragged plumes only 7 % are, at 965 kg/h. The fault is small: 91 % have no pixel further than two from true gas. And caution is dear. The region holds 27 % of the true pixels at that size, and next to nothing at 311 kg/h.

+++

(ftm-excursion-problem)=
## The problem

A mask gets used. Somebody sends a team to look for a pipe, or writes to a company, or starts a case. Then the question isn't "what's your best guess?" but **"where are you sure?"**

You could take a probability for each pixel and keep those above 95 %. It sounds right. But each of these pixels may be wrong one time in twenty. In a region of a hundred pixels that's up to five wrong ones, and if they were independent, you could be almost certain that there's at least one. So you can't say "I'm 95 % sure of this region".

Oceanographers meet the same question. Where is the sea surface more than 1 °C warmer than normal, as a region you'd put your name to?

### Running example: squares around our leaks

We take squares of 96 pixels, 3.8 km, around leaks of 311 to 1,700 kg/h in the Syrian desert. We ask where the gas is above 0.5 noises. And we want the answer for the region, not for its pixels.

(ftm-excursion-idea)=
## The idea

**ELI5: a walk over ice.** You want to cross a frozen lake. For each step you're 95 % sure that it holds. Would you walk a hundred steps? What you want is a path that holds as a whole. But there's good news. If one step holds, the next one likely holds too, since it's the same ice.

So we need to know how much the pixels share their luck:

::::{figure}
:label: fig-ftm-excursion-coins

:::{anywidget} figures/excursion.mjs
:css: figures/start.css

{
  "figure": "coins",
  "alt": "The chance that all pixels of a region are right against its size. If each is right with 95 percent and they're independent, a region of 100 pixels is right with 1 percent. If 20 pixels share their luck, it is 77 percent"
}
:::

Raise the second slider: neighbours that share their luck save you.
::::

:::{prf:algorithm} A region that you can be sure of
:label: ftm-excursion-alg

**Input:** a map, how its noise and the gas vary over the distance, and a level $u$.

1. Learn the noise from empty ground, and the gas from practice leaks ([Step 1](#ftm-excursion-step-1)).
2. Draw many fields that agree with the map ([Step 2](#ftm-excursion-step-2)).
3. Start with the surest pixel and add one after the other. Stop when fewer than 95 % of the draws have *all* of them above $u$ ([Step 3](#ftm-excursion-step-3)).
:::

(ftm-excursion-field)=
## A field under the map

(ftm-excursion-step-1)=
### Step 1: The gas and the noise, wave by wave

Map = gas + noise, and both are random fields:

$$
\begin{aligned}
\mathbf{s} &= \mathbf{g} + \boldsymbol{\varepsilon} \\
\mathbf{g} &\sim \mathcal{GP}(0, k_{\text{Matérn-3/2}}) \\
\boldsymbol{\varepsilon} &\sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_\varepsilon)
\end{aligned}
$$ (ftm-excursion-eq-model)

One thing that [17.12](#ftm-neighbours-sure) got wrong: it took each pixel's noise for its own. So here we measure how the noise hangs together. We cut empty squares from the desert and look at their waves: the longest carry **ten times** the variance of the shortest, 7.8 against 0.75. That's stripes and odd ground.

For the gas, the practice leaks choose a strength and a length. The length is 2 pixels for all sizes. The strength is 0.2 noises at 311 kg/h and 0.7 at 1,700. So we use the true size of each leak to choose its field. In real life you'd have to guess that from the map.

A square of 96 by 96 has 9,216 unknowns. As a matrix that's 85 million numbers. But if we wrap the square round, each wave stands alone, and all we need is a Fourier transform. The best guess keeps a share of each wave:

$$
\hat{g}_k = \frac{S_k}{S_k + N_k}\, s_k
$$ (ftm-excursion-eq-wiener)

$S_k$ and $N_k$ are the variances of gas and noise in wave $k$. You may know it as the **Wiener filter**. Optimal interpolation of sea level does the same, with a covariance in place of the waves.

(ftm-excursion-step-2)=
### Step 2: Draw fields that agree with the map

One guess isn't enough, as it's too smooth. We draw a gas field from the prior, draw a noisy map of it, and see what the filter makes of *that*. The error it makes there is an example of the error it makes on the real map. Add it to the guess:

$$
\mathbf{g}' = \hat{\mathbf{g}}(\mathbf{s}) + \mathbf{g}_0 - \hat{\mathbf{g}}(\mathbf{g}_0 + \boldsymbol{\varepsilon}_0)
$$ (ftm-excursion-eq-matheron)

It's called **Matheron's rule**. Each draw costs a few Fourier transforms.

(ftm-excursion-step-3)=
### Step 3: Together

Now the region. Order the pixels by how sure each one is. Take the first. In how many draws is it above the level? Add the second. In how many draws are *both* above? Go on, and the share only falls. Where it passes 95 %, stop [@bolin2015].

::::{figure}
:label: fig-ftm-excursion-field

:::{anywidget} figures/excursion.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "A leak in a square of desert, as the map, the best guess or a draw, with the true outline, the region that is above the level together, and the region pixel by pixel. At 965 kilograms an hour and 95 percent they have 38 and 46 pixels, and the truth has about 300"
}
:::

Look at the two draws. They agree at the source and quarrel in the tail. That's what "sure" means here.
::::

The region sits on the core near the source. Together it has 38 pixels, pixel by pixel 46, and the true plume above half a noise has about 300.

(ftm-excursion-holds)=
## Does the promise hold?

We said 95 %. We know the truth, so we can count.

::::{figure}
:label: fig-ftm-excursion-promise

:::{anywidget} figures/excursion.mjs
:css: figures/start.css

{
  "figure": "promise",
  "alt": "Share of regions that are right everywhere against what was asked for. For smooth gas as assumed, regions drawn together reach 46, 85, 92 and 96 percent for 50, 80, 90 and 95. For real plumes at 965 kilograms an hour they reach 7 percent at 95. If two pixels off is fine, 91 percent"
}
:::

Press through the three cases.
::::

**Smooth gas, as assumed.** We draw the truth itself from the model. Asked for 50, 80, 90 and 95 %, the regions are right everywhere in 46, 85, 92 and 96 % of the cases. It works. But look at the price: such a field is so faint that the regions are tiny. At 95 % they have 1.3 pixels on average, and a quarter of them are empty, which counts as right. In the code below the field is stronger and the regions are larger, and the promise holds there, too. Pixel by pixel it's 0, 0, 53 and 94 %. So the joint rule is what makes the promise true, above all for the milder ones.

**Real plumes.** At 965 kg/h and 95 % only **7 %** of the regions are right everywhere. At 548 it's 46 %, and at 1.7 t/h none.

What's wrong? Look where the wrong pixels are. They hug the edge. We think it's the shape of our process. Gas near the source jumps from 10 noises to nothing over a pixel, and our process, smooth over two pixels, can't jump. It smears the core over its neighbours and is then sure of them. 91 to 93 % of the region's pixels are right, and if we forgive what's within **two pixels** of true gas, 91 % of the regions are fine at 548 and 965 kg/h, and 85 % at 1.7 t/h. Pixel by pixel it's 83, 76 and 63.

So for real plumes the promise comes close only to within 80 m, and even then it's 91 % and not 95. For a letter to a company that may be enough, for one of two wells next to each other it isn't.

(ftm-excursion-price)=
## What does it cost?

::::{figure}
:label: fig-ftm-excursion-caught

:::{anywidget} figures/excursion.mjs
:css: figures/start.css

{
  "figure": "caught",
  "alt": "The share of true pixels in the region against the size of the leak. At 95 percent it is near zero at 311 kilograms an hour, 9 percent at 548, 27 at 965 and 40 at 1,700. At 50 percent it is 0, 18, 37 and 50"
}
:::

Being less sure buys little.
::::

At 965 kg/h the region holds 27 % of the true pixels. At 311 kg/h it's empty nearly always, though [17.9](#ftm-network-masks) finds most of those leaks. That's no contradiction. "There's a leak somewhere here" is an easy claim. "There's gas in *each of these* pixels" is a hard one.

Don't add up gas over such a region, as it's far too small. It's for the sentence "here, for sure". And the draws won't give you the mass either. We tried: over the true plume, the draws hold 33 % of the gas at 548 kg/h and 56 % at 1,700, and the truth never lies inside their middle 90 %. The model believes that gas is zero on average and never far from it, so it shrinks a strong plume. For the mass, take a mask and add up the map.

(ftm-excursion-code)=
## The code

:::{dropdown} A field from waves, and a region that holds together
```python
import numpy as np

rng, shape = np.random.default_rng(4), (96, 96)
fft, back = np.fft.fft2, lambda a: np.fft.ifft2(a).real
k = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij"))


def matern(sd, ell):
    """The variance of each wave of a Matérn-3/2 field."""
    power = (3 / ell**2 + (2 * np.pi * k) ** 2) ** -2.5
    return sd**2 * power / power.mean()


S, N = matern(1.0, 6.0), 0.6 + matern(0.4, 12.0)                 # gas, and noise that hangs together
draw = lambda power: back(np.sqrt(power) * fft(rng.normal(size=shape)))
best = lambda s: back(S / (S + N) * fft(s))
sd = np.sqrt((S * N / (S + N)).mean())


def region(s, level, sure, many=300):
    guess = best(s)
    order = np.argsort(-guess.ravel())                          # the surest first
    draws = np.empty((many, guess.size), bool)
    for i in range(many):
        g0 = draw(S)
        field = guess + g0 - best(g0 + draw(N))                 # Matheron's rule
        draws[i] = field.ravel()[order] > level
    together = np.logical_and.accumulate(draws, 1).mean(0)
    alone = draws.mean(0)
    out = np.zeros((2, guess.size), bool)
    out[0, order], out[1, order] = together >= sure, alone >= sure
    return out


right, pixels = [], []
for _ in range(60):
    g = draw(S)
    on = region(g + draw(N), 0.5, 0.9)
    right.append([not (m & (g.ravel() <= 0.5)).any() for m in on])
    pixels.append(on.sum(1))
print("asked for 90 %             together   pixel by pixel")
print("right everywhere          ", *(f"{v:8.0%}" for v in np.mean(right, 0)))
print("pixels in the region      ", *(f"{v:8.0f}" for v in np.mean(pixels, 0)))
```
:::

Together, 93 % of the regions are right everywhere, with 319 pixels on average. Pixel by pixel it's none of 60. They're nearly four times as large, and each has a wrong pixel somewhere.

(ftm-excursion-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| gas is smooth and can be negative | always: plumes have edges, and gas is never below zero | sure pixels just outside the edge | promise it to within two pixels, and say 90 % |
| one length for the whole field | a sharp core and a wide tail | the tail is lost | a length that grows downwind |
| the noise is the same everywhere | a city, a field's border | regions on bright roofs | squares of one kind of ground |
| we know how strong the leak is | always, before you've measured it | regions that are too bold or too shy | fit the strength to each square |
| we know where to look | a whole scene | many squares, and each may be wrong | find the plume first, [17.3](#ftm-two-thresholds) |

If you remember one thing: **"each" and "all" are different promises, and people hear "all".**

That was the last way to draw a plume in this chapter. Which one should you take? If you have a network, two lines on its probabilities ([17.9](#ftm-network-masks)). If you don't, total variation and two lines ([17.7](#ftm-level-sets)), at least over calm ground. Over a city it misses more leaks than a blur does ([17.11](#ftm-score-masks)). And if you must be sure, this one. Chapter 18 asks whether a piece is a plume at all, and [chapter 19](#ftm-mask-cost) turns the gas in it into kilograms an hour.

(ftm-excursion-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$ | the map | $\mathbb{R}^{96 \times 96}$ | noises |
| $\mathbf{g}$ | the gas under it | $\mathbb{R}^{96 \times 96}$ | noises |
| $S_k, N_k$ | the variance of gas and noise in wave $k$ | $\mathbb{R}_{>0}$ | noises² |
| $u$ | the level, 0.5 here | $\mathbb{R}$ | noises |
| $\mathbf{g}'$ | a draw that agrees with the map | $\mathbb{R}^{96 \times 96}$ | noises |

:::

:::{dropdown} Words

- **Excursion set**: where a field is above a level.
- **Gaussian process**: a random field in which any set of pixels has a joint normal distribution.
- **Matérn-3/2**: a covariance for fields that are smooth, but not too smooth.
:::

The region's rule isn't in our libraries yet, so the page writes it out, and the fits use the same lines. pyrox has the Gaussian processes, for maps with gaps or uneven samples, where the trick with the waves doesn't work.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
