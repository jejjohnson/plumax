---
title: "14.1 · What would we see without the plume? Four answers"
subtitle: "Follow the methane · find the gas"
short_title: "14.1 Four backgrounds"
description: "To find a plume you compare the scene with one that doesn't exist, the same ground on the same day without the gas. We hide a leak of 3 tonnes an hour in a real satellite image of Dutch fields and make that missing scene in four ways. The one that looks best by the usual score loses 61 % of the gas."
label: "ftm-four-backgrounds"
date: "2027-01-01"
keywords: ["methane", "background", "counterfactual", "imaging spectroscopy", "Tanager-1", "Flevoland", "regression", "autoencoder", "simulation", "matched filter"]
---

+++ {"part": "abstract"}

Every detection of a plume is a comparison with a scene that nobody has seen: the same ground, at the same second, without the gas. This page makes that scene in four ways, for one plume over the fields of Flevoland. We ask the neighbours, we ask the other bands, we simulate, and we train a network. Then we read the gas with each. Because we put the plume in ourselves, we know the right answer. The network's background is closest to the truth, within 1.3 %, and it's the worst one for finding gas: it has painted most of the plume into the background. The plain regression on the other bands finds 99 % of it.

+++

(ftm-four-backgrounds-problem)=
## The problem

In [chapter 12](#ftm-matched-filter) the background was one average ground for the whole desert, and everything else counted as noise. That's fair in a desert. Now look at farmland: wheat next to bare soil next to tulips. No pixel looks like the average.

So we need a background for *each pixel*: what would this pixel have looked like without the gas? You can't measure that. The gas was there when the picture was taken, and you can't ask it to leave. **How do you get a picture that nobody took?**

People who study cause and effect call it a **counterfactual**. You know it from attribution studies in climate. How warm would that summer have been without our CO₂? There's one Earth, so you have to invent the other one, from older years, from other regions, or from a climate model. We have the same choices here.

### Running example: a leak in Flevoland

The fields are real. Tanager-1 saw them on 26 April 2025 near Flevoland's straight canals in the Netherlands. A pixel is 30 m wide, and 36 bands between 2,195 and 2,375 nm feel methane. We know of no leak there, and that's why we picked it.

So we open one. 3,000 kg of methane an hour, with a wind of 3 m/s, made up with the light model of [chapter 9](#ftm-sun-to-sensor) and put into the real light. That's a large leak, like a blown valve on a gas pipeline.

::::{figure}
:label: fig-ftm-four-backgrounds-hidden

:::{anywidget} figures/four_backgrounds.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Fields of Flevoland, 4.5 by 3.6 kilometres, as the eye sees them: brown, green and dark parcels and a canal. In a band of methane the same parcels are white and black, and the leak can't be seen in it. The difference between the picture with and without the gas is a narrow wedge that widens towards the upper right"
}
:::

Look for the leak in the methane band. Then take the difference.
::::

Even in the best band you can't see it. Next to the source it takes more than 10 % of the light. But two parcels differ by a factor of two or three. The last button shows the plume at once, and it's the one button that you don't have in real life.

(ftm-four-backgrounds-idea)=
## The idea

**ELI5: the person in front of the painting.** Somebody stands in front of a painting, and you want to know what's behind them. You could look at the wall around them. You could look at the edges of the painting and carry the lines on. You could paint it again, from what you know about the painter. Or you could study a thousand paintings, until you can fill in any hole. Each way gives you a picture of something that you never saw.

| | The painting | The scene | What it leans on |
|:--|:--|:--|:--|
| **The neighbours** | the wall around the person | the middle of the pixels around | the ground hardly changes over 600 m |
| **The other bands** | the lines that lead behind them | the bands that methane leaves alone | the colour of a ground in one band tells the others |
| **A simulation** | knowing the painter | a surface, the Sun and the air, computed | physics, and a library of surfaces |
| **A network** | a thousand paintings | a network that has seen 67,000 pixels | the scene can be told in a few numbers |

:::{prf:algorithm} Gas from a picture that nobody took
:label: ftm-four-backgrounds-alg

**Input:** the light $\mathbf{y}$ of each pixel in the bands that feel methane, and a way to guess a background.

1. Guess the light without the gas, $\hat{\mathbf{y}}$ ([Step 1](#ftm-four-backgrounds-step-1)).
2. Take the difference, and read the gas out of it ([Step 2](#ftm-four-backgrounds-step-2)).
3. Do the same where there is no gas, to see what the background fakes ([Step 3](#ftm-four-backgrounds-step-3)).
4. Do it in many places, to see how much of the gas comes back ([Step 4](#ftm-four-backgrounds-step-4)).
:::

(ftm-four-backgrounds-how)=
## Four pictures

(ftm-four-backgrounds-step-1)=
### Step 1: Four guesses for one pixel

**The neighbours.** Cut the scene into squares of 21 by 21 pixels. The background of a pixel is the median of its square, band by band, without the plume's own pixels. It's `per_tile_background` in `plumax`, and it's what you'd do by hand.

**The other bands.** 263 bands of the camera feel no methane. Find the 40 patterns that explain them best, and fit a straight line from those to each methane band. [14.2](#ftm-other-bands) takes that apart.

**A simulation.** From some of the bands without methane, work out the ground and the water vapour. Then compute the methane bands with the light model. It's [14.3](#ftm-simulated-ground), with its mean error taken out.

**A network.** Squeeze all bands of a pixel through a door that's only 8 numbers wide, and draw the pixel again on the other side. What doesn't fit through the door isn't ground. That's an autoencoder, and [14.4](#ftm-learned-ground) is about it.

The last three learn from the scene with the leak in it, but somebody has marked the plume's pixels for us, and they're left out. And no pixel is guessed by something that learned from it: we hide the scene in squares of 600 m, a fifth of them at a time.

::::{figure}
:label: fig-ftm-four-backgrounds-spectrum

:::{anywidget} figures/four_backgrounds.mjs
:css: figures/start.css

{
  "figure": "spectrum",
  "alt": "One pixel with 4,880 parts per million metre of methane, in the 36 bands from 2195 to 2375 nanometres. The measured light lies up to 9 percent below the truth without gas. The guess from the other bands stays within 1 or 2 percent of the truth. The neighbours are far off. The network's guess follows the measured light half of the way down"
}
:::

The line at zero is the truth, which only we know. Try each background, and pixels with more or less gas.
::::

Stay on the pixel with 5,000 ppm·m, and press "a network". Its guess isn't a smooth ground with some error. It dips where methane absorbs. The network looked at the pixel *with* the gas, and it let some of the gas through the door.

(ftm-four-backgrounds-step-2)=
### Step 2: Read the gas

Every background goes into the same reader. What's left over after the background is gas plus error:

:::{important} What's left over

$$
\begin{aligned}
\ln \mathbf{y} - \ln \hat{\mathbf{y}} &= \mathbf{s}(\alpha) + \boldsymbol{\varepsilon} \\
\boldsymbol{\varepsilon} &\sim \mathcal{N}(\mathbf{0}, \mathbf{V})
\end{aligned}
$$ (ftm-four-backgrounds-eq-left)

$\mathbf{s}(\alpha)$ is the shadow of $\alpha$ ppm·m of methane in each band, from the light model. $\boldsymbol{\varepsilon}$ is what the background gets wrong, and the covariance $\mathbf{V}$ says how large that is and which bands go wrong together.
:::

For a faint plume the shadow is a straight line, $\mathbf{s}(\alpha) \approx \alpha\,\mathbf{t}$, and the best answer is the matched filter of [12.1](#ftm-matched-filter-step-4):

$$
\begin{aligned}
\hat{\alpha} &= \frac{\mathbf{t}^\top \mathbf{V}^{-1} (\ln \mathbf{y} - \ln \hat{\mathbf{y}})}{\mathbf{t}^\top \mathbf{V}^{-1} \mathbf{t}}
\end{aligned}
$$ (ftm-four-backgrounds-eq-gas)

For a strong one we start there and correct for the bend, twice. Each background gets a $\mathbf{V}$ of its own, measured on the pixels without gas.

::::{figure}
:label: fig-ftm-four-backgrounds-maps

:::{anywidget} figures/four_backgrounds.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Maps of the gas that is read back. With the other bands the plume stands out over its whole length, on a background of fine orange and blue grain. With the neighbours the parcels shine through. With a simulation the plume is there too, with a bit more grain. With the network the map is cleaner, but the plume is pale and ends after half of its way"
}
:::

The same plume, read with four backgrounds.
::::

(ftm-four-backgrounds-score)=
## Which one is best?

(ftm-four-backgrounds-step-3)=
### Step 3: The false gas

The usual way to score a background is to ask how close it is to the truth, on pixels without gas:

| Background | Off by | False gas in a pixel | Of the plume it finds | False gas for each unit found |
|:--|--:|--:|--:|--:|
| the neighbours | 58.1 % | 805 ppm·m | 93 % | 862 ppm·m |
| the other bands | 1.7 % | 617 ppm·m | 99 % | **625 ppm·m** |
| a simulation | 3.3 % | 763 ppm·m | 100 % | 761 ppm·m |
| a network | **1.3 %** | **386 ppm·m** | 39 % | 985 ppm·m |

::::{figure}
:label: fig-ftm-four-backgrounds-scores

:::{anywidget} figures/four_backgrounds.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "Four scores of the four backgrounds as bars. By the miss the network is best with 1.3 percent and the neighbours worst with 58. By the false gas the network is best with 386. By the plume that is found the network is worst with 39 percent. By the false gas for each unit of gas found, the other bands are best with 625 and the network worst with 985"
}
:::

Go through the scores from left to right. The winner changes.
::::

**Look at the first row.** The neighbours are off by 58 %. So how can their false gas be only a third worse than with the other bands? Because of $\mathbf{V}$. Their error is nearly all brightness, one parcel against the next, and all bands go up and down together. The reader sees that in $\mathbf{V}$ and ignores it. So a part of the background's work is done by the covariance. That's why the plain matched filter, with one average ground for a whole desert, works at all.

**Look at the last row.** The network has the smallest error and the least false gas. And then it finds 39 % of the plume.

(ftm-four-backgrounds-step-4)=
### Step 4: How much comes back?

One plume can be lucky. So we put the same leak in forty places, in random directions, and add up the gas inside its outline, where there's more than 500 ppm·m.

::::{figure}
:label: fig-ftm-four-backgrounds-places

:::{anywidget} figures/four_backgrounds.mjs
:css: figures/start.css

{
  "figure": "places",
  "alt": "The gas that is read back at forty places, as a share of what was put in. With the other bands all places lie between 87 and 108 percent. With a simulation between 87 and 122. With the neighbours they spread from 32 to 131 percent. With a network all lie between 31 and 47 percent"
}
:::

Each dot is the same leak in another place.
::::

With the other bands every place reads between 87 and 108 %. With a simulation it's between 87 and 122 %. The neighbours are nearly right on average and wrong each time, anywhere from 32 to 131 %.

And the network reads 39 % on average, *every time*. That's the dangerous kind of error. It doesn't scatter, so it doesn't warn you. Report the leak with it, and 3,000 kg an hour become 1,200. (For the forty places the line learned again each time, without the plume's pixels. The network learned once, with the first plume, because forty times five trainings take hours.)

Why is the network so good and so bad? Its door is 8 numbers wide. The ground of these fields needs about four of them. The others learn whatever else makes pixels differ, and on these fields that includes a dip in the methane bands. Some roads and roofs have one without any gas, as you can see in the maps. So the network has learned to draw it. **It was asked to draw the pixel as it is, and it did.** The other bands and the simulation can't make that mistake. They never look at the bands where the gas is.

(ftm-four-backgrounds-choose)=
**So which one?**

- **The other bands**, if most of the scene is clean. It's the best here, and it's simple.
- **A simulation**, if the gas lies over everything and there's no clean pixel to learn from. Or if you need to ask "what if".
- **The neighbours**, if you have only one or two bands, as with [Sentinel-2](#ftm-ch11).
- **A network**, if you keep the gas away from its door. [14.4](#ftm-learned-ground) and [14.5](#ftm-pretrain) show how.

If the ground were known exactly, the camera's noise alone would leave 150 ppm·m in a typical pixel. The best one that keeps the gas has 617. So there's a lot of room, and the rest of the chapter works on it.

(ftm-four-backgrounds-code)=
## The code

Made-up fields, a made-up plume, and three of the four backgrounds in NumPy. The narrow door here is made of patterns and not of a network. It makes the same mistake.

:::{dropdown} Three backgrounds and a plume
```python
import numpy as np

rng = np.random.default_rng(0)
side, free, feel = 80, 20, 12                                 # pixels, bands without and with methane

# made-up fields: 8 x 8 parcels, each with a ground of its own, and some noise
parcels = np.kron(rng.normal(size=(8, 8, 3)), np.ones((10, 10, 1))) + 0.1 * rng.normal(size=(side, side, 3))
bands = np.linspace(-1, 1, free + feel)
ground = parcels @ np.stack([0.3 + 0 * bands, 0.1 * bands, 0.05 * np.cos(3 * bands)])   # ln light  (H, W, B)
scene = ground + 0.01 * rng.normal(size=ground.shape)

# a plume over it: a wedge that takes light from the last 12 bands
t = np.r_[np.zeros(free), -5e-5 * (1 + np.sin(np.arange(feel)))]                       # per ppm m  (B,)
row, column = np.indices((side, side))
gas = np.where((column > 20) & (abs(row - 40) < (column - 20) / 8), 3000.0 / (1 + (column - 20) / 10), 0.0)
y = scene + gas[..., None] * t
hole = gas > 0                                               # nobody learns from these pixels


def around(y):
    """The middle of the clean pixels of each square of 20."""
    out = np.empty_like(y)
    for r in range(0, side, 20):
        for c in range(0, side, 20):
            s = np.s_[r : r + 20, c : c + 20]
            out[s] = np.median(y[s][~hole[s]], axis=0)
    return out


def patterns(a, k):
    mean = a[~hole].mean(0)
    return mean, np.linalg.svd(a[~hole] - mean, full_matrices=False)[2][:k].T


def other_bands(y, k=6):
    """A straight line from the patterns of the free bands."""
    x = y[..., :free]
    mean, P = patterns(x, k)
    z = (x - mean) @ P
    A = lambda z: np.concatenate([np.ones((*z.shape[:-1], 1)), z], -1)
    return A(z) @ np.linalg.lstsq(A(z[~hole]), y[~hole], rcond=None)[0]


def narrow_door(y, k=6):
    """Every band squeezed through k numbers, the bands of methane too."""
    mean, P = patterns(y, k)
    return mean + (y - mean) @ P @ P.T


for name, guess in {"neighbours": around, "other bands": other_bands, "narrow door": narrow_door}.items():
    left = (y - guess(y))[..., free:]                        # what isn't ground             (H, W, 12)
    w = np.linalg.solve(np.cov(left[~hole].T), t[free:])
    found = left @ w / (t[free:] @ w)                        # the gas, by the matched filter   (H, W)
    print(f"{name:12s} false gas {found[~hole].std():5.0f} ppm m,  plume found {100 * found[hole].sum() / gas.sum():4.0f} %")
```
:::

It prints 99 % of the plume for the neighbours, 100 % for the other bands, and 2 % for the narrow door. And by far the least false gas for the narrow door. If you only looked at that, you'd choose it.

(ftm-four-backgrounds-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know which pixels hold the plume | always, at first | the gas is learned as ground | find it roughly, leave it out, and learn again |
| most of the scene is clean | a landfill, a city, a valley full of gas | the excess is too small everywhere | a simulation, [14.3](#ftm-simulated-ground) |
| the plume only takes light in methane's bands | smoke and steam come with it | the other bands see a plume too | leave those bands out, or [14.3](#ftm-simulated-ground) again |
| the made-up plume is smooth | wind has gusts | real plumes are patchy | the total is less sure than the forty places say |
| one camera, one day | a mosaic | seams between the strips | a background for each strip |

If you remember one thing: **a background isn't good because it looks like the scene. It's good if it looks like the scene and has never seen the gas.**

Next, in [14.2](#ftm-other-bands), we take the winner apart, and make it say how sure it is.

(ftm-four-backgrounds-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}$ | the light of a pixel in the bands that feel methane | $(36,)$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\hat{\mathbf{y}}$ | the background, the same light as it would be without the gas | $(36,)$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\alpha$, $\hat{\alpha}$ | the extra methane over a pixel, and what we read | scalar | ppm·m |
| $\mathbf{s}(\alpha)$ | the logarithm of what the gas leaves of the light | $(36,)$ | — |
| $\mathbf{t}$ | its slope for a faint plume, the fingerprint | $(36,)$ | (ppm·m)⁻¹ |
| $\boldsymbol{\varepsilon}$, $\mathbf{V}$ | the background's error and its covariance | $(36,)$, $(36, 36)$ | — |

:::

:::{dropdown} Words

- **Background**: the scene as it would be without the plume.
- **Counterfactual**: what would have been, if one thing had been different.
- **False gas**: gas that is read where there isn't any. We give its standard deviation over the scene.
- **Outline**: the pixels where the plume has more than 500 ppm·m.
- **Implanted plume**: a made-up plume in a real image, so that the truth is known.
- **Autoencoder**: a network that squeezes its input through a few numbers and draws it again.
- **ppm·m**: a layer of air one metre thick with so many parts per million of extra methane. 1,000 ppm·m over a pixel of 30 m are 0.58 kg.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scene is Tanager-1 open data, © Planet Labs PBC, CC BY 4.0.
