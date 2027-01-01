---
title: "20.4 · One leak or two?"
subtitle: "Follow the methane · how much?"
short_title: "20.4 One leak or two?"
description: "Four wells, one plume: which of them leak? Switches for the wells, one wind for all, and a score that pays for each extra leak. Why a bent plume makes leaks that don't exist, and what an honest error does about it."
label: "ftm-two-leaks"
date: "2027-01-01"
keywords: ["methane", "source attribution", "model selection", "evidence", "Occam's razor", "error model"]
---

+++ {"part": "abstract"}

A gas field has four wells, and one plume crosses it. Which wells leak? Give each well a switch, fit a plume for each way to set them, and score the fits so that an extra leak has to earn its place. That works on paper. On ragged plumes the score is far too easy to please: on 60 pictures with *one* leak, it finds two or more in 52 % of them. The reason is a wrong idea of the error. A plume that bends is wrong over whole patches, not pixel by pixel. Tell the score so, and false leaks drop to 13 %, while a second leak as large as the first is still found in 93 %.

+++

(ftm-two-leaks-problem)=
## The problem

So far there was one leak, and we knew where. Now an operator calls: "Your satellite saw a plume over our field. Which well is it?" They have four wells within three kilometres, and they want to send one truck.

In [19.5](#ftm-broken-plumes-step-3) we had two leaks in one outline, and could split them because somebody told us *that* there were two, and where the second one was. Nobody tells us now.

You know the kind of question from the ocean. Is this bump in the sea level one eddy or two that touch? You can always fit two. Two will always fit better. **When is "fits better" good enough to say that the second one is really there?**

### Running example: a gas field

Four wells. A leaks for sure, since the plume starts there. B is 1.6 km downwind and 400 m to the side, and C and D are nearby. A leaks 4,000 kg/h. We let B leak nothing, or 0.25, 0.5, 1 or 2 times as much as A, with 120 simulated pictures each. C and D never leak. One half of the pictures is for learning, the other for the test. So each percentage here comes from 60 pictures, and can be off by about 6 points.

(ftm-two-leaks-idea)=
## The idea

**ELI5: voices next door.** You hear voices through a wall. One person or three? Somebody who changes their voice could be taken for three. So you start with one, and add a second person only if you hear something that one can't explain. If you know that your neighbour likes to play roles, you ask for more proof.

The plume's the same. It bends and tears, and each torn piece looks a bit like a leak of its own. In symbols, a picture with switches $s$:

$$
\mathbf{y} = \sum_{i \in \{A,B,C,D\}} s_i\, \mathbf{h}_i + \mathbf{e},
\qquad s_i \in \{0, 1\}
$$

$\mathbf{h}_i$ is the plume of well $i$, and all plumes share one wind. What we'll learn is that everything depends on $\mathbf{e}$, the error.

:::{prf:algorithm} Which wells leak?
:label: ftm-two-leaks-alg

**Input:** a picture, and a list of places that could leak.

1. Fit all plumes at once, for each way to set the switches ([Step 1](#ftm-two-leaks-step-1)).
2. Score each setting, with a price for each extra leak ([Step 2](#ftm-two-leaks-step-2)).
3. Try the score on pictures with *one* leak ([Step 3](#ftm-two-leaks-step-3)).
4. Describe the error as it is, in clumps ([Step 4](#ftm-two-leaks-step-4)).
5. Set the bar by how many false leaks you accept ([Step 5](#ftm-two-leaks-step-5)).
6. Only then read the sizes ([Step 6](#ftm-two-leaks-step-6)).
:::

(ftm-two-leaks-fit)=
## Switches and a score

(ftm-two-leaks-step-1)=
### Step 1: A switch for each well

A is always on, so three switches are left, and $2^3 = 8$ ways to set them. For each one we fit the turn of the wind, the width of the plumes and a rate for each well that's on. With eight settings we can simply try them all.

::::{figure}
:label: fig-ftm-two-leaks-switches

:::{anywidget} figures/two_leaks.mjs
:css: figures/start.css

{
  "figure": "switches",
  "alt": "Four wells, A to D, over a picture of gas, the plume that the open wells predict, and what is left. With A alone the leak is 5,300 kg/h and much gas is left over"
}
:::

Press B, and look at the score below the maps. Then try the picture of one leak.
::::

On the picture of two leaks, A alone takes 5,300 kg/h and leaves a lot of gas unexplained. Switch B on, and the score goes up by 96. Good, B does leak. But go on! Add D, and it's 120. D never leaks. And D *without* B gets 51 points too. The fit isn't telling us who leaks. It's filling holes.

(ftm-two-leaks-step-2)=
### Step 2: A price for each leak

What's that score? More leaks always fit better, so the misfit alone can't decide. The **evidence** can. It asks: how likely is this picture if the switches are set like this, *averaged* over all the rates and winds you'd have believed before?

An extra well brings an extra rate, and most of the rates it could have don't fit. They pull the average down. So each leak has to pay for its freedom. That's **Occam's razor**, and it comes out of the sum by itself. How high the price is depends on how wide a range of rates you allowed before you looked. That's your choice, so say what it was. (Ours: a factor of 4.5 up or down.)

For a fit near its best point $\hat{\mathbf{z}}$ with bars $\hat{\mathbf{S}}$, and up to a constant:

$$
\ln p(\mathbf{y} \mid s) \approx
-\tfrac12\, J_s(\hat{\mathbf{z}})
+ \tfrac12 \ln \lvert \hat{\mathbf{S}} \rvert
$$

The first term is the misfit, and it gets better with each leak. $\hat{\mathbf{S}}$ shrinks when the data pin down a new rate, and that's the price. The score in the figure is the gain of this number over A alone. We also say that a well leaks with a chance of 1 in 10 before we look, which costs 2.2 points for each.

(ftm-two-leaks-step-3)=
### Step 3: Try it on one leak

Before you trust a detector, show it nothing. So here are the 60 test pictures in which only A leaks.

::::{figure}
:label: fig-ftm-two-leaks-alone

:::{anywidget} figures/two_leaks.mjs
:css: figures/start.css

{
  "figure": "alone",
  "alt": "How many leaks are found in pictures with one leak. With errors that jump from cell to cell, one leak in 48 percent, two in 45, three in 7. With errors in clumps, one in 87 percent, two in 12"
}
:::

Look at the orange bars first. All of these pictures hold one leak.
::::

Orange: in 52 % of the pictures it finds a second leak, or even a third. And it isn't shy about it. See how sure it is:

::::{figure}
:label: fig-ftm-two-leaks-belief

:::{anywidget} figures/two_leaks.mjs
:css: figures/start.css

{
  "figure": "belief",
  "alt": "The chance of one, two, three and four leaks, for a picture of one leak. With errors that jump, two leaks with nearly 100 percent. With errors in clumps, one leak with 95 percent"
}
:::

The same two pictures as in Step 1. Press the button to compare them.
::::

On this picture of one leak, it gives "one leak" a chance of about 0 %. If you send the truck to B, the crew finds nothing. And on the picture of two leaks it's 99 % sure of three.

(ftm-two-leaks-error)=
## An honest error

(ftm-two-leaks-step-4)=
### Step 4: Errors come in clumps

What went wrong? We told the score that each cell is off *by itself*, like the snow on an old TV. Then a patch of 30 cells that are all too high is next to impossible, and anything that explains it is welcome. A leak, for example.

But go back to the map of what's left. The leftovers aren't snow. They're patches as large as the bends of the plume, since our drawing is straight and the plume isn't. A patch like that is normal.

If you map the sea level, you know this well. Nobody treats the error of a model as new at each grid point. You give it a length scale.

We do the same, and we measure it instead of guessing. Take the 60 *learning* pictures with one leak, fit A, and split what's left into waves, from long to short. That tells how much error sits in each wave. Then the score weighs each wave by its own error:

$$
\operatorname{var}(e_k) = \sigma_k^2 + \tau^2\, c_k
$$

$\sigma_k^2$ is the noise of the desert in wave $k$, $c_k$ the share of the plume's error, large for long waves, and $\tau$ is found anew for each picture.

Nothing else changes. Same drawing, same eight settings, same price. Now look at the green bars in the two figures above. One leak is found in 87 % of the pictures, instead of 48. The picture of one leak is now read as one leak with 95 %, and the picture of two as two, with 95 % as well.

(ftm-two-leaks-step-5)=
### Step 5: Does it still find real ones?

Anyone can avoid false leaks by never finding any. So turn B on.

To be fair, give both scores the same number of false leaks. For each, we take the learning pictures with one leak and set the bar where 1 in 10 would pass. In clumps, a leak has to gain 6.6 points. With errors that jump, 40!

(On the test pictures with one leak, a false leak passes that bar in 8 % with clumps, and in 15 % with errors that jump. So the comparison is even kind to the second.)

::::{figure}
:label: fig-ftm-two-leaks-found

:::{anywidget} figures/two_leaks.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "How often the second leak is found against its size. At one in ten false leaks, errors in clumps find a leak of a quarter in 42 percent, half in 72, equal in 93, double in 98. Errors that jump find 15, 35, 82 and 95"
}
:::

Press the other button to see what the evidence itself says, with no bar.
::::

The clumps find more at every size. A leak half as large as A is found in 72 % of the pictures instead of 35 %. A quarter of A (1,000 kg/h) in 42 % instead of 15 %. For leaks twice as large as A, there's hardly a difference.

So the honest error isn't just more careful. It's *better*. It knows that a patch means little, and so it can listen to the things that do mean something.

(ftm-two-leaks-step-6)=
### Step 6: And how large is it?

::::{figure}
:label: fig-ftm-two-leaks-size

:::{anywidget} figures/two_leaks.mjs
:css: figures/start.css

{
  "figure": "size",
  "alt": "Estimates of both leaks when they're equal. Second leak: lines 0.76 with 8 of 10 between 0.13 and 1.66, fit with errors that jump 0.88, 0.43 to 1.29, in clumps 1.05, 0.46 to 1.49. The first leak is less certain in clumps than with lines"
}
:::

Each bar holds 8 of 10 pictures. Press a button for another size of B.
::::

For two equal leaks, the step between the lines of [19.5](#ftm-broken-plumes-step-3) gave the second one as 0.76 in the middle, with 8 of 10 between 0.13 and 1.66. (Those were other pictures of the same kind.) The fit says 1.05, and 0.46 to 1.49. Better, since it uses the shape and not just a step.

But don't be too happy:

- The **first** leak gets worse. With clumps, 8 of 10 lie between 0.10 and 1.41, and the lines did better. In 7 of the 60 pictures the fit gives A less than 15 % of its gas, and B gets only some of it. When B is twice as large, that happens in 17 of 60.
- A small second leak reads low. A quarter reads as 0.16.
- The **sum** of the two is safer: 0.63 to 1.28 of the truth, 1.02 in the middle.

And this is a kind test. All pictures have the same weather, each of the two plumes has eddies of its own, and we use the true speed of the wind.

So use the switches to say *which* wells, and the sum to say *how much*. For the share of each well, go back another day, when the wind blows from the side.

(ftm-two-leaks-code)=
## The code

Here's the whole thing small enough to read. The wind is known, so the plumes are fixed shapes, and the average over the rates is an exact formula. One leak, a plume that swings, and the two ideas of an error.

:::{dropdown} Which wells leak?
```python
import itertools

import numpy as np
from scipy.fft import dctn

SIZE, WIND, NOISE, CHANCE = 118.0, 3.0, 300.0, 0.1        # m, m/s, ppm m in a cell, of a leak
UNIT = 6.6e-7                                             # kg m-2 in 1 ppm m
WELLS = np.array([[0, 0], [1600, 400], [900, -500], [2600, -300]])
x, y = (np.arange(48) - 2.5) * SIZE, (np.arange(40)[:, None] - 20) * SIZE


def plume(well, bends=0.0):
    """ppm m for 1 kg/h from a well, in a wind that blows to the right."""
    along, aside = x - well[0], y - well[1] - bends
    wide = 50 + 0.08 * np.maximum(along, 0)
    shape = np.exp(-0.5 * (aside / wide) ** 2) / (np.sqrt(2 * np.pi) * wide) * (along > 0)
    return shape / (3600 * WIND * UNIT)


def evidence(picture, variance, prior=3000.0):
    """ln of how likely the picture is for each setting of the switches. The leaks are
    averaged over, each a bell curve around 0 as wide as `prior` in kg/h."""
    whole = np.sqrt(variance).ravel()
    draws = np.stack([dctn(plume(w), norm="ortho").ravel() / whole for w in WELLS], 1)
    seen, out = dctn(picture, norm="ortho").ravel() / whole, {}
    for on in itertools.product([0, 1], repeat=len(WELLS)):
        h = draws[:, np.array(on, bool)]
        inner = h.T @ h + np.eye(sum(on)) / prior**2
        best = np.linalg.solve(inner, h.T @ seen)
        size = np.linalg.slogdet(inner * prior**2)[1]
        out[on] = 0.5 * (seen @ h @ best - size) + sum(on) * np.log(CHANCE / (1 - CHANCE))
    return out


rng = np.random.default_rng(4)
swing = 250 * np.sin(x / 700) * np.clip(x / 1500, 0, 1)   # one leak, whose plume swings
picture = 4000 * plume(WELLS[0], swing) + NOISE * rng.normal(size=(40, 48))
size = np.hypot(*np.meshgrid(np.arange(40) / 40, np.arange(48) / 48, indexing="ij"))
clumps = 1 / (1 + (size / 0.15) ** 2)                     # more error in the long waves
left = picture - 4000 * plume(WELLS[0])
own = left.var() - NOISE**2
for name, shape in (("errors jump  ", np.ones_like(size)), ("errors clump ", clumps / clumps.mean())):
    found = evidence(picture, NOISE**2 + own * shape)
    best = max(found, key=found.get)
    print(name, "wells that leak:", "".join(n for n, s in zip("ABCD", best) if s))
```
:::

The same picture, and two answers. Only one line differs: how the error is shared out over the waves.

In plumax, `infer_multi_source` has the same switches, and samples them together with the rates. That works for 30 wells too, where you can't try all settings. But you have to tell it the wind, and all its error models jump from point to point. So do the test of Step 3 before you count leaks with it. The eight fits of this page, with a wind direction that is found too, are in the report.

(ftm-two-leaks-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know all the places | a leak on a pipe in between | the nearest well takes the blame | look at the map of what's left |
| few wells | 30 wells, a billion settings | it never ends | sample the switches, as `infer_multi_source` does |
| one wind for all | hills, 10 km between the wells | plumes that point in different ways | a turn for each well |
| wells side by side in the wind | B right behind A | the sum is fine, the split isn't | wait for another wind |
| clumps like in our simulation | other weather | too many leaks on days with one | learn the clumps on single leaks of your own |

If you remember one thing: **a second leak is a claim against your error model.** If that model thinks that errors are snow, each bend of the plume becomes a leak.

Next: eight fits for a picture are nothing. But a satellite takes thousands of pictures, and each wants its own fits or its own sampler. Can a network learn the answer once and for all? That's [20.5](#ftm-amortised).

(ftm-two-leaks-words)=
## Words and symbols

:::{dropdown} Words

- **$s_i$**: the switch of well $i$. 1 when it leaks.
- **Evidence**: how likely the picture is for one setting of the switches, averaged over all rates and winds.
- **Occam's razor**: the simpler story wins, unless the other explains clearly more.
- **$J_s$**: twice the cost of the best fit: misfit, belief, and the size of the errors.
- **Error model**: what you say about the part that the drawing can't explain. Snow or clumps.
- **$\tau$**: how large the plume's own error is in this picture.
- **Point of evidence**: 1 more means $e \approx 2.7$ times as likely.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-plume-inversion/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-plume-inversion). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
