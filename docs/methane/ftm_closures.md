---
title: "6.2 · What goes on inside a box"
subtitle: "Follow the methane · the gas in the wind"
short_title: "6.2 Closures"
description: "A grid can't see the swirls that are smaller than its boxes, so it needs a recipe for them. We put three recipes to 63 real releases over a meadow. One holds without any fitting, one depends on the size of your boxes, and then heat flows uphill."
label: "ftm-closures"
date: "2027-01-02"
keywords: ["methane", "closure", "K-theory", "Monin-Obukhov", "Smagorinsky", "eddy diffusivity", "Prairie Grass", "plumax"]
---

+++ {"part": "abstract"}

A grid knows one number for each box, but most of the mixing happens inside the box. A recipe has to stand in for it, and that's called a closure. We let three of them mix the gas of 63 real releases on an open plain. One number for the whole sky puts 72 % of the samplers within a factor of two. Monin and Obukhov's recipe, which grows with height and knows the sun, reaches 90 % without a single fitted number, and is at least as good as the letters of [2.2](#ftm-six-letters). Smagorinsky's gets 55, 36 or 14 %, for boxes of 5, 20 or 100 m, because it's made for a model that already has the large swirls in it. We cut such a model into boxes to see what its recipe does there: it's about right on average, and hardly knows anything about a single wall. And in the middle of a warm layer no recipe of this kind can work, because there the heat flows from cool to warm.

+++

(ftm-closures-problem)=
## The problem

In [6.1](#ftm-boxes) we cut the sky into boxes. The gas that the mean wind carries was easy. But we also had to type in a number, the mixing $K$, and the plume was too wide near the leak and too narrow far away, however small the boxes were.

Where does this number come from? The wind isn't smooth. It's full of swirls, from the size of your hand to that of the whole lower air. A box keeps one wind and one amount of gas. All swirls that are smaller than the box are gone, and their work with them.

If you've run an ocean model you know the feeling. The Gulf Stream's rings fit on the grid or they don't. When they don't, you choose an eddy viscosity, and everyone hopes that nobody asks where it came from.

**What should stand in for the swirls that we can't see, and how would we know that it's right?**

### Running example: an open plain

We need a place where somebody measured. In the summer of 1956, at Project Prairie Grass in Nebraska, a pipe let out gas for ten minutes, 46 cm above a mown meadow, and samplers stood on five arcs from 50 to 800 m. We know these data from [3.2](#ftm-ground-and-lid). A mast stood beside it, so we know the wind and the warmth at eight heights. 63 releases have a plume that lies on the arcs as a whole. We add up the gas along each arc, so only the mixing *upwards* counts.

(ftm-closures-idea)=
## The idea

**ELI5: a crowd between two rooms.** Two rooms have a wide door. One is full of people in red shirts, the other of people in blue. Nobody has a plan, they just walk about. After a while there are red shirts in both rooms. You can guess how fast without following anyone, if you know two things: how fast people walk, and how far they go before they turn. That's a closure. It works as long as people only wander a few steps. If a whole school class marches through the door, your guess is useless.

:::{prf:algorithm} Choose a closure
:label: ftm-closures-alg

**Input:** the boxes, a mast or a weather model, the question.

1. Compare the box with the largest swirls. Near the ground they're as large as the height, in the middle of a warm day as the whole warm layer.
2. If the boxes are much larger than the swirls, take a recipe that stands for *all* swirls: Monin and Obukhov near the ground ([Step 2](#ftm-closures-step-2)).
3. If the boxes are much smaller, take one for the *small* swirls only: Smagorinsky ([Step 5](#ftm-closures-step-5)).
4. If they're about the same size, neither is right. Change the boxes.
5. Put the recipe to measured releases before you use it, near and far, by day and by night ([Step 3](#ftm-closures-step-3)).
:::

(ftm-closures-recipes)=
## Three recipes

(ftm-closures-step-1)=
### Step 1: Swapping is mixing

A swirl takes a lump of air from one height and brings one back from another. If there's more gas below, the lump that goes up is fuller than the one that comes down. So gas goes up, though no air does on balance:

$$
F = \overline{w' C'} \approx -K\, \frac{\partial C}{\partial z}
$$

$F$ is the gas that goes up through a square metre in a second, and the line over $w'C'$ is the mean of "how fast up" times "how much more gas than usual". The second half is the guess. It says that gas flows from much to little, and faster if the step is steeper. The number in front, $K$, is the size of a swirl times its speed.

**All recipes on this page only differ in what they take for the size and the speed.**

(ftm-closures-step-2)=
### Step 2: Where the size and the speed come from

::::{figure}
:label: fig-ftm-closures-recipes

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "recipes",
  "alt": "The mixing against the height, both in powers of ten, for three real releases. One K for the letter is an upright line. Monin and Obukhov's K grows with height, from 0.24 square metres a second at 1 metre to 5 at 10 metres on a sunny afternoon. Smagorinsky's K falls with height"
}
:::

Three releases of Prairie Grass. Point at a height, and change the size of the boxes.
::::

**One number for the letter.** Take the plume's height $\sigma_z$ from the curve of [2.2](#ftm-six-letters) at 200 m, and choose the $K$ that gives it there: $K = \sigma_z^2 U / 2x$. That's `pg_eddy_diffusivity` in plumax. It's the same at 1 m and at 100 m.

**Monin and Obukhov.** Near the ground a swirl can't be larger than its height, because the ground is in the way. So the size is $\kappa z$, with $\kappa = 0.4$. The speed is the friction velocity $u_*$, which we can read from the wind on a mast ([2.1](#ftm-wind-profile)). Warm ground makes swirls livelier, and cold ground damps them. That's in the function $\phi_h$, which is below 1 on a sunny day and above 1 on a clear night:

$$
K(z) = \frac{\kappa\, u_*\, z}{\phi_h(z/L)}
$$

Nothing in it is fitted to gas. It needs the mast and no more.

**Smagorinsky.** He needed a recipe for the first models of the whole atmosphere [@smagorinsky1963]. Here the size is the box itself, and the speed comes from how strongly the wind differs between neighbouring boxes, $|S|$:

$$
K = (c_s\, \Delta)^2\, |S|, \qquad c_s \approx 0.2
$$

Move the slider. The same air on the same afternoon gets 25 times more mixing if you choose boxes that are five times larger. That looks absurd, and we'll see in Step 5 when it makes sense.

(ftm-closures-real)=
## Real gas

(ftm-closures-step-3)=
### Step 3: Ask the samplers

We march the gas downwind, height by height, with the mast's wind and each recipe's $K$. Ground-level boxes are a few cm high here, so the grid itself does no harm.

::::{figure}
:label: fig-ftm-closures-releases

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "releases",
  "alt": "The gas at the five arcs of one release, and three curves. With Monin and Obukhov's recipe the curve follows the samplers from 50 to 800 metres. With one K for the letter it's too flat: too little gas near the leak and too much far away"
}
:::

One release after the other, from the sunniest to the coldest.
::::

One number for the whole sky is too flat on nearly every release. Near the ground it mixes too much, so the gas is gone too early. Further up it mixes too little, so the gas can't get away. By day it goes from 0.37 of what the samplers found at 50 m to 2.84 times as much at 800 m.

::::{figure}
:label: fig-ftm-closures-ratio

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "ratio",
  "alt": "What four recipes say over what the samplers found, for the middle release at each arc. By day Monin and Obukhov's recipe goes from 0.86 at 50 metres to 1.59 at 800, one K for the letter from 0.37 to 2.84. By night Monin and Obukhov's goes from 1.00 to 1.45"
}
:::

The middle of the releases by day, and by night. The band holds 8 of 10 releases.
::::

| Recipe | Fitted to gas? | Within a factor of two |
|---|---|---|
| One $K$ for the letter | yes, the letter's curves | 72 % |
| The letter's plume of [3.2](#ftm-ground-and-lid) | yes | 85 % |
| Monin and Obukhov | no | 90 % |
| Smagorinsky, boxes of 5, 20, 100 m | no | 55, 36, 14 % |

The recipe that has never seen any gas does at least as well as the curves that were drawn through gas, some of it from this very meadow. With 63 releases, 90 against 85 % could still be luck. But its errors also scatter less. It pays to put in what you know about the air: the mast tells more than one of six letters can hold.

But look at the far end. At 800 m it says 1.59 times too much by day and 1.45 times by night. That's the same mistake in both, and it grows with the distance.

(ftm-closures-step-4)=
### Step 4: Two numbers that explain the same thing

If you come from machine learning you want to fit now. So let's. What could be wrong? We can think of two things:

- **The mixing is too weak.** Multiply $K$ by a factor.
- **The ground takes gas.** The gas at Prairie Grass was sulphur dioxide, and grass takes it up. Let the ground take $v\,C$, with $v$ in cm/s.

::::{figure}
:label: fig-ftm-closures-valley

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "valley",
  "alt": "A map of how far off the recipe is. The factor on K goes from 0.5 to 2.5 to the right, and what the ground takes from 0 to 3 centimetres a second upwards. The best places form a slanted valley, from a factor of 1.35 at no loss to 0.9 at 3 centimetres a second"
}
:::

Pale is good. The good places form a valley, and not a point.
::::

There's a valley. 1.35 times the mixing and no loss puts 93 % within a factor of two. The mixing as it is and a loss of 1.5 cm/s puts 93 % there too. Both together (1.15 and 0.75 cm/s) get 95 %. All of these were learned on six sevenths of the releases and tried on the last seventh, so it isn't overfitting. **The data just can't tell the two apart.**

Does it matter, if both fit? Yes, because we want to use the recipe for methane, and grass doesn't take up methane to speak of. If the truth is "the ground took it", we have to drop the loss and keep $K$. If the truth is "the mixing is too weak", we have to keep the factor. At 800 m the factor gives a quarter less gas than the recipe as it is, and a third less on sunny days. A network that learned a correction from these releases would carry the loss of sulphur dioxide into every methane plume, and no test on this meadow would show it.

What others know helps here. Gryning, van Ulden and Larsen marched the same releases with a $K$ model in 1983, and took the uptake of the gas into account [@gryning1983]. So at least part of the truth is on the grass. We also looked for a reason why the mixing itself should be too weak, in the numbers $\kappa$ and $\phi_h$. Businger's team measured other ones over a field in Kansas [@businger1971]: $\kappa = 0.35$, and $\phi_h = 0.74$ for air that's neither warmed nor cooled. That looks like 18 % more mixing. But then $u_*$, which we read from the same mast with the same $\kappa$, gets smaller too, and only 3 % are left. So that isn't it. **We can't say where in the valley the truth is. For methane we'd keep $K$ as it is, and expect up to 1.5 times too much gas at 800 m.**

(ftm-closures-grid)=
## Recipes for a grid

(ftm-closures-step-5)=
### Step 5: Smagorinsky needs swirls

Smagorinsky's recipe did badly at Prairie Grass. That was unfair. We gave it the mast's *mean* wind, which has no swirls in it. The recipe is meant for a model whose wind already swirls in many boxes, where it stands only for the swirls that fall through the grid. Then it makes sense that it knows the box: **larger boxes lose larger swirls, so the recipe has more to make up for.**

To see it at its real work we need such a wind. In [6.3](#ftm-large-eddies) we make one: an afternoon over the Permian Basin in cubes of 25 m, with four gas leaks in it. Here we only use it as a place where we know everything. We put its cubes together to larger boxes. For each wall we know how much gas really went through, and how much the mean wind of the wall accounts for. The rest is what a closure must supply. And plumax's `smagorinsky_k_h` tells us what it would supply, from the same coarse wind.

::::{figure}
:label: fig-ftm-closures-inside

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "inside",
  "alt": "The mixing that boxes need against their side, with a wide band, and what Smagorinsky's recipe says. Both grow with the box, from 3 and 2 square metres a second for boxes of 50 metres to 56 and 61 for boxes of 800. The band goes from below zero to 163 at 800 metres"
}
:::

What's missing across the walls of a box, and what the recipe gives.
::::

The size is right, and so is the way it grows. Boxes of 200 to 800 m need 11, 30 and 56 m² s⁻¹, and the recipe says 13, 30 and 61. That it's so close at 800 m is luck: our four plumes need 20, 28, 86 and 182 there. For boxes of 50 and 100 m the recipe gives about two thirds of what's needed. Nobody fitted anything to gas here. And the growth with the box, which looked absurd in Step 2, is what the air asks for. (We look at the walls to the *sides* here. plumax's recipe takes only the differences of the level wind from place to place, while in Step 3 the mixing went upwards.)

Now look at single walls. Where the recipe says a lot, is there really a lot? The correlation is 0.3 for boxes of 50 and 100 m, and 0.1 for 800. And the band dips below zero: at some moments the gas as a whole goes from little to much. **The recipe knows how much mixing there is, but hardly where.** For a mean plume that's enough. For one picture it isn't, and that's why people try to replace such recipes by learned ones. We do that in [6.5](#ftm-learned-transport).

(ftm-closures-step-6)=
### Step 6: Heat that flows uphill

Every recipe so far says: from much to little. Is that always so?

::::{figure}
:label: fig-ftm-closures-uphill

:::{anywidget} figures/closures.mjs
:css: figures/start.css

{
  "figure": "uphill",
  "alt": "The warmth of the air against height in the finest run, and the heat that goes up. The air is coolest at about 640 metres and gets warmer above that. The heat that goes up falls in a straight line from the ground and reaches zero only at about 1,150 metres"
}
:::

Press the second button and compare the two at one height.
::::

The air is warmest at the ground and coolest at about 640 m. Between 540 and 700 m it hardly changes, and above that it gets warmer again. So a recipe with a $K$ says: up to 640 m heat goes up, and above it goes down. But the heat goes *up* all the way to 1,150 m. At 800 m it's still 30 % of what the ground gives off, and it goes from cooler air to warmer air.

Here the crowd in the two rooms is the marching school class. The heat doesn't diffuse. Warm lumps leave the ground and rise through the whole layer like corks, no matter how warm the air is that they pass. So the flow at 800 m depends on the ground, and not on the step of warmth at 800 m. Deardorff pointed this out in 1966 [@deardorff1966]. No $K$ can fix it, unless you let it be negative, and a grid with a negative $K$ blows up.

What does it mean for gas? A leak on the ground feeds the same rising lumps. As long as the plume is low and young, $K$ works, as the meadow shows. Once it fills the warm layer, a few km downwind on a sunny day, be careful.

(ftm-closures-code)=
## The code

One release of Prairie Grass, and three recipes:

:::{dropdown} March a plume downwind
```python
import numpy as np
from plumax.met.surface_layer import phi_h

KAPPA, ROUGH, NOSE = 0.4, 0.0064, 1.5          # -, m, m: the height of the samplers
ARCS = np.array([50.0, 100.0, 200.0, 400.0, 800.0])
# release 49 of Project Prairie Grass, a sunny afternoon, from its mast
STAR, INVERSE, RATE = 0.49, -0.0345, 0.102       # m/s, 1/m, kg/s
FOUND = np.array([4338.5, 2353.8, 1155.2, 446.0, 155.5])  # mg/m2 at 1.5 m, across the whole plume

walls = np.concatenate([[0], np.geomspace(0.02, 600, 90)])
z, tall = (walls[1:] + walls[:-1]) / 2, np.diff(walls)
up = walls[1:-1]


def bend(s):                                   # the law of the wind, in warm air
    q = (1 - 16 * s) ** 0.25
    return 2 * np.log((1 + q) / 2) + np.log((1 + q**2) / 2) - 2 * np.arctan(q) + np.pi / 2


wind = STAR / KAPPA * (np.log(np.maximum(z, 1.2 * ROUGH) / ROUGH) - bend(z * INVERSE))
similar = KAPPA * STAR * up / np.asarray(phi_h(up * INVERSE))                # K, m2/s
smag = lambda box: (0.2 * box) ** 2 * np.diff(wind) / np.diff(z)


def march(k, loss=0.0, steps=800):
    """u dC/dx = d/dz (K dC/dz), for a leak 0.46 m up. The ground takes `loss` C."""
    c = np.zeros(len(z))
    here = np.searchsorted(walls, 0.46) - 1
    c[here] = RATE / (wind[here] * tall[here])
    way = np.unique(np.concatenate([[0], np.geomspace(0.2, 800, steps), ARCS]))
    swap, out = k / np.diff(z), []
    for a, b in zip(way[:-1], way[1:]):
        m = np.diag(wind)
        i = np.arange(len(up))
        m[i, i] += (b - a) * swap / tall[:-1]
        m[i, i + 1] -= (b - a) * swap / tall[:-1]
        m[i + 1, i + 1] += (b - a) * swap / tall[1:]
        m[i + 1, i] -= (b - a) * swap / tall[1:]
        m[0, 0] += (b - a) * loss / tall[0]
        c = np.linalg.solve(m, wind * c)
        if b in ARCS:
            out.append(np.interp(NOSE, z, c) * 1e6)
    return np.array(out)


show = lambda words, v: print(f"{words:34s}", np.round(v, 2))
show("K 10 m up, m2/s", np.interp(10, up, similar))
for words, v in {
    "Monin and Obukhov": march(similar),
    "1.15 K, the ground takes 0.75 cm/s": march(1.15 * similar, 0.0075),
    "Smagorinsky, boxes of 5 m": march(smag(5.0)),
    "Smagorinsky, boxes of 100 m": march(smag(100.0)),
}.items():
    show(words, v / FOUND)
```
:::

In plumax the recipes are `pg_eddy_diffusivity`, `mo_eddy_diffusivity` and `smagorinsky_k_h`. The maths is in [the derivation](../theory/les_fvm/00_eulerian_dispersion_derivation.md).

(ftm-closures-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| swirls are smaller than the plume | the plume is young, and the swirls push it about | one picture that's thin and crooked | [3.4](#ftm-wavy-axis), [6.3](#ftm-large-eddies) |
| gas flows from much to little | the plume fills a warm layer | flow against the step | swirls on the grid ([6.3](#ftm-large-eddies)), or particles ([chapter 5](#ftm-ch5)) |
| the mast speaks for the whole way | hills, a lake, a town | errors that grow downwind | $u_*$ and $L$ from a weather model, box by box |
| Monin and Obukhov's law | above the lowest tenth of the warm layer | a $K$ that grows for ever | `mo_eddy_diffusivity`, which bends it back to zero at the lid |
| the ground doesn't take the gas | sulphur dioxide, ammonia | too much gas far away | a loss at the ground, measured and not guessed |
| boxes much smaller than the swirls (Smagorinsky) | boxes of a few hundred metres on a warm day | right on average, wrong wall by wall | smaller boxes, or a recipe for all swirls |

If you remember one thing: **a closure is a guess about the swirls that you can't see, so its first question is how large your boxes are. And two different guesses can fit the same data and still disagree about your gas.**

Next: we make the boxes so small that the large swirls are on the grid. That's [6.3](#ftm-large-eddies).

(ftm-closures-words)=
## Words and symbols

:::{dropdown} Words

- **Closure**: a recipe for what goes on inside a box, in terms of what the model knows.
- **$K$**: how fast swirls mix, in m² s⁻¹.
- **$F$**: the gas that goes up through a square metre in a second, in kg m⁻² s⁻¹.
- **$C$**: the gas, in kg m⁻³.
- **$u_*$**: the friction velocity, in m s⁻¹: how hard the wind rubs on the ground.
- **$L$**: the Obukhov length, in m. Below zero on a sunny day, above zero on a clear night.
- **$\phi_h$**: how much harder (or easier) warmth makes it to mix.
- **$\kappa$**: von Kármán's constant, 0.4.
- **$\Delta$**: the side of a box, in m.
- **$|S|$**: how strongly the wind differs between neighbouring boxes, in 1/s.
- **$v$**: how fast the ground takes up the gas, in m s⁻¹.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-large-eddies/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-large-eddies).
