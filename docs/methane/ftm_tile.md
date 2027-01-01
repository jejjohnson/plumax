---
title: "22.3 · What is in this tile? A classifier"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.3 What is in this tile?"
description: "A small network looks at 640 m of ground and says: well pad, landfill, feedlot, or nothing. We make rare kinds count more, give it bands beyond colour, and test it on places that experts checked. Then comes the sum that decides whether you can use it: how many of its alarms are true when sites are rare?"
label: "ftm-tile"
date: "2027-01-01"
keywords: ["methane", "classification", "softmax", "class weights", "METER-ML", "average precision", "base rate"]
---

+++ {"part": "abstract"}

Give a small network a tile of 640 m and ask what's in it: a landfill, a feedlot, a gas plant, nothing? We explain how scores become chances, and how to make rare kinds count more. Then we test on scenes that it hasn't seen. It's good at feedlots and refineries, which it names right in two cases of three, and bad at landfills and mines, with about one in ten. And then comes the sum that should worry you. Set the line so that it finds half of the feedlots, its best kind. Where one tile in a thousand holds a feedlot, 98 of 100 alarms are false.

+++

(ftm-tile-problem)=
## The problem

In [22.2](#ftm-open-maps) we checked our labels. Now we use them. We start with the easiest question you can ask of a picture: *what is in it?* Not where, and not how large. Just one word for a tile of 640 m.

That's less than we want in the end. But it's quick, it works for kinds that have no outline on any map, and it shows all the troubles that will come back later: some kinds are rare, some look alike, and a good score can mean little.

### Running example: seven kinds of sites and nothing

We have 6,040 tiles of 64 by 64 Sentinel-2 pixels, cut from 70 scenes all over the United States. The places come from METER-ML, a set of sites that leak methane, collected from public lists [@zhu2022meterml]. It has feedlots, landfills, mines, refineries, gas plants and sewage plants, and places with none of them. We add well pads from the open map, and cut new pictures from the summer of 2026.

| | tiles | weight in training |
|---|---|---|
| nothing | 2,345 | 0.57 |
| feedlots | 408 | 1.36 |
| landfills | 574 | 1.15 |
| coal mines | 335 | 1.50 |
| refineries and terminals | 528 | 1.20 |
| gas plants | 452 | 1.29 |
| sewage plants | 937 | 0.90 |
| well pads | 461 | 1.28 |

The site isn't always in the middle: we shift each tile at random, by up to 120 m.

(ftm-tile-idea)=
## The idea

**ELI5: the sorting hat.** You have a stack of photos and eight boxes with names on them. You look at each photo and say how well it would fit in each box. Then you put it in the box that fits best. If you're honest, you also say how sure you are.

A weather person does the same with cloud pictures: cumulus, stratus, cirrus, or clear. And they know the trouble too. If nine days in ten are clear, somebody who always says "clear" is right 90 % of the time, and useless.

:::{prf:algorithm} Name what is in a tile
:label: ftm-tile-alg

**Input:** tiles with six bands, and a name for each.

1. Turn the tile into one score for each kind, and the scores into chances ([Step 1](#ftm-tile-step-1)).
2. Train it, and let rare kinds count more ([Step 2](#ftm-tile-step-2)).
3. Look at what's taken for what ([Step 3](#ftm-tile-step-3)).
4. Compare with something simpler ([Step 4](#ftm-tile-step-4)).
5. Work out how many alarms are true where sites are rare ([Step 5](#ftm-tile-step-5)).
:::

(ftm-tile-how)=
## A network that names tiles

(ftm-tile-step-1)=
### Step 1: From scores to chances

The network is small. Four times it halves the picture and looks for patterns with more channels: 24, 48, 96 and 96. At the end it takes the mean and the maximum of each channel over the whole tile. So it forgets *where* something was, which is fine, since nobody asked. From those numbers it makes one score $f_c$ for each kind $c$.

A score can be anything, 3 or −7. To get chances, we use the softmax:

:::{important} Chances from scores

$$
p(\ell = c \mid \mathbf{X}) = \frac{e^{f_c(\mathbf{X})}}{\sum_{c'} e^{f_{c'}(\mathbf{X})}}
$$ (ftm-tile-eq-softmax)

$\mathbf{X}$ is the tile, $\ell$ its kind, and $f_c$ the network's score for kind $c$.
:::

::::{figure}
:label: fig-ftm-tile-softmax

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "softmax",
  "alt": "Three scores that you can set, and the chances that the softmax makes of them. With scores 1, 2 and minus 1 the chances are 26, 71 and 4 percent"
}
:::

Add 1 to all three scores. Nothing changes: only the differences count.
::::

Note what it can't do: say "none of these". If you show it a football stadium, the chances still add up to 100 %. That's why "nothing" is a kind of its own here, with the most examples.

Try it against the network. These tiles are from scenes that it hasn't learned from.

::::{figure}
:label: fig-ftm-tile-guess

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "Sixteen tiles of 640 metres, one at a time, in colour or with infrared, with the chances that the network gives to each of the eight kinds"
}
:::

Say your answer first. Half of them are easy ones, and half are hard, measured by how sure the network was of the truth.
::::

(ftm-tile-step-2)=
### Step 2: Let the rare ones count more

It learns by minimising how surprised it is by the truth:

:::{important} A loss with weights

$$
\mathcal{L} = - \sum_i w_{\ell_i} \ln p(\ell_i \mid \mathbf{X}_i)
$$ (ftm-tile-eq-loss)

$\ell_i$ is the true kind of tile $i$, and $w_c$ the weight of kind $c$.
:::

Without weights, 2,345 tiles of nothing shout louder than 335 mines. So we turn the rare ones up. A usual choice is $w_c \propto 1 / n_c$, with $n_c$ tiles of kind $c$. That makes all kinds equally loud. We take the square root of it, which goes half of the way.

::::{figure}
:label: fig-ftm-tile-weights

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "Share of each kind that is named right, with and without weights. With weights nothing falls from 77 to 58 percent, while refineries rise from 50 to 66, sewage plants from 31 to 43, feedlots from 52 to 62 and mines from 4 to 10"
}
:::

Look at "nothing" and at the mines. What one side wins, the other side pays.
::::

With weights, refineries go from 50 to 66 %, sewage plants from 31 to 43 %, and feedlots from 52 to 62 %. "Nothing" pays for it, and falls from 77 to 58 %.

Has the network become better? No. Put all tiles in order by their chance, kind by kind, and the order is as good as before (we'll measure that in Step 4, and it's 35 % both times). The weights only moved the lines between the boxes. That's useful if a missed refinery costs you more than a false one. But it's a choice, and not skill.

(ftm-tile-step-3)=
### Step 3: What's taken for what?

How do we test it? We split the 70 scenes into three groups, train on two and test on the third, and go round. So each tile is judged by a network that hasn't seen its scene. All numbers here are from such tests.

::::{figure}
:label: fig-ftm-tile-table

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "table",
  "alt": "Table of true kinds against the network's answers. Refineries are named right in 66 percent, feedlots in 62, nothing in 58, sewage plants in 43, gas plants in 35, well pads in 22, landfills in 12 and mines in 10. A quarter of the landfills are called sewage plants, and a third of the mines nothing"
}
:::

Each row is a true kind and adds up to 100 %. Press a square.
::::

Feedlots (62 %) and refineries (66 %) have a pattern of their own, pens in rows and round tanks. Landfills are a mess: only 12 % are named right, and 25 % are called sewage plants. A third of the mines pass as nothing.

In all, 45 % of the tiles get the right name. Somebody who always says "nothing" has 39 %. So this is a weak network, and we'd better say so. It had about 4,000 tiles to learn from, and eight kinds to tell apart in 64 by 64 pixels.

(A few places lie in two scenes that overlap, so 291 tiles have a twin in the training set. Without them it's 45 % too.)

(ftm-tile-step-4)=
### Step 4: Is it better than something simple?

Two comparisons. First, how much do the bands beyond colour bring? We train the same network with blue, green and red only. Second, do we need a network at all? We take a few numbers from each tile: for each band its mean, its scatter and three percentiles, 30 numbers in all. A straight rule turns them into scores, with the same softmax, loss and weights. It knows the colours of a tile, and nothing about shapes.

We compare by *average precision*. Sort all tiles by the chance for, say, "landfill". Go down the list, and at each true landfill note what share of the tiles so far were landfills. The mean of these is the average precision. Guessing blindly gives the share of landfills, about 10 %.

::::{figure}
:label: fig-ftm-tile-bands

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "bands",
  "alt": "Average precision of eight kinds for the network with six bands, with three colours, and for a few numbers of each tile without a network. Over all kinds 35, 33 and 27 percent. For feedlots 47, 50 and 36, for landfills 18, 20 and 16, for gas plants 32, 25 and 16"
}
:::

The second button shows a harder test: 726 places of METER-ML that experts checked by hand, at least 2 km from any tile that we trained on.
::::

Averaged over the eight kinds, the network gets 35 %. With the three colours alone it's 33 %, so the infrared brings little. It helps with gas plants (32 against 25 %) and with refineries (42 against 37 %). For feedlots and well pads the colours alone are even a bit better.

The simple rule gets 27 %. So everything that the network adds, shapes included, is worth 8 points. A few numbers about colour already get you most of the way. On the places that experts checked, the order is the same: 42, 40 and 34 %, over the seven kinds that they have.

(ftm-tile-rare)=
## The sum that decides

(ftm-tile-step-5)=
### Step 5: How many alarms are true?

In our tiles one in ten is a landfill. Out there it's not. If you go over a whole country tile by tile, maybe one in several thousand has one. The network doesn't know that, and your alarms will drown.

Say your line on the chance finds a share $r$ of the sites, and rings by mistake in a share $a$ of the empty tiles. And a share $q$ of all tiles holds a site. Then:

:::{important} Alarms that are true

$$
P(\text{site} \mid \text{alarm}) = \frac{r\,q}{r\,q + a\,(1 - q)}
$$ (ftm-tile-eq-rare)
:::

That's Bayes' rule. We met the same sum with the false finds of [18.9](#ftm-decide), for plumes.

::::{figure}
:label: fig-ftm-tile-rare

:::{anywidget} figures/tile.mjs
:css: figures/start.css

{
  "figure": "rare",
  "alt": "Share of alarms that are true against how rare a site is, for three lines and seven kinds of sites. With a line that finds half of the landfills, 23 percent of the alarms are true where one tile in ten holds one, 2.6 percent at one in a hundred, and 0.3 percent at one in a thousand"
}
:::

Start at one tile in 10 and go to the right. The network stays the same all the way.
::::

With the line that finds half of the landfills, 19 % of the empty tiles ring too. At one landfill in ten tiles, 23 % of the alarms are true. At one in a thousand it's 0.3 %: three in a thousand alarms.

Now press *feedlot*, the best kind. Its line rings in only 3 % of the empty tiles. That sounds excellent. At one in a thousand it's still 98 false alarms for 2 true ones.

What do you do then?

- **Don't search everywhere.** In the Delaware Basin, pads are in 40 % of the tiles ([22.2](#ftm-open-maps)).
- **Ask a second witness.** A plume that starts in the tile, for example. We aren't looking for landfills, we're looking for who leaked.
- **Look yourself.** A hundred alarms take a person half an hour.

(ftm-tile-code)=
## The code

The heart of it, small enough to run here: softmax, loss and weights, on made-up tiles with two numbers each. Kind 0 is common, kind 2 is rare.

:::{dropdown} Softmax, a weighted loss, and the sum with rare sites
```python
import jax
import jax.numpy as jnp
import numpy as np

rng = np.random.default_rng(0)
middle = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.5]])


def draw(counts):
    kind = np.repeat(np.arange(3), counts)
    return jnp.array(middle[kind] + rng.normal(size=(len(kind), 2))), jnp.array(kind)


def scores(a, x):
    return x @ a[:2] + a[2]                                   # (tile, kind)


def loss(a, x, kind, weight):
    ln = jax.nn.log_softmax(scores(a, x))                     # ln p, safe for large scores
    return -(weight[kind] * ln[jnp.arange(len(kind)), kind]).sum() / weight[kind].sum()


x, kind = draw([2000, 400, 100])
new, truth = draw([1000, 1000, 1000])
count = jnp.bincount(kind)
for name, power in [("all the same", 0.0), ("square root", 0.5), ("one over count", 1.0)]:
    weight, a = (count.mean() / count) ** power, jnp.zeros((3, 3))
    step = jax.jit(lambda a: a - 0.5 * jax.grad(loss)(a, x, kind, weight))
    for _ in range(500):
        a = step(a)
    said = scores(a, new).argmax(1)
    print(f"{name:15s} named right, by kind:", [f"{float((said == c)[truth == c].mean()):.0%}" for c in range(3)])

r, alarm = 0.50, 0.01                                         # finds half, rings in 1 % of the empty tiles
for q in (0.1, 0.01, 0.001):
    print(f"one tile in {1 / q:5.0f}: {r * q / (r * q + alarm * (1 - q)):.0%} of the alarms are true")
```
:::

The heavier the weights, the more of the rare kind is named right, and the more of the common kind is lost. And then the second half: a network that rings in only 1 % of the empty tiles is right in 85 % of its alarms, or in 5 %. That depends on the place, not on the network.

(ftm-tile-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a tile holds one kind | a gas plant with pads around it | the chances are split between two | ask yes or no for each kind, not one out of eight |
| "nothing" looks like our nothing | airports, greenhouses, salt pans | alarms with great confidence | add such tiles to the nothings |
| the chance is a chance | always, a bit: networks tend to be too sure | 90 % that's right 70 % of the time | compare chance and truth on held-out tiles |
| the United States look like everywhere | another country | see [22.7](#ftm-new-country) | see there |

If you remember one thing: **a classifier's score belongs to the mix of tiles that it was tested on.** Before you use it, put in how rare the site is where you're going.

Next, in [22.4](#ftm-where): now that we know *what*, we ask *where*.

(ftm-tile-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{X}$ | a tile | $\mathbb{R}^{6 \times 64 \times 64}$ | — |
| $\ell$, $c$ | kind of site, 0 for none | $\{0, \dots, 7\}$ | — |
| $f_c$ | the network's score for kind $c$ | scalar | — |
| $w_c$, $n_c$ | weight of kind $c$, its number of tiles | scalars | — |
| $r$, $a$ | share of sites found, share of empty tiles with an alarm | scalars | — |
| $q$ | share of tiles that hold a site | scalar | — |

:::

:::{dropdown} Words

- **Classifier**: a rule that gives a picture one name out of a list.
- **Softmax**: turns scores into positive numbers that add up to one.
- **Confusion matrix**: the table of what's taken for what.
- **Average precision**: the share of right ones, averaged down a list that's sorted by chance.
- **Base rate**: how common a thing is before you look.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The places are from METER-ML (Zhu et al., 2022), CC BY 4.0. The well pads are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0. The pictures contain modified Copernicus Sentinel data, 2026.
