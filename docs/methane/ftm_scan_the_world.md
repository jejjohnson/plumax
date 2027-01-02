---
title: "34.1 · Scan the world: find every plume in TROPOMI"
subtitle: "Follow the methane · the planet's plumes"
short_title: "34.1 Scan the world"
description: "TROPOMI sees the whole Earth every day. Nobody can look at all of it, so a small network does. We train it on 3,070 tiles that people labelled, let it read 723,269 tiles of 2021, and put plumes of our own into real tiles to see from which leak on it finds them. Then we hold it against a rule with one line."
label: "ftm-scan-the-world"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "convolutional network", "plume detection", "probability of detection", "base rate"]
---

+++ {"part": "abstract"}

In 2021 TROPOMI flew 5,134 orbits over sunlit land. We cut them into 723,269 tiles of methane, and ask of each: is there a plume? A small network learns that from 3,070 tiles that people have labelled. On plumes from new places it finds 89 %, and it cries wolf in 6 % of the empty tiles from new orbits. In the whole year it makes 10,318 finds. Of the 2,974 plumes that experts published for that year, 70 % lie in a tile that it flags. A rule that only looks for the loudest spot gets 45 % with as many tiles. Then we put plumes of our own into real tiles. In a single tile, the network sees half of the leaks at some 40 t/h. That's 15 in a light wind and 85 in a strong one. And we find two holes. The network misses giants in a light wind, and a third of its finds lie on the ice of Greenland, where nobody has a leak.

+++

(ftm-scan-the-world-problem)=
## The problem

Until now we looked at one scene at a time, with a site in the middle. But nobody tells you where the next pipe will burst. So you need to watch everywhere.

TROPOMI does. This satellite passes each place at about half past one in the afternoon, every day, in pixels of 5.5 by 7 km. For each pixel without clouds, a retrieval gives us $X$: the share of methane in the whole column of air, in parts per billion (ppb). The usual value is about 1,880. A very large leak adds 20 or 50 ppb in a few pixels.

A year of that is 5,134 orbits over sunlit land. If you took one second for each tile, you'd sit there for eight days and nights.

**Can a machine look at the whole year for us, and how large must a leak be before it sees it?**

### Running example: the world

We take every orbit of 2021, in the newest version of the data. We keep the best readings, over land. Then we cut each orbit into **tiles** of 32 by 32 pixels, about 200 km wide. They overlap by half, so that a plume at the edge of one is in the middle of the next. Tiles with less than 20 % of readings go out. That leaves 723,269.

(ftm-scan-the-world-idea)=
## The idea

**ELI5: a friend who has seen many bonfires.** You want to know where bonfires burn in your country, and you have a million photos from a plane. So you take a few thousand, and write "fire" or "no fire" on the back of each. You show them to a friend, one after the other, until they get it. Then your friend goes through the million. They won't be perfect. So before you believe them, you slip in some photos with a fire that you have painted yourself, and count how many they spot.

```
 one orbit          tiles      network

 ░░▒░░░░░░       ┌──┐┌──┐
 ░░░░█▓░░░  cut  │░▒││█▓│  ──▶  0.02
 ░░░░░░▒░░  ──▶  └──┘└──┘       0.97
 ░░░░░░░░░       ┌──┐┌──┐       0.01
 ░▒░░░░░░░       │░░││▒░│       0.05
                 └──┘└──┘
```

Ocean people do the same to find eddies in maps of sea level: a person marks some, a network learns, and then it reads thirty years of altimetry.

:::{prf:algorithm} Scan the world
:label: ftm-scan-the-world-alg

**Input:** all orbits of a year, and a few thousand labelled tiles.

1. Keep the good readings over land, and take the camera's stripes away.
2. Cut the orbits into tiles that overlap by half.
3. Scale each tile the same way, and add a second picture that says where there's no reading ([Step 1](#ftm-scan-the-world-step-1)).
4. Train a small network on the labelled tiles ([Step 2](#ftm-scan-the-world-step-2)), and test it on places and orbits that it hasn't seen ([Step 3](#ftm-scan-the-world-step-3)).
5. Let it read the year. In each tile that it flags, mark the loudest spot, and count a spot once ([Step 4](#ftm-scan-the-world-step-4)).
6. Put plumes of your own into real tiles, and note which ones it finds ([Step 5](#ftm-scan-the-world-step-5)).
:::

(ftm-scan-the-world-see)=
## What does a plume look like?

::::{figure}
:label: fig-ftm-scan-the-world-tiles

:::{anywidget} figures/scan_the_world.mjs
:css: figures/start.css

{
  "figure": "tiles",
  "alt": "Twelve tiles of methane with two buttons under each, plume and nothing. Six hold a plume: an orange spot with a tail, or a patch with a clear edge. Six hold none: some of them have pale patches, wide gradients or large holes"
}
:::

Twelve tiles that people labelled. What would you say? A press tells you who's right.
::::

Give it a try before you read on.

Most plumes are easy: a dark spot, with a tail that fades. But some tiles without a plume have bright patches too, and much of the picture is often missing. Clouds do that, and water.

(ftm-scan-the-world-step-1)=
### Step 1: Show it what matters

Methane rises by about 15 ppb a year, and it's higher in the north than in the south. None of this tells us about a plume. So we first scale each tile by its own mean $\bar X$ and its own spread $s$:

$$
x = \operatorname{clip}\!\left(\frac{X - \bar X + s}{100\ \text{ppb}},\ 0,\ 1\right)
$$

Zero is a bit below the usual value of the tile, and one is 100 ppb higher. Everything above 100 ppb looks the same. Keep that in mind, we'll need it.

And the holes? A network can't take "no reading", so we set holes to zero. But then a hole looks like clean air. So we add a second picture with 1 where there's a reading and 0 where there's none.

(ftm-scan-the-world-step-2)=
### Step 2: A small network

We follow the layout of Schuit and others [@schuit2023], who did the first scan of this kind. Its main part is the **convolution**. It slides a window of 3 by 3 weights $w$ over the picture, and writes down how well each place fits:

$$
h_{ij} = \max\!\Big(0,\ b + \sum_{a,b'} w_{ab'}\, x_{i+a,\,j+b'}\Big)
$$

One window may learn to like bright spots, another one edges. We have 16 of them, and then 16 that look at the answers of the first. Then we keep the largest of each 2 by 2 pixels, so the picture gets half as wide. Two more rounds with 32 windows, and two dense layers turn it all into one number, a score for "plume".

You know this from [16.2](#ftm-unet). The U-Net there gives an answer for each pixel. Here one answer for the tile is enough.

The training set has 828 tiles with a plume and 2,242 without. That isn't much. So we turn and flip the tiles at random, since a plume may point anywhere. In each batch we show as many plumes as empty tiles.

(ftm-scan-the-world-step-3)=
### Step 3: A fair test

The same landfill may be in five tiles. If three of them are in the training set and two in the test, the network only has to know the landfill. So we deal whole squares of 15° for the plumes, and whole orbits for the empty tiles.

And we need a rival. Ours has no network at all. It smooths the tile a little, takes the **loudest spot**, and divides its height over the middle of the tile by the usual spread. One line of code.

| How many plumes are found | with 1 % of the empty tiles | with 5 % |
|---|---|---|
| network, tiles dealt at random | 84 % | 92 % |
| **network, plumes from new places, empty tiles from new orbits** | **69 %** | **89 %** |
| loudest spot | 31 % | 66 % |

Read it like this: set the line so that 1 % of the empty tiles are called plumes. Then the network finds 69 % of the real ones, and the loudest spot 31 %. So the network has learned more than "bright".

But look at where the labels come from. The plumes are from 670 orbits. The 2,242 empty tiles are from just **six**, over Africa, Europe and the west of Asia, and the same places come back in several of them. They also have more holes: readings in 56 % of their pixels, against 87 % in the plume tiles. So part of what the network knows may be "few holes". We haven't tested that. And think about what it has never been shown.

(ftm-scan-the-world-year)=
## The whole year

(ftm-scan-the-world-step-4)=
### Step 4: Read 723,269 tiles

Now the network reads the year. With three trained networks and the mean of their answers, this takes a few minutes. It flags 16,668 tiles, 2.3 %. Many of them show the same plume twice, since tiles overlap. We mark the loudest spot in each, count a spot once, and keep **10,318 finds**.

::::{figure}
:label: fig-ftm-scan-the-world-world

:::{anywidget} figures/scan_the_world.mjs
:css: figures/start.css

{
  "figure": "world",
  "alt": "Two maps of the world. The first shows where the network made its finds in 2021: many in Turkmenistan, Iran, India, China, the south of the United States, north Africa and Australia, and the brightest patch of all on Greenland. The second shows how often there was a clear look: more than 150 days in the Sahara, Arabia, South Africa and Australia, and hardly any in the Amazon, the Congo and Indonesia"
}
:::

The finds of 2021, and how often there was a look at all. Each square has 2 degrees.
::::

You see the gas fields of Turkmenistan, the Permian in Texas, the coal of northern China, the cities of India. But look at **Greenland**. Nobody has a leak on an ice sheet. Still, 3,259 finds are there, a third of them all. The network flags one tile in five there, and one in sixty elsewhere.

Why? We think that two things come together. Ice is dark in the colour that TROPOMI uses for methane, so each reading hangs on few photons, and the ice draws its own patterns. And of the 2,242 empty tiles, only four were from there. So nobody ever told the network what ice looks like. **A network knows what it was shown, and nothing else.** You could leave out snow and ice, and that's what we'd do in a real service. Here we leave them in. In [34.2](#ftm-plume-or-artefact) they're a gift: a place where we know that every find is false.

Now press the second button. A white spot on the first map has two meanings: no leak, or no look. The usual square of 1° has 46 days with a clear look. But 19 % of the squares have less than 20, and much of the Amazon has one or two. If the satellite hasn't seen it, that says nothing about the gas.

How good is it? Experts went through the same year and published 2,974 plumes [@schuit2023]. Of these, 70 % lie in a tile that our network flags. The loudest spot gets 45 % with just as many tiles. This test helps us, though. Their list began with a network much like ours, and both learned from the same tiles, many of them from the same places.

And of our 10,318 finds, 1,810 are on the list. That's less than one in five. Is the network so bad? It's the count that does this. Call the share of tiles with a plume $\pi$, the share of them that we find $d$, and the share of empty tiles that we flag $f$. Then of all flagged tiles, the share with a real plume is

$$
\frac{\pi\, d}{\pi\, d + (1 - \pi)\, f}
$$

In our year, one tile in a hundred holds a published plume. We flag 50 % of those, and 1.8 % of the others. Then it's 0.0050 over 0.0228: 22 %. Some of the others may be real plumes that the list doesn't have, but most won't be. **When the thing you look for is rare, most finds are false, even with a good detector.** That's why there's a second model in [34.2](#ftm-plume-or-artefact).

(ftm-scan-the-world-own)=
## From which leak on?

(ftm-scan-the-world-step-5)=
### Step 5: Put in plumes of your own

The published list can't tell us what both networks miss. So we do what we did in [25.3](#ftm-metered): we make plumes with a known leak and put them into real tiles. 24,000 tiles, 2,000 from each month, with no published plume near. Each gets a plume from a wind that turns over the hours, with a leak from 2 to 200 t/h and a wind of 1 to 10 m/s. Its clouds and its noise are real. If a tile was flagged even before, we don't count it.

Each plume gets one tile here. In the real scan it's in up to four, since tiles overlap, so the true chance is somewhat better.

::::{figure}
:label: fig-ftm-scan-the-world-curve

:::{anywidget} figures/scan_the_world.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The chance that a leak is found against its size, for the network and for the loudest-spot rule, in four kinds of wind. Under 2 metres a second the network finds 18 percent at 6 tonnes an hour, 61 percent at 23 and 70 percent at 45, and then it falls to 28 percent at 160, while the rule rises to 90. Over 6 metres a second the network finds 9 percent at 23 tonnes an hour, 52 at 91 and 65 at 160, the rule 2, 44 and 71"
}
:::

The chance to find a leak, by its size and the wind. Both may flag equally many tiles.
::::

| Leak | Network | Loudest spot |
|---|---|---|
| 4 to 8 t/h | 7 % | 1 % |
| 8 to 16 t/h | 19 % | 10 % |
| 16 to 32 t/h | 36 % | 27 % |
| 32 to 64 t/h | 55 % | 53 % |
| 64 to 128 t/h | 60 % | 71 % |
| 128 to 200 t/h | 54 % | 83 % |

Three things to take away.

1. **The wind decides.** Strong wind thins the gas. In less than 2 m/s the network sees half of the leaks at some 15 t/h. Above 6 m/s it needs about 85.
2. **On small leaks the network wins**, in every wind. A faint spot with a tail is a plume, a faint spot without one isn't, and the rule can't see tails.
3. **On giants it loses to one line of code.** In a light wind it finds only 28 % of the largest leaks. That's embarrassing. Our guess is that two things come together. We cut everything above 100 ppb, so a giant becomes a flat white patch. And giants in a light wind hardly occur in the training set. We haven't tested either.

So if we ran a service, we'd use both: the network, and the rule next to it. A machine that misses the biggest leak of the year is no good, however fine its average looks.

No row gets close to 100 %, and the holes are to blame. Above 64 t/h the network finds 34 % in tiles with readings in less than 40 % of the pixels, and 83 % in tiles with more than 70 %.

(ftm-scan-the-world-code)=
## The code

Here's the whole first part: the labelled tiles, the network, the training, and a test on orbits that it has never seen. The two files are 330 MB. The training takes 20 seconds on a laptop.

:::{dropdown} Train the network on the labelled tiles
```python
import urllib.request
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import optax

zenodo = "https://zenodo.org/records/13903869/files/{}?download=1"


def read(name):
    """Tiles of methane that people labelled (Schuit et al., 2023), and their orbits."""
    if not Path(name).exists():
        urllib.request.urlretrieve(zenodo.format(name), name)
    with netCDF4.Dataset(name) as d:
        return np.ma.filled(d["xch4"][:].astype("f4"), np.nan), np.asarray(d["orbit_number"][:])


def look(gas):
    """Two pictures: methane from 0 to 1 over a span of 100 ppb, and where there's a reading."""
    mean, spread = (f(gas, (1, 2), keepdims=True) for f in (np.nanmean, np.nanstd))
    return np.stack([np.nan_to_num(np.clip((gas - mean + spread) / 100, 0, 1)), np.isfinite(gas)], 1)


class Eye(eqx.Module):
    """Two blocks of two convolutions, and two dense layers."""

    layers: list

    def __init__(self, key):
        k = jax.random.split(key, 6)
        wide = [(2, 16), (16, 16), (16, 32), (32, 32)]
        self.layers = [eqx.nn.Conv2d(a, b, 3, padding=1, key=q) for (a, b), q in zip(wide, k)]
        self.layers += [eqx.nn.Linear(32 * 8 * 8, 64, key=k[4]), eqx.nn.Linear(64, 1, key=k[5])]

    def __call__(self, x):
        for n, layer in enumerate(self.layers[:4]):
            x = jax.nn.relu(layer(x))
            if n % 2:  # keep the largest of each 2 x 2 pixels
                x = x.reshape(len(x), x.shape[1] // 2, 2, x.shape[2] // 2, 2).max((2, 4))
        return self.layers[5](jax.nn.relu(self.layers[4](x.ravel())))[0]


plumes, a = read("CNN_pos_trainingdata.nc")
empty, b = read("CNN_neg_trainingdata.nc")
x = look(np.concatenate([plumes, empty])).astype("f4")
y = np.repeat([1.0, 0.0], [len(plumes), len(empty)]).astype("f4")
# whole orbits that the network never sees: all empty tiles are from six orbits, we keep one
test = np.concatenate([a % 5 == 0, b == np.unique(b)[3]])

rng, steps = np.random.default_rng(0), 600
eye, tool = Eye(jax.random.key(0)), optax.adam(optax.cosine_decay_schedule(1e-3, steps))
state = tool.init(eqx.filter(eye, eqx.is_array))


@eqx.filter_jit
def step(eye, state, x, y):
    wrong = lambda eye: optax.sigmoid_binary_cross_entropy(jax.vmap(eye)(x), y).mean()
    change, state = tool.update(eqx.filter_grad(wrong)(eye), state)
    return eqx.apply_updates(eye, change), state


kinds = [np.flatnonzero(~test & (y == k)) for k in (1, 0)]
for _ in range(steps):
    k = np.concatenate([rng.choice(q, 32) for q in kinds])  # as many plumes as empty tiles
    batch = np.rot90(x[k], rng.integers(4), (2, 3))  # a plume may point anywhere
    eye, state = step(eye, state, jnp.asarray(batch), y[k])

said = np.asarray(jax.vmap(eye)(x[test])) > 0
print(f"{test.sum()} tiles of new orbits")
print(f"plumes found: {said[y[test] == 1].mean():.0%}, empty tiles called plumes: {said[y[test] == 0].mean():.1%}")
```
:::

It finds 90 % of the plumes in new orbits. But it also calls 14 % of the empty tiles plumes, more than our 6 %. It's a single network with a shorter training, and its empty test tiles all come from one orbit. Keep another one of the six, and you get another number. That's how much hangs on six orbits.

(ftm-scan-the-world-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the labelled tiles look like the world | ice, salt, a new version of the data | a third of all finds on Greenland | label some tiles from there |
| a plume has the shape of a plume | no wind, hills all around | a giant that nobody flags | run the simple rule beside it |
| a quiet spot is clean | clouds all year, dark forest | white on the map | draw the map of the looks as well |
| a shape in the methane is methane | bright rock, lakes, coasts | the same "plume" every month | a second model, [34.2](#ftm-plume-or-artefact) |
| our own plumes are like real ones | a city, a field with a hundred wells | the real chance is another one | metered releases, [25.3](#ftm-metered) |

If you remember one thing: **a small network can watch the whole planet for you. But it only knows what you've shown it, so ask it about a place where you know the answer.**

Next, we throw out the false ones: [34.2](#ftm-plume-or-artefact).

(ftm-scan-the-world-words)=
## Words and symbols

:::{dropdown} Words

- **TROPOMI**: the methane camera on the satellite Sentinel-5P, in orbit since 2017.
- **$X$**: methane in the whole column of air, in ppb of dry air. Also written XCH₄.
- **Tile**: 32 by 32 pixels of one orbit, about 200 km wide.
- **$\bar X$, $s$**: the mean and the spread of a tile.
- **$x$**: what the network sees, from 0 to 1, shape $(32, 32)$.
- **$w$, $b$**: the weights of a window and its offset. The network learns them.
- **$h_{ij}$**: how well the window fits at row $i$ and column $j$.
- **Find**: the loudest spot of a tile that the network flags, counted once.
- **Clear look**: a day on which a square of 1° has at least a quarter of the readings of its best day.
- **$\pi$, $d$, $f$**: the share of tiles with a plume, the share of them that is found, and the share of empty tiles that is flagged.
- **Loudest spot**: our rule without a network, the height of the brightest spot over the usual spread.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-plumes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-plumes). The labelled tiles and the list of plumes are open data of SRON (CC BY 4.0). It has modified Copernicus Sentinel-5P data of 2021, processed by SRON.
