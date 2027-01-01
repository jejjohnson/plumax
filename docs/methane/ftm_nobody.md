---
title: "24.4 · A plume with no site"
subtitle: "Follow the methane · whose?"
short_title: "24.4 A plume with no site"
description: "Gas, and no site upwind. That is no failure, it is a hint that the map has a hole, and it says roughly where. How to draw the ground to search, why a second plume helps so much, and what stands at ten real places where the map shows nothing."
label: "ftm-nobody"
date: "2027-01-01"
keywords: ["methane", "missing infrastructure", "source localisation", "active search", "Permian", "Sentinel-2"]
---

+++ {"part": "abstract"}

Sometimes the wind points at nothing. Don't throw such a plume away: it's the best hint you'll get that your map has a hole. One plume narrows the search from 100 km² to about 0.8, and a second one to 0.16. On the whole square a new find of our pad detector is the missing site in 6 % of the cases. On those 0.8 km² it's 88 %. And it happens for real. We looked at ten places in the Permian with plumes and no site on our map. At four of them there's a pad or a plant, and four more lie along what looks like one long strip.

+++

(ftm-nobody-problem)=
## The problem

In [24.2](#ftm-which) we put "nobody" on the list of suspects. What do we do when nobody wins?

Oceanographers know the feeling. An altimeter track shows a bump where the chart shows deep, flat sea. You could call it noise. But most of the underwater mountains on today's charts were found in just that way: the sea surface was wrong in the same spot again and again. To many of them nobody has sent a ship yet.

**If gas comes from a place with no site, how much ground do we have to search, and what will we find there?**

### Running example: 24 places on no map

It's our square of the Permian with its 182 sites. We let gas leak from 24 places that are at least 300 m from any of them, and look at eight torn plumes from each. Every picture has a wind of its own, and an error of the wind of its own. At the end we leave the simulation and look at real places.

(ftm-nobody-idea)=
## The idea

**ELI5: the eleventh kitchen.** It smells of toast, and the draught comes from a wall. You could say that your nose is broken. Or you could knock on the wall, *there*, and not on every wall in the house.

In [24.2](#ftm-which-step-2) we slid a leak over every place $s$ of the square and noted how well it explains the picture. That map is all we need. Several plumes from one place multiply:

$$
P(s \mid \mathbf{y}_1, \dots, \mathbf{y}_n) \propto \prod_{k=1}^{n} p(\mathbf{y}_k \mid s)
$$

Then take the best places, one after the other, until they hold 90 % of the chance. That's the ground to search. The detector, a network that looks for pads and tanks in photos, only has to look there.

Why does the area matter so much? Because a detector is wrong at some *rate per square kilometre*. With $d$ the chance that it sees a site that's really there, $c$ the 90 %, $f$ its false finds in a square kilometre, and $A$ the area:

$$
\text{a find is right with} \quad \frac{d\,c}{d\,c + f A}
$$

:::{prf:algorithm} Send the detector back
:label: ftm-nobody-alg

**Input:** pictures of plumes, the sites, and a detector for sites in photos.

1. Keep plumes where "nobody" gets more than some line ([Step 1](#ftm-nobody-step-1)).
2. Draw the ground that holds 90 % of the chance ([Step 2](#ftm-nobody-step-2)).
3. If there's another plume, multiply, and draw it again ([Step 3](#ftm-nobody-step-3)).
4. Let the detector search there, and only there ([Step 4](#ftm-nobody-step-4)).
5. Look at what it found. Put it on the map, and go back to [24.2](#ftm-which) ([Step 5](#ftm-nobody-step-5)).
:::

(ftm-nobody-search)=
## Where to look

(ftm-nobody-step-1)=
### Step 1: How surprised must we be?

"Nobody" gets a chance for every plume. Above which line do we go and look?

::::{figure}
:label: fig-ftm-nobody-line

:::{anywidget} figures/nobody.mjs
:css: figures/start.css

{
  "figure": "line",
  "alt": "Two curves over the line for the chance of nobody. At 20 percent we look again after 82 percent of the leaks that are on no map and after 12 percent of the others. At 50 percent it is 50 and 4 percent"
}
:::

200 leaks on no map, and 200 at our sites.
::::

A line at 50 % sounds natural, and it misses half of the holes. At 20 % we catch 82 %, and for 12 % of the other plumes we look for nothing. Looking means running a program over one square kilometre of photos. That's cheap, so set the line low. If looking means a truck and a day, set it high.

(ftm-nobody-step-2)=
### Step 2: The ground to search

Here's one of the 24 places: the one in the middle after eight plumes. Its first plume went better than usual, with 0.33 km², where 0.8 is typical.

::::{figure}
:label: fig-ftm-nobody-again

:::{anywidget} figures/nobody.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "A torn plume in the square, and a green patch that holds the leak with a chance of 90 percent. After one plume the patch has 0.33 square kilometres, after three 0.05. The leak is inside"
}
:::

Move the slider: each step adds another plume from the same place, on another day.
::::

After one plume the green patch is long and thin, and it points upwind. That's typical: across the wind we know the place well, along the wind we don't. On another day the wind blows from elsewhere, and its long thin patch crosses the first one.

(ftm-nobody-step-3)=
### Step 3: The second plume is worth the most

::::{figure}
:label: fig-ftm-nobody-shrink

:::{anywidget} figures/nobody.mjs
:css: figures/start.css

{
  "figure": "shrink",
  "alt": "The ground to search over the number of plumes, on a logarithmic scale. 0.8 square kilometres after one plume, 0.16 after two, 0.1 after three and 0.03 after eight. The band is widest for one plume, up to 73 square kilometres"
}
:::

The line is the place in the middle, and the band holds eight of ten places.
::::

0.8 km² after one plume, 0.16 after two, 0.03 after eight. Look at the band, too. After *one* plume some places still need 73 km²: a faint plume, or one that's half outside the picture, says nearly nothing. After two that's over.

And the promise? The 90 % patch holds the leak for 21 to 23 of the 24 places, whatever the number of plumes. That's what it should be.

One warning. Every picture here had a *new* error of the wind. If your weather model is always 20° off in this valley, then ten plumes agree nicely, and they agree on the wrong place. [20.3](#ftm-posterior) ran into the same thing.

(ftm-nobody-step-4)=
### Step 4: What is a find worth?

Chapter 22 of this series trains a network that finds pads in Sentinel-2 pictures. On ground that it had never seen, it found three of four pads of the map, and about one thing in every eight square kilometres that isn't a pad. Let's send that one.

::::{figure}
:label: fig-ftm-nobody-search

:::{anywidget} figures/nobody.mjs
:css: figures/start.css

{
  "figure": "search",
  "alt": "How often a find is the missing site. Searching all 100 square kilometres 6 percent, after one plume 88 percent, after two 97 percent, after eight over 99 percent. A slider sets the number of false finds"
}
:::

Move the slider to a worse detector.
::::

On the whole square it makes about 12 false finds, and the one that we want if we're lucky. So a find that isn't on the map yet is the leaking site in 6 % of the cases. On the 0.8 km² after one plume it's 88 %, and after two plumes 97 %. It's the same detector, and we didn't train anything. We only told it where to look.

Now pull the slider to one false find in every square kilometre, a much worse detector. On the whole square it's useless, and on the small patch it still gets nearly half of them right.

Don't read too much into the 88 %. It's for the place in the middle, and for a faint plume with 73 km² to search it's 7 %. It also assumes that there *is* a pad to find. At the real places of [Step 5](#ftm-nobody-step-5) that held for four of ten, and with that share it's 74 %.

And it still overlooks one pad in four. If it finds nothing there, that doesn't mean that there's nothing.

(ftm-nobody-real)=
## For real

(ftm-nobody-step-5)=
### Step 5: Ten places in the Permian

Enough simulation. These are the 1,220 plumes of [24.3](#ftm-prior-problem), from a plane in the spring of 2024[^cusworth]. Most of them start at a site of our map. We took places with two plumes or more and no site within 240 m, and looked at ten of them from Sentinel-2[^s2].

::::{figure}
:label: fig-ftm-nobody-real

:::{anywidget} figures/nobody.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "Ten pieces of Sentinel-2 pictures, 1.2 kilometres wide, around places with several published plumes and no site on our map. Four show a pad or a plant, four a cleared strip as along a pipeline, and two open ground"
}
:::

The ring is where the plumes start. 1.2 km from side to side, in April and May 2024.
::::

What do we see?

- **At four there's a pad or a plant.** So the map has a hole. Number 9 is a whole plant.
- **Four lie on a bright, straight strip** of cleared ground, as you find it along a pipeline. It's probably the same one: all four are on one line from west to east, 17 km long. So count them as one find and not as four. There's no *site*, and there won't ever be one on a map of pads.
- **At two there's open ground.** Number 4 lies in our square: 12 plumes on 5 days, all from the same spot, about 180 kg/h. The next site on the map is 1.2 km away. If you look closely, a faint straight line runs near it. A buried pipe? We can't tell from here.

We judged that by eye, and you can do the same: the pictures are all there. For four of the ten (2, 6, 8 and 10), the data call every plume "questionable". Ten places are also far too few for a percentage.

But the kinds of answer are what matters. "No site" can mean a site that's missing, or a thing that was never on that map, or something under the ground. Only the first one is fixed by a better detector of pads.

[^cusworth]: Data of Cusworth and others (2026), [doi:10.5281/zenodo.17862304](https://doi.org/10.5281/zenodo.17862304), CC BY 4.0. The map of sites: © OpenStreetMap contributors, Overture Maps Foundation.
[^s2]: Contains modified Copernicus Sentinel data 2024, from the open archive of Sentinel-2 on AWS.

(ftm-nobody-code)=
## The code

There's no function for this one in `plumax`. It's the evidence of [24.2](#ftm-which), multiplied, and a sorted list. Smooth plumes again, to keep it short.

:::{dropdown} From plumes to the ground that you search
```python
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates
from plumax.lagrangian import HannaTurbulence, compute_footprint, linear_gaussian_inversion
from tracerax.velocity import uniform

CELL, DEPTH, NOISE, rng = 200.0, 1000.0, 93.0, np.random.default_rng(3)     # m, m, mg/m2
air = HannaTurbulence(u_star=0.25, pbl_height=DEPTH, obukhov_length=-40.0, w_star=1.0)
# the footprint of 24.1 for 3 m/s: gas above a pixel, for 1 kg/h so far upwind and aside
runs = [
    compute_footprint((0.0, 0.0, z), air, (0.0, 14000.0, 70), (-3000.0, 3000.0, 30),
                      wind=uniform([-3.0, 0.0, 0.0]), n_particles=2000, t_back=5400.0, dt=6.0,
                      pbl_height=DEPTH, pbl_fraction=0.05, seed=k)[0]
    for k, z in enumerate((np.arange(10) + 0.5) / 10 * DEPTH)
]
ground = np.mean(runs, 0) * 1.2 * DEPTH / CELL**2 / 3600 * 1e6              # mg m-2 for each kg/h

east, north = np.meshgrid((np.arange(50) + 0.5) * CELL, (np.arange(50) + 0.5) * CELL)


def picture(place, toward, wind=3.0):
    """What 1 kg/h at a place puts into every cell of the square."""
    c, s = np.cos(np.radians(toward)), np.sin(np.radians(toward))
    e, n = east - place[0], north - place[1]
    at = [(e * c + n * s) / CELL - 0.5, (n * c - e * s + 3000) / CELL - 0.5]
    return map_coordinates(ground, at, order=1, cval=0.0).ravel() * 3.0 / wind      # gas goes as 1 / wind


place, toward = np.array([4200.0, 5200.0]), 40.0              # the leak, on no map
spots = np.arange(100, 10000, 200.0)
grid = np.stack(np.meshgrid(spots, spots), -1).reshape(-1, 2)     # places 200 m apart


def evidence(seen, told):
    """ln p(picture | place) for a leak at every place, over winds beside the one that we were told."""
    each = []                                                   # a real plume is torn: each cell counts for a fifth
    for t in np.arange(-60, 61, 10):
        h = np.stack([picture(p, told + t) for p in grid]) / NOISE
        size = (h**2).sum(1) + 1e-12
        gain = np.maximum(h @ (seen / NOISE), 0) ** 2 / size / 2   # what the best rate explains
        each.append(0.2 * gain - 0.5 * (t / 30) ** 2)
    return np.logaddexp.reduce(each)


total = np.zeros(len(grid))
for plume in range(1, 5):
    told = toward + 30 * rng.normal()                           # a new day, a new mistake of the wind
    rate = np.exp(rng.uniform(np.log(500), np.log(3000)))
    seen = rate * picture(place, toward) + NOISE * rng.normal(size=2500)
    total += evidence(seen, told)
    p = np.exp(total - total.max())
    p = np.sort(p / p.sum())[::-1]
    area = (np.searchsorted(np.cumsum(p), 0.9) + 1) * 0.2**2
    extra = 0.5 * area                                          # false finds of the detector, half a one in a km2
    print(f"{plume} plume(s): search {area:5.2f} km2; a find is the missing site with {0.8 / (0.8 + extra):.0%}")
```
:::

One plume leaves 0.80 km², two 0.20, four 0.04. That last one is a single cell of this grid, so it can't get any smaller here.

(ftm-nobody-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| all plumes come from one place | two new wells close to each other | two patches, or an empty one in between | try two places |
| the error of the wind is new each time | a valley, a coast, always the same model | a tiny patch in the wrong place | leave a part of the error shared, as in [20.3](#ftm-posterior) |
| the leak is in the square | a plume that enters from the side | a patch on the edge | look at the neighbouring square |
| there's something to see | buried pipes | a search that finds nothing, again and again | ask for maps of pipelines, or go there |

If you remember one thing: **a plume with no site isn't a failure.** It's a map of where your map is wrong.

Next we go back to solving for many sites at once, and to those negative rates: [24.5](#ftm-positive).

(ftm-nobody-words)=
## Words and symbols

:::{dropdown} Words

- **$s$**: a place, on a site or not.
- **$\mathbf{y}_k$**: the picture of plume $k$.
- **The ground to search**: the fewest places that hold 90 % of the chance.
- **Detector**: a program that finds sites in photos, as in chapter 22.
- **$d$, $f$**: the share of sites that it finds, and its false finds in a square kilometre.
- **$c$, $A$**: the chance that the ground holds, and its area.
- **Nobody**: the leak is at no site of our map.
:::

The fits, the pieces of Sentinel-2 and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
