---
title: "24.3 · What stands there"
subtitle: "Follow the methane · whose?"
short_title: "24.3 The site map as a prior"
description: "A large site with tanks leaks fifteen times as often as a small pad without. Multiply that with what the wind says. What is gained, what is lost when the map is wrong, and why two witnesses have to be equally honest about how sure they are."
label: "ftm-prior"
date: "2027-01-01"
keywords: ["methane", "source attribution", "prior", "infrastructure", "Bayes rule", "spike and slab"]
---

+++ {"part": "abstract"}

The wind points at two sites. One is a small empty pad, the other a large site with tanks. Of course you'd bet on the large one: in this basin such sites leak fifteen times as often. Written down, that's one multiplication. On one picture it turns a wrong answer into the right one with 85 %. Over 800 pictures it does ... nothing much: right in 79 %, and 81 % without it. But with a *wrong* map we fall to 59 %. So the map is a good tie-breaker and a bad judge.

+++

(ftm-prior-problem)=
## The problem

In [24.2](#ftm-which) each of the 182 sites was as likely as the next one. We knew better, and didn't say so. A plant with compressors, flares and tanks has hundreds of places that can leak. A cleared pad with one wellhead has a few.

If you've ever classified something in satellite pictures, say sea ice against open water, you've used this. The pixel looks a bit like ice. It's August, and it's off Portugal. You don't say "ice".

**How much should it count what stands at a site, and not only where the wind points?**

### Running example: 15,204 sites and 1,220 real plumes

This time the *prior* is real. The places and sizes of the sites come from an open map[^overture]. In April and May 2024 a plane looked for plumes over a piece of this basin, about 90 by 100 km, and the authors published 1,220 of them[^cusworth]. So we can count, kind by kind, how many sites had a plume in those 18 days. We counted only *outside* our square, so that the square can't help itself.

The pictures are simulated again, 800 of them. In these, kinds that leak more often in the real basin also leak more often here.

[^overture]: Places: © OpenStreetMap contributors, Overture Maps Foundation (release 2026-12-16). Small is below 0.8 hectares and large from 1.5 on. "With tanks" means that the map shows a storage tank.
[^cusworth]: Data of Cusworth and others (2026), [doi:10.5281/zenodo.17862304](https://doi.org/10.5281/zenodo.17862304), CC BY 4.0.

(ftm-prior-idea)=
## The idea

**ELI5: who ate the cake?** There are crumbs in front of two doors. Behind one lives your little brother, behind the other your grandmother, who doesn't like cake. The crumbs can't decide it. What you know about the two can.

The rule is the one of [24.2](#ftm-which-idea), and now $\pi_j$ has something to say:

$$
P(j \mid \mathbf{y}) \propto
\underbrace{\pi_j}_{\text{what stands there}} \times
\underbrace{p(\mathbf{y} \mid j)}_{\text{what the wind says}}
$$

Two witnesses, and we multiply. If both say "twice as likely", it's four times. That only works if they don't copy from each other, and here they don't: the map has never seen the picture.

:::{prf:algorithm} The map as a prior
:label: ftm-prior-alg

**Input:** the site map, past plumes, and the evidence of the wind from [24.2](#ftm-which).

1. Count how often each kind of site leaks ([Step 1](#ftm-prior-step-1)).
2. Multiply that with what the wind says ([Step 2](#ftm-prior-step-2)).
3. Test it against the wind alone, and with a map that is wrong ([Step 3](#ftm-prior-step-3)).
4. Check that both witnesses say honestly how sure they are ([Step 4](#ftm-prior-step-4)).
5. If several sites may leak at once, give each a switch ([Step 5](#ftm-prior-step-5)).
:::

(ftm-prior-count)=
## Count, then multiply

(ftm-prior-step-1)=
### Step 1: Some kinds leak more often

For each kind of site: how many are there, and how many of them had a plume?

::::{figure}
:label: fig-ftm-prior-kinds

:::{anywidget} figures/prior.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "A map of 182 sites, and how many of 1,000 sites of each kind leaked: small without tanks 4, middling 7, large 24, small with tanks 21, middling with tanks 32, large with tanks 56"
}
:::

Tap a kind of site, and see where they are.
::::

Of 1,000 small sites without tanks, 4 had a plume. Of 1,000 large ones with tanks, 56. That's a factor of 15, and it took nothing but counting. If a kind is so rare that nobody has seen it leak, don't write zero. Add half a leak to each kind. Otherwise no evidence in the world can ever convince you.

Is it a fair count? Not quite. "Leaked" means that Carbon Mapper *saw* a plume, and they fly where they expect some. And from the air you only see the larger leaks. So it's how often a kind is *seen* leaking.

(ftm-prior-step-2)=
### Step 2: Multiply

Here's the picture where the map helped most.

::::{figure}
:label: fig-ftm-prior-product

:::{anywidget} figures/prior.mjs
:css: figures/start.css

{
  "figure": "product",
  "alt": "A torn plume with two sites at its start. From the wind alone the small site without tanks gets 52 percent and the large one with tanks 40. With the map the large one gets 85 percent, and it is the one that leaks. A slider sets the trust in the map"
}
:::

Pull the slider to "none", and then past "as counted".
::::

Two sites stand at the start of this plume. From the wind alone, the small one without tanks gets 52 % and the large one 40 %. With the map it's 7 and 85 %, and the large one it is.

But we picked this picture *because* it worked. Don't trust a single picture from us.

(ftm-prior-worth)=
## What is it worth?

(ftm-prior-step-3)=
### Step 3: Over 800 pictures

::::{figure}
:label: fig-ftm-prior-score

:::{anywidget} figures/prior.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "How often the right site is named in 800 pictures. The map alone 1 percent, nearest to the upwind end of the plume 49, the wind alone 81, the wind with a wrong map 59, the wind with the map 79 percent. A second view shows the share over the trust in the map"
}
:::

"A map that is wrong" has the same six chances, given to the wrong kinds.
::::

The wind alone: 81 %. The wind and the map: 79 %. I had expected the map to win this, and it didn't. It turned 35 wrong answers into right ones, and 49 right ones into wrong ones.

Why so little? The map has a favourite. Of the 49 answers that it spoiled, 37 went to a large site with tanks, and the real leak was most often at a large site *without* them. And 35 against 49 is close enough that the gap of two points could also be luck. So let's say that the map doesn't help here.

It's not worth nothing. The chance of the right site goes up a little, typically from 32 to 35 %. But look at the wrong map: 59 %. A good map gains us little, and a bad one costs 22 points.

And the map alone, without any wind? It names the right site in 1 %. So much for blaming the largest site in town.

(ftm-prior-step-4)=
### Step 4: Two honest witnesses

Press the second button of the figure above. The green line is how often we're right, the blue one is how sure we say we are. Where the map is ignored, we say 64 % and we're right in 81 %. So our wind is a *modest* witness: it knows more than it admits.

That's how a multiplication goes wrong. If one witness mumbles and the other one shouts, the loud one wins, whether it's right or not. Here the map counts for too much, because the wind claims too little. With a quarter or half of the trust in the map we're at 81 %. That's as good as the wind alone, and not better.

Could we make the wind more sure of itself? We tried, and then the map no longer hurts. It still doesn't help.

How does the map do on *real* plumes, where no wind is involved? We split the basin into squares of 5 km, learned the chances on half of them, and looked at the other half. There, a site that leaked had been given a chance 1.39 times as high as a site drawn blindly (1.31 to 1.46 over 200 splits). That's real, and it's modest too. The size and a tank aren't much to know about a site. Who runs it, how old it is, and whether it leaked last year would tell us more.

(ftm-prior-step-5)=
### Step 5: A switch for each site

So far one site leaked. If several may leak at once, give each site a **switch** $s_j$, on or off, and a rate that only counts when it's on:

$$
\begin{aligned}
\mathbf{y} &= \sum_j \mathbf{H}_j\, s_j\, q_j + \boldsymbol{\varepsilon} \\
P(s_j = 1) &= \pi_j
\end{aligned}
$$

$\mathbf{H}_j$ is the column of $\mathbf{H}$ that belongs to site $j$.

::::{figure}
:label: fig-ftm-prior-switches

:::{anywidget} figures/prior.mjs
:css: figures/start.css

{
  "figure": "switches",
  "alt": "Eight neighbouring sites, two of which leak 3,000 and 1,200 kilograms per hour. Their switches are on in all draws, with rates of about 2,860 and 1,270. The switches of the other six are on in 1 percent or less"
}
:::

Two of eight neighbours leak in the same picture. This plume is smooth, and the wind is right.
::::

It finds both, 2,860 kg/h for the 3,000 and 1,270 for the 1,200, and keeps the other six switched off. Compare that with the linear inversion of [24.2](#ftm-which-step-1), which gave *everybody* a bit. A switch lets a site be exactly zero.

But this is the easy case. We haven't tried the switches on torn plumes with a wrong wind, and I'd expect them to blame neighbours too.

(ftm-prior-code)=
## The code

`infer_masked_k_sources` in `plumax.coupled` has the switches. It takes one $\pi$ for all sites. So if you want the kinds in there, multiply as in [Step 2](#ftm-prior-step-2), which is the last line here.

:::{dropdown} Six sites with a switch each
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


class Ready:
    """The pictures of the sites, in the shape that plumax.coupled asks for."""

    background = 0.0

    def __init__(self, matrix):
        self.matrix = jnp.asarray(matrix)

    def column_response(self, instrument):
        return self.matrix


from plumax.coupled import Instrument, MaskedKPrior, infer_masked_k_sources

sites = np.array([[4000, 4000], [4250, 4100], [4600, 3700], [3600, 4300], [5200, 4500], [3900, 3300]], float)
H = np.stack([picture(s, 40.0) for s in sites], -1) * 3600 / NOISE            # noises for each kg/s
true = np.array([2000, 900, 0, 0, 0, 0]) / 3600                               # two neighbours leak
seen = H @ true + rng.normal(size=2500)
camera = Instrument("camera", np.zeros((2500, 2)), retrieval_variance=np.ones(2500))
found = infer_masked_k_sources(
    {"camera": seen}, instruments=[camera], transport=Ready(H),
    prior=MaskedKPrior(k_max=6, prior_active=0.05, emission_mean=0.4, emission_std=0.4, background_std=0.1),
    num_warmup=200, num_samples=400,
)
on = np.asarray(found.active)
rate = np.asarray(found.emission_rate) * 3600
for k in range(6):
    words = f"about {np.median(rate[on[:, k], k]):.0f} kg/h" if on[:, k].mean() > 0.05 else ""
    print(f"site {k + 1}: on in {on[:, k].mean():4.0%} of the draws {words}")
# a camera that can't tell: what the kind of site does to two that the wind finds equally good
wind, leaks_in_1000 = np.array([0.5, 0.5]), np.array([55.7, 3.7])
both = wind * leaks_in_1000
print("large with tanks against small without:", np.round(both / both.sum(), 2))
```
:::

The leaks are 2,000 and 900 kg/h. We get 2,306 and 799: the two are 270 m apart, so their plumes overlap, and one can take a bit from the other. Together it's 3,105 for 2,900. The sum of two neighbours is always better known than their split.

(ftm-prior-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| kinds leak here as they do there | another basin, another year | a wrong map, which costs more than a good one gains | count again, and trust it half until you have |
| plumes were looked for everywhere | planes fly where the plants are | large sites look worse than they are | count only sites that were flown over |
| the wind says how sure it is | always a little | the map wins too often | check both on leaks with a known site |
| the map is complete | new pads every week | the nearest old site gets the blame | keep "nobody": [24.4](#ftm-nobody) |

If you remember one thing: **a prior breaks ties.** If it decides more than that, ask who's wrong: the map, or the one who thinks he knows the wind.

And what if the best answer is nobody? Then the map has a hole, and we know where: [24.4](#ftm-nobody).

(ftm-prior-words)=
## Words and symbols

:::{dropdown} Words

- **Prior, $\pi_j$**: how likely site $j$ was to leak before we looked at the picture.
- **$p(\mathbf{y} \mid j)$**: how well a leak at $j$ explains the picture.
- **$P(j \mid \mathbf{y})$**: both together, the chance after we looked.
- **Trust in the map**: we use $\pi_j$ to some power. 1 is as counted, and 0 ignores the map.
- **$s_j$, $q_j$**: the switch of site $j$ and its rate.
- **$\mathbf{H}_j$**: what 1 kg/h at site $j$ puts into every cell.
- **Tie-breaker**: what decides when all else is equal.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
