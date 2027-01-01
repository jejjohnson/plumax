---
title: "24.2 · Which site, or none of them?"
subtitle: "Follow the methane · whose?"
short_title: "24.2 Which site?"
description: "A plume, 182 sites and a wind that is a little wrong. Solve for the rate of every site at once, or ask for a chance for each of them, and always leave room for the answer nobody."
label: "ftm-which"
date: "2027-01-01"
keywords: ["methane", "source attribution", "linear inversion", "posterior probability", "calibration", "open set"]
---

+++ {"part": "abstract"}

There's gas, and there are 182 sites. Blaming the nearest one is right 16 % of the time. Solving for the rates of all sites at once gives 41 %, and it falls to 9 % when our wind is off by more than 40°. Asking instead *how likely* each site is, over all the winds that could have been, gives 82 %. But that only holds if the leak is on our list. If it isn't, the same method is more than 90 % sure of an innocent site in 23 % of the cases. The cure is one more name on the list: nobody. Then that mistake drops to 1 in 200 pictures. We pay for it: when the leak *is* on our list, we're right in 68 % and not in 82.

+++

(ftm-which-problem)=
## The problem

[24.1](#ftm-footprint) gave us a weight for every patch of ground. So for each site we know what its gas *would* look like. Now there's a real picture, and we have to name somebody.

It's like a sound in the ocean. You have a few hydrophones, a rough idea of how fast sound travels down there, and a list of ships. Somebody made that noise. You want the ship, but you'd better not accuse one only because it's the closest on your list. There are ships that aren't on your list.

**Which site is it? And how would we notice that it's none of them?**

### Running example: 182 sites, and a leak

It's the square of [24.1](#ftm-footprint-problem), with real places and simulated leaks. We made 200 pictures of leaks that are at one of our sites, and 200 of leaks that are on no map, at least 300 m from every site. They leak 500 to 8,000 kg/h, and the plumes are torn. We only keep pictures that somebody would notice.

The wind is where it hurts. We aren't told the true one. What we get is like a weather model: off by about 30° and 30 % in speed. [24.6](#ftm-winds) looks at how wrong real ones are. Over this basin they're often worse.

(ftm-which-idea)=
## The idea

**ELI5: the smell of toast, part two.** You could try to work out how much toast *every* kitchen is making, all at once, so that the smells add up right. Or you go through the kitchens one by one and ask: if it were this one, how well would that explain what I smell? And then you leave a little room for a kitchen that you forgot.

The first way is a big linear puzzle. All rates $\mathbf{q}$ at once, with $\mathbf{H}$ from [24.1](#ftm-footprint-idea):

$$
\begin{aligned}
\hat{\mathbf{q}} &= \mathbf{q}_a + \mathbf{K}\, (\mathbf{y} - \mathbf{H} \mathbf{q}_a) \\
\mathbf{K} &= \mathbf{B} \mathbf{H}^\top (\mathbf{H} \mathbf{B} \mathbf{H}^\top + \mathbf{R})^{-1}
\end{aligned}
$$

If you've done optimal interpolation of sea level, you've seen this before. $\mathbf{q}_a$ is what we thought of the rates before, $\mathbf{B}$ how unsure that was, and $\mathbf{R}$ is the noise.

The second way gives a chance to each candidate $j$:

$$
P(j \mid \mathbf{y}) \propto \pi_j\; p(\mathbf{y} \mid j), \quad j = 0, \dots, 182
$$

$p(\mathbf{y} \mid j)$ says how well a leak at $j$ explains the picture, for all rates and all winds that could have been. $\pi_j$ is how likely $j$ was before we looked. And $j = 0$ is **nobody**: a leak at any place of the square.

:::{prf:algorithm} Name a site, or nobody
:label: ftm-which-alg

**Input:** a picture, the sites, a wind with its error, and the footprints of [24.1](#ftm-footprint).

1. Solve for all rates at once, as a first look ([Step 1](#ftm-which-step-1)).
2. For each site, add up how well it explains the picture over many winds and rates ([Step 2](#ftm-which-step-2)).
3. Compare with simple rules ([Step 3](#ftm-which-step-3)).
4. Add nobody, and turn it all into chances ([Step 4](#ftm-which-step-4)).
5. Check that a chance of 90 % is right nine times in ten ([Step 5](#ftm-which-step-5)).
:::

(ftm-which-blame)=
## Blame somebody

(ftm-which-step-1)=
### Step 1: All rates at once

Here's the linear puzzle, solved on your device. One site leaks 2,500 kg/h, and the plume is smooth, so this is as easy as it gets. The only thing that can go wrong is the wind that we put in.

::::{figure}
:label: fig-ftm-which-blame

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "blame",
  "alt": "The square with a plume and 182 sites, drawn larger for a larger rate. With the right wind the leaking site gets 2,140 kilograms per hour. With the wind turned by 30 degrees an innocent neighbour gets 1,150 and the leaking site 249. Sliders turn the wind and change its speed"
}
:::

Turn the wind and watch who gets the blame. Then let another site leak.
::::

With the right wind it works well: the right site gets 2,140 kg/h. Turn the wind by 30° and the blame moves to a neighbour. The right site keeps 249 kg/h. And nothing in the answer warns you.

Look at the last sentence as well. About 70 sites get less than −50 kg/h, and nearly half of all sites are below zero, as if they sucked in methane. That's what [24.5](#ftm-positive) is about.

(ftm-which-step-2)=
### Step 2: One by one, over all winds

Now the second way. For each place we slide a plume over the picture, in 48 directions, 4 speeds and 12 strengths, and add up how well each fits. A wind far from the one that we were told counts for less, but it does count:

$$
p(\mathbf{y} \mid j) = \sum_{u, q} p(\mathbf{y} \mid j, u, q)\; p(u)\; p(q)
$$

Torn plumes need two more things. Each cell may be off by a share of its own gas, not only by the noise. And cells repeat each other, so each counts only for a tenth. We found both numbers on simulated plumes that aren't used again here. The same went for the start of a torn plume, which seems to lie beside its leak, by 75 m or so.

::::{figure}
:label: fig-ftm-which-cases

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "cases",
  "alt": "Seven pictures of torn plumes with the sites. The best chance names the right site, or nobody, in four of them. The nearest site and the largest rate of the inversion are wrong in all seven"
}
:::

The first five leaks at a site and the first two that are on no map, of those in the middle of the square. Not picked by hand.
::::

Torn plumes are a mess. The strongest gas is often kilometres from the leak, so "nearest to the strongest gas" is wrong in all seven. So is the linear inversion. The chances get four right.

Look at the three that they get wrong, too. In picture 1 we name a site that's 570 m from the right one. In picture 2 we said "nobody", with 88 %, although it was one of ours.

(ftm-which-step-3)=
### Step 3: How often is it right?

Seven pictures prove nothing. Here are all 200 leaks that are at one of our sites. For now every method knows that the leak is on the list.

::::{figure}
:label: fig-ftm-which-share

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "How often the right site is named. Nearest to the strongest gas 16 percent, nearest upwind of it 25, nearest to the upwind end of the plume 50, largest rate of the inversion 41, best chance 82 percent. By the error of the wind the inversion falls from 59 to 9 percent, and the best chance from 88 to 73"
}
:::

The second button splits them by how wrong our wind was.
::::

There's a simple rule here that deserves respect: look for the *upwind end* of the plume and take the nearest site. It's right in 50 % of the cases, and it beats the linear inversion with its 41 %. It only needs the wind to know which end is which, so it takes a bad one better: 53 % with a good wind, and 36 % when it's off by more than 40°.

The second view shows one reason why the inversion is so poor. It believes the wind that you give it: with a good one it's right in 59 %, and when the wind is off by more than 40°, in 3 of 33 pictures. The chances go from 88 % to 73 %, because they've also tried the other winds. But even with a good wind the inversion stays far behind. Only the chances know that plumes are torn, and that one site leaks.

(ftm-which-nobody)=
## Or nobody

(ftm-which-step-4)=
### Step 4: The leak that's on no map

Now the 200 leaks that are at *none* of our sites. What does the best method say?

::::{figure}
:label: fig-ftm-which-innocent

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "innocent",
  "alt": "Leaks that are on no map. If the list must be complete, the method is more than 50 percent sure of an innocent site in 69 percent of the cases, and more than 90 percent sure in 23 percent. With nobody as a candidate these are 17 and 1 percent"
}
:::

Two buttons: with a list that must be complete, and with "nobody" on it.
::::

If one of the 182 *must* have done it, the chances have to add up to one among them. So the method picks the least bad one. In 23 % of the cases it's more than 90 % sure of somebody who did nothing.

So we add nobody. Before we look we give it $\pi_0$ = 20 %, and its leak can be anywhere in the square. Now the same mistake happens in 1 of 200 pictures. And in 70 % of them "nobody" is the best answer, which is the right one.

It isn't free. When the leak *is* at one of our sites we're now right in 68 % instead of 82 %, since we sometimes say "nobody" about somebody we know. I'd take that deal. The first mistake sends an inspector to the wrong company with a letter.

(ftm-which-step-5)=
### Step 5: Does 90 % mean 90 %?

A chance is a promise. Collect all pictures where the best answer got about 90 %, and count how often it was right.

::::{figure}
:label: fig-ftm-which-reliable

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "reliable",
  "alt": "How often the best answer is right, by the chance that it gets. With a complete list an answer with 99 percent is right in 75 percent. With nobody as a candidate, answers with 89 percent are right in 92 percent, and those with 98 percent in 93"
}
:::

On the dashed line, a chance means what it says. Leaks on no map count as one in five.
::::

With a complete list, being 99 % sure means being right in 75 %. The list simply isn't complete, and the method doesn't know it. With nobody on it, 89 % turns out to be 92 %, and 70 % turns out to be 78 %. At the very top it's still a bit too sure: 98 % is right in 93 %.

That's with one leak in five off the map, in our simulation *and* in our $\pi_0$. Is that a fair number? In this basin we can look. Of the 407 places where Carbon Mapper saw plumes[^cusworth], 13 % lie more than 150 m from every site of our map. And only 6 % lie more than 300 m away, which is how far our simulated ones are. So one in five is on the careful side here. Where your map is older, take more.

[^cusworth]: The plumes of Carbon Mapper over the Permian, from the data of Cusworth and others (2026), [doi:10.5281/zenodo.17862304](https://doi.org/10.5281/zenodo.17862304), CC BY 4.0. Plumes whose origins lie within 150 m of each other count as one place.

(ftm-which-code)=
## The code

`linear_gaussian_inversion` in `plumax.lagrangian` does the first way. The second is a loop over places and winds. To keep it short the plumes here are smooth, there are 40 made-up sites, and each place gets its best rate instead of a sum over all rates.

:::{dropdown} A rate for every site, and a chance for every site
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


sites = rng.uniform(1000, 9000, (40, 2))         # 40 sites, 40 places for a leak
off_map = np.stack(np.meshgrid(np.arange(250, 10000, 500), np.arange(250, 10000, 500)), -1).reshape(-1, 2)


def invert(seen, toward):
    """A rate for every site at once."""
    H = np.stack([picture(s, toward) for s in sites], -1) / NOISE
    out = linear_gaussian_inversion(H, seen / NOISE, prior_mean=jnp.zeros(40), prior_cov=jnp.eye(40) * 1000.0**2,
                                    obs_variance=jnp.ones(len(H)))
    return np.asarray(out.mean), np.asarray(out.std)


def chances(seen, toward, nobody):
    """P(nobody), P(site 1), ... for winds up to 60 degrees beside the one we were told."""
    turns = np.arange(-60, 61, 5)
    weight = np.exp(-0.5 * (turns / 30) ** 2)
    score = []
    for places in (off_map, sites):
        fits = np.empty((len(places), len(turns)))
        for i, p in enumerate(places):
            for k, t in enumerate(turns):
                h = picture(p, toward + t) / NOISE
                rate = max(h @ (seen / NOISE) / (h @ h + 1e-12), 0)           # the best rate for this place
                fits[i, k] = -0.5 * np.sum((seen / NOISE - rate * h) ** 2)
        score.append(fits)
    top = max(s.max() for s in score)
    each = [(np.exp(s - top) * weight).sum(1) for s in score]
    p = np.append(nobody * each[0].mean(), (1 - nobody) * each[1] / len(sites))
    return p / p.sum()


for words, place in {"a leak at site 1": sites[0], "a leak on no map": np.array([4200.0, 5200.0])}.items():
    seen = 1500 * picture(place, 40.0) + NOISE * rng.normal(size=2500)        # 1,500 kg/h, and the wind blows to 40
    told = 60.0                                                               # the weather model says 60
    rates, bars = invert(seen, told)
    print(f"{words}\n  inversion: site {rates.argmax() + 1} gets {rates.max():.0f} ± {bars[rates.argmax()]:.0f} kg/h,"
          f" {np.sum(rates < 0)} of 40 sites are below zero")
    for nobody in (0.0, 0.2):
        p = chances(seen, told, nobody)
        who = "nobody" if p.argmax() == 0 else f"site {p.argmax()}"
        print(f"  chances, nobody allowed {nobody:.0%} before: {who} {p.max():.0%}")
```
:::

Our wind is off by 20° here. For the leak at site 1 the inversion gives the most to site 12, with 1,043 ± 106 kg/h. Sure of itself, and wrong. The chances find site 1.

Then the leak that's on no map. The inversion names site 37. The chances, if they aren't allowed to say nobody, name site 6, *with 100 %*. Allow it, and nobody gets 75 %. Nothing changed but one line in the list.

(ftm-which-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one leak in the picture | a busy field | two sites with half of the chance each | solve for several at once: [24.3](#ftm-prior), [24.5](#ftm-positive) |
| each site is as likely as the next | always | a tiny pad that gets as much as a gas plant | [24.3](#ftm-prior): the map as a prior |
| we know how wrong the wind is | a weak wind | chances that are too sure | [24.6](#ftm-winds) |
| one in five is on no map | an old map | "nobody" too rarely | count it on plumes that you could check |
| we tuned on plumes like these | a real afternoon | chances that don't mean what they say | check them on leaks with a known site |

If you remember one thing: **always put "nobody" on the list.** A method that must name somebody will, and it'll sound sure.

All sites were alike here. But a gas plant and an empty pad aren't alike. That's [24.3](#ftm-prior).

(ftm-which-words)=
## Words and symbols

:::{dropdown} Words

- **Attribution**: saying whose gas it is.
- **$\mathbf{y}$**: the picture. **$\mathbf{H}$**: the footprints of [24.1](#ftm-footprint). **$\mathbf{q}$**: the rates of all sites, and $\hat{\mathbf{q}}$ what we think they are.
- **$\mathbf{q}_a$, $\mathbf{B}$**: what we thought of the rates before, and how unsure we were.
- **$\mathbf{R}$**: the noise of the picture. **$\mathbf{K}$**: how much each pixel moves each rate.
- **$\pi_j$**: how likely site $j$ was before we looked. $\pi_0$ is nobody.
- **$P(j \mid \mathbf{y})$**: how likely it is after we looked.
- **$u$**: a wind, with its direction and speed.
- **Calibrated**: a chance of 90 % is right nine times in ten.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
