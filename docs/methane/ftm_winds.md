---
title: "24.6 · The wind is wrong"
subtitle: "Follow the methane · whose?"
short_title: "24.6 The wind is wrong"
description: "A weather model's wind is off by 30 to 50 degrees, and by far more on a calm day. Ask twenty winds instead of one. Put their disagreement into the error, or weigh every wind with the picture. The second one finds the right site far more often."
label: "ftm-winds"
date: "2027-01-01"
keywords: ["methane", "ensemble", "transport error", "error covariance", "wind", "attribution"]
---

+++ {"part": "abstract"}

Everything in this chapter hangs on a wind that we don't know. We compared 452 real plumes with the wind of a weather model: two of three lie within about 48°, and on a calm day within 96°. So let's ask many winds and not one. Take twenty and treat their disagreement as an error, and the right site comes out in 58 of 100 pictures in place of 40. Better: try every direction, and let the picture say which wind it was. That gives 82, more than the inversion gets when it *knows* the wind.

+++

(ftm-winds-problem)=
## The problem

In [24.2](#ftm-which-step-1) you could turn the wind and watch the blame move to a neighbour. Nothing in the answer warned you. And [24.5](#ftm-positive) simply assumed that the wind was right.

If you've followed drifters in the ocean, you know this. You don't launch one virtual drifter in one current. You launch a hundred, in currents that are all a bit different, and look at the cloud. Ensembles in a weather forecast do the same.

**How wrong is our wind, and what can we do about it without a better one?**

### Running example: 452 real plumes, and 200 simulated ones

The first step is real: plumes of Carbon Mapper over the Permian[^cusworth], each with the wind of a weather model. After that we need to know who did it, so we go back to the square of [24.1](#ftm-footprint-problem) and take the 200 pictures of [24.2](#ftm-which-problem). Their wind is off by about 30° and 30 % in speed.

[^cusworth]: Data of Cusworth and others (2026), [doi:10.5281/zenodo.17862304](https://doi.org/10.5281/zenodo.17862304), CC BY 4.0.

(ftm-winds-idea)=
## The idea

**ELI5: ask the whole class.** You ask one child where the music comes from, and it points at a door. Ask twenty, and they point at five doors. Now you know two more things: roughly where it is, and that the first child had no reason to be so sure.

So draw $N_e$ winds that could have been, and make the footprints $\mathbf{H}^{(m)}$ for each. Then there are two ways to go on.

**The disagreement is an error.** Take the mean of all footprints, and wherever the members disagree, trust the picture less:

$$
\bar{\mathbf{H}} = \frac{1}{N_e} \sum_m \mathbf{H}^{(m)}
$$

$$
\mathbf{R}_\text{wind} = \text{cov}_m\big(\mathbf{H}^{(m)} \mathbf{q}_a\big)
$$

Then solve as in [24.2](#ftm-which-idea), with $\mathbf{R} + \mathbf{R}_\text{wind}$ in place of $\mathbf{R}$. It's one solve more or less, and `plumax` has it.

**Every wind is a suspect.** Don't draw winds, but go through them: here 48 directions and 4 speeds. Ask for each site *and* each wind $u$ how well the two together explain the picture, and add up over the winds. That's what the chances of [24.2](#ftm-which-step-2) do:

$$
\begin{aligned}
&p(\mathbf{y} \mid j) \\
&\quad = \sum_u p(\mathbf{y} \mid j, u)\, p(u)
\end{aligned}
$$

Do you see the difference? The first way averages the winds *before* it looks at the picture. The second one lets the picture vote.

:::{prf:algorithm} Many winds
:label: ftm-winds-alg

**Input:** a picture, the sites, a wind and how wrong it may be.

1. Find out how wrong your wind is, on real plumes ([Step 1](#ftm-winds-step-1)).
2. Draw winds, and make a plume for each ([Step 2](#ftm-winds-step-2)).
3. Turn their disagreement into an error, with its groups ([Step 3](#ftm-winds-step-3)).
4. Or go through all winds, and weigh each by how well it fits. Compare the two ([Step 4](#ftm-winds-step-4)).
5. Take enough winds ([Step 5](#ftm-winds-step-5)).
:::

(ftm-winds-wrong)=
## How wrong is it?

(ftm-winds-step-1)=
### Step 1: Ask the real plumes

A plume is a wind vane. So for each real plume we took the direction from its start to its middle, and compared it with the wind of the weather model.

::::{figure}
:label: fig-ftm-winds-real

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "The angle between 452 real plumes and the wind of a weather model, over its speed. Two of three lie within 96 degrees below 2 metres per second, within 53, 39 and 42 degrees up to 6, and within 28 degrees above"
}
:::

Tap a band of wind speeds.
::::

Below 2 m/s, two of three plumes lie within 96° of the model's wind, and 37 % point *backwards*. That's hardly better than guessing. Above 6 m/s it's 28°, and nobody points backwards.

Not all of it is the model's fault. A torn plume bends, so its middle isn't exactly downwind. But if your plan is to follow the wind back to a site, that's the error that you have. On a calm day, don't.

And the errors lean to one side. Below 2 m/s, the plume in the middle lies 40° to the *left* of the model's wind, and above 6 m/s less than 1°. We don't know why. If you draw your winds evenly around the model's, as we do next, you don't repair that.

In our simulated pictures the wind alone is off by 30°, and it doesn't lean. So they're easier than a real calm day.

(ftm-winds-step-2)=
### Step 2: Twenty winds, and a plume for each

::::{figure}
:label: fig-ftm-winds-members

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "members",
  "alt": "A torn plume, the plume of each of twenty winds, their mean, which is a wide fan, and how much they differ"
}
:::

Step through the winds, then press "the mean of 20".
::::

Each wind gives a neat plume. Six of the twenty point within 6° of the real one, and the others fan out, most of them to one side. Now look at the mean. It's a wide, pale fan. *No* wind makes such a picture. Keep that in mind: an average of plumes isn't a plume.

(ftm-winds-step-3)=
### Step 3: Errors that come in groups

Where the twenty disagree, the model may be badly off. But it isn't like noise, where each cell is off on its own. If the true wind is a bit to the left, all cells on the left have too little gas, *together*.

::::{figure}
:label: fig-ftm-winds-together

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "together",
  "alt": "For one cell of the fan, all cells whose error goes along with it, in a stripe away from the leak, and those that go against it"
}
:::

Tap a cell of the fan.
::::

One tap shows one row of $\mathbf{R}_\text{wind}$ for this one leak, scaled so that the strongest colour means "always together". Cells along the same ray go together, and a plume to the other side goes against them. It's what an ensemble Kalman filter does with its members, and for the same reason: nobody can write this matrix down by hand.

(ftm-winds-worth)=
## Does it help?

(ftm-winds-step-4)=
### Step 4: Average the winds, or weigh them?

::::{figure}
:label: fig-ftm-winds-ways

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "How often the right site is named. Inversion with one wind 40 percent, with many winds as an error 58, the same with the leak's own size 59, if we knew the wind 71. Chances with one wind that we trust 51, with every wind weighed 82 percent"
}
:::

Three views: who's right, whether the bars hold, and what happens as the wind gets worse.
::::

With one wind, the inversion names the right site in 40 %. (In [24.2](#ftm-which-step-1) it was 41. That's one picture, because here we add up each cell from fewer points.) With twenty winds as an error, 58 %. That's for one extra matrix.

There's a catch in $\mathbf{R}_\text{wind}$: it needs to know how large the leak is. We guess 50 kg/h for each site, and for that the error of the wind is small. Our leaks are up to 160 times as large. So solve twice: once with the guess, and again with the rates that came out as the new guess. (That uses the picture twice, which isn't clean.) That gives 59 %, so it hardly changes who did it. But the bars grow by half, from 300 to 470 kg/h in the middle picture.

And the chances with every wind weighed: 82 %. The inversion that *knows the true wind* gets 71 %. How can that be? Its plume is smooth and the real one is torn. If plumes *were* smooth, it would get 94 %. The chances allow for torn plumes. They also know that only one site leaks, and we didn't test how much that part helps.

Is it the many winds, or is it just a better way to ask? Take the same chances and trust the one wind that we're told: 51 %. So all the winds give the chances 31  points, and the twenty winds give the inversion 18. The other 11 are the better way to ask.

The last view says when: with a wind that's off by more than 40°, the inversion with one wind is right in 2 of 33 pictures, with many winds in 6, and the weighed winds in 24.

**And the bars?** An 80 % bar should hold the true rate in 80 of 100 pictures. With one wind it's 14, and with many winds 28. So the many winds don't repair it, and the wind isn't the only reason. Even if we know it, the bar holds in 28 %. If the plumes were smooth, it's 63 % with the known wind, and with one wrong wind 17, with many 34 (and 43 if we solve twice). So two mistakes make the bars too short, the wrong wind and the torn plume. Many winds repair a part of the first one and nothing of the second. And even without either it's not 80: our guess expects small rates, and the middle answer is 5 % too low.

(ftm-winds-step-5)=
### Step 5: How many winds?

Every wind costs a run of the particles. So how many are enough?

::::{figure}
:label: fig-ftm-winds-count

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "count",
  "alt": "The chance that at least one of N winds is within 10 degrees of the real one. 19 percent for one wind, 45 for three, 62 for five, 81 for ten, 93 for twenty and 98 for fifty"
}
:::

Winds that are off by 30° in the usual case.
::::

That's for winds that you *draw*. If none of them is close to the real one, they're no use, whatever you do with them. One wind is within 10° of it in 19 % of the cases, ten in 81 %, and twenty in 93 %. That's for the direction only. With a speed and a shift of the wind in time, you need more.

Here we had it easy. Our footprint is the same everywhere, so another wind is only a turn of the same map. With real winds each one is a new run, and that's why [24.7](#ftm-emulator) trains a network.

(ftm-winds-code)=
## The code

`ensemble_footprints` runs the particles for several winds. `ensemble_inversion` takes them and does all of the first way, and `transport_covariance` is $\mathbf{R}_\text{wind}$ alone.

:::{dropdown} One wind, and twenty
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


from plumax.lagrangian import ensemble_footprints, ensemble_inversion, transport_covariance

sites = np.array([[3000, 3000], [3600, 3200], [3100, 3700], [5000, 5000], [6000, 4300], [2500, 2200]], float)
true = np.array([1500.0, 0, 0, 0, 0, 0])                       # kg/h
real, told, WRONG = 40.0, 62.0, 30.0                           # degrees: the wind, what we hear, how wrong it may be
matrix = lambda toward: np.stack([picture(s, toward) for s in sites], -1) / NOISE
y = matrix(real) @ true + rng.normal(size=2500)
prior = dict(prior_mean=jnp.full(6, 300.0), prior_cov=jnp.eye(6) * 1000.0**2, obs_variance=jnp.ones(2500))

one = linear_gaussian_inversion(matrix(told), y, **prior)
winds = told + WRONG * rng.normal(size=20)
members = np.stack([matrix(w) for w in winds])                 # (wind, cell, site)
many = ensemble_inversion(members, y, **prior)
_, error = transport_covariance(members, prior["prior_mean"])  # how much the winds disagree, as a covariance
print("the winds disagree by up to", round(float(jnp.sqrt(jnp.diag(error)).max()), 1), "noises in a cell")
for words, out in {"one wind  ": one, "many winds": many}.items():
    print(words, " ".join(f"{m:5.0f} ± {s:3.0f}" for m, s in zip(out.mean, out.std, strict=True)))

# plumax runs the particles for several winds at once; here a sensor on the ground and three winds
turn = lambda a: uniform([3.0 * np.cos(np.radians(a)), 3.0 * np.sin(np.radians(a)), 0.0])
rows = ensemble_footprints([turn(a) for a in (40, 62, 84)], np.array([[8000.0, 8000.0, 10.0]]), air, (0.0, 10000.0, 25),
                           (0.0, 10000.0, 25), n_particles=3000, t_back=3600.0, dt=6.0, pbl_height=DEPTH, pbl_fraction=0.05)
print("winds, sensors, cells of ground:", rows.shape)
```
:::

Site 1 leaks 1,500 kg/h, and the wind is 22° off. With one wind we'd accuse site 5, with 870 ± 81 kg/h. With twenty it's site 1, with 1,574 ± 225. But site 2 still gets 590 ± 201, and it leaks nothing. Better, and not cured.

(ftm-winds-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know how wrong the wind is | another season, a valley | the true wind is outside of all members | measure it on real plumes, as in [Step 1](#ftm-winds-step-1) |
| the members are as different as the truth | many ensembles of weather models are too tight | bars that are too short | spread them until they hold |
| one turn for the whole square | fronts, the sea breeze | plumes that bend | real fields of wind, and [24.7](#ftm-emulator) |
| plumes are smooth | every single picture | bars that don't hold, even with the true wind | an error for the torn gas too: [24.2](#ftm-which-step-2) |

If you remember one thing: **don't average the winds, weigh them.** The picture knows something about the wind too, so let it vote.

(ftm-winds-words)=
## Words and symbols

:::{dropdown} Words

- **Ensemble, member**: many winds that could have been, and one of them. There are $N_e$.
- **$\mathbf{H}^{(m)}$**: the footprints for wind $m$. **$\bar{\mathbf{H}}$**: their mean.
- **$\mathbf{R}$, $\mathbf{R}_\text{wind}$**: the noise of the picture, and the error that comes from the wind.
- **$\mathbf{q}_a$**: what we think of the rates before.
- **$\text{cov}_m$**: how the members go together, cell by cell.
- **$p(u)$**: how likely wind $u$ is, before we look at the picture.
- **Bar**: the range that should hold the true rate in 80 % of the cases.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
