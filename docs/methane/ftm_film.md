---
title: "4.2 · A wind and a leak that change"
subtitle: "Follow the methane · the gas in the wind"
short_title: "4.2 Changing wind and leak"
description: "Each puff remembers when it left. So one picture of a plume is a record of the last minutes, if you know the wind of those minutes. We read a real film of a metered leak that way, and see how often a straight plume points the wrong way."
label: "ftm-film"
date: "2027-01-02"
keywords: ["methane", "Gaussian puff", "time-varying wind", "emission history", "AVIRIS-3", "controlled release", "METEC"]
---

+++ {"part": "abstract"}

Gas that's far from the pipe left it long ago. So a picture of a plume is a record of the last minutes, lying on its side. To read it you need the wind of those minutes. We try it on a real film: three pictures in half a minute of a leak of 150 kg/h, and the wind every five seconds. The picture holds about three times as much gas per metre far from the pipe as near it. Read with the wind of the moment, that's a leak that was 550 to 800 kg/h three minutes ago and has dropped since. Read with the wind record, the burst is gone: the leak scatters between about 40 and 340 kg/h, around 220, for four minutes. The wind had risen from 2 to 6 m/s. That explains a good part of the pattern, but not all of it: the gas is still 1.5 times too much, and we say what may be behind it. Then we follow 8,793 moments of a spring in Colorado. After one kilometre a straight plume drawn with the last minute's wind misses the gas by 93 m in the middle case, and with the mean of ten minutes by 39 m.

+++

(ftm-film-problem)=
## The problem

In [4.1](#ftm-one-puff) we built a plume from puffs, in a wind that never changed. That was practice. This page is what puffs are for.

Think of two things that happen all the time. The wind turns, and the plume gets a kink. Or somebody opens a valve for five minutes, and a thick piece of plume drifts away. In a picture both look like a plume with an odd shape. **Can we tell from one picture what the wind did, and what the leak did?**

You've done something like it if you've worked with a sediment core or an ocean section. Depth is time. But only if you know how fast the mud came down. For a plume, distance is time, and the wind is the rate of the mud.

### Running example: a well, and a pipe that we know

The story is about a gas well that burps now and then. To learn how to read its plumes, we start with a pipe where somebody knew the answer.

On 26 January 2025 a team let out 150 kg/h of methane from a pipe 7 m high, near Casa Grande in Arizona. A plane with the camera AVIRIS-3 flew over, and by tilting the camera it took three pictures within 29 s [@eastwood2025]. On the ground a mast measured the wind at 2 and 10 m, and a lidar the wind above. All of it is open data.

(ftm-film-idea)=
## The idea

**ELI5: a conveyor belt.** You stand at the end of a belt in a bakery. Somebody puts on one roll every second. If the belt runs steadily, the rolls lie evenly, and where they lie closer together, the baker was faster. But if the belt itself ran slowly for a while, the rolls also lie closer together, and the baker did nothing. To know about the baker you need to know about the belt.

:::{prf:algorithm} Read a picture as a history
:label: ftm-film-alg

**Input:** a picture of a plume, the place of the leak, and the wind $u(t)$ of the time before the picture.

1. Move a puff from each moment $t_k$ with the wind that came after it. That gives its place now ([Step 1](#ftm-film-step-1), [Step 2](#ftm-film-step-2)).
2. So each place in the picture has a time: when its gas left.
3. Take the gas per metre of the plume, $\lambda$, at that place ([Step 3](#ftm-film-step-3)).
4. The leak at that time was $Q(t_k) = \lambda \cdot u(t_k)$ ([Step 4](#ftm-film-step-4)).
5. Stop where the picture ends, or where the wind record does.
:::

(ftm-film-turn)=
## Puffs in a changing wind

(ftm-film-step-1)=
### Step 1: Each puff goes its own way

A puff that left at $t_k$ has been pushed by every wind since. Its middle is now at

$$
\mathbf{c}_k(t) = \mathbf{c}_0 + \int_{t_k}^{t} \mathbf{u}(t')\,dt'
$$

That's a sum of arrows, one a minute. It's how you'd work out where a drifter is from a current meter.

Here's an hour of real wind. At the test site METEC in Colorado, sensors wrote down the wind every minute from January to May 2022 [@jia2025].

::::{figure}
:label: fig-ftm-film-follow

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "follow",
  "alt": "Puffs from a gas well in an hour of real wind that turns by about 90 degrees, seen from above. The line of puffs bends away from the straight plume of the minute's wind and is about 3 kilometres long"
}
:::

Three real hours. Move the minute, switch to the burst, and touch a puff to see its age.
::::

In the hour that turns, look at what the dashed line gets wrong. It's the plume that you'd draw with the wind of this minute. Close to the well it's right. A kilometre out, the gas is somewhere else.

Then switch on the burst. For five minutes the leak is 25 times stronger, and you can watch that piece of plume travel. At minute 50 it's more than a kilometre away, and the well looks quiet again.

In the calm hour there's no plume at all. The puffs pile up, go out and come back. Distance isn't time any more, and no reading of the picture will work.

(ftm-film-film)=
## A real film

(ftm-film-step-2)=
### Step 2: Three pictures and a wind record

::::{figure}
:label: fig-ftm-film-film

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "A real methane plume from above, 1,300 metres long, north to the right. From the pipe a thin ribbon bends to the east, turns back, and ends in a wide, patchy cloud 700 to 1,200 metres away"
}
:::

The metered leak in Arizona, three times in half a minute. North is to the right, and west is on top.
::::

Near the pipe the plume is thin. Far away it's wide, and it has *more* gas. That can't be from spreading, since spreading doesn't make gas.

Now the wind before the pictures.

::::{figure}
:label: fig-ftm-film-wind

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "wind",
  "alt": "The wind in the five minutes before the pictures. At 10 metres it stays near 2 metres a second until two minutes before, then rises to between 5 and 8. At 2 metres it is mostly lower"
}
:::

The mast's wind. Each moment also tells you how far its gas has come by now.
::::

For minutes the wind was about 2 m/s. Then, one to two minutes before the pictures, it rose to 6. The gas at 800 m left the pipe about four minutes earlier, in the slow wind.

(ftm-film-step-3)=
### Step 3: Gas per metre

In one second the leak lets out $Q$ kilograms, and the wind spreads them over $u$ metres. So behind the pipe there are

$$
\lambda_k = \frac{Q(t_k)}{u(t_k)}
$$

kilograms in each metre. If all puffs then move along together, the metres between them stay as they are, and $\lambda$ stays what it was at the start. **The picture doesn't show the leak. It shows the leak divided by the wind, at the time when the gas left.**

To get $\lambda$ from a picture, add up all gas across the plume in each step to the north.

::::{figure}
:label: fig-ftm-film-metre

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "metre",
  "alt": "Grams of methane in each metre of the plume against the distance from the pipe, in the first picture: about 10 near the pipe, 20 at 600 metres and 41 at 975. Puffs in the wind of the record rise from 8 to 20, and a steady plume is flat at 8"
}
:::

Gas per metre in the picture, from puffs in the measured wind, and from a steady plume.
::::

In the first picture there are 9 to 13 g in each metre near the pipe, and 33 and 41 g at 825 and 975 m. (Beyond 750 m we count only gas less than 190 m east of the pipe, to leave out an older strand there. It matters most in the last step, where the plume seems to end.) A steady plume in the wind of the moment would have 8 g everywhere. Puffs in the mast's wind rise too, from 8 to 20 g.

We put it to all three pictures at once. Each model may be scaled by one number, since a camera's scale is never perfect. What's left then is the shape:

| Wind from | Steps of 150 m | Miss factor, puffs | Miss factor, steady | Scale for the puffs |
|---|---|---|---|---|
| mast, 10 m | 19 | 1.60 | 1.81 | 1.46 |
| lidar, 11 m | 23 | 1.50 | 1.90 | 1.80 |
| lidar, 40 m | 23 | 1.59 | 1.90 | 1.89 |
| mast, 2 m | 13 | 1.87 | 1.61 | 0.70 |

With the wind at 10 m and above, the puffs get the shape better than a flat line does. It isn't a triumph, though. A slower wind reaches less far back, so each row of the table has its own steps. On the 13 steps that all four winds reach, close to the pipe, the flat line misses by 1.61, and the puffs by 1.63 to 1.71, and by 1.87 with the wind at 2 m. **So the puffs win only with the far gas, the gas from before the wind rose.** That's where a steady plume has nothing to say. Near the pipe all the gas is young, and there both are equally good.

(ftm-film-step-4)=
### Step 4: Read the leak

Now we turn it around: $Q = \lambda \cdot u$. We do it twice. Once as you would with only a weather report: one wind, the one of the last minute, for all gas. And once with the record.

::::{figure}
:label: fig-ftm-film-history

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "history",
  "alt": "The leak rate read from one picture against the minutes before it. With the wind of the moment it rises backwards from 236 kilograms an hour to 802 three minutes earlier. With the wind record it stays between 158 and 273 for four minutes. The meter says 150"
}
:::

The same picture, read in two ways. The meter's record covers only the time of the pictures.
::::

With one wind for everything, the picture tells a dramatic story: three minutes ago the leak was at 650 to 800 kg/h, and then somebody turned it down. With the record the drama is gone. The first picture then says 158 to 273 kg/h over four minutes, and the last one 40 to 317, with no clear burst in either. (With the lidar's wind single steps go up to 480 at 11 m, and to 640 at 40 m.) And each piece of gas gets another age: the gas at 825 m left 3.9 minutes before the picture, and not 2.5.

**So the slow wind looked like a large leak.** If this had been a well with no meter, we'd have reported a burst that never was.

What's still wrong? The record gives about 220 kg/h on average, and the meter says 150. We don't know why, and there are five suspects.

- **The leak.** The meter's record starts 44 s before the first picture. It may have been larger before. The team itself averages only the last minute.
- **The camera.** It turns light into gas with a table, and a wrong scale would push all numbers up.
- **Our steps to the north.** The wind also had a part to the east, and then the gas in one metre to the north is a bit more than the gas in one metre of plume. That's up to 13 % near the pipe and 5 % far away.
- **Gas that catches up.** If the near gas goes faster than the far gas, it piles up in between, and the gas per metre grows on the way.
- **The wind.** The gas may have gone more slowly than the mast's wind. That one we can look at, and the piling up with it.

(ftm-film-step-5)=
### Step 5: Watch the gas move

We have three pictures, so we can do what the team did: see how far the gas itself has gone. We cut out a piece of the first picture and look for the place where it fits best in the last.

| Piece, metres north of the pipe | It went | The wind at 10 m in that time |
|---|---|---|
| 150 to 350 | 5.3 m/s | 6.6 m/s |
| 300 to 500 | 5.0 m/s | 6.6 m/s |
| 700 to 1,200 | 3.2 m/s | 6.6 m/s |

The gas is slower than the mast's wind, and the far gas is much slower. So the near gas does catch up: with these speeds the gas per metre grows by 14 to 22 % a minute. The paper follows pieces that are 1.2 km away on average, in two pairs of pictures, and gets a leak of 165 and of 128 kg/h. The mean, 148 kg/h, is right on the meter. (We can't say anything about the piece between 500 and 700 m. It finds no good match.) (Gas that's higher up also seems to shift when the camera tilts: 0.5 m to the east for every metre of height. At these heights it changes our speeds by less than 1 m/s.)

Why would far gas be slower? Our guess: the gust that the mast felt hadn't reached everything a kilometre away. Our puffs all feel one wind at the same moment, everywhere, and the real air doesn't do that. It's the question of [4.3](#ftm-random-paths).

Could each puff simply keep the wind that it left with? Then the gas of the slow minutes would still be crawling at 2 m/s. Nothing that left within the record, the last four to five minutes, would be further than about 740 m with the mast's wind at 10 m, or 930 m with the lidar's at 11 m. Only its wind at 40 m gets to between 990 and 1,110 m. The thick gas goes on to 1,050 m in the first picture, and to 1,200 m in the others. We think, but can't show, that the truth is in between: the old gas was pushed by the new wind, but not by all of it.

(ftm-film-often)=
## How much does it matter?

(ftm-film-step-6)=
### Step 6: A spring of wind

One morning in Arizona is one case. So we take the whole record from Colorado, 155,000 minutes. Every ten minutes we look at where the gas of the last three hours is, and how far it lies beside the straight plume. We leave out the calm moments, below 1.5 m/s. That leaves 8,793 looks.

::::{figure}
:label: fig-ftm-film-turns

:::{anywidget} figures/film.mjs
:css: figures/start.css

{
  "figure": "turns",
  "alt": "How many metres the gas lies beside a straight plume, 1 kilometre from the leak. With the wind of the last minute 93 metres in the middle case, with the mean of ten minutes 39, and with the mean of an hour 173"
}
:::

The middle case and 8 of 10 cases, for three distances.
::::

| Beside the straight plume, middle case | Last minute | Mean of 10 minutes | Mean of an hour |
|---|---|---|---|
| at 300 m | 8 m | 31 m | 59 m |
| at 1 km | 93 m | 39 m | 173 m |
| at 3 km | 422 m | 141 m | 345 m |

There's no best wind. There's a best wind *for a distance*. At 300 m the gas is two minutes old, and the last minute knows it best. At 1 km it's six minutes old in the middle case, and at 3 km 17. **Average the wind over the time that the gas has been on its way.** An hourly wind from a weather model, as in [2.3](#ftm-which-wind), is a blunt tool for a plume of 1 km. With it the gas is outside the plume of a cloudy day (more than two widths off) in 54 % of the looks, and with the mean of ten minutes in 10 %.

One caution: here all gas goes with the wind of the site, everywhere. Step 5 showed that it doesn't. So these are numbers about the wind, and the misses of real plumes will differ.

(ftm-film-step-7)=
### Step 7: How far back does a picture go?

Two clocks end the story. The first is the picture: gas that has left it is gone. If the plume can be followed over a length $\ell$, the history is $\ell / U$ long. In Arizona that was four to five minutes for 1,200 m. A satellite that follows a large plume for 5 km in 3 m/s sees half an hour.

The second is the blur. Puffs also spread along the wind, and two events closer together than $2\,\sigma_x / U$ melt into one. At 1 km on a cloudy day with 3 m/s that's 50 s. Here we took the width of a mean plume, and a puff is narrower ([4.1](#ftm-one-puff-step-6)), so take it as an upper limit. So old news is not only older. It's vaguer.

After that, [21.2](#ftm-changing-leak) goes on: there several pictures together give the history of a leak.

(ftm-film-code)=
## The code

`infer_emission_timeseries` reads a history from puffs. It gives each puff its own leak rate and lets the rate walk randomly, so that neighbours are alike. Here's a well with a burst, and a wind that rises and turns. One picture, 30 noses.

:::{dropdown} Let the wind turn, let the leak burst, and read it back
```python
import jax
import jax.numpy as jnp
import numpy as np
from plumax.gauss_puff import (
    WindSchedule, evolve_puffs, get_dispersion_scheme, infer_emission_timeseries,
    make_release_times, release_durations, simulate_puff_field,
)

jax.config.update("jax_enable_x64", True)
NOW, EVERY = 600.0, 30.0                       # s: the picture, and one puff to the next
clock = np.arange(0.0, NOW + 1, 60.0)
speed = np.linspace(1.5, 6.0, 11)              # m/s: the wind rises
way = np.linspace(250.0, 290.0, 11)            # degrees that it comes from: it turns
params, widths = get_dispersion_scheme("briggs")

# a leak of 150 kg/h, and 900 kg/h for two minutes
born = make_release_times(0.0, NOW, 1 / EVERY)
leak = np.where((born >= 300) & (born < 420), 900.0, 150.0) / 3600
wind = WindSchedule.from_speed_direction(clock, speed, way)
mass = leak * release_durations(born, NOW)
puffs = evolve_puffs(wind, born, jnp.array(NOW), (0.0, 0.0, 0.0), mass)

# one picture: the gas near the ground, on three noses beside every second puff
near = np.arange(0, len(born), 2)
spots = [(float(puffs.x[k]) + a, float(puffs.y[k]) + b) for k in near for a, b in ((0, 0), (20, 30), (-20, -30))]
spots = (*np.array(spots).T, np.zeros(len(spots)))
gas = simulate_puff_field(tuple(map(jnp.asarray, spots)), puffs, params["D"], widths)
NOISE = 1e-6                                   # kg/m3, about 1.5 ppm
seen = np.asarray(gas) + np.random.default_rng(0).normal(0, NOISE, gas.shape)

draws = infer_emission_timeseries(
    seen, spots, np.full(seen.shape, NOW), (0.0, 0.0, 0.0), clock, speed, way,
    release_frequency=1 / EVERY, t_start=0.0, t_end=NOW, stability_class="D",
    scheme="briggs", prior_mean=0.05, prior_std=0.05, rw_step_std=0.5,
    obs_noise_std=NOISE, num_warmup=400, num_samples=400,
)["emission_rate"] * 3600
low, middle, high = np.percentile(draws, [10, 50, 90], axis=0)
for k in range(0, len(born), 2):
    print(f"{(NOW - born[k]) / 60:4.1f} minutes ago, {float(puffs.travel_distance[k]):5.0f} m on: "
          f"{middle[k]:4.0f} kg/h ({low[k]:.0f} to {high[k]:.0f}), really {leak[k] * 3600:.0f}")
```
:::

It takes about half a minute and needs NumPyro. The burst is found, but its edges are soft. Just inside it reads 388 kg/h (222 to 593) where 900 is true, and just outside 282 (198 to 391) where 150 is true. There even the bars miss, because the walk wants neighbours to be alike. The oldest puffs have wide bars. That's the blur of Step 7.

And this test is easy: the code knows the true wind, the true widths, and where each puff is. In Arizona we knew none of them exactly.

(ftm-film-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know the wind of the last minutes | only an hourly wind | bursts that never were | a mast, or two pictures |
| one wind for all gas | a gust that's smaller than the plume | far gas that's too slow or too fast | [4.3](#ftm-random-paths), or watch the gas move |
| the wind at the gas's height | hot gas, tall stacks | a leak that's off by a steady factor | the wind higher up, [3.3](#ftm-hot-gas) |
| distance is time | calm air, a wind that turns back | puffs on top of each other | many pictures, [21.2](#ftm-changing-leak) |
| all gas is in the picture | a faint far end | a leak that seems to have just begun | trust only what you can see |

If you remember one thing: **a picture shows the leak divided by the wind of back then. Without the wind of back then, a lull looks like a burst.**

Next: what if nobody measured the wind? Then we let it be random. That's [4.3](#ftm-random-paths).

(ftm-film-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{c}_k(t)$**: where the middle of puff $k$ is at time $t$, in m.
- **$t_k$**: when puff $k$ left.
- **$\mathbf{u}(t)$**: the wind, an arrow, in m/s. $u$ is its length.
- **$\lambda$**: the gas in each metre of the plume, in kg/m.
- **$\ell$**: the length over which a plume can be followed, in m.
- **Typical miss**: take the ratio of picture and model in each step. A miss of 1.5 means that the ratios scatter by a factor of 1.5 around the best single scale.
- **METEC**: a test site for leaks, in Fort Collins, Colorado.
- **Random walk**: a prior in which each value is the last one plus a small random step.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-puff/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-puff). [The film](https://zenodo.org/records/15185461) is under CC BY 4.0, and [its winds](https://zenodo.org/records/16782430) under Apache 2.0. The wind in Colorado comes with the code [FastGaussianPuff](https://github.com/Hammerling-Research-Group/FastGaussianPuff), under MIT.
