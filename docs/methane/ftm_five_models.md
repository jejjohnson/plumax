---
title: "6.4 · One leak, five models"
subtitle: "Follow the methane · the gas in the wind"
short_title: "6.4 Five models"
description: "We give a plume, puffs, particles and a grid the same few numbers about the air, and ask them what a large-eddy run shows. Which one you need depends on the question, and for a single picture even the best mean is 77 % off."
label: "ftm-five-models"
date: "2027-01-02"
keywords: ["methane", "model comparison", "Gaussian plume", "Gaussian puff", "Lagrangian particles", "Eulerian grid", "large-eddy simulation", "plumax"]
---

+++ {"part": "abstract"}

We now have five ways to carry gas. Here they get the same leak and the same afternoon, and three questions. What's the mean plume? What's on one picture? When does the gas of a leak that stops come and go? For the mean, the grid is 22 % off the large eddies, particles 30 % and the plume formula 41 %. But a second large-eddy run is 19 % off the first one, and it puts the particles in front. For one picture they're all about 77 % off, and so is the true mean itself. Puffs that follow the wind of a mast don't help either. For the leak that stops, a formula that takes no time at all is right to within two minutes. But on a sunny day the cheap models keep far too much gas at the ground beyond a kilometre. On the real gas of [6.2](#ftm-closures)'s meadow the order is another one again: the grid's recipe puts 90 % of the samplers within a factor of two, the plume 85 %, and plumax's particles 66 %.

+++

(ftm-five-models-problem)=
## The problem

Someone at a compressor station calls. There's a leak of 1,500 kg/h. They want to know where the gas goes. Which model do you open?

If you come from ocean modelling, you've been there. An oil spill can be a formula on the back of an envelope, a cloud of drifters in last night's currents, or a 1 km ocean model that needs the whole night. The last one isn't always the best answer. It's only the most expensive.

We have five such models now: the plume of [chapter 3](#ftm-ch3), the puffs of [chapter 4](#ftm-ch4), the particles of [chapter 5](#ftm-ch5), the grid of [6.1](#ftm-boxes) and the large eddies of [6.3](#ftm-large-eddies).

**What's the cheapest one that answers your question?**

### Running example: a compressor station on a warm afternoon

1,500 kg/h leave a compressor station in the Permian Basin around noon. The afternoon is the one of [6.3](#ftm-large-eddies): 3.6 m/s of wind and a warm layer that's 1.4 km deep. The large-eddy run plays the part of the real air. That's a choice, and we come back to it in [Step 5](#ftm-five-models-step-5).

(ftm-five-models-idea)=
## The idea

**ELI5: how do you get to school?** You can ask how long it takes. "Ten minutes" is a good answer, and nobody needs a map for it. You can ask which way to go, and then you need the map. And if you ask whether the light at the corner will be red tomorrow at 7:52, then no map in the world will tell you. So before you look for a better map, look at the question.

:::{prf:algorithm} Choose a model
:label: ftm-five-models-alg

**Input:** a question, and what you know about the air.

1. Write down the question with a unit: gas per metre, a width, a time, a picture.
2. Is it about a *mean*, or about *one moment*? For one moment, don't expect any model to put the gas in the right place ([Step 3](#ftm-five-models-step-3)).
3. Take the cheapest model that can answer at all ([Step 6](#ftm-five-models-step-6)).
4. Run the next better one once, for a case like yours. If the answer is the same, go back to the cheap one.
5. Check against real gas whenever there's any ([Step 5](#ftm-five-models-step-5)).
:::

(ftm-five-models-same)=
## The same air for everybody

(ftm-five-models-step-1)=
### Step 1: What each model is told

It wouldn't be fair to tune each model to the large eddies. So all of them only get what a mast, a balloon and the sun would tell you: the mean wind $U$, the friction velocity $u_*$, the Obukhov length $L$, the depth $h$ of the warm layer, and the natural speed of rising air, $w_*$.

| Model | What it makes of these numbers |
|---|---|
| **Plume** | Golder's rule turns $u_*$ and $L$ into a letter, and the letter into a width ([2.2](#ftm-six-letters)). It's an A, but only just |
| **Puffs** | the same letter, and a puff every 10 s that goes where the mast's wind blows in that minute |
| **Particles** | gusts at each height from Hanna's formulas, and 10,000 particles that remember their gust |
| **Grid** | Monin and Obukhov's $K$ up to a tenth of the layer and a bend back to zero at the lid [@troen1986]. Sideways $K$ is the gusts squared times how long they last, 174 m² s⁻¹ |
| **Large eddies** | the heat of the ground, and nothing about gusts |

Oceanographers know the grid's recipe as KPP, which does the same for the upper ocean.

(ftm-five-models-ask)=
## Three questions

(ftm-five-models-step-2)=
### Step 2: What's the mean plume?

::::{figure}
:label: fig-ftm-five-models-means

:::{anywidget} figures/five_models.mjs
:css: figures/start.css

{
  "figure": "means",
  "alt": "The mean plume from above by four models. The large eddies give a broad fan, 325 metres wide at 1 kilometre. The plume formula is a narrower wedge, 210 metres wide, with more gas on its axis. The grid's is as broad as the large eddies'"
}
:::

4.8 by 2.5 km, seen from above. The mean of 400 pictures, and three models. Steady puffs in a steady wind are the plume ([4.1](#ftm-one-puff)).
::::

::::{figure}
:label: fig-ftm-five-models-along

:::{anywidget} figures/five_models.mjs
:css: figures/start.css

{
  "figure": "along",
  "alt": "The width of the mean plume up to 3.5 kilometres. At 1 kilometre the large eddies say 325 metres, the grid 327, particles 250 and the plume 210. In the third view, gas at the ground, all three models rise from about the right amount near the leak to three or four times too much at 2 kilometres"
}
:::

Width, gas on the axis and gas at the ground.
::::

| | Width at 1 km | Whole map off from the 25 m run | … from the 50 m run |
|---|---|---|---|
| Plume, letter A | 210 m | 41 % | 24 % |
| Particles | 250 m | 30 % | 13 % |
| Grid | 327 m | 22 % | 27 % |
| Large eddies, cubes of 25 m | 325 m | | 19 % |
| Large eddies, cubes of 50 m | 257 m | 20 % | |

Who wins? The grid, if you believe the run with cubes of 25 m, and the particles, if you believe the one with 50 m. 100 minutes of a warm afternoon hold only a few of the largest swirls, and each run catches others. So the judge isn't sharp enough to rank them. The most we can say is that the plume of the letter is never the best, and that **for a mean from above, the particles and the grid are about as far from the large eddies as these are from themselves.** The plume is further off, at least from one of the two runs.

Some errors have a cause, though. The grid is too wide near the leak, 198 m instead of 146 m at 300 m, because a $K$ spreads gas as if the gusts had already forgotten where they came from ([5.1](#ftm-eddy-memory)).

Look at the third button. **At the ground all three are far higher than the large eddies from 1 km on**: 1.5 to 2.2 times at 1 km, and three to four times at 2 km. On a warm day the gas doesn't spread upwards like a stain. It's swept into the rising columns, leaves the ground as a whole, and only comes down again a few km later. None of the three has such columns: a formula, a $K$, and particles that each have a gust of their own. It's the school class from [6.2](#ftm-closures) again. Willis and Deardorff saw it in a water tank fifty years ago [@willis1976], and the sunny releases at Prairie Grass agree with the tank [@nieuwstadt1980]. So the sign is right. The size is less sure, because a large-eddy run is at its weakest at the ground ([6.3](#ftm-large-eddies-step-3)). From above, on a satellite's picture, you don't notice any of this.

(ftm-five-models-step-3)=
### Step 3: What's on one picture?

Now someone has *a* picture. We put twelve stations into the run, let all of them leak, and look at the gas 24 to 30 minutes later.

::::{figure}
:label: fig-ftm-five-models-one

:::{anywidget} figures/five_models.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "Above, one picture from the large-eddy run: a crooked band with lumps. Below, what a model says about it, a smooth wedge. Its middle is often a hundred metres or more beside the real one"
}
:::

The picture above and a model's answer below. Change the station, then the model.
::::

| Who | Off from the picture | Middle of the gas at 1 km, off by |
|---|---|---|
| Plume | 77 % | 204 m |
| Particles | 76 % | 203 m |
| Grid | 78 % | 204 m |
| The mean of the other eleven stations | 77 % | 211 m |
| Puffs in the mast's wind | 79 % | 198 m |

The fourth row is the one to remember. Even if somebody gave you the perfect mean, you'd be 77 % off. So **no better model of the mean will ever help you with a single picture.** All the differences of Step 2 are gone.

(Read the 77 % with care. We divide by the picture here, so a map without any gas would be 100 % off. In [6.3](#ftm-large-eddies-step-6) we divided by the mean, which is much paler than a picture, and got 156 %.)

Puffs should be the way out, because they get the wind of each minute. But here they gain nothing. The mast stands at the leak. By the time the gas is 1 km away it sits in other swirls, which the mast doesn't feel. And the letter's width already holds the waving of the plume, so puffs that wave do it twice. In [4.2](#ftm-film) a real mast didn't help much either. Puffs help when the wind turns for *all* the air, when a front comes in or the evening calm. They don't help against swirls of a few hundred metres, unless you have several masts.

(ftm-five-models-step-4)=
### Step 4: When does it come, and when is it gone?

The leak starts at noon and is closed half an hour later. 2 km downwind there's a village. We count the gas that goes over a line there.

::::{figure}
:label: fig-ftm-five-models-stops

:::{anywidget} figures/five_models.mjs
:css: figures/start.css

{
  "figure": "stops",
  "alt": "The gas that crosses a line 2 kilometres away against time. It begins after about ten minutes, holds the level of the leak for half an hour and is gone after about 40. The mean of twelve leaks follows the models, single leaks go from nearly nothing to more than twice the leak"
}
:::

The mean of twelve leaks, all of them as a band, and a model.
::::

| Minutes until … of the gas went by | 5 % | half | 95 % |
|---|---|---|---|
| Plume, moved by $x / U$ | 10.5 | 24.0 | 37.5 |
| Puffs | 10.7 | 24.6 | 38.9 |
| Particles | 9.6 | 24.3 | 38.9 |
| Grid | 10.3 | 24.2 | 38.1 |
| Large eddies, mean of twelve | 11.2 | 25.3 | 39.1 |

"The distance over the wind" gets all three times to within two minutes. Twelve single leaks differ by one to two minutes from each other. For a question like this you don't need a computer.

But look at the band. While the leak is steady, the gas that crosses the line isn't. At single stations it reaches 1.5 to 2.9 times the leak, when a lump goes by, and a few minutes later there's nearly nothing. Whoever drives through this plume once and multiplies gas by wind gets one draw from that band. That's why you drive through it several times.

(ftm-five-models-choose)=
## Check and choose

(ftm-five-models-step-5)=
### Step 5: Ask real gas

So far a model was the judge. Let's ask the meadow of [6.2](#ftm-closures) again: 63 real releases, measured at five arcs, and the gas added up along each arc.

::::{figure}
:label: fig-ftm-five-models-meadow

:::{anywidget} figures/five_models.mjs
:css: figures/start.css

{
  "figure": "meadow",
  "alt": "What three models say over what the samplers found, for the middle release at each arc. By day the plume goes from 0.68 at 50 metres to 1.38 at 800, particles stay around one half, and the grid goes from 0.86 to 1.59. By night particles and the grid go from 1.0 to 1.45, and the plume falls to 0.63"
}
:::

By day and by night. Distances up to 800 m.
::::

| Within a factor of two | |
|---|---|
| Plume by the letter | 85 % |
| Particles, plumax's own gusts | 66 % |
| The grid's recipe, Monin and Obukhov | 90 % |

Particles know the most about gusts, and still they come last. By day they have half the gas at the samplers. [5.2](#ftm-gusts-by-height) found out why: near the ground the gusts of Hanna's formulas last far too long, so the gas shoots up and away. With a memory that fits the mixing near the ground, particles reach 92 %. plumax has such a memory after version 0.7.2, and this page was computed with the old one. So it isn't the kind of model that fails here, it's one number in it.

The grid's recipe says too much gas at 800 m, by 1.59 on sunny days. That's the same sign as in Step 2, where the gas leaves the ground faster than any of these models think. Some of it may be the grass that took up gas ([6.2](#ftm-closures)).

And the large eddies? We can't ask them. The swirls at 1.5 m above a meadow are a metre large, and our cubes have 25 m. **The model that was the judge in Step 2 can't even enter this contest.**

(ftm-five-models-step-6)=
### Step 6: Which one, then?

First the price. All of them ran on the same four cores, for one map of a steady plume:

| Model | Seconds |
|---|---|
| Plume | 0.0001 |
| Puffs | 0.0006 |
| Particles (10,000) | 1.4 |
| Grid (boxes of 50 by 40 m) | 11 |
| Large eddies, for an hour, cubes of 50 m | 40 |
| Large eddies, for an hour, cubes of 25 m | 1,100 |

From the first to the last it's a factor of about ten million. So the question is where that money buys you something.

| Your question | Take | Why |
|---|---|---|
| How much gas is in each metre of a steady plume? | $Q/U$ | no model at all ([3.1](#ftm-plume-formula)) |
| When does it arrive, when is it over? | the distance over the wind | within two minutes at 2 km |
| The mean over an hour, from above | plume, or particles for a better width | 24 to 41 and 13 to 30 % off |
| The same with hills, sea breeze or a changing wind field | the grid | the only cheap one with a wind in every box |
| The leak changes, or the wind turns everywhere | puffs | a history for each puff |
| Who leaks, seen from one sensor? | particles, backwards | only the sensor's gas has to be followed ([24.1](#ftm-footprint)) |
| Gas at the ground, 1 km and more, on a sunny day | large eddies, or better a few samplers | the others say 1.5 to 5 times as much, and nobody's sharp there |
| What could a picture look like? | large eddies | the others only know means |
| What *did* this picture look like? | nobody | fit the picture itself ([chapter 20](#ftm-ch20)) |

If you remember one thing: **first ask whether you want a mean or a moment. For a mean, a cheap model is often enough. For a moment, the expensive one only tells you how wrong you may be.**

Next: can a network learn to do what a grid does? That's [6.5](#ftm-learned-transport).

(ftm-five-models-code)=
## The code

The four cheap models all live in plumax. Here they get the same leak, one after the other:

:::{dropdown} One leak, four calls
```python
import time
import numpy as np
from plumax.gauss_plume import simulate_plume
from plumax.gauss_puff import simulate_puff
from plumax.lagrangian import HannaTurbulence, simulate_lagrangian
from plumax.les_fvm import simulate_eulerian_dispersion

LEAK, WIND, LID = 1500 / 3600, 3.6, 1400.0          # kg/s, m/s, m
STAR, L, LIVELY = 0.29, -10.0, 2.06                 # m/s, m, m/s
SPOT, FROM = (0.0, 0.0, 10.0), 270.0                # a low leak, wind from the west
box = dict(domain_x=(25, 2525, 50), domain_y=(-975, 975, 40), domain_z=(10, 1390, 70))
half_hour = np.arange(0, 1801, 60.0)

runs = {
    "plume": lambda: simulate_plume(LEAK, SPOT, WIND, FROM, "A", **box),
    "puffs": lambda: simulate_puff(
        LEAK, SPOT, np.full(31, WIND), np.full(31, FROM), "A",
        **box, time_array=half_hour, release_frequency=0.1, scheme="briggs").isel(time=-1),
    "particles": lambda: simulate_lagrangian(
        LEAK, SPOT, HannaTurbulence(STAR, LID, L, LIVELY),
        (0, 2500, 50), (-1000, 1000, 40), (0, LID, 70), n_particles=5000,
        t_end=1800, dt=2.0, wind_speed=WIND, wind_direction=FROM, pbl_height=LID),
    "grid": lambda: simulate_eulerian_dispersion(
        domain_x=(-525, 2975, 70), domain_y=(-975, 975, 40), domain_z=(0, LID, 70),
        t_start=0, t_end=1800, save_interval=600, emission_rate=LEAK, source_location=SPOT,
        source_radius=5.0, uniform_wind=(WIND, 0, 0), eddy_diffusivity=(50.0, 30.0)).isel(time=-1),
}
for name, run in runs.items():
    began = time.time()
    gas = run()
    column = gas.concentration.sum("z") * 20 * 1.504e6      # ppm m, from kg/m2
    line = column.sel(x=1000, method="nearest")                          # across the wind, 1 km away
    wide = float(np.sqrt((line * gas.y**2).sum() / line.sum()))
    print(f"{name:10s} {wide:4.0f} m wide, {float(line.max()):4.0f} ppm m, {time.time() - began:5.1f} s")
```
:::

It prints

```text
plume       209 m wide,  330 ppm m,   1.1 s
puffs       233 m wide,  330 ppm m,   3.3 s
particles   250 m wide,  306 ppm m,   4.8 s
grid        172 m wide,  407 ppm m,  13.5 s
```

The widths are 1 km downwind, and the ppm m are the most in that row. The times contain the compilation. The grid gets one $K$ for the whole sky here, and a smaller one to the sides, so it's narrower than the one on this page.

(ftm-five-models-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the large eddies are the truth | near the ground, and for the few largest swirls | another run, another width (257 or 325 m) | real releases, several runs |
| a mean wind that holds for an hour | a front, a sea breeze, sunset | a plume in the wrong direction | puffs, or a grid with a real wind field |
| flat ground | hills and towns | nothing warns you | the grid, or large eddies with a surface |
| a leak without any heat | a flare | gas that starts high up | [3.3](#ftm-hot-gas) |
| twelve stations are enough | rare pictures | the extremes are missing | a longer run |

(ftm-five-models-words)=
## Words and symbols

:::{dropdown} Words

- **$Q$**: how much leaks, in kg s⁻¹.
- **$U$**: the mean wind, in m s⁻¹.
- **$u_*$**: the friction velocity, in m s⁻¹: how hard the wind rubs on the ground.
- **$L$**: the Obukhov length, in m: below zero when the sun warms the ground.
- **$h$**: the depth of the warm layer, in m.
- **$w_*$**: the natural speed of rising air, in m s⁻¹ ([6.3](#ftm-large-eddies)).
- **$K$**: how fast swirls mix, in m² s⁻¹.
- **Off by**: the root of the summed squares of the difference, over that of the large eddies, from 200 m to 3.5 km.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-large-eddies/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-large-eddies).
