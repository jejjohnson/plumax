---
title: "21.2 · A leak that changes"
subtitle: "Follow the methane · how much?"
short_title: "21.2 A leak that changes"
description: "A gas well lets go of ten times as much for half an hour. From a few pictures and a grid model run backwards we find when, and how much. And we learn what torn gas does to the error bars."
label: "ftm-changing-leak"
date: "2027-01-01"
keywords: ["methane", "4D-Var", "adjoint", "data assimilation", "time-varying emission", "background"]
---

+++ {"part": "abstract"}

A plume is a tape recorder. The gas close to the well left a minute ago, and the gas at the far end half an hour ago. So a few pictures hold the whole history of a leak, if you know how to play the tape. We do it with a model of wind and mixing on a grid, and you'll see why people run such a model *backwards*. In a world that the model knows, we get the gas of a half-hour burst to within 1 %. With torn gas it's harder: 8 of 10 answers for the burst lie between 0.83 and 1.09 times the truth, and the rate at one moment is off by about 760 kg/h. And if you tell the method that only the camera makes errors, its 80 % bars hold the truth in 14 % of the cases.

+++

(ftm-changing-leak-problem)=
## The problem

In this chapter we fit what was measured, and nothing that somebody made from it. In [21.1](#ftm-one-fit) that was the light of one picture, and the leak was steady. Real leaks often aren't. A worker opens a valve to let the liquid out of a well, gas rushes out for half an hour, and then it's over.

You know this kind of question from the ocean. A drifter shows up on a beach on Tuesday. Where and when did it go into the water? You take a current model and run it *backwards* from the beach. Or you have a week of altimeter tracks and want the state of the sea on each day: you put all the tracks into one window and find the one history that fits them all. That's 4D-Var.

**When did the well let go of more, and how much gas was it?**

### Running example: a gas well

Our well leaks 500 kg/h. Between minute 60 and minute 90 it's 5,000 kg/h. That's the burst. A camera takes a picture of 3 × 8 km every 15 minutes, for three hours. Everything is simulated, in a wind of 3 m/s at 10 m: once by the same model that we use to look for the leak, and then in 64 worlds with eddies that tear the gas.

(ftm-changing-leak-idea)=
## The idea

**ELI5: toothpaste.** Squeeze a tube while you walk slowly along a table. You get a long stripe, thick where you squeezed hard and thin where you didn't. Later somebody looks at the stripe. They know how fast you walked. So they can say: "here, twenty seconds before the end, you squeezed hard."

The stripe is the plume, and your walking is the wind. Here's what makes it harder: the toothpaste spreads, and the walk wobbles.

$\mathbf{q}$ holds the leak every five minutes. $\mathbf{H}_k$ is the grid model: it takes the whole history $\mathbf{q}$ and says what picture $k$ should look like. $\mathbf{y}_k$ is the real picture. The best history makes this cost small:

$$
\begin{aligned}
\mathcal{J}(\mathbf{q}) = \; & \tfrac{1}{2} \sum_k \Vert \mathbf{y}_k - \mathbf{H}_k \mathbf{q} \Vert^2_{\mathbf{R}^{-1}} \\
& + \tfrac{1}{2} \Vert \mathbf{q} - \mathbf{q}_a \Vert^2_{\mathbf{B}^{-1}}
\end{aligned}
$$

The first line says: fit all the pictures. $\mathbf{R}$ is how wrong we expect them to be. The second line says: don't go wild. $\mathbf{q}_a$ is what we think before we look (1,500 kg/h, give or take 2,000), and $\mathbf{B}$ says that a leak now and a leak five minutes later are probably similar.

:::{prf:algorithm} Find the history of a leak
:label: ftm-changing-leak-alg

**Input:** a few pictures and their times, the wind, and how large and how jumpy a leak may be.

1. For each five minutes of the leak, ask the grid model where that gas is in each picture ([Step 1](#ftm-changing-leak-step-1)).
2. Find the history that fits all pictures at once. For a large model, run it backwards ([Step 2](#ftm-changing-leak-step-2)).
3. Ask how wrong the *model* is, and put that into $\mathbf{R}$ ([Step 3](#ftm-changing-leak-step-3)).
4. Check the error bars on leaks that you know ([Step 4](#ftm-changing-leak-step-4)).
5. Look at the wind and at the gas that was there before ([Step 5](#ftm-changing-leak-step-5)).
:::

(ftm-changing-leak-tape)=
## Play the tape

(ftm-changing-leak-step-1)=
### Step 1: When did this gas leave?

The grid model of [chapter 6](#ftm-ch6) cuts the air into boxes, and moves the gas from box to box. Here the boxes are 100 m wide. Let the leak run, and colour the gas by the time at which it left the well.

::::{figure}
:label: fig-ftm-changing-leak-tape

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "tape",
  "alt": "A plume in the grid model. Tapping it shows when the gas in that cell left the well: 2 km downwind about 10 minutes before the picture"
}
:::

Tap the plume, near the well and far away.
::::

Two kilometres downwind you look ten minutes into the past. At the far end of our picture it's about 35 minutes. Beyond that the tape is cut off: that gas has left the picture.

You can read two rules from this. A picture tells you about the last half an hour and nothing before. And the further out you look, the more the minutes blur into each other.

(ftm-changing-leak-step-2)=
### Step 2: One history for all pictures

Our unknown is the leak every five minutes, from minute −50 to minute 180: 47 numbers. To improve a guess, we need to know for each of them whether a bit more would help. We could run the model 47 times, each time with one number changed.

Or we run it once, backwards. Start with the misfit in each picture. Let it drift *upwind*, back to the well, and note when it gets there. If there's too much gas 2 km downwind in the picture of minute 90, the misfit arrives at the well at minute 80. So that's the number to change. This backward run is called the **adjoint**, and JAX writes it for us. Our model is small, so for the figures we did make all 47 runs. One backward run gives the same slopes to within half a percent, and that's what the code block below uses.

First the easy case: the gas is moved by the very model that we use, and only the camera is noisy.

::::{figure}
:label: fig-ftm-changing-leak-calm

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "calm",
  "alt": "The leak over three hours, true and found, in a world that the model knows. With a picture every 15 or 30 minutes the burst is found in the right place, with its gas right to within 1 percent. With a picture every hour the gas is still right to within 3 percent, but the bars are much longer"
}
:::

The triangles are the pictures. We draw a point every five minutes, so the two jumps look like ramps.
::::

By the gas of the burst we mean all that left between minute 50 and minute 100, with the usual leak in it: 2,708 kg. With a picture every 15 minutes we find 2,699. Every 30 minutes still gives 2,703. Every hour gives 2,647 ± 226 kg (one standard deviation), where it was ± 14 before, and the start of the burst is a guess. Of course: the tape is 35 minutes long, so with a picture every hour there are 25 minutes that nobody ever recorded. There the answer comes from $\mathbf{q}_a$ and $\mathbf{B}$, and not from the data.

So here's a rule for planning: **a picture at least as often as the wind empties your picture.**

(ftm-changing-leak-torn)=
## Now tear the gas

(ftm-changing-leak-step-3)=
### Step 3: The model is wrong, and how

Real gas doesn't spread smoothly. So we take 64 worlds with eddies, and let the same well leak in them. Our grid model knows nothing about the eddies. It only knows one steady wind, 3.5 m/s. We picked that by hand, because most of the gas rides higher than 10 m, where the wind is faster.

::::{figure}
:label: fig-ftm-changing-leak-film

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "Three maps for a picture at 90 minutes: torn gas with clumps and gaps, the smooth plume of the grid model with the same leak, and the difference, which is larger than the smooth plume"
}
:::

Move the slider through the burst. The leak is the *same* in both.
::::

Look at the difference. It's larger than the smooth plume itself, and far more than the camera's noise. It also isn't noise: it comes in clumps, a few hundred metres long. If one cell holds too much gas, so do its neighbours.

So what do we put into $\mathbf{R}$? Three choices:

- **Only the camera errs.** $\mathbf{R}$ is the camera's noise. That's what you get if you don't think about it.
- **The model errs too, cell by cell.** We let the fit find out how much, as in [20.1](#ftm-fit-plume-step-2).
- **The model errs in clumps.** As before, but the error has its own pattern of long and short waves. We learn that pattern from 32 of the worlds, where we know the leak, and then use it on the other 32.

::::{figure}
:label: fig-ftm-changing-leak-torn

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "torn",
  "alt": "The leak over three hours in one world of torn gas, true and found, with bars, and the rate from each picture alone. With a picture every 15 minutes the burst is visible, but its height and edges are off by hundreds of kilograms per hour"
}
:::

One of the worlds that we test on, with errors in clumps. The blue dots take each picture by itself.
::::

With clumps, a typical rate is off by 760 kg/h. Cell by cell it's 970, and with only the camera 1,940. So telling the truth about the model makes the rates better too, and not just the bars. The gas of the whole burst gets no better from it: it comes out at 0.94 times the truth in the middle, and 8 of 10 worlds lie between 0.83 and 1.09.

And the blue dots? They're the simple way: take the gas in the first 1.5 km, divide by the 1.5 km, and multiply by the wind. For the leak *right now* that's the better way, as long as it hasn't just jumped: a typical dot is off by 370 kg/h, and the window by 720 at the same moments. So for "is it leaking now?" one picture is enough. But draw straight lines between the dots, and you're off by 1,090 kg/h on average, where the window is off by 760. For the gas of the whole burst, the straight lines do about as well if there's a picture every 15 or 30 minutes.

The model pays off when pictures are rare. With one every hour, the simple way sees almost none of the extra gas, because the burst happened between two pictures. The window finds almost three quarters of it. It knows where the gas went *in between*.

(ftm-changing-leak-step-4)=
### Step 4: Do the bars hold?

Each way also gives error bars. We ask for 80 % bars, so they should hold the truth in 8 of 10 cases.

::::{figure}
:label: fig-ftm-changing-leak-bars

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "bars",
  "alt": "How often 80 percent bars hold the truth. With only the camera in the error about one time in seven, with the model's error cell by cell one in four, in clumps 42 in 100. Bars made longer by what we learn on other worlds hold in about 80 percent"
}
:::

Press the second button for the gas of the whole burst.
::::

They don't. With only the camera in $\mathbf{R}$ they hold in 14 %. Cell by cell it's 24 %, and with clumps 42 %. Better each time, and still not good. What's missing? Probably several things. We expect the same error everywhere, though it sits in the plume. We treat each picture's error as new, though clumps drift from one picture into the next. And we say that it's a bell curve. We didn't test which one matters most.

There's a blunt fix. On the 32 worlds where we know the leak, we look how much longer the bars should have been: 2.4 times for the clumps, 10 times for the camera alone. Then we make them that much longer in the other 32. Now the bars of the rates hold in 80 %. For the gas of the burst it works less well: with errors in clumps, the longer bars hold in 94 %, so now they're too long. And both halves have the same leak and the same weather. A real leak could be worse.

If you've ever inflated an ensemble, that's the same move. And a factor of 10 tells you that your $\mathbf{R}$ is nonsense. A factor of 2.4 tells you that it's roughly right.

(ftm-changing-leak-step-5)=
### Step 5: The wrong wind, and gas from elsewhere

Two things that can go wrong outside.

::::{figure}
:label: fig-ftm-changing-leak-wrong

:::{anywidget} figures/changing_leak.mjs
:css: figures/start.css

{
  "figure": "wrong",
  "alt": "The gas of the burst over the true one. With a wind 20 percent too low about 0.6, with the right wind about 0.9, with a wind 20 percent too high about 1.2. Gas from elsewhere makes the spread wider unless we look for it"
}
:::

The gas of the burst over the true one, on the 32 test worlds.
::::

**The wind.** Tell the model a wind that's 20 % too low, and the burst comes out at 0.64 times the truth. With 20 % too much it's 1.24. So 20 % of wind moves the burst by about a third. That's more than in [20.2](#ftm-rate-or-wind), where the two go one to one. Pictures at many times could tell you the wind, because you can see the clumps move. We didn't try that here.

**Gas that was there before.** The air always holds some methane, and how much changes from hour to hour. Suppose that each picture is off by half a percent of it, the same in all cells. That sounds like nothing. But it's as much as the noise of one cell, and there are 2,400 cells. If we forget about it, 8 of 10 answers lie between 0.68 and 1.29. If we let the fit look for one extra number in each picture, it's 0.81 to 1.17, and close to what we had without any extra gas. So always look for it. It costs one unknown per picture.

(ftm-changing-leak-code)=
## The code

`build_forward`, `build_problem` and `solve_4dvar` in `plumax.les_fvm` do the whole thing. The block uses larger cells and two pictures, so that it runs in about a minute.

:::{dropdown} Find a burst from two pictures
```python
import jax
import jax.numpy as jnp
from plumax.lagrangian.inversion import matern32_covariance
from plumax.les_fvm import build_forward, build_problem, solve_4dvar

jax.config.update("jax_enable_x64", True)
MINUTE, KGH, NOISE = 60.0, 3600.0, 5.2e-5        # s, kg/h in 1 kg/s, kg m-2 of one cell

# the gas leaves the box after about 20 minutes, so we look for the leak from minute -20
times = jnp.arange(-20, 41, 5) * MINUTE
pictures = jnp.array([20, 40]) * MINUTE          # the camera passes twice
model = build_forward(
    domain_x=(-400.0, 3600.0, 20), domain_y=(-800.0, 800.0, 8), domain_z=(0.0, 400.0, 5),
    save_times=times, source_location=(0.0, 0.0, 40.0), uniform_wind=(3.5, 0.0, 0.0),
    eddy_diffusivity=(40.0, 10.0), source_radius=100.0, advection_scheme="upwind1",
    solver_kwargs=dict(dt0=20.0),
)

true = jnp.where((times >= 10 * MINUTE) & (times < 25 * MINUTE), 5000.0, 500.0) / KGH
clean = model.predict(true)                           # (times, cells), kg m-2 above each cell
seen = clean + NOISE * jax.random.normal(jax.random.key(0), clean.shape)

# at the other times there is no picture: an enormous error, so that they don't count
error = jnp.where(jnp.isin(times, pictures)[:, None], NOISE, 1e3) * jnp.ones_like(clean)
found = solve_4dvar(
    build_problem(
        forward=model, observations=seen, obs_variance=error**2,
        prior_mean=jnp.full(times.shape, 1000 / KGH),
        prior_covariance=matern32_covariance(times, variance=(2000 / KGH) ** 2, length_scale=10 * MINUTE),
    ),
    method="lbfgs", rtol=1e-4, compute_posterior=True,
)
for when, was, now, bar in zip(times / MINUTE, true * KGH, found.source * KGH, found.posterior.source_std * KGH):
    print(f"{when:4.0f} min: true {was:5.0f}, found {now:5.0f} ± {bar:4.0f} kg/h")
burst = (times >= 0) & (times <= 30 * MINUTE)
gas = lambda rate: (rate * burst).sum() * 5 * MINUTE
print(f"gas that left from minute 0 to 30: true {gas(true):.0f}, found {gas(found.source):.0f} kg")
```
:::

The burst is there: 4,285, 5,420 and 4,550 kg/h where we put in 5,000. Its edges are soft, because $\mathbf{B}$ doesn't like jumps. Look at the bars too. Before minute 0 they're 1,600 to 2,000 kg/h wide, which is what we believed beforehand. Nobody recorded that part of the tape.

These bars assume that the model is right, and here it is. For real gas, do what we did in Steps 3 and 4.

How windows and adjoints work inside is taught in [the data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/), and the grid model's own pages are in [the design notes](../design/03_tier3_eulerian.md).

(ftm-changing-leak-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| pictures often enough | one satellite a day | a history that's just $\mathbf{q}_a$, except for the half hour before each picture | more satellites ([21.3](#ftm-two-satellites)), or only the last half hour |
| we know the wind | always 20 to 30 % off | the gas of the burst is off by as much or more | put the wind's error into the bar |
| a steady wind | a sea breeze comes in | a plume that bends | give the grid model a wind that changes ([chapter 6](#ftm-ch6)) |
| one well | two wells in line | a burst that never happened | one history for each well |
| changes take about 15 minutes | a blowdown of two minutes | a lower and longer bump | trust the gas and not the height |

If you remember one thing: **a plume remembers half an hour. Take pictures at least that often, and tell the fit that the model is wrong.**

All our pictures came from one camera. What if two satellites look at the same leak and don't agree? That's [21.3](#ftm-two-satellites).

(ftm-changing-leak-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{q}$**: the history of the leak, one number for each five minutes.
- **$\mathbf{H}_k$**: the model. A history goes in, and picture $k$ comes out.
- **$\mathbf{y}_k$**: picture $k$.
- **$\mathbf{R}$**: how wrong we expect the picture *and the model* to be.
- **$\mathbf{q}_a$, $\mathbf{B}$**: what we believed beforehand, and how strongly.
- **4D-Var**: find the one history that fits all data in a window of time.
- **Adjoint**: the model run backwards. It carries the misfit back to the well.
- **Inflation**: make bars longer because they were too short on cases that you know.
- **Background**: the methane that's in the air anyway.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-one-model/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-one-model).
