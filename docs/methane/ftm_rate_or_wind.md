---
title: "20.2 · Leak or wind?"
subtitle: "Follow the methane · how much?"
short_title: "20.2 Leak or wind?"
description: "A strong leak in a strong wind makes the same picture as a weak leak in a weak wind. What a picture can tell apart and what it can't, how the wind's error becomes the leak's error, and two ways out that only half work."
label: "ftm-rate-or-wind"
date: "2027-01-01"
keywords: ["methane", "identifiability", "prior", "wind", "Fisher information", "Cramér-Rao bound"]
---

+++ {"part": "abstract"}

Double the leak and double the wind, and the picture doesn't change by a single pixel. So the picture gives you the leak *over* the wind, and nothing about either one alone. What you say about the leak is then what you believed about the wind: a wind that's off by 30 % makes a leak that's off by 30 %, whatever the camera. Could the look of the plume betray the wind? A little. In our simulation it guesses the wind to 33 %, no better than the 30 % that we assume for a weather model. More pictures help only if the wind is wrong in a *new* way each time.

+++

(ftm-rate-or-wind-problem)=
## The problem

[The last page](#ftm-fit-plume) ended with a fit that gives the leak over the wind, $Q/U$. Then we multiplied by the true wind, because in a simulation we have it.

In the real world nobody stands next to the leak with an anemometer. You take the wind from a weather model, and that is easily off by 30 % at one place and one minute.

You've met this before. An altimeter sees the *slope* of the sea surface, and that gives you a current only once you know the Coriolis parameter. Lucky for us, that one is known. Here it's as if somebody gave you the slope and said "the latitude is somewhere between 20 and 40°".

**Can the picture tell us the wind too, so that we don't have to trust the weather model?**

### Running example: a compressor station

The same picture as on [the last page](#ftm-fit-plume): a simulated leak of 1,500 kg/h in a wind of 3 m/s, over real desert. And then 400 simulated leaks with winds from 1.5 to 8 m/s.

(ftm-rate-or-wind-idea)=
## The idea

**ELI5: cars on a motorway.** You see a photo of a motorway with 20 cars on each kilometre. How many cars leave the city every hour? If they drive 100 km/h, it's 2,000. If they're stuck at 10 km/h, it's 200. The photo is exactly the same. To know, you need a speed, and a photo doesn't show speed.

In symbols, for any factor $c$:

$$
\mathbf{h}(c\,Q,\; c\,U) = \mathbf{h}(Q,\, U)
$$

The drawing $\mathbf{h}$ only ever sees $Q/U$. No camera, however good, can undo that.

:::{prf:algorithm} What can this picture tell apart?
:label: ftm-rate-or-wind-alg

**Input:** a fitted plume, and what you believed before you saw the picture.

1. Change the leak and the wind together. Does the picture change ([Step 1](#ftm-rate-or-wind-step-1))?
2. Bring a wind from elsewhere, *with its error* ([Step 2](#ftm-rate-or-wind-step-2)).
3. For each unknown: how much doubt is left after the picture ([Step 3](#ftm-rate-or-wind-step-3))?
4. Need to know more? Look for data that depend on the wind in another way ([Step 4](#ftm-rate-or-wind-step-4), [Step 5](#ftm-rate-or-wind-step-5)).
:::

(ftm-rate-or-wind-ridge)=
## One picture, many answers

(ftm-rate-or-wind-step-1)=
### Step 1: Change both

::::{figure}
:label: fig-ftm-rate-or-wind-swap

:::{anywidget} figures/rate_or_wind.mjs
:css: figures/start.css

{
  "figure": "swap",
  "alt": "The picture and the plume that two sliders predict, one for the leak and one for the wind. The best leak for 2, 3 and 6 m/s gives the same drawing and the same error of 274 ppm m"
}
:::

Press the three buttons one after the other, and watch the second map.
::::

1,370 kg/h in a wind of 2 m/s, 2,000 in 3 m/s, 3,910 in 6 m/s. The second map doesn't move. All three put 180 g of gas over each metre of way, and that's all the picture can see.

(On [the last page](#ftm-fit-plume-step-4) it was 1,940 for 3 m/s, since there we took the wind at 10 m as it is. With the line of [Step 5](#ftm-fit-plume-step-5) it's 2,000. And the true leak is 1,500. That's the plume's own error, and we deal with it in [20.3](#ftm-posterior).)

(ftm-rate-or-wind-step-2)=
### Step 2: The wind decides

So draw *all* pairs of leak and wind that fit. They form a long, thin line. To get an answer, you need a second opinion that cuts through it.

::::{figure}
:label: fig-ftm-rate-or-wind-ridge

:::{anywidget} figures/rate_or_wind.mjs
:css: figures/start.css

{
  "figure": "ridge",
  "alt": "Leak against wind. The pairs that fit the picture form a thin straight band that rises from 400 kg/h at half a metre per second to more than 5,000 at 8. A wind of 3 m/s known to 30 percent cuts out the part from 1,400 to 2,900"
}
:::

The orange band is what fits the picture. The blue band is the wind that somebody told you.
::::

Play with the second slider. The orange band never gets wider or thinner, since it belongs to the picture. But your *answer* does. With a wind that may be off by 30 %, 8 of 10 answers lie between 1,400 and 2,900 kg/h. With 60 %, between 980 and 4,200.

That's from the wind alone. The plume's own 20 % comes on top, and the picture doesn't know about it. That's why the black dot, the truth, lies beside the orange band and not on it.

That's what people mean when they say that the **prior** decides. A prior is what you believe before you look at the data. Usually data wash it out. Here they can't, however many pixels you have.

It works the other way too. Whoever gives you a leak from a single picture has used a wind. If they don't say which one and how wrong it may be, you can't judge the number.

(ftm-rate-or-wind-step-3)=
### Step 3: What does the picture know?

The leak and the wind are stuck together. What about the rest? For each unknown, compare the doubt before the picture with the doubt after it. We get both from the slopes of the drawing, and it's the same sum as the averaging kernel in [15.1](#ftm-optimal-estimation).

::::{figure}
:label: fig-ftm-rate-or-wind-bars

:::{anywidget} figures/rate_or_wind.mjs
:css: figures/start.css

{
  "figure": "bars",
  "alt": "Doubt that is left after the picture. Leak 20 percent, wind 98, direction 1, place along the wind 12, across 8, width 5"
}
:::

A full bar means: we know as much as before. An empty one: the picture settled it.
::::

There are two groups. (We left out a seventh number, the growth of the width. It sits at the limit that we allow, and there this sum can't judge it.)

- **Settled by the picture:** the direction, the place, the width. Hardly any doubt left. (That's what the fit *claims*. It thinks that the real plume is as smooth as the drawing. Here it's sure of the direction to 0.2°, and off by 2.6°.)
- **Stuck together:** the leak and the wind. The wind keeps 98 % of its doubt, so the picture taught us nothing about it. The leak seems fine, with 20 % left. But careful. Without a wind from elsewhere, the picture alone leaves it *completely* open. Those 20 % are the wind's 30 %, in disguise. We started with "anything from a few hundred to ten thousand kg/h", and compared to that, 30 % is a lot of progress.

So a small bar can come from the picture or from your prior. To tell them apart, compute the error *without* any prior (it's called the **Cramér-Rao bound**). If that's infinite, the picture has nothing to say, and the answer came from you.

(ftm-rate-or-wind-out)=
## Two ways out

(ftm-rate-or-wind-step-4)=
### Step 4: Does the look give the wind away?

Our drawing says that the wind doesn't show. But our drawing is simple. In a real calm, a plume is fat and lumpy, and in a storm it's a thin straight line. Any sailor can look at the smoke of a ship and guess the wind. So can we?

We take the width of each fitted plume, its growth, its bends, how ragged it is, and its $Q/U$. Then we fit a straight line from those to the wind, on half of the simulated plumes, and test it on the other half.

::::{figure}
:label: fig-ftm-rate-or-wind-look

:::{anywidget} figures/rate_or_wind.mjs
:css: figures/start.css

{
  "figure": "look",
  "alt": "Guessed against true wind for 200 plumes. The guesses follow the truth loosely, too high when it is calm and too low in strong wind. Plumes with weak eddies lie mostly above those with strong ones"
}
:::

Each dot is a plume that the guess hasn't seen.
::::

It does work, a bit. The guess is off by 33 %. It shies away from the ends: below 2.5 m/s it reads 45 % too high, and above 6 m/s 29 % too low. If you ignored the picture and always said the same wind, you'd be off by 49 %. So the look knows *something*. It's about as good as our weather model with its 30 %, and if the two made independent errors, together they'd reach 22 %.

But look at the colours. With strong eddies the guess reads 7 % low, with weak ones 16 % high. So what it sees is probably how the wind *compares* with the eddies: a ragged plume may mean little wind, or much sun on the ground. And it learned that from our simulation. In another climate, over another ground, the rule is another one. We'll come back to this in [20.5](#ftm-amortised), where a network does it on its own.

(ftm-rate-or-wind-step-5)=
### Step 5: Come back another day

The other way out: more pictures of the same leak, if it's a steady one. Each day has its own eddies and its own error of the wind. Average, and they cancel.

If they're independent. Say your weather model always has too little wind in this valley. Then it's wrong in the same way each day.

::::{figure}
:label: fig-ftm-rate-or-wind-days

:::{anywidget} figures/rate_or_wind.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Error of the mean leak against the number of pictures. With a new wind error each day it falls from 41 percent to 10 with 24 pictures, with half of it shared to 22, with the same error every day only to 29"
}
:::

Pictures of the station on up to 24 days in the same true wind of 3 m/s, always told 30 % off. What differs is how much of that error stays the same from day to day.
::::

With one picture you're off by 41 % (30 from the wind and the rest from the plume). After 24 pictures:

- a new error each day: **10 %**. A part of that never goes away, because our plume reads a few percent high at this station.
- half of its square stays (that's 21 of the 30 %): **22 %**.
- the same error every day: **29 %**. All those pictures, and nothing but the eddies averaged out.

It's the same with a tide gauge whose zero was set wrong. A longer record beats down the waves, but not the zero.

So ask for the *kind* of error, not just its size. And if it's an error that stays, a cheap weather station at the site for one week can show it. Twenty more satellite passes can't.

(ftm-rate-or-wind-code)=
## The code

`fit_diagnostics` in plumax does Step 3 for you. Its own plume has only $Q/U$, which is wise. Here we put a leak and a wind in, to see it complain.

:::{dropdown} What the picture decided
```python
import jax
import jax.numpy as jnp
import plumax.coupled as cpl
from plumax.gauss_plume import ColumnPlume, ColumnPlumeSource, PlumeGeometry

jax.config.update("jax_enable_x64", True)
SIZE, NOISE, WIND, ERROR = 39.2, 1.3e-4, 3.0, 0.3         # m, kg m-2, m/s, and the wind's error


class WithWind(ColumnPlumeSource):
    """The plume of 20.1, scaled by a leak and a wind instead of their ratio."""

    @property
    def control_blocks(self):
        return {"log_wind": (), "direction": (), "log_reference_width": (), "width_exponent": ()}

    @property
    def emission_blocks(self):
        return ("log_emission_rate",)

    def response_at(self, instrument, control):
        return super().response_at(instrument, control) / jnp.exp(control.get("log_wind", jnp.log(WIND)))


x, y = jnp.meshgrid((jnp.arange(150) - 8) * SIZE, (jnp.arange(70) - 30) * SIZE)
pixels = jnp.stack([x.ravel(), y.ravel()], -1)
plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0, pixel_size=SIZE)
shape = PlumeGeometry(location=jnp.zeros(2), direction=0.05, reference_width=70.0, width_exponent=0.85)
camera = cpl.Instrument("camera", pixels, retrieval_variance=NOISE**2)
clean = 1500 / 3600 / WIND * plume(pixels, shape)
picture = clean + NOISE * jax.random.normal(jax.random.key(0), clean.shape)


def look(wind_error):
    """The fit with a wind that may be off by so much, and what the picture decided."""
    mean = {"log_emission_rate": jnp.log(1000 / 3600), "log_wind": jnp.log(WIND), "direction": 0.0,
            "log_reference_width": jnp.log(80.0), "width_exponent": 0.75}
    std = {"log_emission_rate": 1.5, "log_wind": wind_error, "direction": 0.35,
           "log_reference_width": 0.5, "width_exponent": 0.15}
    problem = cpl.CoupledProblem(
        forward=cpl.build_coupled_forward(WithWind(plume=plume, geometry=shape), [camera]),
        prior=cpl.CoupledPrior.from_std(mean, std),
        observations={"camera": picture},
    )
    result = cpl.solve_coupled(problem)
    return result, cpl.fit_diagnostics(problem, result), std


result, told, before = look(ERROR)
print("                     picture alone   doubt left with a wind")
for name in before:
    alone, left = float(told.cramer_rao_std[name]), float(jnp.sqrt(1 - told.data_fraction[name]))
    print(f"{name:20s} {alone:10.3f}      {100 * left:8.0f} %")
for error in (0.1, 0.3, 0.6):
    left = jnp.sqrt(1 - look(error)[1].data_fraction["log_emission_rate"]) * 1.5
    print(f"wind off by {100 * error:.0f} %: leak off by {100 * float(left):.0f} %")
```
:::

`inf` in the first column is the complaint. And the last three lines are the whole page in numbers: the leak is as uncertain as the wind.

(ftm-rate-or-wind-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the picture only holds $Q/U$ | two pictures, minutes apart | clumps that have moved | follow them, and you have a wind |
| the leak is steady from day to day | maintenance, pressure | rates that jump more than the winds | don't average, [chapter 21](#ftm-ch21) |
| the wind's error is known | hills, a sea breeze, night | rates that change with the direction of the wind | a station on the ground |
| errors are new every day | a model with a bias | a mean that settles on the wrong value | compare the model with one real anemometer |
| the simulation has the right eddies | another climate | a guess from the look that's always off in the same direction | don't use it as your only wind |

If you remember one thing: **a picture fixes the leak over the wind, and nothing in it fixes the leak.** So always ask where the wind came from.

Next: we know that a whole band of answers fits. [20.3](#ftm-posterior) writes them all down, with the real error of the plume, and checks if the bars hold.

(ftm-rate-or-wind-words)=
## Words and symbols

:::{dropdown} Words

- **$Q$**: the leak, in kg/h.
- **$U$**: the wind that carries the gas. We get it from the wind at 10 m with the line of [20.1](#ftm-fit-plume-step-5).
- **$Q/U$**: kg of gas over each metre of way. What the picture sees.
- **Prior**: what you believe before you look at the data, with its error.
- **Ridge**: the long, thin set of pairs that all fit equally well.
- **Not identifiable**: no amount of this kind of data can settle it.
- **Cramér-Rao bound**: the smallest error that the data alone allow. Infinite for the leak and for the wind.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-plume-inversion/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-plume-inversion). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The sum behind Step 3 is in @rodgers2000.
