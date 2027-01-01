---
title: "2.3 · Which wind?"
subtitle: "Follow the methane · the gas in the wind"
short_title: "2.3 Which wind?"
description: "Most leaks are worked out with the wind of a weather model. We put two of them, ERA5 and HRRR, next to ten airports and eight masts for a year, find that the better one partly knows the answers beforehand, and build an error bar that holds on calm days too."
label: "ftm-which-wind"
date: "2027-01-02"
keywords: ["methane", "ERA5", "HRRR", "WRF", "wind error", "calibration", "error bar", "coverage"]
---

+++ {"part": "abstract"}

Nobody has a mast at the leak, so the wind comes from a weather model. How wrong is it? We take a year of late mornings and noons in the Permian Basin and compare two models with ten airports. ERA5, with cells of 30 km, is off by 36 % of the mean wind. HRRR, with cells of 3 km, is off by 26 %. But HRRR has read those airports before it answers. Its forecast from some hours earlier does worse than ERA5, and at eight masts that it probably hasn't read, its lead is about half as large. An error of "30 %" is right on average for HRRR, and wrong on calm days: a bar that promises 80 % then holds 57 %. Think of the error as an unknown arrow instead, whose two parts each scatter by 1.0 to 1.5 m/s, and the bar holds 78 to 83 % at airports it wasn't fitted on. For HRRR, take the wider arrow of its forecast, since it hasn't read your site either. And averaging over many days doesn't save you: after two months, the mean wind at a place is still off by 9 to 13 %.

+++

(ftm-which-wind-problem)=
## The problem

In [2.1](#ftm-wind-profile) and [2.2](#ftm-six-letters) we knew the wind at 10 m. Now look at a real case. A satellite flew over at 18:07 UTC and saw a plume next to a compressor station. The nearest airport is 50 km away and reports once an hour. What was the wind at the station?

You ask a model. That's like taking the current for your drifter from an ocean reanalysis with cells of a quarter of a degree. You get a number for each place and hour, with no gaps and lots of digits. It looks like data. But it's a mean over a cell in which your mooring is one spot, and it comes without an error bar.

And the leak goes with the wind:

$$
\frac{\delta Q}{Q} \approx \frac{\delta U}{U}
$$

In [19.4](#ftm-effective-wind-step-5) we assumed that the wind is off by 30 %. Is it?

**How far is a model's wind from the real one, and how do I put that into an error bar?**

### Running example: a compressor station in the Permian

The oil fields of Texas and New Mexico, 2024, at 17, 18, 19 and 20 UTC. That's 10 to 13 by the Sun, when the satellites that map methane pass. We have:

- **ten airports** with the wind at 10 m, in whole knots, as the stations write it down;
- **eight masts** of the US Climate Reference Network [@diamond2013] in and around the basin and on the plains of Oklahoma, at 1.5 m;
- **ERA5** [@hersbach2020], the reanalysis that everybody uses, hourly, cells of about 30 km;
- **HRRR** [@dowell2022], NOAA's weather model for the United States, cells of 3 km, new every hour. Under the hood it's **WRF**, the model that many groups run themselves.

(ftm-which-wind-idea)=
## The idea

**ELI5: two friends and a quiz.** One friend knows a bit about everything. The other gets nearly every answer right, and you're impressed, until you notice the answer sheet on their lap. Are they still better without it? To find out, ask questions that aren't on the sheet. That's what we do with weather models. And when you know how often a friend is wrong, and on which kind of question, you can use their answers, even the bad ones.

:::{prf:algorithm} An error bar for a wind that nobody measured
:label: ftm-which-wind-alg

**Input:** a model's wind at the leak, as an arrow, and stations in the same region with a year of data.

1. Take the model at the stations, at the hours of your satellite ([Step 1](#ftm-which-wind-step-1)).
2. Ask whether the model has read those stations. If so, look for others ([Step 3](#ftm-which-wind-step-3)).
3. Fit an unknown arrow: how much its two parts scatter, and how much that grows with the wind ([Step 5](#ftm-which-wind-step-5)).
4. Test the bar on stations that weren't in the fit ([Step 5](#ftm-which-wind-step-5)).
5. At the leak: take the model's arrow, add the unknown one, and carry the whole spread into the rate ([Step 6](#ftm-which-wind-step-6)).
:::

(ftm-which-wind-models)=
## Two models and a year of airports

(ftm-which-wind-step-1)=
### Step 1: Put them on a map

::::{figure}
:label: fig-ftm-which-wind-map

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of ten airports in the Permian Basin on 20 April 2024 at 18 UTC, with three arrows each: measured, ERA5 and HRRR. Most point to the south-west, and they differ by some metres per second"
}
:::

Four days at 18 UTC. The arrows point to where the wind blows.
::::

On 20 April a steady wind blew over the whole basin, and both models have it. That's the easy case. On 23 October the air was nearly calm. Hobbs, Pecos and Seminole reported no wind at all, the others 1.5 to 3 m/s, and the three arrows at one airport point wherever they like. On 10 July it was patchy: nearly 9 m/s at Artesia and Fort Stockton, where the models have less than 5.

Keep the steady and the calm day in mind. The rest of the page is about the difference between them.

(ftm-which-wind-step-2)=
### Step 2: Put a number on it

13,936 winds from ten airports, about 1,400 each:

| | ERA5 | HRRR |
|---|---|---|
| mean error | −0.42 m/s | −0.35 m/s |
| scatter around it, as a share of the mean wind of 4.9 m/s | 36 % | 26 % |
| correlation, all places together | 0.82 | 0.91 |
| two of three directions are within (wind above 2 m/s) | 24° | 16° |

So the 30 % that we assumed in chapter 19 was in the right region. Both models are a little too slow. HRRR looks clearly better.

(A trap, if you load HRRR yourself: its winds follow the lines of its own map, not north and east. Here the map leans by 3 to 4°. We've turned the arrows back. Forget it, and your plume points the wrong way.)

But one number for all winds hides the shape:

::::{figure}
:label: fig-ftm-which-wind-off

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "off",
  "alt": "The wind measured at the airports against ERA5's wind. The middle follows the diagonal, with 8 of 10 winds within about 2 metres per second of it. When ERA5 says 1.5 metres per second, 8 of 10 airports have between 0 and 3.6"
}
:::

What the airports had when the model said so much. The band holds 8 of 10.
::::

The band is about equally wide everywhere, 3 to 4 m/s for ERA5 up to a wind of 5 or 6, and then it grows slowly. So at 5 or 6 m/s you're mostly off by less than 40 %. At 1.5 m/s anything from nothing to 3.6 is normal.

And look at the left end. When a model says **almost no wind, there's mostly more**. That's no fault of the model. A wind speed can't be below zero, so if the arrow is uncertain, mistakes around a short arrow can only make it longer. People who average noisy currents know this: the mean speed of a drifter is never zero, even when its mean velocity is.

(ftm-which-wind-judge)=
## Has the model seen the answers?

(ftm-which-wind-step-3)=
### Step 3: Ask someone it hasn't read

Before HRRR gives you the wind of 18 UTC, it reads in what airports and other stations have just measured [@benjamin2016]. That makes sense for a forecast. But we've judged it with the airports. That's testing on the training data.

Two ways out:

1. Ask HRRR's **forecast**. The run of 12 UTC gives a wind for 17 to 20 UTC too, 5 to 8 hours ahead, and it can't have read anything from then.
2. Ask the **masts** of the climate network. They measure at 1.5 m, and we've found no sign that HRRR reads their wind.

A mast at 1.5 m has less wind than a model at 10 m. So we only ask how well the two go up and down together, with the correlation at each place:

::::{figure}
:label: fig-ftm-which-wind-follow

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "follow",
  "alt": "Correlation with the measured wind at ten airports: ERA5 0.83, HRRR now 0.91, and HRRR's forecast of 5 to 8 hours ahead 0.78. At eight masts: 0.78, 0.82 and 0.78"
}
:::

The mean over the places, and the range from the worst place to the best.
::::

At the airports HRRR leads ERA5 by 0.08. Its forecast, the same model with the same cells of 3 km, is 0.05 **behind** ERA5. So the small cells alone don't explain the lead. What HRRR has read in the last hours does a lot of it.

At the masts the lead shrinks to 0.04, and the forecast is level with ERA5. We can't say that the other half was all copied from the airports. At 1.5 m, trees and hollows add scatter of their own, which pulls every correlation down and brings them closer together. But a compressor station is a place that no model has read. So for your leak, the truth about HRRR lies nearer to the masts than to the airports: **better than ERA5, by less than it looks**.

(ERA5 isn't entirely innocent either. It reads a lot of data, balloons for instance. Its forecast would be a fairer rival for HRRR's.)

(ftm-which-wind-step-4)=
### Step 4: And a real measurement, from an hour ago?

Perhaps you do have a mast at the site, and the satellite came 20 minutes after its last value. Or there's only the airport's report from the last hour. How fast does a wind get old?

::::{figure}
:label: fig-ftm-which-wind-gap

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "The error of a measured wind against its age. At the masts it is 18 percent after 5 minutes, 25 after 30 and 29 after an hour. At the airports it is 38 percent after an hour, as much as ERA5"
}
:::

The same instrument, some minutes or hours earlier.
::::

After only **five minutes** a mast is off by 18 %. That isn't a fault, it's gusts. The mean wind of five minutes is a different number five minutes later. And it puts a limit on how well a model can do in this test. If the two gusts have nothing to do with each other, each mean is off by 18 % / √2, so about 13 %, and that part of any mismatch isn't the model's fault. A plume averages over more air than a mast does, so for your plume the limit is probably lower.

After half an hour it's 25 %, and after an hour 29 % at the masts and 38 % at the airports. (The airports' wind is a mean over two minutes and not five, in whole knots and at another height. That may be why.) So at the airports, the **measured wind of an hour ago is no better than ERA5** right now.

(ftm-which-wind-bar)=
## An error bar that holds

(ftm-which-wind-step-5)=
### Step 5: Add an unknown arrow

Most papers write something like "we assume 30 % for the wind". Step 2 says that's the wrong shape. At 8 m/s it's too much for HRRR and about right for ERA5, and at 1.5 m/s it's far too little for both.

So turn it around. The model gives an arrow $\vect{m}$, with a part to the east and one to the north. The real wind is that arrow, plus one that we don't know:

$$
\begin{aligned}
\vect{u} &= a \, \vect{m} + \vect{e}, \qquad \vect{e} \sim \mathcal{N}(\vect{0}, \, s^2 \mat{I}) \\
s^2 &= s_0^2 + (b \, |\vect{m}|)^2
\end{aligned}
$$

Three numbers: $a$ stretches the model's wind, $s_0$ is the scatter of each of its two parts in calm air, to the east and to the north, and $b$ lets it grow with the wind. (The whole arrow is a quarter longer than that on average.) The speed $|\vect{u}|$ then has a known distribution, the one of Rice. You may know it from the amplitude of a radar signal with noise. We fit the three numbers to the speeds at nine airports, and test them on the tenth. Then we go round.

| | $a$ | $s_0$ | $b$ |
|---|---|---|---|
| ERA5 | 1.02 | 1.38 m/s | 0.21 |
| HRRR, now | 1.04 | 1.01 m/s | 0.13 |
| HRRR, its forecast | 0.99 | 1.54 m/s | 0.23 |

Why the third row? HRRR has read all ten airports, so leaving one out of the *fit* doesn't make it a stranger. Its second row is what you get at a place that it has read. The forecast hasn't read the hour, and its arrow is half as long again. Your compressor station lies somewhere between the two, so **use the third row to be safe**.

::::{figure}
:label: fig-ftm-which-wind-bar

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "bar",
  "alt": "How often the measured wind lies in the error bar against what the bar promises, for hours in which ERA5 has less than 3 metres per second. A bar of 80 percent with 30 percent for every wind holds 49 percent, and with an unknown arrow 78 percent"
}
:::

A promise against what happened, at airports that weren't in the fit.
::::

In the hours when the model has less than 3 m/s:

| An 80 % bar holds | ERA5 | HRRR, now | HRRR, its forecast |
|---|---|---|---|
| 30 % for every wind | 49 % | 57 % | 46 % |
| an unknown arrow | 78 % | 79 % | 79 % |

Now press **HRRR** and **all hours**. There the flat 30 % holds 79 % of the winds, nearly perfect! If you'd only looked at that, you'd have signed it. But it's made of 57 % on calm days and 89 % above 3 m/s. **A bar can be right on average and wrong in every group.** In machine learning people call that calibrated overall, but not in the groups. Always cut the test by the thing that you'd act on.

The stretch $a$ is nearly one, so the models' bias mostly goes away by itself. A good part of it was the effect from Step 2: the unknown arrow makes the real speed longer.

(ftm-which-wind-step-6)=
### Step 6: What it does to the leak

Say the model's wind gives you a leak of 1,000 kg/h. What could it be, if the wind is all that's wrong?

::::{figure}
:label: fig-ftm-which-wind-leak

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "leak",
  "alt": "The likely range of a leak that the model's wind makes 1,000 kilograms an hour. With ERA5 at 3 metres per second it is 560 to 1,770, at 1 metre per second 730 to 3,370 and at 8 metres per second 710 to 1,400"
}
:::

8 of 10 chances for the leak, if it goes straight with the wind.
::::

At 6 m/s and above, ERA5 is good for about 70 to 145 %. At 3 m/s it's 560 to 1,770 kg/h. HRRR's button shows a narrower band, but that's the one for a place it has read. And with ERA5 at 1 m/s the middle isn't at 1,000 any more but near **1,900**, with a tail up to 3,400. On calm days a model's wind doesn't just blur the leak, it makes it too small.

That hurts, since calm days are when plumes look best. The gas piles up, the picture is bright, and you find the small leaks. So the plumes that are easiest to see have the worst winds. Many teams throw out scenes below 1.5 or 2 m/s, and now you can see why.

(ftm-which-wind-better)=
## Can we do better?

(ftm-which-wind-step-7)=
### Step 7: Ask several

Two models and an airport 50 km away: surely the three together know more?

::::{figure}
:label: fig-ftm-which-wind-helps

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "helps",
  "alt": "The error of six ways to guess the wind at an airport. The mean wind of the year is off by 62 percent, the nearest other airport 46, ERA5 36, HRRR 26, both models together 26 and all three 26"
}
:::

A straight line through what each source says, fitted on nine airports and tried on the tenth.
::::

ERA5 alone is off by 36 %. HRRR alone: 26.2 %. HRRR with ERA5: 26.2 %. And the airport next door adds nothing on top. It's 17 to 77 km away, which is too far for the weather of this minute.

This is the friendly test for HRRR, at airports that it has read. So don't take it as proof that ERA5 is useless next to it. But a second model isn't a second opinion if both are watching the same weather. To gain from averaging, you need errors that have nothing to do with each other.

What does help is to measure at the site.

(ftm-which-wind-step-8)=
### Step 8: Wait for more days

If a satellite sees the same station on 30 days, don't the errors cancel? Partly:

::::{figure}
:label: fig-ftm-which-wind-many

:::{anywidget} figures/which_wind.mjs
:css: figures/start.css

{
  "figure": "many",
  "alt": "The error of a place's mean wind against the number of days in the mean. With ERA5 it falls from 32 percent after 4 days to 19 after 8 and 13 after 64, where it stays. With HRRR it ends at 9 percent"
}
:::

One hour a day, days drawn from the year. The dashed line is what you'd get if each day's error were new.
::::

From 1 to 8 days it goes down quickly, and then it flattens at **13 % for ERA5 and 9 % for HRRR**. What's left is of two kinds. Both models are 7 to 8 % too slow over the ten airports together, and you could take that out with one factor. The rest belongs to the place: a scatter of 9 % for ERA5 and 5 % for HRRR from one airport to the next. ERA5 has 18 % too little wind at Hobbs and Artesia and 13 % too much at Pecos, all year long. That can be a hill, a town, or an anemometer that stands badly. A cell of 30 km can't know.

So keep the two kinds apart in your model. One part of the error is new every day, and one belongs to the station. In [20.2](#ftm-rate-or-wind) we saw what happens if you mix them up: with 24 pictures the leak is known to 10 % if the wind's error is new each day, and to 29 % if it stays.

(ftm-which-wind-code)=
## The code

`MetField` holds the weather on a grid with a time axis. `load_era5` and `load_wrf` fill it from files, and `wind_at` gives the wind at the minute of your satellite. Here we fill it by hand with two hours, so that it runs without a download. Then we add the unknown arrow.

:::{dropdown} The wind of one minute, with an error bar
```python
import jax.numpy as jnp
import numpy as np
from plumax.les_fvm.grid import make_grid
from plumax.met import MetField

grid = make_grid((0.0, 4000.0, 4), (0.0, 4000.0, 4), (0.0, 80.0, 4))    # the lowest level is at 10 m
hours = lambda first, second: jnp.broadcast_to(                         # two hours, the same everywhere
    jnp.array([first, second])[:, None, None, None], (2, 4, 4, 4)
)
RULES = {"ERA5": (1.02, 1.38, 0.21), "HRRR": (0.99, 1.54, 0.23)}        # stretch, calm part [m/s], growth; HRRR's forecast
rng = np.random.default_rng(0)


def real_winds(arrow, rule, many=100_000):
    """Speeds [m s-1] that the real wind may have, when the model says `arrow`."""
    stretch, calm, grows = rule
    size = np.hypot(calm, grows * np.hypot(*arrow))
    return np.hypot(*(stretch * np.array(arrow)[:, None] + size * rng.normal(size=(2, many))))


for words, east, north in [("a windy day", (5.0, 6.0), (4.0, 3.0)), ("a calm day", (1.0, 0.5), (1.0, 1.0))]:
    field = MetField(
        plume_grid=grid, times=jnp.array([0.0, 3600.0]), u=hours(*east), v=hours(*north), w=hours(0.0, 0.0),
        temperature=hours(300.0, 301.0), pressure=hours(9.1e4, 9.1e4), pbl_height=jnp.full((2, 4, 4), 1200.0),
        t0="2024-04-20T18:00:00",
    )
    u, v, _ = field.wind_at(7 * 60.0)                                   # the satellite came at 18:07
    arrow = float(u[0, 1, 1]), float(v[0, 1, 1])
    print(f"{words}: the model has {np.hypot(*arrow):.1f} m/s at 18:07")
    for name, rule in RULES.items():
        rate = 1000.0 * real_winds(arrow, rule) / np.hypot(*arrow)      # kg/h, 1,000 with the model's wind
        low, middle, high = np.quantile(rate, [0.1, 0.5, 0.9])
        print(f"  {name}: a leak of {low:.0f} to {high:.0f} kg/h, the middle at {middle:.0f}")
```
:::

(ftm-which-wind-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| your site is like these airports | valleys, coasts, mountains | flat land with runways tells you nothing | fit the three numbers on stations in the same kind of land |
| late morning to noon | night, early passes | models that miss the still air of [2.1](#ftm-wind-profile-step-1) | fit again for your hour |
| 10 m is the height of the plume | the gas is at 2 or at 80 m | an error that no model can fix | [2.1, Step 6](#ftm-wind-profile-step-6), and the effective wind of [19.4](#ftm-effective-wind) |
| the unknown arrow has no favourite direction | a model that always turns the wind too little | directions that lean to one side, as in [24.6](#ftm-winds) | take out the mean turn first |
| the airport is the truth | whole knots, no wind written down below 3 knots | a pile of zeros | count a zero as "somewhere below 1.3 m/s", as we did |
| errors of two hours have nothing to do with each other | always, a little | bars on a daily mean that are too short | draw whole days again and not hours |

If you remember one thing: **a model's wind isn't off by so many per cent, it's off by an unknown arrow, whose two parts each scatter by 1 to 1.5 m/s even in calm air. On a windy day you hardly notice. On a calm day that arrow is the wind.**

Next: with the wind, the mixing and the lid, we can build a plume. That's [chapter 3](#ftm-ch3).

(ftm-which-wind-words)=
## Words and symbols

:::{dropdown} Words

- **Reanalysis**: a weather model that's run over the past and pulled towards the measurements all the time. ERA5 is one.
- **HRRR**: High-Resolution Rapid Refresh, NOAA's model of the United States with cells of 3 km. It runs on WRF.
- **Analysis**: a model's state right after it has read the measurements. A **forecast** is what comes out later.
- **$\vect{m}$**: the model's wind at 10 m, as an arrow. $\vect{u}$: the real one. $\vect{e}$: what's between them.
- **$a$, $s_0$, $b$**: the stretch, the scatter of each part of the unknown arrow in calm air (m/s), and how it grows with the wind.
- **Coverage**: how often the truth is inside the bar.
- **$Q$**: the leak, in kg/h. $U$: the wind speed, in m/s.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-near-ground/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-near-ground). The airports are from NOAA's Global Hourly archive and the masts from the US Climate Reference Network. ERA5 is by the Copernicus Climate Change Service, read from NCAR's open copy, and HRRR is by NOAA, read from the University of Utah's archive.
