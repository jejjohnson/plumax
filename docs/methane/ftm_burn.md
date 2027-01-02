---
title: "32.3 · Burn it: OH, soils and the seasons"
subtitle: "Follow the methane · the whole globe"
short_title: "32.3 Burn it"
description: "Where and when methane burns, on a globe with real winds. OH follows the Sun, and cold air burns slowly, so 72 percent of the loss is between 28 degrees south and north. With the soils and the stratosphere, methane lives 9.1 years. In the south the seasons of methane are made by OH. North of 50 degrees it takes OH, the wetlands and the winds together."
label: "ftm-burn"
date: "2027-01-02"
keywords: ["methane", "hydroxyl radical", "atmospheric lifetime", "seasonal cycle", "soil uptake", "stratospheric loss"]
---

+++ {"part": "abstract"}

Methane ends in the air, a molecule at a time, when it meets OH. We put that into our model of the globe. OH needs sunlight, and the reaction needs warmth, so it happens low down in the tropics: 72 % of it between 28° S and 28° N, and 83 % below 6 km. With a little help from the stratosphere and the soils, methane then lives 9.1 years. And who makes the seasons that the flasks see? We run the model with a fire that burns the same all year, and with sources that do. In the south it's all the fire. With it, the model misses the season by 3 ppb, and without its seasons by 13. North of 50° N it takes the fire, the wetlands and the winds, and the first two partly cancel. In between, near cities and rice fields, our boxes are too coarse to say.

+++

(ftm-burn-problem)=
## The problem

In [32.1](#ftm-globe) the gas went around the globe, and in [32.2](#ftm-up-and-over) it went up. But it lived forever. Real methane doesn't. In [31.1](#ftm-one-box) the drain was one number for the whole planet: a ninth of the gas goes every year.

That one number hides a map and a calendar. Look at the flasks from any clean station, and you see the methane go down and up again each year, by 20 to 60 ppb. Is that because cows, swamps and gas wells have seasons? Or because the drain has one?

It matters a lot. If you invert the planet for its sources, as we'll do in chapter 33, and your drain has the wrong calendar, the inversion will invent sources with a season to make up for it.

**Where does methane burn, when, and who makes the seasons?**

### Running example: twelve flasks a year

We take monthly means of NOAA's flasks from 2015 to 2023, at every station with at least four whole years. From each year we take out its mean and its growth, and keep what's left: the season. The model is the one of the last two pages. Now it has all known sources, and three places where methane ends.

(ftm-burn-idea)=
## The idea

**ELI5: a bath with a drain that opens with the Sun.** You fill a bath with a steady tap. The drain is a flap that the Sun holds open. In summer it's wide open, and the water falls. In winter it's nearly shut, and the water rises. The tap did nothing all year, and still the level swings. Somebody who only watches the level might say that the tap has seasons.

```text
  sunlight + ozone + water vapour
              │
              ▼
   OH ── lives for a second
              │ + CH₄
              ▼
  CH₃ + H₂O ──► ... ──► CO₂ + H₂O

  more Sun, more OH: fast
  cold air:          slow
```

:::{prf:algorithm} A drain with a map and a calendar
:label: ftm-burn-alg

**Input:** maps of OH by month, the warmth of the air, maps of what soils take in.

1. Work out the speed of the reaction in each box from its warmth ([Step 1](#ftm-burn-step-1)).
2. Multiply by the OH in the box. That's the share of the methane that goes each second ([Step 2](#ftm-burn-step-2)).
3. Above the weather, use the losses of a model of the stratosphere. At the ground, take out what the soils eat.
4. Run it for three years. Then run it again with a drain that has no seasons, and with sources that have none ([Step 4](#ftm-burn-step-4)).
:::

(ftm-burn-fire)=
## The fire

(ftm-burn-step-1)=
### Step 1: Cold air burns slowly

It isn't a fire with flames. A molecule called OH takes a hydrogen atom from the methane, and the rest falls apart over the next weeks until it's CO₂ and water. But it's the same chemistry as in a flame, one molecule at a time. OH is made by sunlight, from ozone and water vapour, and it lives for about a second.

How often does a meeting of the two end in a reaction? That depends on the warmth $T$:

$$
k_\text{OH}(T) = 2.45 \times 10^{-12} \, e^{-1775 / T}
\quad \text{in cm}^3\text{/s} .
$$

::::{figure}
:label: fig-ftm-burn-speed

:::{anywidget} figures/burn.mjs
:css: figures/start.css

{
  "figure": "speed",
  "alt": "The speed of the reaction of methane and OH against the warmth of the air, from 0.34 at 200 K to 8.0 at 310 K in units of 10 to the minus 15 cubic centimetres a second"
}
:::

Point at the curve to compare two heights.
::::

At 290 K, near the ground in the tropics, the reaction is seven times as fast as at 220 K, where planes fly. So the same OH does most of its work low down.

(ftm-burn-step-2)=
### Step 2: Follow the Sun

The share of the methane that goes in a box each second is $k_\text{OH}(T) \, [\text{OH}]$. For the OH we don't solve any chemistry. That would need hundreds of reactions, and the answer would depend on how much smoke and ozone there is. We take a map for each month from a chemistry model, the one that the GEOS-Chem project uses for methane.

::::{figure}
:label: fig-ftm-burn-sunlight

:::{anywidget} figures/burn.mjs
:css: figures/start.css

{
  "figure": "sunlight",
  "alt": "OH by month and latitude. There's a belt of it that moves with the Sun, strongest at 26 degrees north in July and 22 degrees south in January, and none in the polar night"
}
:::

The second button adds the warmth, and gives the share of the methane that goes in a year.
::::

The belt of OH moves with the Sun. It's strongest at 22° S in January and at 26° N in July, and in the polar night there's none at all. Below the lid of the weather, 17 % of the methane goes in a year at the equator, 13 % at 30° N, 5 % at 50° N, and 1 to 2 % near the poles.

So it's a tropical business. The Arctic has the most methane of all places and hardly burns any. What the Arctic loses, it loses because the winds take it south.

::::{figure}
:label: fig-ftm-burn-where

:::{anywidget} figures/burn.mjs
:css: figures/start.css

{
  "figure": "where",
  "alt": "Where methane burns in July, by latitude and height: in a wide patch below 8 km, from the equator to 50 degrees north, and hardly anywhere above 12 km"
}
:::

Press play to follow it through the year.
::::

In July methane burns above all in the lowest kilometres between the equator and 45° N, over the sea as much as over land. Over the year, 53 % burns below 3 km and 83 % below 6. The air between 28° S and 28° N, which is 47 % of the globe, does 72 % of it.

The planet as a whole burns 449 Tg a year in January and 525 in August. That's only a small swing, because the two halves take turns. But each half on its own swings a lot. That's why you see the seasons at a station and not in the sum.

(ftm-burn-step-3)=
### Step 3: The books

Now add it all up for the third year of the run:

| Where it ends | Tg in the year | It alone would need |
|---|---|---|
| OH in the weather | 486 | 10.7 years |
| Above the weather | 49 | 105 years |
| Soils | 34 | 154 years |
| All three | 569 | **9.1 years** |

The last column is the gas in the air, 5,181 Tg, over what goes in a year. Shares add up, so it's the rates you add: $1/10.7 + 1/105 + 1/154 = 1/9.1$. That's the nine-year drain of [31.1](#ftm-one-box), and it came out of a map of OH and a thermometer.

Our maps let out 596 Tg and 569 are gone, so 27 stay. The model's methane grows by 9.6 ppb in the year. The flasks went up by about 10 ppb a year from 2018 to 2020. Don't be too impressed. It's the small gap between two large numbers, and each of them is known to ten percent at best. Another map of OH, and it would shrink or double.

One more thing to try with the model: make the air 1 K warmer and keep the OH. Methane then lives 2.3 % shorter.

(ftm-burn-calendar)=
## The calendar

(ftm-burn-step-4)=
### Step 4: Who makes the seasons?

Here's the test. At 47 stations we have a season from the flasks. We run the model in full, with a fire that burns the same all year, and with sources that are the same all year. A fourth run has neither season, so only the winds, the storms and the mixing can make one.

::::{figure}
:label: fig-ftm-burn-seasons

:::{anywidget} figures/burn.mjs
:css: figures/start.css

{
  "figure": "seasons",
  "alt": "The season of methane at Svalbard: highest in February, lowest in July, 39 ppb apart. The full model follows it. With a steady fire it rises from July on, and with steady sources it falls too low and too late"
}
:::

Go to Tasmania and the South Pole, then back to Svalbard.
::::

At the South Pole the flasks go from 16 ppb below the mean in March to 16 above in September. The full model does the same, with 27 ppb between the two instead of 33. Take the seasons out of the sources, and hardly anything changes. Take them out of the fire, and the season is gone. So down there, **the seasons are made by the Sun**, by way of OH.

In the far north it takes more. At Svalbard the flasks are lowest in July. With steady sources the model falls much deeper, and in September. So some source must lift the real air from August on. In [32.4](#ftm-emission-maps) each source has its own dye, and there we can read it off. North of 50° N, the wetlands alone add a season of 32 ppb, lowest in April and highest in October. Rice adds 7 and the fires 5. The wetlands are at their best just when the fire is, too. The two partly cancel, and what we see is the difference.

::::{figure}
:label: fig-ftm-burn-misses

:::{anywidget} figures/burn.mjs
:css: figures/start.css

{
  "figure": "misses",
  "alt": "How far three models miss the season at 47 stations. South of 20 degrees south the full model misses by 2 to 5 ppb and the steady fire by about 12. In the north all of them miss by 6 to 42"
}
:::

The grey dots are what you miss if you say there's no season.
::::

Here's the typical miss of each, the median over the stations of a zone. The number of stations is in brackets.

| Miss, ppb | full | steady fire | steady sources | only winds | no season |
|---|---|---|---|---|---|
| South of 20° S (9) | 2.8 | 12.6 | 2.1 | 10.8 | 11.7 |
| 20° S to 20° N (8) | 8.0 | 10.3 | 11.0 | 11.1 | 10.5 |
| 20° to 50° N (20) | 12.7 | 17.0 | 16.7 | 16.3 | 12.2 |
| North of 50° N (10) | 9.4 | 15.1 | 20.3 | 11.3 | 11.8 |

North of 50° N there's a third player, and it surprised me. With neither season in the model, the winds alone still make one of 22 ppb: low in August, high in April. In summer the gas is stirred up high, and in winter it stays near the ground, and the flasks are at the ground. So up there you can't read the fire off a station without a good model of the air.

Look at the third row. Between 20 and 50° N the full model is no better than saying that there's no season at all. That's where the cities, the rice and the gas fields are. A box of 400 km puts all of that into the same air as the station on the coast next to it. Over all stations, the full model wins against "no season" at 33 of 47.

(ftm-burn-code)=
## The code

One box is enough to see that a steady tap and a drain with a calendar make a season.

:::{dropdown} A box whose drain follows the Sun
```python
import diffrax as dfx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

YEAR = 365 * 86400.0                                      # s


def speed(warm):
    """How fast methane meets OH   [cm3/s], `warm` in K."""
    return 2.45e-12 * jnp.exp(-1775 / warm)


def burns(t, swing):
    """The loss at time t   [1/yr]. OH and the warmth peak in the middle of the year."""
    sun = 1 - jnp.cos(2 * jnp.pi * t)                     # 0 in January, 2 in July
    oh = 8e5 * (1 - swing + swing * sun)                  # molecules in a cm3
    return speed(270 + 8 * (sun - 1) * swing) * oh * YEAR


def box(t, level, args):
    """The air of one hemisphere   [ppb/yr], with a tap that never changes."""
    swing, tap = args
    return tap - burns(t, swing) * level


print(f"290 K burns {speed(290.0) / speed(220.0):.1f} times as fast as 220 K")
at = jnp.arange(36) / 12 + 27 + 1 / 24                    # the middle of each month
for swing in (0.0, 0.5, 0.8):
    tap = 1900 * burns(0.25, 0.0)
    out = dfx.diffeqsolve(dfx.ODETerm(box), dfx.Tsit5(), 0.0, 30.0, 0.01, 1900.0,
                          (swing, tap), saveat=dfx.SaveAt(ts=at), max_steps=100_000,
                          stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8))
    months = out.ys[-12:]
    print(f"swing {swing:.1f}: {months.max() - months.min():5.1f} ppb from top to bottom, "
          f"highest in month {int(months.argmax()) + 1}, lowest in {int(months.argmin()) + 1}")
```
:::

Look at the months it prints. The level is lowest in September and highest in April, a season after the drain was widest and narrowest. That's because the drain sets how fast the level *falls*, and not the level itself. The warm layer of the ocean does the same: it's warmest in September, not in June.

(ftm-burn-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a map of OH that doesn't know our methane | years with big fires, or much more methane | a drain that's too strong: methane uses up its own OH | OH that reacts, as in [31.1](#ftm-one-box-step-4) |
| one map for all years | clean-air laws, lockdowns, El Niño | a growth that you'd put down to the sources | OH as an unknown, [31.4](#ftm-leaks-or-oh) |
| monthly means of OH and warmth | the two go up and down together in a day | a drain that's a little too slow | hourly fields |
| no chlorine from sea salt | always | a few Tg a year too little burns | a small extra loss over the sea |

If you remember one thing: **most of what you see come and go at a clean station in the south is the drain and not the tap. So before you blame a source for a season, check what the Sun did.**

Next: where does it all come from? [32.4](#ftm-emission-maps) lays the sources on the map.

(ftm-burn-words)=
## Words and symbols

:::{dropdown} Words

- **$[\text{OH}]$**: how many molecules of OH there are in a cm³ of air. A typical mean is a million.
- **$k_\text{OH}(T)$**: how fast methane and OH react at the warmth $T$, in cm³/s. We use the numbers of NASA's JPL.
- **Lifetime**: the methane in the air over what goes in a year. Several drains add up as rates: $\frac{1}{\tau} = \sum_k \frac{1}{\tau_k}$.
- **Lid of the weather**: the tropopause, above which the stratosphere begins.
- **Soil uptake**: microbes in dry soils that live on the methane of the air.
- **Season**: what's left of twelve months after we take out their mean and their growth.
:::

The model and the drawing code are in GeoBench, in [`reports/ftm-around-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-around-the-planet). OH is from GEOS-Chem v5-07-08 [@park2004] and the loss above the weather from GEOS-Chem 14, both from the project's open archive. Soil uptake is from MeMo [@murguia2018]. Methane is from NOAA GML's flasks. Warmth is from MERRA-2 [@gelaro2017].
