---
title: "3.3 · Plume rise: hot gas, stacks, effective height"
subtitle: "Follow the methane · the gas in the wind"
short_title: "3.3 Plume rise"
description: "Hot gas climbs before it drifts. We follow one slice of a rising plume, get Briggs' famous 1.6 out of it, and then run a flare through a year of real weather to see how high its methane goes."
label: "ftm-hot-gas"
date: "2027-01-02"
keywords: ["methane", "plume rise", "Briggs", "buoyancy flux", "flare", "effective stack height", "unlit flare"]
---

+++ {"part": "abstract"}

A flare that burns badly lets methane through, and the heat of the flame carries it up. So the gas drifts away at a height that nobody built. We follow one slice of hot gas that climbs and takes in air, and find the rule that Gary Briggs wrote down in 1969, with its 1.6, from a single measured number. Cold methane from a 1,000 kg/h leak climbs about 5 m in a windy air. The gas of a flare that burns 10,000 kg/h climbs about 570 m. Over a year at Midland in Texas, such a flare's gas ends at 373 m in the middle hour around noon. It's above the mixed air in 11 % of the noon hours, and in 29 % of all hours. For somebody with a sensor on the road, an unlit flare stands out and a burning one that leaks as much is nearly invisible.

+++

(ftm-hot-gas-problem)=
## The problem

In [3.1](#ftm-plume-formula) and [3.2](#ftm-ground-and-lid) the gas left the pipe and drifted off at the height of the pipe. That's fine for a cold leak in a fence. But a lot of methane comes with heat: out of the exhaust of a compressor's engine, or through a flare that doesn't burn everything.

Hot gas is light. It rises like the plume over a hydrothermal vent, until it has mixed in so much of the water around it that it weighs the same. Only then the current takes over. For the vent, oceanographers ask how high above the sea floor the cloud will hang. We ask the same of a flare.

And it matters for three people. The one on the road wonders why there's nothing to smell. The one with the satellite needs the wind at the height of the gas, and not at 10 m. And the one with the model must know whether the gas is still below the lid.

**How high does the gas go before it just drifts?**

### Running example: a flare in the Permian Basin

Our flare stands 10 m tall. It's supposed to burn gas from the wells around it. Of what it gets, 1,000 kg/h of methane pass through the flame without burning. We'll let it burn 100, 1,000 or 10,000 kg/h. The weather is a whole year of ERA5 at Midland, hour by hour, from [chapter 2](#ftm-ch2) [@hersbach2020].

(ftm-hot-gas-idea)=
## The idea

**ELI5: a hot-air balloon with a hole.** A balloon goes up because its air is hot. Now imagine that it sucks in cold air all the time, and grows. The same heat is shared by more and more air, so it pulls less and less. In the end it hangs there and goes where the wind goes. A plume of hot gas is that balloon. How high it gets depends on how much heat it started with, and on how fast the wind blows it into fresh, cold air.

:::{prf:algorithm} The height where the gas drifts
:label: ftm-hot-gas-alg

**Input:** the heat that goes into the air, or the temperature, speed and width of a stack; its height; the wind; a letter.

1. Work out the push $F$ ([Step 1](#ftm-hot-gas-step-1)).
2. The plume bends over and climbs as $1.6\,F^{1/3}x^{2/3}/U$ ([Step 2](#ftm-hot-gas-step-2)).
3. Stop it at the final rise: by the letter in mixed air, and by the layering at night ([Step 3](#ftm-hot-gas-step-3)).
4. Add the height of the stack. That's the **effective height** $H$ for the formula of 3.1.
5. Is $H$ above the lid? Then the gas isn't in the mixed air any more ([Step 4](#ftm-hot-gas-step-4)).
:::

(ftm-hot-gas-rise)=
## How it rises

(ftm-hot-gas-step-1)=
### Step 1: The push

What lifts the plume is called the **buoyancy flux**. Think of it as how much lift leaves the pipe each second. For gas that comes out of a pipe of width $d$ with speed $w$ and temperature $T_s$, in air of temperature $T_a$,

$$
F = g \, w \, \frac{d^2}{4} \, \frac{T_s - T_a}{T_s}
$$

For a flame there's no pipe to measure, but the heat is enough. If a power $P$ in watts warms the air, $F = g P / (\pi \, c_p \rho T)$. That's about 9 m⁴/s³ for each megawatt.

Three sources at our station:

| Source | $F$ in m⁴/s³ |
|---|---|
| a cold leak of 1,000 kg/h; methane is lighter than air | 0.6 |
| an engine's exhaust, 2 MW of heat | 18 |
| a flare that burns 10,000 kg/h | 557 |

(Gas that shoots out of a pipe also has a push from its speed. That counts close to the pipe, and plumax takes the larger of the two. With hot gas the heat wins within seconds.)

A flare that burns 10,000 kg/h makes about 139 MW. But 55 % of that is lost as light, by the rule of thumb that EPA uses for flares, and light doesn't lift anything.

::::{figure}
:label: fig-ftm-hot-gas-push

:::{anywidget} figures/hot_gas.mjs
:css: figures/start.css

{
  "figure": "push",
  "alt": "The rise of three plumes against the distance in a wind of 3 metres a second, on a windy or cloudy day. Cold methane climbs 5 metres, the exhaust of an engine 62 metres and the gas of a large flare about 570 metres"
}
:::

How high each of the three climbs, in a wind of 3 m/s.
::::

On a windy or cloudy day, with letter D, cold methane climbs 5 m. So for a leak you can forget the rise, unless it's really large. The engine's exhaust gets to 62 m, and the flare's gas to 573 m.

Press the night. Now the flare stops at 140 m. Cold night air is layered, and the plume soon finds air above it that's as light as itself. The cold leak is the odd one out. It gets to 14 m, higher than by day, because the rule for the night has no eddies that end the climb early.

(ftm-hot-gas-step-2)=
### Step 2: One slice

Where does a number like 62 m come from? Follow one slice of the plume, as in [3.1](#ftm-plume-formula-step-2). After a few seconds the wind has bent it over, and it drifts with $U$ while it climbs with the speed $w$.

Two things happen to it. It takes in air, so its radius grows with its height: $r = \beta z$. And the push makes it move: the lift per metre of plume is $F/U$, and it changes the upward motion of all the air in the slice:

$$
\frac{d}{dt}\big(w \, r^2\big) = \frac{F}{U}, \qquad \frac{dz}{dt} = w, \qquad t = \frac{x}{U}
$$

Put $r = \beta z$ in and integrate twice. Out comes

$$
z = \Big(\frac{3}{2\beta^2}\Big)^{1/3} \frac{F^{1/3} x^{2/3}}{U}
$$

The only thing that physics doesn't tell us is $\beta$: how greedily the plume takes in air. Photos and tanks give about 0.6. Then the number in front is **1.61**. Briggs wrote 1.6, and it's called the two-thirds law [@briggs1969].

::::{figure}
:label: fig-ftm-hot-gas-slice

:::{anywidget} figures/hot_gas.mjs
:css: figures/start.css

{
  "figure": "slice",
  "alt": "The rise of a slice of hot gas and of Briggs' rule against the distance, for a flare that burns 1,000 kilograms an hour. Both follow the same line up to 600 metres, where the rule stops at 144 metres and the slice goes on"
}
:::

The slice that we followed, and the rule in plumax. Switch to the cold night.
::::

The two lie on top of each other, until the rule goes flat and the slice doesn't. Our slice only knows the air that it takes in by itself. In the real air the eddies of the wind tear at it too, and at some point they win. Briggs put the end where the measurements had it, about 119 $F^{2/5}$ metres downwind for a strong plume. So the slope is physics, and the end is a curve fit. You've seen that before.

(ftm-hot-gas-step-3)=
### Step 3: The night

At night the air gets warmer with height, and the plume loses its push while it climbs. So the slice has a spring in it. It shoots up, finds itself too heavy, and sinks back. (The speed of that swing is the one of internal waves. Oceanographers call it $N$.) We follow it only to the top, since the air that it took in can't be unmixed on the way down. The top is at

$$
z = 2.6 \, \Big(\frac{F}{U s}\Big)^{1/3}, \qquad s = \frac{g}{T_a}\frac{\partial \theta}{\partial z}
$$

Here our slice gives 2.55, and Briggs has 2.6. From the same $\beta$. With letter F, half a swing takes 91 seconds. So in a wind of 3 m/s the gas is at its highest after about 270 m.

That's a nice result: one number for how a plume takes in air, and both of the famous constants fall out.

**How good is it outdoors?** Not very. In 2013 an aircraft flew around the stacks of the oil sands in Alberta. Of the plume heights that Briggs' rules gave, only 22 to 42 % were within a factor of two of the measured ones, depending on where the weather came from, and half or more were less than half of the measured height [@gordon2018]. Older studies found better agreement. So a factor of two is the good case, and the real height may well be more than what follows.

(ftm-hot-gas-uses)=
## What it changes

(ftm-hot-gas-step-4)=
### Step 4: A year of flares

Now run the flare through 2024 at Midland. Each hour has its own wind, letter and lid, all from ERA5.

::::{figure}
:label: fig-ftm-hot-gas-year

:::{anywidget} figures/hot_gas.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "The height where the flare's gas ends against the height of the mixed air, for 300 hours around noon in 2024. For a flare that burns 1,000 kilograms an hour most dots lie near 100 metres, far below the line of the lid"
}
:::

300 of the 1,464 hours around noon. Dots above the dashed line have gone through the lid.
::::

| The flare burns | Gas ends at, middle hour around noon | Above the lid, around noon | Above the lid, all hours |
|---|---|---|---|
| 100 kg/h | 26 m | 0 % | 3 % |
| 1,000 kg/h | 101 m | 2 % | 9 % |
| 10,000 kg/h | 373 m | 11 % | 29 % |

Around noon, when the satellites come, a small or middle flare keeps its gas in the mixed air. A big one sometimes doesn't. Gas above the lid stays up there as a thin, narrow sheet, and nobody on the ground will ever smell it.

Look at the outliers of the big flare, far up at 2,000 m and more. Those are hours without wind. The rule divides by $U$, and with a small $U$ it goes wild. Don't trust it below 1 or 2 m/s.

(ftm-hot-gas-step-5)=
### Step 5: The nose on the road

Here's a case that matters in the field. A flare goes out. The gas keeps coming, cold, and 1,000 kg/h of methane drift off. Next door another flare burns 10,000 kg/h, and lets 1,000 kg/h slip through. Both leak the same. You drive by with a sensor.

::::{figure}
:label: fig-ftm-hot-gas-nose

:::{anywidget} figures/hot_gas.mjs
:css: figures/start.css

{
  "figure": "nose",
  "alt": "Methane at 1.5 metres against the distance from an unlit flare in a wind of 3 metres a second with letter D. It is highest near 200 metres with about 100 parts per million and falls to 14 at one kilometre. The burning flare gives about 0.007 there, two thousand times less"
}
:::

The same 1,000 kg/h of methane, cold and hot. We let the climb itself open the plume too.
::::

With letter D, 1 km downwind, the unlit flare gives 14 ppm. The burning one gives 0.007 ppm, and the air has 2 ppm of methane anyway. Only in the sunny air, where big eddies bring the gas back down, do the two meet. That takes about 10 km, and by then both are nearly too thin to see.

(Here we had to add one thing. A plume that climbs takes in air, so it also gets wider and taller, and a bit of it reaches down. The usual rule adds the climb over 3.5 to both widths, squared. plumax's formula doesn't have it. Without it the burning flare would give zero with many more zeros, and that's too good to be true.)

So by this formula, a survey by car would find unlit flares and miss badly burning ones. That isn't a fault of the sensor. It's the geometry. A column from above sees both, and the hot one only a bit fainter, as the next step shows.

(ftm-hot-gas-step-6)=
### Step 6: The wind up there

For the picture from above there's still one catch, and it's the usual one: $Q/U$. Which $U$? The gas is at 100 m or at 400 m, where the wind is faster than at 10 m.

::::{figure}
:label: fig-ftm-hot-gas-wind

:::{anywidget} figures/hot_gas.mjs
:css: figures/start.css

{
  "figure": "wind",
  "alt": "The wind at the height of the gas over the wind at 10 metres, for three flares. Around noon the middle hour is 1.09, 1.23 and 1.31 times, and over all hours 1.18, 1.51 and 1.79 times"
}
:::

The wind at the gas over the wind at 10 m, from ERA5's winds at 10 and 100 m. Above 200 m we keep it constant.
::::

Around noon the wind at the flare's gas is 1.23 times the wind at 10 m for 1,000 kg/h, and 1.31 times for 10,000. Put the wind at 10 m into $Q/U$, and your leak comes out 19 to 24 % too low. Over all hours, with the nights in, it's 1.5 to 1.8 times.

Careful with one thing. The rates of [chapter 19](#ftm-ch19) use an "effective wind" that was learned on plumes from the ground. That already holds the climb of ordinary gas through the mixed layer, but not the jump of a hot flare.

(ftm-hot-gas-code)=
## The code

`BriggsPlumeRise` is the rule, and every formula in plumax's Gaussian plume takes it as `plume_rise`. It wants a stack. For a flare we hand it a wide, slow one with the same push.

:::{dropdown} A flare, lit and unlit
```python
import jax.numpy as jnp
from plumax.gauss_plume import BriggsPlumeRise, get_dispersion_params, plume_concentration

G, AIR, WIDE, WARM = 9.81, 290.0, 50.0, 400.0          # m/s2, K, m, K
PPM = 1e6 / 0.665


def push(megawatts):
    """Buoyancy flux [m4/s3] of heat that goes into the air."""
    return G * megawatts * 1e6 / (jnp.pi * 1005.0 * 1.2 * 293.0)


def rise(flux, letter):
    """Briggs' rule for a given push: a stack so wide that the speed of its gas lifts nothing."""
    speed = flux * 4 * WARM / (G * WIDE**2 * (WARM - AIR))
    return BriggsPlumeRise(speed, WARM, WIDE, AIR, stability_class=letter)


flare = push(10_000 / 3600 * 50 * (1 - 0.55))          # 50 MJ in a kilogram, 55 % is light
print(f"push of the flare: {flare:.0f} m4/s3")
for letter in "DF":
    hot = rise(flare, letter)
    print(letter, [f"{v:.0f} m" for v in hot(jnp.array([100.0, 1000.0, 5000.0]), wind_speed=3.0)])

for name, flux in {"lit": flare, "unlit": 0.58}.items():
    gas = plume_concentration(
        jnp.array([300.0, 1000.0, 3000.0]), 0.0, 1.5, 0.0, 0.0, 10.0, 3.0, 0.0, 1000 / 3600,
        get_dispersion_params("B"), plume_rise=rise(flux, "B"),
    )
    print(f"{name:5s}", [f"{v * PPM:.2g} ppm" for v in gas])
```
:::

(ftm-hot-gas-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the wind bends the plume over | less than 1 to 2 m/s | heights of kilometres | a rule for still air, or a real simulation |
| all the heat goes in at one point | a pit, a field on fire | a plume that rises less | many small sources, [3.5](#ftm-many-sources) |
| 55 % of the heat is light | smoky or very clean flames | the push is off by up to a factor of two, the height by 26 % at night and 50 % by day | say so, and give a range |
| no building is near | a stack that's lower than 2.5 times the hall next to it | gas pulled down behind the building | rules for downwash |
| the plume stops for good | it meets the lid and has push left | part of the gas goes through | models that split the plume |
| a jet doesn't matter | a burst pipe at 50 bar | gas shot up by its speed, not its heat | the momentum part of the rule, or a jet model |

If you remember one thing: **in mixed air ten times the heat gives four to six times the climb, and twice the wind gives half of it. On a cold night it's only about two times, and a fifth less. The gas of a large flare is hundreds of metres up, where hardly any car smells it and the wind is faster than your weather station says.**

Next: a picture from space isn't a mean over ten minutes. The plume waves. That's [3.4](#ftm-wavy-axis).

(ftm-hot-gas-words)=
## Words and symbols

:::{dropdown} Words

- **$F$**: the buoyancy flux, or push, in m⁴/s³. Lift per second, divided by π and the density of the air.
- **$\beta$**: how greedily the plume takes in air: its radius over its height, about 0.6. Also entrainment parameter.
- **$s$**: how strongly the air is layered, in 1/s². It's $N^2$.
- **$\theta$**: the potential temperature, in K.
- **Effective height**: the height of the stack plus the rise.
- **Final rise**: where the plume stops climbing.
- **Unlit flare**: the gas comes out, and nobody burns it.
- **Lid**: the mixing height from [2.2](#ftm-six-letters-lid).
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-plume/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-plume). ERA5 is by the Copernicus Climate Change Service, read from NCAR's open copy.
