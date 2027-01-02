---
title: "32.1 · Carry a gas on a sphere: poles, mass, real winds"
subtitle: "Follow the methane · the whole globe"
short_title: "32.1 Carry a gas on a sphere"
description: "A small model that carries methane around the globe with the winds of 2019. Boxes near the poles are thin and need short steps. The winds of a reanalysis don't add up: an evenly mixed gas is off by 81 ppb after one day, until a push of 0.23 m/s mends them. A puff from Texas needs two weeks to go almost around the world, and after three months 77 percent of it is still in the north."
label: "ftm-globe"
date: "2027-01-02"
keywords: ["methane", "global transport model", "pressure fixer", "flux-form advection", "MERRA-2", "interhemispheric transport"]
---

+++ {"part": "abstract"}

We build a small model that carries a gas around the globe with the winds of 2019, on boxes of 4 by 5 degrees. Moving the gas is the easy part. Not making any on the way is hard. We start with the same amount of methane everywhere, 1,900 ppb. It should stay that way. With the winds as they come, it's off by 81 ppb after one day, which is more than a third of what all the sources of the world add in a year. A tiny push of the wind, 0.23 m/s next to winds of 7.4, mends that down to rounding. Then we let out a million tonnes in Texas. After two weeks it has almost gone around the world. After three months, 77 % of it is still in the north.

+++

(ftm-globe-problem)=
## The problem

In [chapter 31](#ftm-two-boxes) the planet was two boxes. They told us how much comes out on each side of the equator. But they can't say that a plume from the Permian went over Ireland last Tuesday. For that the gas needs real winds, on a real globe.

And we have real winds. Weather centres take every balloon, plane and satellite of the last decades and work out one best guess of the air, everywhere, every few hours. That's a reanalysis. Ours is NASA's MERRA-2 [@gelaro2017].

So take the winds, put the gas into boxes, and move it from box to box. What could go wrong? Two things. Near the poles the boxes get so thin that the wind jumps over them. And the winds in the file are numbers on a map, not air. Add up what they blow into a box, and it isn't what the box holds the next day. Then gas comes out of nowhere.

If you've moved a tracer in an ocean model, you know this one. The tracer has to ride on exactly the same transports that move the sea surface, or an even salinity doesn't stay even.

**How do I carry a gas around a sphere without making any?**

### Running example: the winds of 2019

One year of MERRA-2 on a globe of 46 rows and 72 columns. We squeeze its 72 layers into 29. For each day we have the mean air flow through each wall of each box, and the weight of each box at midnight. The gas is methane, and we start with the dullest gas there is: the same everywhere.

(ftm-globe-idea)=
## The idea

**ELI5: a bucket line.** People stand in a ring and pass water from bucket to bucket. Each one is told how much to pass left and right. If the orders are right, every bucket stays as full as it should. Now somebody rounds the orders. One person passes on a bit more than comes in, and that bucket slowly runs dry, though nobody spilled anything. Before you put dye into the water, fix the orders.

```text
        ▲ north wall
   ┌────┴────┐
   │  air m  │
 ─►│         ├─► east wall
   │  gas χm │
   └────┬────┘
        │
 what passes a wall: air F, gas F·χ
 same F for both!
```

:::{prf:algorithm} One day on the globe
:label: ftm-globe-alg

**Input:** the air through each wall, the weight of each box at both ends of the day, and the gas.

1. Add up what leaves each column of boxes. Compare it with how much its weight really changed ([Step 2](#ftm-globe-step-2)).
2. Push the winds a little until the two agree ([Step 3](#ftm-globe-step-3)).
3. What's left over in each box goes up or down.
4. In short steps, carry the gas east, then north, then up, with the same air ([Step 4](#ftm-globe-step-4)). Next to the poles, take even shorter steps.
:::

(ftm-globe-air)=
## First the air

(ftm-globe-step-1)=
### Step 1: Thin boxes

A box that is 5 degrees wide is 556 km wide at the equator. At latitude $\varphi$ it's only

$$
\Delta x = R_e \cos \varphi \, \Delta \lambda ,
$$

and that goes to nothing at the pole.

::::{figure}
:label: fig-ftm-globe-boxes

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "boxes",
  "alt": "The width of a box by latitude: 556 km at the equator, 278 km at 60 degrees, and 39 km in the last row before the pole"
}
:::

The second button shows how fast the strongest wind of 2019 crosses a box.
::::

Why does that matter? In one step we hand gas to the next box, and only to the next. If the wind crosses a whole box in less than a step, we'd have to hand over more than the box holds. At the equator the strongest wind needs more than two hours for a box. In the last row next to the north pole it needs four and a half minutes.

One way out is a tiny step for the whole world. That's a waste. We take 30 minutes everywhere, and let the two rows next to each pole take ten short steps in the meantime, and the next six rows three. The boxes that touch the pole are just one round box.

(ftm-globe-step-2)=
### Step 2: The test that everyone should run

Here is the best test I know for a transport model, and it needs no data. Fill the world with one and the same mixing ratio. Nothing leaks, and nothing burns. Then wait. Nothing may happen.

Why? Look at the equations of the gas and of the air, with $\rho$ the density of the air, $\mathbf{u}$ the wind and $\chi$ the mixing ratio:

$$
\begin{aligned}
\partial_t (\rho \chi) + \nabla \cdot (\rho \mathbf{u} \chi) &= 0 \\
\partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0
\end{aligned}
$$

If $\chi$ is the same everywhere, the first line is the second one times a number. So an even gas stays even as long as **the wind and the weight of the air tell the same story**. Do ours?

::::{figure}
:label: fig-ftm-globe-even

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "even",
  "alt": "A map of the column of an evenly mixed gas after one day on the winds as they are. It should be 1,900 ppb everywhere, and it's a patchwork of stripes that are 200 ppb too high or too low, worst near the poles"
}
:::

An even gas after some days. Then press the button with the mended winds.
::::

They don't. After one day the columns are off by 81 ppb, as a root mean square over the globe, and it isn't only the poles: in the tropics it's 55. All the sources of the world add about 210 ppb in a *year*. So this fake methane would bury everything we're looking for.

Nobody made a mistake here. The reanalysis keeps its books on a finer grid, with winds that change every few minutes. We have three-hour means at the middles of large boxes. We average them to the walls, and what comes out no longer balances. The gap in a column is 10 % of its air a day, as a root mean square. For a gas of 1,900 ppb you'd expect 190 from that. It's less, probably because on its way the air passes through gaps of both signs. (In our test the gas rides on the mended winds of [Step 3](#ftm-globe-step-3), and each column gains or loses gas by its gap. That's the same as what bad winds do, but the air doesn't run out.)

(ftm-globe-step-3)=
### Step 3: Mend the wind

So we change the wind. But as little as possible. Say $g$ is the gap of each column in kg/s: the air that the winds take away, plus what the weight says it gained. We look for extra flows $\mathbf{f}$ between the columns that close the gap:

$$
\min_{\mathbf{f}} \sum_{\text{walls}} \frac{f^2}{w}
\quad \text{with} \quad \nabla \cdot \mathbf{f} = -g .
$$

Here $w$ is the width of a wall over the distance between the two middles. You may know the answer from ocean models, where the same trick finds the barotropic flow. The flows run down the slope of a potential, $\mathbf{f} = -w \nabla \phi$, and the potential solves a Poisson equation, $\nabla \cdot (w \nabla \phi) = g$. That's one sparse system of 3,169 unknowns, the same one every day. We factor it once. Then we spread the flow over the height in proportion to the air in each layer, so that the whole column gets the same small push.

Modellers call this a pressure fixer, and all models that borrow their winds have one in some form [@horowitz2003].

::::{figure}
:label: fig-ftm-globe-push

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "push",
  "alt": "The north-south wind by latitude, between 4 and 11 m/s, and below it the push that mends it, 0.1 m/s at the equator, 0.2 to 0.4 in the middle latitudes and up to 1 next to the poles"
}
:::

Root mean squares over heights, longitudes and days.
::::

The push is 0.23 m/s, next to a north-south wind of 7.4. That's 3 %. Now go back to the last figure and press the button. The even gas stays even to $10^{-10}$ ppb.

**Changing the wind by 3 % is enough to take away an error of 81 ppb. It wasn't the size of the wind error that hurt, but that it gathers air where no air gathers.**

(ftm-globe-gas)=
## Then the gas

(ftm-globe-step-4)=
### Step 4: Carry a hill

Now a gas that isn't even. What passes a wall is the air times the mixing ratio of the box it comes from. That's simple, it never loses a gram, and it smears terribly. Each step mixes the gas that arrives through the whole box, as if it had already reached the far end.

It gets better if we give each box a tilt. We look at both neighbours, and lay a slope through the box. Where the box is a peak or a dip, we leave it flat, so that no new peaks can grow. That's van Leer's old idea [@vanleer1979], and Lin and Rood took it to the sphere in the form that most global models use [@lin1996].

There's a standard test for it [@williamson1992]. Put a round hill on the globe and turn the whole air like a solid ball. After twelve days the hill must be back. Turn it along the equator, aslant, or straight over the poles.

::::{figure}
:label: fig-ftm-globe-ball

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "ball",
  "alt": "A round hill of gas west of South America, before and after one trip around the world. With flat boxes 14 to 28 percent of its height is left, with tilted boxes 58 to 69 percent"
}
:::

Pick a way around, then flat or tilted boxes.
::::

| One trip | flat boxes: height left | tilted boxes | error, flat | tilted |
|---|---|---|---|---|
| round the equator | 28 % | 64 % | 74 % | 36 % |
| aslant | 14 % | 58 % | 83 % | 34 % |
| over the poles | 20 % | 69 % | 79 % | 27 % |

The pole itself does no harm: the hill goes over it and comes out as well as on the other ways. (This test takes steps of 15 minutes everywhere. The model takes 30, and shorter ones near the poles, as in [Step 1](#ftm-globe-step-1).) But don't fall in love with the tilted boxes either. The hill has a radius of 30 degrees, and after one trip a third of its height is gone. **This model is fine for the haze of a continent. It's useless for a single plume.** For that, go back to [chapter 24](#ftm-ch24).

(ftm-globe-step-5)=
### Step 5: A million tonnes

Time for the real winds. On the first of January we let out 1 Tg of methane near the ground, in one day. That's a good part of what the Permian Basin leaks in a year. Once in Texas, and once in the Congo.

::::{figure}
:label: fig-ftm-globe-puff

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "puff",
  "alt": "A map of the extra methane in the column after a puff of 1 Tg in Texas. After a week the thick part is still over North America, with a thin streak over the Atlantic to Europe, and after two weeks it has gone around the northern half of the globe"
}
:::

Press play. The colours are on a log scale.
::::

The Texan puff rides the westerlies. It's over Europe within a week, and after two weeks it has almost gone around the world. Its column has fallen from 562 ppb on the first day to about 7 in the thickest spot. Spread over the whole planet it would be 0.35.

The Congo puff does something else. The winds there are weak and go the other way, and storms pull the gas up. (Our puffs already ride with storms and with the mixing near the ground.) How they do that is the subject of [32.2](#ftm-up-and-over).

Now look at who crosses the equator.

::::{figure}
:label: fig-ftm-globe-across

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "across",
  "alt": "The share of each puff that is north of the equator over 90 days. The Texan puff stays in the north for three weeks and then falls slowly to 77 percent. The Congolese puff goes from 2 to 37 percent in the first week and then creeps to 44"
}
:::

North of the equator, day by day.
::::

East to west takes weeks. North to south takes a year. After three months 77 % of the Texan gas is still in the north. This is the pipe of [31.2](#ftm-two-boxes-pipe), only that here nobody told the model how wide it is. It came out of the winds, the storms and the mixing.

And where you let it out matters. The Congo is at 1° S, so on paper it's in the south. Within a week 37 % of its gas is in the north. A two-box model would leave all of it in the south.

(ftm-globe-step-6)=
### Step 6: One wind a day?

One last confession. We feed the model one mean wind a day, not one every three hours. That makes the files eight times smaller, and the model with them. What does it cost? We ran a puff for nine days in July both ways, with the winds only.

::::{figure}
:label: fig-ftm-globe-daily

:::{anywidget} figures/globe.mjs
:css: figures/start.css

{
  "figure": "daily",
  "alt": "A puff from Texas after nine days in July, on eight winds a day and on one. The two maps look the same, with a correlation of 0.99"
}
:::

The third button shows the difference.
::::

The maps have a correlation of 0.99, and the error is 14 % of the puff. Fronts and jets live for days, so a daily mean still has them. What it loses is whatever goes to and fro within a day, such as the wind at the coasts. That's one puff in July, so take the 14 % as a first idea.

(ftm-globe-code)=
## The code

This is the whole trick without any files: winds that come from a streamfunction add up, and the same winds, written down at the middles of the boxes, don't.

:::{dropdown} An even gas on two versions of one wind
```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

R, DAY, STEPS = 6.371e6, 86400.0, 288                      # m; s; steps a day
wall = jnp.deg2rad(jnp.array([-90, *range(-88, 89, 4), 90.0]))       # between the rows
lon = jnp.deg2rad(jnp.arange(-180, 180, 5.0))                        # middles
half = jnp.deg2rad(2.5)
area = R**2 * 2 * half * jnp.diff(jnp.sin(wall))[:, None] * jnp.ones(72)     # m2


def psi(lat, lon):
    """A wavy jet   [m2/s]. Any function of the place gives a wind that adds up."""
    return -R * 30 * jnp.sin(lat) + 8e7 * jnp.cos(lat) ** 4 * jnp.sin(4 * lon)


def slope(x, axis):
    """No new highs and no new lows (van Leer)."""
    right = jnp.roll(x, -1, axis) - x
    left = jnp.roll(right, 1, axis)
    same = right * left > 0
    return jnp.where(same, 2 * right * left / jnp.where(same, right + left, 1.0), 0.0)


def sweep(x, mass, flow, axis):
    """Carry x through the far walls of the boxes; `flow` is the air that passes [kg]."""
    far = lambda v: jnp.roll(v, -1, axis)
    s = slope(x, axis) if axis == 1 else slope(x, axis).at[jnp.array([0, -1])].set(0)
    part = jnp.where(flow > 0, flow / mass, -flow / far(mass))
    edge = jnp.where(flow > 0, x + (1 - part) * s / 2, far(x) - (1 - part) * far(s) / 2)
    new = mass - flow + jnp.roll(flow, 1, axis)
    return (x * mass - flow * edge + jnp.roll(flow * edge, 1, axis)) / new, new


@jax.jit
def day(x, east, north):
    """One day, for 1 kg of air over each m2."""
    def step(x, _):
        y, m = sweep(x, area, east * DAY / STEPS, 1)
        y, m = sweep(y, m, north * DAY / STEPS, 0)
        pole = jnp.array([0, -1])                          # each pole is one box
        gas = (y * m)[pole].mean(1, keepdims=True) / area[pole]
        return (y * m / area).at[pole].set(gas), None
    return jax.lax.scan(step, x, None, STEPS)[0]


# from the corners: what passes a wall is the difference of psi between its two ends
corner = psi(wall[:, None], lon + half)
east = -jnp.diff(corner, axis=0)
north = (corner - jnp.roll(corner, 1, 1))[1:].at[-1].set(0)

# from the middles: a wind in each box, averaged to the walls
middle = (wall[1:] + wall[:-1]) / 2
wind = jax.vmap(jax.vmap(jax.grad(psi, (0, 1)), (None, 0)), (0, None))(middle, lon)
u, v = -wind[0] / R, wind[1] / R / jnp.cos(middle)[:, None]
east2 = (u + jnp.roll(u, -1, 1)) / 2 * R * jnp.diff(wall)[:, None]
north2 = (v + jnp.roll(v, -1, 0)) / 2 * R * jnp.cos(wall[1:, None]) * 2 * half
east2, north2 = east2.at[jnp.array([0, -1])].set(0), north2.at[-1].set(0)

even = jnp.full((46, 72), 1900.0)                          # ppb everywhere
for name, e, n in (("corners", east, north), ("middles", east2, north2)):
    off = day(even, e, n) - 1900
    rms = jnp.sqrt((off**2 * area).sum() / area.sum())
    print(f"{name}: after a day off by {rms:.2g} ppb, at worst {abs(off).max():.2g}")
```
:::

It prints an error of $10^{-12}$ ppb for the corners and 15 ppb a day for the middles. The wind is smooth and free of any gathering, and averaging it to the walls is enough to break it. If you want grids like this one ready-made, gridax has them: see [its page on advection](https://jejjohnson.github.io/gridax/advection/).

(ftm-globe-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| boxes of 4 by 5 degrees | you care about a city, a basin or a front | plumes that are too wide and too weak | a finer grid, or [footprints](#ftm-footprint) |
| one wind a day | sea breezes, fast storms | gas on the wrong side of a coast | winds every three hours |
| the push is the same at all heights | the wind's error sits in one layer | a slow drift up or down | winds from the centre's own fluxes |
| the storms and the mixing of the weather files are right | always somewhat | gas that's too high or too low | look at them one by one, [32.2](#ftm-up-and-over) |

If you remember one thing: **before you carry anything real, carry an even gas. If it doesn't stay even, fix the air and not the gas.**

Next: our gas went around, but what took it up? That's [32.2](#ftm-up-and-over).

(ftm-globe-words)=
## Words and symbols

:::{dropdown} Words

- **$\chi$**: the mixing ratio, in ppb. Out of a billion molecules of dry air, so many are methane.
- **$\rho$, $m$**: the density of the air, and the weight of the air in a box.
- **$\mathbf{u}$, $F$**: the wind, and the air through a wall, in kg/s.
- **$\varphi$, $\Delta\lambda$, $R_e$**: latitude, the width of a box in degrees of longitude (in radians in the formula), the radius of the Earth.
- **$g$, $\mathbf{f}$, $\phi$**: the gap in the books of a column, the extra flow that closes it, and the potential it comes from.
- **Reanalysis**: the best guess of past weather, from a model and all measurements.
- **Pressure fixer**: the small push that makes borrowed winds add up with the weight of the air.
- **Limited slope**: the tilt of the gas in a box, set to zero where it would make a new peak.
:::

The model and the drawing code are in GeoBench, in [`reports/ftm-around-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-around-the-planet). Winds are MERRA-2 from NASA's Global Modeling and Assimilation Office, on the 4 by 5 degree grid of the [GEOS-Chem project](https://geos-chem.org). Coasts are from Natural Earth.
