---
title: "6.1 · The plume on a grid"
subtitle: "Follow the methane · the gas in the wind"
short_title: "6.1 The plume on a grid"
description: "We cut the sky into boxes and count the gas in each of them. Nothing gets lost, the wind may do what it likes, and the grid is 20 times too thin near the leak, until we find out that it isn't the boxes' fault."
label: "ftm-boxes"
date: "2027-01-02"
keywords: ["methane", "finite volumes", "advection", "diffusion", "numerical diffusion", "grid", "plumax"]
---

+++ {"part": "abstract"}

Plumes and puffs need one wind for the whole sky. A grid doesn't. We cut the sky into boxes and write down what crosses each wall. Of 625 kg that our compressor station lets go in 25 minutes, the grid loses track of less than 0.2 kg. But near the leak it looks hopeless: 200 m downwind, with boxes of 50 m, the ground has 5 % of the gas that the formula says. Most people blame the boxes. We find that it's the *leak*: plumax smears it over a ball four boxes wide. Put it into one box and the same grid is within 10 % from 200 m on, for no extra work. Then a second error shows, and finer boxes don't help with it: with one mixing everywhere the plume is twice too wide at 200 m and a third too narrow at 3 km. At the end two winds meet, which no formula can do, and a test with even air finds a hole in the floor.

:::{note} plumax has changed since
This page found two faults, and both are now repaired in plumax. Without a `source_radius`, the leak starts half a box wide along each side, and no longer as a ball two boxes in radius. And no wind comes through the floor. So where the text or a figure says "plumax's own choice" or "as plumax does it", read "as plumax did it". The new choice gives the ground 0.85, 0.98 and 0.99 of the formula at 200, 500 and 1,000 m with boxes of 50 m, where the old ball gave 0.05, 0.12 and 0.21.
:::

+++

(ftm-boxes-problem)=
## The problem

In [3.1](#ftm-plume-formula) a leak and a wind that never change gave us a formula. In [4.1](#ftm-one-puff) puffs let the leak and the wind change with time. But all puffs feel the same wind. In real air, the wind over the lake isn't the wind over the town. It blows round a hill, and the sea breeze meets the land wind in the middle of your map.

If you've used an ocean model, you know what we do next. You don't ask where a parcel of salt goes. You cut the sea into boxes, and for each box you keep a list of what flows in and what flows out. That's a **finite-volume** model, and it's what this page does with gas.

**What does the grid give us, and what does it cost us near the leak?**

### Running example: a compressor station

The station leaks 1,500 kg/h on the ground. It's cloudy (letter D), and the wind is 3 m/s. The boxes are 100, 50 or 25 m wide and a quarter as high (10 m for the smallest ones).

(ftm-boxes-idea)=
## The idea

**ELI5: counting people in a building.** You want to know how many people are in each room. You could follow every person. Or you put somebody at every door, who counts who goes through. At the end of each minute you update the rooms: the old number, plus who came in, minus who went out. Nobody can vanish, because whoever leaves one room is counted into the next. But if someone asks *where in the room* a person stands, you don't know.

:::{prf:algorithm} A plume on a grid
:label: ftm-boxes-alg

**Input:** the boxes, a wind on every wall, the mixing $K$, the leak.

1. Test the wind first: fill all boxes evenly, without a leak, and run the model. They must stay even ([Step 6](#ftm-boxes-step-6)).
2. For each wall, work out how much gas crosses it in one step: what the wind carries, and what the mixing swaps ([Step 1](#ftm-boxes-step-1)).
3. Each box gets what came in minus what went out, and the box with the leak gets the leak ([Step 3](#ftm-boxes-step-3)).
4. Repeat, with steps so short that the wind doesn't cross a box ([Step 1](#ftm-boxes-step-1)).
5. Add up the budget: let go = still there + gone through the outer walls ([Step 2](#ftm-boxes-step-2)).
:::

(ftm-boxes-grid)=
## Boxes and walls

(ftm-boxes-step-1)=
### Step 1: What crosses a wall

Let $C$ be the gas in a box, in kg m⁻³, and $\Delta$ the length of the box. In a step $\Delta t$ the wind $U$ sweeps through a part of the box, $s = U \Delta t / \Delta$. That part leaves through the wall ahead, and the box behind sends its part in:

$$
C_i^\text{new} = C_i - s\,\big(C_{i+1/2} - C_{i-1/2}\big)
$$

The half numbers are the walls. The only question is what gas to put there, since we only know the boxes.

::::{figure}
:label: fig-ftm-boxes-walls

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "walls",
  "alt": "Thirty boxes in a row, four of which were full at the start. After 8 steps of half a box the gas should fill boxes 6 to 10. If each wall takes the gas of the box behind it, the gas has spread over ten boxes and the fullest box holds 0.82"
}
:::

A row of boxes with four full ones, and the wind from the left. Take more steps, and then make them longer than a box.
::::

There are two lessons in this toy.

**The simplest choice smears.** "Take the box behind the wall" sounds harmless. But it mixes old and new gas in every step. That's mixing that isn't in the air. It's as large as

$$
K_\text{grid} = \tfrac{1}{2}\, U \Delta\, (1 - s)
$$

With boxes of 50 m, 3 m/s and $s = 0.5$ that's 38 m² s⁻¹. The real mixing across the wind on our cloudy day is 9. So the plume would be made by the grid and not by the weather. The second button also looks at the neighbours and puts a slope into the box, unless this would make a new highest or lowest value. That's what good schemes do, and plumax does it with five boxes at a time (the scheme is called WENO). Upwards, plumax still takes the box behind, which doesn't matter as long as the wind is level. In [Step 5](#ftm-boxes-step-5) it isn't, and there the grid adds some mixing of its own.

**The step has a limit.** Push $s$ over 1. The wind now crosses more than a box in a step, but the wall can only hand over gas from the box next to it. The list is wrong, the next step makes it worse, and soon there's less than no gas. So $\Delta t < \Delta / U$: 17 s for boxes of 50 m.

(ftm-boxes-step-2)=
### Step 2: Nothing gets lost

Now in three directions, and with mixing. Every box of plumax's grid follows the budget

$$
\partial_t C + \nabla \cdot (\mathbf{u}\, C) = \nabla \cdot (\mathbf{K}\, \nabla C) + S
$$

The gas changes ($\partial_t C$) because the wind carries it ($\mathbf{u}\,C$), because eddies swap it from full boxes to empty ones ($\mathbf{K}\,\nabla C$), and because of the leak ($S$). What leaves one box enters the next, so only the outer walls can lose gas.

::::{figure}
:label: fig-ftm-boxes-budget

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "budget",
  "alt": "Three curves against the minutes since the leak began. What the station lets go rises in a straight line to 625 kilograms after 25 minutes. The gas in the boxes follows it for 16 minutes and then stays at 417 kilograms, while the gas that has left through the eastern wall grows to 208 kilograms"
}
:::

The budget of the whole grid, with boxes of 25 m.
::::

For the first 16 minutes all gas is still on the map. Then the plume gets to the eastern wall. After that as much leaves as leaks out, and the map holds 417 kg. At no moment are more than 0.2 kg missing, and most of that is our own adding-up of what goes through the wall.

This number is worth a second look. 417 kg in a steady plume of 3 km means $417 / 3000$ kg a metre, times 3 m/s is 0.417 kg/s, and that's 1,500 kg/h. It's the mass balance of [19.3](#ftm-flux-lines), and the grid keeps it by itself.

(ftm-boxes-near)=
## Near the leak

(ftm-boxes-step-3)=
### Step 3: The grid looks terrible

Now we look at the plume. To be fair, we don't compare it with a real one yet. We compare it with the exact answer for *the same* wind and the same mixing. With one $K$ everywhere, that's a bell with the width $\sigma = \sqrt{2 K x / U}$. So whatever differs now is the grid's fault.

::::{figure}
:label: fig-ftm-boxes-blob

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "blob",
  "alt": "The plume from above on boxes of 100 metres, 3.3 kilometres long. With plumax's own choice it is a wide, pale band that starts upwind of the leak, 204 metres wide at 500 metres, where the same mixing without boxes makes it 54 metres"
}
:::

The same leak on four grids.
::::

The first picture is a disaster. 500 m from the leak the plume is 204 m wide and should be 54 m. It even starts upwind of the leak.

The usual story goes: a valve is as large as your hand and a box is as large as a football field, so the gas starts its life spread over the field. That's true, but it isn't what we see here. **The plume is four times wider than it has to be because of how the leak is put in.** plumax doesn't put it into one box. It makes a ball of gas with a radius (σ) of two boxes, so that the numbers stay smooth. And the ball is as tall as it is wide: 200 m up, when the boxes are only 25 m high.

Press the second button. Same boxes, same wind, same mixing, but all the gas starts in the one box where the leak is.

::::{figure}
:label: fig-ftm-boxes-near

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "near",
  "alt": "The gas in the lowest box over the formula, against the distance from 100 metres to 3 kilometres. With the leak in one box, boxes of 25 metres are within 5 percent everywhere, boxes of 50 metres have 82 percent at 100 metres and are within 10 percent from 200 metres on, and boxes of 100 metres have 64 percent at 200 metres. With plumax's own choice it is 18, 5 and 2 percent at 200 metres"
}
:::

How much of the gas the ground gets. Dashed is a ball two boxes in radius, a full line is one box.
::::

| Gas on the ground, over the formula | at 200 m | 500 m | 1 km |
|---|---|---|---|
| boxes of 100 m, a ball | 0.02 | 0.04 | 0.08 |
| boxes of 100 m, one box | 0.64 | 0.94 | 1.10 |
| boxes of 50 m, a ball | 0.05 | 0.12 | 0.21 |
| boxes of 50 m, one box | 1.02 | 1.10 | 1.05 |
| boxes of 25 m, a ball | 0.18 | 0.34 | 0.50 |
| boxes of 25 m, one box | 1.04 | 1.01 | 1.00 |

Boxes of 100 m with the leak in one box beat boxes of 25 m with a ball, and at 1/40 of the boxes. So before you pay for a finer grid, look at `source_radius`. About a quarter of a box's *shortest* side keeps nearly all the gas in one box, if the leak is in its middle. The shortest side matters, because the ball is round and boxes are flat. Ours are four times as wide as high. We got this wrong at first: a quarter of the long side put 40 % of the gas into the boxes above, and the ground at 200 m had a third less.

Why would anyone use a ball, then? Because a single full box is the hardest thing you can give a scheme. A poor one answers with ripples and gas below zero. The one in plumax doesn't: we saw no box below zero by more than rounding.

What's left of the error is the honest part. 200 m from the leak the plume is 34 m wide, and a box of 100 m can't hold a plume of 34 m. **Trust the grid from where the plume is about as wide as a box.** Nearer than that, use the plume's formula or puffs.

(ftm-boxes-step-4)=
### Step 4: The mixing is wrong too

Now compare with the weather. We chose $K$ so that the plume has Briggs' width at 1 km. How about elsewhere?

::::{figure}
:label: fig-ftm-boxes-growing

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The width of the plume against the distance up to 3 kilometres. Briggs' curve for cloudy days gives 16 metres at 200 metres and 209 at 3 kilometres. One mixing everywhere gives 34 and 132 metres. The grid with a mixing that grows away from the leak lies on Briggs' curve"
}
:::

The width with one mixing, and with a mixing that grows.
::::

With one $K$ the width grows like $\sqrt{x}$. Real plumes grow almost like $x$. So the plume is 34 m wide at 200 m where Briggs says 16, and 132 m at 3 km where he says 209. **Finer boxes don't help: this isn't a mistake of the grid but of the physics that we gave it.**

We can force it. If $K$ grows away from the leak as $K(x) = \tfrac{1}{2}\, U\, \mathrm{d}\sigma^2/\mathrm{d}x$, the grid gives Briggs' widths to within a metre.

But think about what we've done. A mixing that depends on the distance from *our* leak isn't a property of the air. Put a second leak 1.5 km downwind of the first. Its plume starts in air that we've told to mix like a 1.5 km old plume. 500 m further it's 94 m wide, and it should be 39 m.

You've met this at sea. The patch of dye in [3.1](#ftm-plume-formula-step-4) feels larger and larger eddies as it grows. So the mixing belongs to the patch, and not to the water. A grid can't know how old the gas in a box is. There are three ways out: accept it and describe the mixing by height and weather ([6.2](#ftm-closures)), follow particles that remember ([5.1](#ftm-eddy-memory)), or make the boxes so small that the eddies themselves are on the grid ([6.3](#ftm-large-eddies)).

(ftm-boxes-wind)=
## What the grid is for

(ftm-boxes-step-5)=
### Step 5: Two winds that meet

So far the grid has worked hard for what one formula gives us for free. Here's its reward. The station stands 1 km from a line where two winds meet: 3 m/s from the west, and 2 m/s from the east. It happens on many afternoons near a coast. The air can't go on, so it goes up, and at 500 m it turns back.

::::{figure}
:label: fig-ftm-boxes-front

:::{anywidget} figures/boxes.mjs
:css: figures/start.css

{
  "figure": "front",
  "alt": "The gas from the side, 4 kilometres wide and 1 kilometre high. It leaves the station along the ground to the east, rises in a wall where the two winds meet, and flows back to both sides above 500 metres. Behind the line there is next to no gas on the ground"
}
:::

The gas from the side. Move the time.
::::

On the ground 500 m downwind, the grid has 23 ppm and the plume's formula says 20. All is well. And then the plume ends. Behind the line there's next to nothing on the ground, where the formula still promises 6.5 ppm. All the gas has gone up, and it flows back over the heads of the people at the station.

If you work with drifters, you know this line: it's where foam and seaweed gather. Foam floats and has to stay. Gas doesn't float, so it goes where the air goes.

And note what it does to a satellite that looks straight down. It sees the thickest gas 1 km *downwind* of the leak, in a line across the wind.

(ftm-boxes-step-6)=
### Step 6: First test the wind

There's a test that every grid model should pass before you look at a plume. Fill all boxes evenly, with no leak, and let the wind blow. Air that's evenly mixed has to stay evenly mixed.

Ours didn't. After ten minutes the fullest box on the ground held 1.8 times what it began with (and 2.5 times with boxes twice as high). Gas came out of nowhere, exactly where the winds meet.

The reason was a hole in the floor. plumax keeps the upward wind in the middle of each box, and takes the mean of two boxes for the wall between them. At the ground there's no box below, so it takes the lowest one. In our front the air rises already in the lowest box. So on paper it came through the ground, and brought gas along. The cure takes one line: tell the grid that the wind at the floor is zero (the last part of the code below). Then the fullest box holds 1.00 after ten minutes.

**If you give plumax a level wind, this doesn't touch you. If your wind goes up or down, run the test.**

(ftm-boxes-step-7)=
### Step 7: What it costs

Halve the side of the boxes. There are eight times as many of them, and the step must be half as long, so it's 16 times the work. In practice a small grid has fixed costs:

| Boxes | How many | Seconds for 25 minutes of wind |
|---|---|---|
| 100 m | 4,752 | 1.9 |
| 50 m | 38,016 | 2.5 |
| 25 m (10 m high) | 190,080 | 7.9 |

(On a machine with four cores and no graphics card.)

That's why the trick of Step 3 is worth so much. Another halving would cost you ten times the time or more. Putting the leak into one box costs nothing.

(ftm-boxes-code)=
## The code

Both lessons of this page: the leak in one box, and the test with even air.

:::{dropdown} A plume on a grid, and two winds that meet
```python
import jax.numpy as jnp
import numpy as np
from plumax.les_fvm import (
    make_grid, simulate_eulerian_dispersion, wind_field_from_callable,
)

LEAK, WIND = 1500 / 3600, 3.0                  # kg/s, m/s
K = (8.7, 2.2)                                 # m2/s, across the wind and upwards
FLAT, TALL = 50.0, 12.5                        # m: the sides of a box


def station(radius):
    gas = simulate_eulerian_dispersion(
        domain_x=(-325, 2975, 66), domain_y=(-625, 575, 24), domain_z=(0, 300, 24),
        t_start=0, t_end=1200, save_interval=600,
        emission_rate=LEAK, source_location=(0, 0, TALL / 2), source_radius=radius,
        uniform_wind=(WIND, 0, 0), eddy_diffusivity=K,
    )
    return gas.concentration[-1, 0].sel(y=0, method="nearest")  # lowest boxes, on the axis


x = np.array([200.0, 500.0, 1000.0])
wide, tall = (np.sqrt(2 * k * x / WIND) for k in K)
says = LEAK / (np.pi * WIND * wide * tall) * np.exp(-0.5 * (TALL / 2 / tall) ** 2)
for words, radius in {"a ball of two boxes": 100.0, "the leak in one box": 3.0, "plumax's choice now": None}.items():
    print(f"{words:20s}", np.round(station(radius).interp(x=x).values / says, 2), "of the formula")

# the test with even air: no leak, every box as full as the next, two winds that meet
DX, DZ, H = 50.0, 50.0, 1000.0
ground = lambda e: 0.5 - 2.5 * jnp.tanh(e / 500)


def meet(t, e, n, z):
    rise = -(ground(e + DX / 2) - ground(e - DX / 2)) / DX * H
    return ground(e) * (1 - 2 * z / H), 0 * e, rise * (z / H * (1 - z / H) + (DZ / H) ** 2 / 4)


box = dict(domain_x=(-2000, 2000, 80), domain_y=(0, 400, 8), domain_z=(0, H, 20))
wind = wind_field_from_callable(make_grid(**box), meet)


def floored(t):                                # no wind through the floor or the lid
    u, v, w = wind(t)
    return u, v, w.at[0].set(-w[1]).at[-1].set(-w[-2])


# plumax closes the floor by itself now, but not the lid: there the air still leaves
for words, field in {"as it is": wind, "and with a lid": floored}.items():
    air = simulate_eulerian_dispersion(
        **box, t_start=0, t_end=600, save_interval=600, emission_rate=0.0,
        source_location=(0, 200, 25), wind_field=field, eddy_diffusivity=(10, 10),
        bc_x=("outflow", "outflow"), initial_concentration=jnp.ones((20, 8, 80)),
    ).concentration[-1]
    print(f"{words:20s} the fullest box has {float(air.max()):.2f}, the emptiest {float(air.min()):.2f}")
```
:::

The maths of the grid is in [the derivation](../theory/les_fvm/00_eulerian_dispersion_derivation.md).

(ftm-boxes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the plume is wider than a box | you look near the leak | a plume that's too wide and too thin | the leak in one box, and the formula or puffs nearby |
| one $K$ for all gas | the plume is much younger or older than where you set it | too wide near the leak, too narrow far away | [6.2](#ftm-closures), [chapter 5](#ftm-ch5) |
| steps shorter than a box | the wind gets up | gas below zero, then nonsense | a step that follows the wind (plumax does it by itself) |
| no wind through the floor | the air rises or sinks near the ground | boxes that fill by themselves | the test with even air |
| the map is large enough | gas comes back, or leaves to the side | a budget with a hole | a larger map, and look at all its walls |
| a smooth plume | you compare with one picture | no ribbons, no gaps | [6.3](#ftm-large-eddies) |

If you remember one thing: **a grid keeps every kilogram, in any wind. It can't see inside a box, so give it the leak in one box, trust it from where the plume is as wide as a box, and test it with even air.**

Next: what goes on inside a box, and three recipes for it. That's [6.2](#ftm-closures).

(ftm-boxes-words)=
## Words and symbols

:::{dropdown} Words

- **Box**, also cell: a piece of the sky with one number for the gas in it.
- **$\Delta$**: the side of a box, in m.
- **$s$**: the part of a box that the wind sweeps in one step, also the Courant number.
- **$C$**: the gas in a box, in kg m⁻³.
- **$\mathbf{u}$**: the wind, in m s⁻¹, with one part for each direction.
- **$\mathbf{K}$**: how fast small eddies mix, in m² s⁻¹: across and along the wind, and upwards.
- **$S$**: the leak, in kg m⁻³ s⁻¹.
- **$\sigma$**: the width of the plume, in m: the scatter of the gas around its middle.
- **Numerical diffusion**: mixing that the grid adds by itself.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-large-eddies/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-large-eddies).
