---
title: "3.5 · Several sources, lines and areas"
subtitle: "Follow the methane · the gas in the wind"
short_title: "3.5 Lines and areas"
description: "A landfill isn't a pipe. Plumes simply add up, so lines and fields are sums of points. We work out when a field can pass for a point, how many points a sum needs, and what a satellite makes of it, with 930 real plumes over landfills."
label: "ftm-many-sources"
date: "2027-01-02"
keywords: ["methane", "area source", "line source", "superposition", "landfill", "Gauss-Legendre", "moving source", "GHGSat"]
---

+++ {"part": "abstract"}

Methane from a landfill comes out of a whole hill, and the formula of 3.1 wants a point. Since gases don't get in each other's way, plumes add up, and any shape is a sum of points. For a line across the wind the sum has a closed form with two error functions. If you treat a field of 500 m as a point and stand 1 km away on a cloudy day, you read 39 % of the leak. To be within 10 % you must be 10 field sizes away, and 23 on a clear, cold night. A satellite is hurt much less. With a rate from the area of the picture, a field of 500 m reads 86 to 89 % of its leak, if the leak is large enough to be seen well. In 930 real pictures of landfills with one source, the middle plume is already 96 m wide where it starts. And of all 1,083 pictures, one in seven has more than one source.

+++

(ftm-many-sources-problem)=
## The problem

So far the gas came out of one point: a pipe, a stack, a burst pipeline. But a lot of methane has no address. It seeps through the cover of a landfill, from a lagoon of manure, from a rice field. And even in an oil field there may be three leaks on one pad.

In the ocean you'd compare an outfall with a seep field. Dye from the outfall gives you a clean thread. Gas from a seep field comes up over a kilometre of sea floor, and from a ship you can't say where it began.

There's no function for this in plumax yet. But we don't need one. The formula of [3.1](#ftm-plume-formula) is enough, if we use it more than once.

**When can I treat a field as a point, and what do I do when I can't?**

### Running example: a landfill

A square landfill, 500 m on each side, leaks 1,000 kg/h through its cover. The wind is 3 m/s. For the real thing we use the plumes that GHGSat's satellites saw over 151 landfills and dumps, in the open data of [3.4](#ftm-wavy-axis) [@dogniaux2025].

(ftm-many-sources-idea)=
## The idea

**ELI5: a choir.** One singer, and you can point at them. Put fifty singers in a row. Close by, you hear the left end and the right end. From the far side of the square it's one sound from one place. Nobody sings differently because of the others: you just hear the sum. How far away you must stand to hear "one" depends on how long the row is, and on how much the sound spreads on the way.

:::{prf:algorithm} The gas from any shape
:label: ftm-many-sources-alg

**Input:** the shape and its leak $Q$, the wind, a letter, your place.

1. How many sizes of the field are you away? Use the curves of [Step 4](#ftm-many-sources-step-4): if a point will do, take a point.
2. Is it a line across the wind, or a field that you can cut into such lines? Use the closed form ([Step 2](#ftm-many-sources-step-2)).
3. Otherwise lay points over the shape, closer together than one width $\sigma_y$ at your distance, and add up their plumes ([Step 3](#ftm-many-sources-step-3)).
4. Does the source move? Put the wind in that blows *over the source* ([Step 6](#ftm-many-sources-step-6)).
:::

(ftm-many-sources-sums)=
## Sums of plumes

(ftm-many-sources-step-1)=
### Step 1: Plumes add up

The equation for a tracer is linear in the gas. Twice the leak, twice the gas. Two leaks, the sum of both. So

$$
c(x, y, z) = \sum_i Q_i \, g_i(x, y, z)
$$

where $g_i$ is the plume of 1 kg/s from place $i$. It works for methane since one molecule doesn't care about the others.

::::{figure}
:label: fig-ftm-many-sources-sum

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "sum",
  "alt": "Gas across the wind from two leaks 400 metres apart. One kilometre downwind the two bells are 76 metres wide and there are two clear peaks"
}
:::

Two equal leaks side by side, with letter D. Go downwind until they melt.
::::

The two leaks are 400 m apart, and at 1 km you see two peaks. At 3 km you see one. Two equal bells melt into one peak when they're closer than $2\sigma$, just like two stars in a small telescope. And once they've melted, it gets very hard to say how much came from the left one. The sum is still fine. That's the trouble with two leaks on a pad in [20.4](#ftm-two-leaks).

(ftm-many-sources-step-2)=
### Step 2: A line across the wind

Now put many small leaks next to each other on a line of length $S$ across the wind. The sum becomes an integral over bells, and that's an error function at each end:

$$
\begin{aligned}
&\frac{1}{S}\int_{-S/2}^{S/2} \frac{e^{-(y - s)^2/2\sigma_y^2}}{\sqrt{2\pi}\,\sigma_y} \, ds \\
&\;= \frac{1}{2S}\Big[\text{erf}\Big(\frac{y + S/2}{\sqrt{2}\,\sigma_y}\Big) - \text{erf}\Big(\frac{y - S/2}{\sqrt{2}\,\sigma_y}\Big)\Big]
\end{aligned}
$$

Close to the line it's a box with soft edges. Far away it's the bell of a point. The upward part of the formula doesn't change, with its mirrors and all.

Here's a shortcut for later. The scatter of a box of length $S$ is $S/\sqrt{12}$, and scatters add up like in [3.4](#ftm-wavy-axis-step-2). So the plume of a line is $(\sigma_y^2 + S^2/12)^{1/2}$ wide.

(ftm-many-sources-step-3)=
### Step 3: How many points?

For a shape without a closed form you lay points over it. How many?

::::{figure}
:label: fig-ftm-many-sources-strip

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "strip",
  "alt": "Gas 300 metres downwind of a line of 500 metres, and the sum of six points on it. The sum has six spikes that are up to 45 percent off the line, which is flat on top"
}
:::

A line of 500 m and the same gas from points. The second button shows the error for each number of points.
::::

With 6 points and 300 m downwind, you get a comb. The points are 83 m apart, and each plume is only 24 m wide. With 24 points they're closer than one width, and the error is 0.8 %. At 3 km the plumes are 210 m wide, and 6 points already do it to 0.4 %.

So the rule is: **put the points closer together than one width $\sigma_y$ of the plume where you look.** It's the sampling rule that you know from altimeter tracks and mooring arrays, where the spacing must beat the scale of the eddy.

Gauss's points are the smart version: uneven places with uneven weights. Once you're past that rule they win by a lot. At 300 m, 24 of them are 0.01 % off instead of 0.8 %. Before that they're no better than equal ones.

(ftm-many-sources-field)=
## A whole field

(ftm-many-sources-step-4)=
### Step 4: When will a point do?

A square is a stack of lines, one behind the other. Each has its own distance to you, so its own $\sigma_y$ and $\sigma_z$. We take the closed form across the wind and 64 of Gauss's points along it.

Now the mistake that everybody makes at some time: you stand downwind, measure the gas, and work out the leak as if it all came from the middle of the field. How much of the leak do you find?

::::{figure}
:label: fig-ftm-many-sources-far

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "far",
  "alt": "The leak that you read if you take a field of 500 metres for a point, against the distance in field sizes, for three letters. At two field sizes it is about 72 percent on a sunny day, 40 percent on a cloudy one and 20 on a cold night. All rise to 100 percent far away"
}
:::

A nose in the middle of the plume, and a field that it takes for a point.
::::

On a cloudy day, 1 km from the middle of the field, you'd read 39 % of the leak. The real gas is spread over 500 m, and you expect it all in a plume of 76 m.

How far must you go for 10 %?

| Field of 500 m | In field sizes | In metres |
|---|---|---|
| sunny, light wind (B) | 4 | 2,100 |
| windy or cloudy (D) | 10 | 4,900 |
| clear, cold night (F) | 23 | 11,000 |

Stiller air needs more distance, since the plume must outgrow the field, and it opens slowly. And there's a catch. Over 11 km the wind turns, the land changes and other sources join in, and the curves were only tested to 800 m. So for a landfill there's often no good place for the point formula. Use the sum.

(This is a comparison of two formulas, with the curves of [3.2](#ftm-ground-and-lid). It says what the *shape* does, and nothing about how good the formula is.)

(ftm-many-sources-step-5)=
### Step 5: What does a satellite see?

A picture doesn't care where under it the gas came from. So does the shape matter at all? Let's look at real ones first. For 930 pictures a person pinned exactly one source on the landfill. We measure how wide the gas is, step by step downwind of that pin.

::::{figure}
:label: fig-ftm-many-sources-real

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "The width of 433 plumes over landfills against the distance from the pinned source. The middle plume is about 130 metres wide at the pin and 200 metres at 1.5 kilometres. 8 of 10 are between 60 and 290 metres wide at the pin"
}
:::

How wide plumes over landfills are, from 300 m upwind of the pin to 1.5 km downwind. Only plumes that we can follow all the way.
::::

A plume from a pipe would start with a width of zero. Here the middle one of all 930 has 96 m at the pin, which is three to four pixels. To see how they open we need the same plumes at every distance. Otherwise the small ones drop out on the way, and the rest looks as if it grew. That leaves 433, and they're larger from the start, with about 130 m. If we fit a source with a width and a plume that opens, the source has a scatter of 157 m. As a box that's 540 m from end to end.

Careful: that's an upper end, and for the larger plumes. The wind also smears gas while it drifts, the pin may be off, and a camera with pixels of 27 m and some blur makes everything a bit wider. But it's the size of a landfill.

And 153 of the 1,083 pictures, one in seven, have two or three pins. In half of them the two sources are less than 410 m apart. With the rule of Step 1 and letter D they'd melt into one peak within about 3 km.

What does it do to the rate? [Chapter 19](#ftm-ch19) gets a rate from a picture with $Q = U_\text{eff} \cdot M / L$: the mass of the gas in the mask, over a length, times a wind that was learned on plumes from points. For $L$ people take the root of the mask's area. GHGSat's own rates work like that.

::::{figure}
:label: fig-ftm-many-sources-camera

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "camera",
  "alt": "The rate from a picture over the real rate, against the leak, for square fields of 100, 300, 500 and 1,000 metres. A field of 100 metres is read as about 99 percent from 2,000 kilograms an hour on, one of 500 metres as 86 to 89 percent and one of 1,000 metres as 68 to 76 percent"
}
:::

Our calculation: smooth plumes, 3 m/s, letter D, and a camera that needs 200 ppm·m in a pixel. The wind is learned so that points come out right.
::::

For a field of 500 m the rate is 86 to 89 % of the leak, from 2,000 kg/h up. The mask of a field is wide, so $L$ is too long for its gas. That's a small error next to the wind. But it always goes the same way, and a mean over a thousand landfills won't remove it.

At the left end it gets worse. With 1,000 kg/h from 500 m the gas is so thin that much of it stays below what the camera needs, and we find 70 %. With 500 kg/h there's nothing in the picture at all. The same leak from a pipe would have shown. So **area sources are harder to see than points, and a list of detections holds too few of them.**

(ftm-many-sources-move)=
## A source that moves

(ftm-many-sources-step-6)=
### Step 6: Ships, trucks and the wind on deck

An LNG carrier burns gas, and some methane slips through its engines. It does 10 m/s, in a wind of 6. Where does its plume go?

Stand on deck. The ship doesn't move there, and the wind you feel is the real wind minus the ship's speed. In that wind the plume is an ordinary steady plume. So

$$
\begin{aligned}
\vect{u}_\text{deck} &= \vect{u}_\text{wind} - \vect{v}_\text{ship} \\
\text{gas per metre} &= \frac{Q}{|\vect{u}_\text{deck}|}
\end{aligned}
$$

::::{figure}
:label: fig-ftm-many-sources-ship

:::{anywidget} figures/many_sources.mjs
:css: figures/start.css

{
  "figure": "ship",
  "alt": "A ship that sails across the wind, as fast as the wind. Its plume lies at 45 degrees between the wind and the ship's wake, and the wind on deck is 8.5 metres a second"
}
:::

Arrows for the wind and the ship. The plume lies along the wind that you feel on deck.
::::

A ship that crosses the wind as fast as it blows has its plume at 45° to the wind. If you read the wind's direction off that plume, you're 45° wrong. And the plume holds 0.71 times the gas per metre that a ship at anchor would have, so the rate is wrong too if you forget the ship. With the wind from behind at the ship's own speed, the gas just stays over the funnel.

That's the plume in a picture, which takes a second. If you stand on the shore and average for an hour while ships go by, you're back at Step 2: a moving point is a line.

One more trap. The widths grow with the *time* the gas has been in the air. $\sigma_y(x)$ was measured behind a pipe that stood still, so for a ship you should look up the distance that the *air* has gone: time since the gas left, times the real wind.

(ftm-many-sources-code)=
## The code

plumax has the plume of a point. The line, the field and the sum are ours, a few lines each.

:::{dropdown} A landfill as lines, as points, and as one point
```python
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf
from plumax.gauss_plume import get_dispersion_params, plume_concentration
from plumax.gauss_plume.dispersion import calculate_briggs_dispersion

LEAK, WIND, SIZE = 1000 / 3600, 3.0, 500.0           # kg/s, m/s, m
CURVES = get_dispersion_params("D")
PPM = 1e6 / 0.665


def point(x, y, at=(0.0, 0.0), leak=LEAK):
    """Methane [ppm] on the ground, from a point on the ground."""
    return PPM * plume_concentration(x, y, 0.0, *at, 0.0, WIND, 0.0, leak, CURVES)


def line(x, y, size, leak=LEAK):
    """The same from a line across the wind: two error functions."""
    wide, tall = calculate_briggs_dispersion(x, CURVES)
    edge = lambda v: erf(v / (jnp.sqrt(2.0) * wide))
    across = (edge(y + size / 2) - edge(y - size / 2)) / (2 * size)
    return PPM * leak / WIND * across * jnp.sqrt(2 / jnp.pi) / tall


def field(x, y, size, strips=32):
    """A square, cut into lines one behind the other, with Gauss's places and weights."""
    at, weight = np.polynomial.legendre.leggauss(strips)
    return sum(w / 2 * line(x - a * size / 2, y, size) for a, w in zip(at, weight))


for x in (600.0, 1000.0, 3000.0, 10_000.0):
    wide = float(calculate_briggs_dispersion(x - SIZE / 2, CURVES)[0])
    n = int(np.ceil(SIZE / wide)) + 1                # closer together than one width
    places = (np.arange(n) + 0.5) / n * SIZE - SIZE / 2
    dots = sum(point(x, 0.0, (a, b), LEAK / n**2) for a in places for b in places)
    real = field(x, 0.0, SIZE)
    print(f"{x:6.0f} m: field {real:6.2f} ppm, {n:2d} x {n:2d} points {dots:6.2f} ppm,"
          f" read as one point {100 * real / point(x, 0.0):3.0f} % of the leak")
```
:::

(ftm-many-sources-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| every square metre leaks the same | always: cracks, wells, the side that's being filled | a plume that starts at one corner | a map of weights over the points of Step 3 |
| the wind is one for the whole field | a landfill is a hill of 40 m | gas that goes around it | a simulation, [chapter 6](#ftm-ch6) |
| the gas is steady | the pressure falls, and the ground breathes out | more gas before a storm | measure more than once |
| sources don't touch each other | hot plumes side by side | they climb together, higher than alone | rules for merged stacks |
| the field's gas is all in the mask | weak leaks from large fields | a rate that's too low, or no plume | add up many pictures |

If you remember one thing: **plumes add up. From the ground you need ten field sizes of distance or a sum. From above the shape costs you about a tenth, but it hides the weak ones.**

That's the steady plume, with everything that you can do to it. Next comes wind that changes, and gas that leaves in puffs: [chapter 4](#ftm-ch4).

(ftm-many-sources-words)=
## Words and symbols

:::{dropdown} Words

- **$S$**: the length of a line, or the side of a field, in m.
- **$g_i$**: the plume of 1 kg/s from place $i$, in s/m³.
- **Superposition**: gases from several sources simply add up.
- **$\text{erf}$**: the error function, the bell added up from the middle outwards.
- **Gauss's points**: places and weights for an integral (Gauss–Legendre), exact for smooth curves with few points.
- **$Q = U_\text{eff} M / L$**: a rate from a picture: mass of the gas, over a length, times a learned wind. Also IME.
- **Pin**: the place on a picture that a person marked as the source.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-plume/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-plume). The plumes over landfills are from GHGSat, published by [Dogniaux and others](https://zenodo.org/records/16641834) under CC BY-NC-SA 4.0. We show numbers worked out from their pictures, and not the pictures.
