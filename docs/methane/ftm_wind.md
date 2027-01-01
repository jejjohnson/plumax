---
title: "18.6 · Does it follow the wind?"
subtitle: "Follow the methane · is it real?"
short_title: "18.6 Does it follow the wind?"
description: "A plume starts at a point and goes where the wind goes. A weather model knows the wind, and the satellite map doesn't know the weather model. So for once we have a test that's independent of the filter."
label: "ftm-wind"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "wind direction", "ECMWF IFS", "advection cone", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
  IFS: the weather model of ECMWF
---

+++ {"part": "abstract"}

Every test so far looked at the same light as the filter. The wind is different: it comes from a weather model that never saw our picture. We compare 25 published plumes in Syria, Pakistan and Siberia with the wind above them. 19 of them point within 30° of it. A candidate has no known source, so we compare its long axis. In Syria that lies within 30° of the wind for eight of nine published outlines. But the filter sees only pieces of them, and of these it's 19 of 37, against 8 of 29 false finds. So the test drops two thirds of what's false, and half of what's real. We also try it on two clouds that nobody published.

+++

(ftm-wind-problem)=
## The problem

The filter, the shape of the absorption and the shape of the mask all come from one picture. If something odd in that picture fools one test, it may fool the next. What we'd like is a second witness who wasn't in the room.

If you've ever followed the smoke of ships in a satellite image, you know the witness. All tracks bend the same way, because the same wind blows over all of them. One that runs across the others is something else, like a coastline or a crack in the ice.

**Does the candidate lie where the wind would have carried gas?**

### Running example: three scenes with a known wind

With each published plume, Planet gives the wind there, from the IFS model of ECMWF: direction, speed, and how much the direction varies. We use the scenes with five plumes or more: 12 in Syria, 5 in Pakistan and 8 in Siberia. Off Brazil the direction varies by 20 to 60°, so there's nothing to compare with.

The numbers differ a lot. In Siberia it blows at 6 m/s, in Syria at 2, and in Pakistan at 0.8. At 0.8 m/s we don't expect much from a wind direction.

(ftm-wind-idea)=
## The idea

**ELI5: the crumbs.** Somebody walked through the kitchen with a biscuit. If you know where they started and which way they went, you know where to look for crumbs. Crumbs *behind* them belong to someone else.

:::{prf:algorithm} The cone
:label: ftm-wind-alg

**Input:** a source $\mathbf{s}_0$, a wind $\mathbf{u}$, a half angle $\theta$ and a reach $L$.

1. For each pixel, take the vector $\mathbf{d}$ from the source to the pixel, in metres on the ground.
2. Keep the pixel if $|\mathbf{d}| \le L$ and if the angle between $\mathbf{d}$ and $\mathbf{u}$ is at most $\theta$.
:::

In `plumax.geo` that's `WindAdvectionCone`. Two traps before you use it:

- **Weather people say where the wind comes *from*.** A wind of 297° comes from the north-west, and the gas goes to 117°.
- **The rows of a raw satellite picture don't run north to south.** In the desert scene one row is 39 m to the south and 8 m to the west. If you skip this step, you're 12° off before you start. In Siberia it's 22°.

(ftm-wind-one-plume)=
## One plume, one cone

::::{figure}
:label: fig-ftm-wind-cone

:::{anywidget} figures/wind.mjs
:css: figures/start.css

{
  "figure": "cone",
  "alt": "The filter's map around plume D, B or J, with the published outline, the source and a blue cone along the wind. For plume D a cone of 30 degrees to each side holds 75 percent of the outline"
}
:::

Choose a plume, and how wide the cone is.
::::

Plume D sits in its cone as if it were painted. Plume B bends away at first. Plume J starts next to another one, K, and they share an outline, so the cone of J misses K's gas.

How wide should the cone be? With 30° to each side, half of the Syrian plumes have at least 66 % of their outline inside. A cone of 30° holds a sixth of the circle. So by chance it would be 17 %.

(ftm-wind-compass)=
## All of them

For each plume we take the part of the outline within 1.5 km of the source, find the centre of its gas, and see which way that is:

::::{figure}
:label: fig-ftm-wind-compass

:::{anywidget} figures/wind.mjs
:css: figures/start.css

{
  "figure": "compass",
  "alt": "A dial with 25 plumes, where up is along the wind. Nineteen point within 30 degrees of the wind. The others are at 32, 36, 45, 47, 64 and 80 degrees to either side"
}
:::

Up is where the model's wind goes. Tap a line.
::::

19 of 25 lie within 30°. By chance, one in six would. Of the six others, three share an outline with a second source, and two are the smallest ones of Syria. The farthest off, 80°, is plume F in Pakistan. It shares its outline with plume B, and B is only 2° off. The three other plumes there follow the wind too, though it hardly blows.

Is that impressive? For a weather model with boxes of 9 km, and plumes of 1 km, we think so. But there's a catch. Analysts may see the wind when they draw plumes, and a plume that ran *against* it might not have been published. So the real scatter is probably larger.

(ftm-wind-axis)=
## Candidates without a source

A candidate doesn't come with a source. Nobody tells you which end is the start. But you can still measure its **long axis** and compare that with the wind. Now there's only half a circle, and chance gives $\theta / 90°$.

::::{figure}
:label: fig-ftm-wind-axis

:::{anywidget} figures/wind.mjs
:css: figures/start.css

{
  "figure": "axis",
  "alt": "The share of published outlines, of the pieces that the filter sees, and of false finds whose long axis is within an angle of the wind, for three scenes. In Syria the outlines rise steeply, the pieces lie between them and the line of chance, and the false finds follow that line. In Siberia the false finds rise early too"
}
:::

If the purple line follows the dashed one, false finds don't care about the wind.
::::

**Syria** looks like the textbook case at first. The 12 plumes share nine outlines, and eight of them are within 30°. Of the false finds it's 8 of 29, where chance says 10.

But a filter doesn't give you outlines. It gives you pieces, and the axis of a small piece is mostly luck. Of 37 pieces, 19 are within 30°. So on what we'd really test, a limit of 30° drops two thirds of the false finds *and half of the real pieces*. It's a hint to add to others, not a test on its own.

In **Pakistan** it's 7 of 17 pieces and 2 of 10 false finds.

**Siberia** has a surprise. 14 of 26 pieces are within 30°, much as in Syria. But 10 of 29 false finds lie within *15°* of the wind, and chance says 5. Within 30° it's 12, where chance says 10. That may just be luck. Or something on the ground is lined up with the wind. It's February, the ground is snow, and wind makes ridges in snow. Some may also be real gas that nobody published. We can't tell these apart here.

Still, keep the question in mind. Snow, dunes and waves are all made by wind, and there a false find can point along it for its own reasons.

(ftm-wind-clouds)=
## Two clouds without a source

In [16.2](#ftm-unet) a network was very sure of two faint clouds in Syria that aren't in the published list, one of 1,031 pixels and one of 816. We left that open. Now we can ask if they lie downwind of somebody.

::::{figure}
:label: fig-ftm-wind-clouds

:::{anywidget} figures/wind.mjs
:css: figures/start.css

{
  "figure": "clouds",
  "alt": "For each of two clouds, the distance and the angle to each of the twelve published sources. The larger cloud lies 2.6 km from source B, 11 degrees off the wind"
}
:::

The shaded band is within 20° of the wind.
::::

The larger one is 2.6 km from source B, and 11° off its wind. At 2.1 m/s, gas from B needs 21 minutes to get there. So it could be gas that left B earlier, in one puff. The sources C and L are in the band as well. The smaller cloud has four sources in its band, B, C, D and L, but the nearest is 6.4 km away.

Is that proof? No. The published sources in this scene lie more or less in a row along the wind, so many places are downwind of something. It fits, and that's all. In [18.10](#ftm-whole) we look at the clouds again with all the tests.

(ftm-wind-code)=
## The code

The block draws a cone with `WindAdvectionCone`, and shows what happens if you mix up "from" and "to".

:::{dropdown} A cone, and the classic mistake
```python
import numpy as np
from affine import Affine
from geoarray import GeoArray
from plumax.geo import WindAdvectionCone

size = 40.0                                                     # m, one pixel
place = Affine(size, 0, 500_000, 0, -size, 4_000_000)           # north is up
grid = GeoArray(np.zeros((81, 81), "float32"), place, dims=("y", "x"), crs="EPSG:32637")
source = place * (40.5, 40.5)                                   # the middle pixel

comes_from, speed = 297.0, 2.1                                  # as a weather service says it
angle = np.deg2rad(comes_from + 180)                            # where it goes
u, v = speed * np.sin(angle), speed * np.cos(angle)             # to the east, to the north

rows, columns = np.mgrid[:81, :81] - 40
along = (columns * np.sin(angle) - rows * np.cos(angle))        # a plume along the wind
across = (columns * np.cos(angle) + rows * np.sin(angle))
plume = (along > 0) & (along < 30) & (abs(across) < 1 + along / 8)


def inside(u, v, half):
    """The share of the plume in a cone."""
    op = WindAdvectionCone(source=source, wind_u=u, wind_v=v, half_angle_deg=half, max_distance=1500.0)
    cone = np.asarray(op(grid)).squeeze() > 0
    return (cone & plume).sum() / plume.sum()


print(f"toward {np.rad2deg(angle) % 360:.0f} degrees: u {u:.1f}, v {v:.1f} m/s")
for half in (10, 30, 60):
    print(f"half angle {half}: {inside(u, v, half):.0%} inside, "
          f"with from and to mixed up {inside(-u, -v, half):.0%}")
```
:::

(ftm-wind-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the model's wind is the wind at the plume | valleys, coasts, a box of 9 km | all plumes are off by the same angle | compare the plumes with each other |
| there is a wind | under 1 m/s | plumes in all directions | don't use the test |
| the ground doesn't know the wind | snow, dunes, waves | false finds line up with the wind | count them first, as above |
| one source per candidate | an oil field | a bent outline, or a cone that misses half | split the outline by source |
| north is up | a raw picture from orbit | everything is off by 10 to 20° | turn the axes, or map the picture first |

If you remember one thing: **a test is worth more if its data come from somewhere else.** The wind test isn't sharp, but the weather model doesn't know our picture.

Next, in [18.7](#ftm-area), we go back to the map and ask how much of a candidate is left if we raise the line.

(ftm-wind-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}_0$ | the source | $\mathbb{R}^2$ | m |
| $\mathbf{d}$ | from the source to a pixel | $\mathbb{R}^2$ | m |
| $\mathbf{u}$ | the wind, east and north | $\mathbb{R}^2$ | m/s |
| $\theta$ | the half angle of the cone | $\mathbb{R}$ | ° |
| $L$ | the reach of the cone | $\mathbb{R}$ | m |

:::

:::{dropdown} Words

- **Downwind**: where the wind goes to. The wind direction in a weather report is the opposite one.
- **Half angle**: how far the cone opens to *each* side.
- **Long axis**: the direction in which a candidate's pixels spread most, weighted by what they read.
:::

`WindAdvectionCone` is in `plumax.geo`. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their winds (ECMWF's IFS) are by Carbon Mapper and come with Planet's scenes.
