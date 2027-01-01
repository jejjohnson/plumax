---
title: "17.8 · A wind cone and a source as priors"
subtitle: "Follow the methane · draw the plume"
short_title: "17.8 A wind cone"
description: "You know where the well is, and the forecast says where the wind blows. So look only there. At one place, a detector can afford a much lower line than on a whole map: with one false alarm in ten places, it finds half of the leaks of 104 kg/h, where the whole map needs 223."
label: "ftm-wind-cone"
date: "2027-01-01"
keywords: ["methane", "wind", "prior", "source location", "look-elsewhere effect", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

A search over a whole map has to be strict, because the map has thousands of places that can fool you. If you ask about one well, you can be more relaxed. We draw a cone downwind of a known source and keep only what begins at the source. At 1 false alarm in 100 places, half of the leaks of 201 kg/h are found, against 223 for the whole map. At 1 in 10 it's 104. With the best low line it's 187 and 104. What brings that? At 1 in 10, mostly the place: alone, without the wind, it gives 146. At 1 in 100 the place alone gives 240, no better than the whole map, and it's the wind that helps. If the wind is wrong by about 50°, a cone of ±30° is no better than a search of the whole map.

+++

(ftm-wind-cone-problem)=
## The problem

All tutorials of this chapter so far have searched a whole scene, and acted as if nobody knew anything about it. That's not how it is. There are lists of wells, compressor stations and landfills. There's a weather model that says which way the wind blew at 08:19.

A plume has to obey both. It begins at a source, and it goes downwind. So a smudge that lies north of the well, while the wind blows to the south, isn't from that well.

How much is that worth? And what if the forecast is wrong?

### Running example: a compressor station

We ask about one station at a time. We put 120 simulated leaks into the Syrian desert, in 3 m/s, and keep for each its source and the direction in which its gas drifts. And we ask the same question at 3,000 empty places with a made-up wind, to see how often the answer is wrong.

(ftm-wind-cone-idea)=
## The idea

**ELI5: whose footprints?** You find muddy footprints somewhere in a large house. They could be anyone's. But if the trail starts at your dog's basket and goes to the kitchen, you know enough, even if each print is faint.

Two things helped you: where the trail starts, and that it goes where the dog likes to go.

:::{prf:algorithm} Ask one place
:label: ftm-wind-cone-alg

**Input:** a smoothed map, a source, a wind direction, half an angle $\alpha$.

1. Mark the cone downwind of the source ([Step 1](#ftm-wind-cone-step-1)).
2. Inside it, take the pieces above a low line that **begin at the source** ([Step 2](#ftm-wind-cone-step-2)).
3. Is the brightest pixel of these above a high line? Set that line at empty places ([Step 3](#ftm-wind-cone-step-3)).
:::

(ftm-wind-cone-how)=
## Look downwind

(ftm-wind-cone-step-1)=
### Step 1: The cone

:::{important} Which pixels are downwind

Pixel $i$ lies in the cone if both hold:

$$
\begin{aligned}
\mathbf{d}_i \cdot \hat{\mathbf{w}} &\geq \|\mathbf{d}_i\| \cos\alpha \\
\|\mathbf{d}_i\| &\leq R
\end{aligned}
$$ (ftm-wind-cone-eq-cone)

$\mathbf{d}_i$ is the way from the source to the pixel, $\hat{\mathbf{w}}$ points where the wind goes, and $R$ is the reach.
:::

The dot product is how far the pixel lies downwind. If that's most of its distance, the pixel is in the cone. We take $\alpha = 30°$ and $R = 2.4$ km. In plumax it's `WindAdvectionCone`.

One trap: a weather report names the wind by where it comes *from*. A north wind blows south. `WindAdvectionCone` wants the components, $u$ to the east and $v$ to the north, which say where it goes.

(ftm-wind-cone-step-2)=
### Step 2: It has to begin at the source

Most of what lies in the cone isn't plume. So we ask for more: the piece must begin within 3 pixels of the source, and hang together from there.

::::{figure}
:label: fig-ftm-wind-cone-cone

:::{anywidget} figures/wind_cone.mjs
:css: figures/start.css

{
  "figure": "cone",
  "alt": "A piece of desert with a marked source and a pale cone downwind of it. Sliders set the width of the cone, an error of the wind, and the low line. For a leak of 594 kilograms an hour the mask that begins at the source follows the true outline"
}
:::

Turn the wind away from the plume and see what is left. Then widen the cone to 180°, and watch what else gets in.
::::

Now the low line may be low, 0.5 noises here. In [17.3](#ftm-two-thresholds-flood) we had to stay away from the flood. The cone is a dam.

(ftm-wind-cone-step-3)=
### Step 3: How sure is sure enough?

At an empty place something begins as well now and then. We ask at 3,000 of them and write down the brightest pixel of whatever begins there. In one of a hundred it's above 1.42 noises. In one of ten it's above 0.81. These are our two lines.

(ftm-wind-cone-worth)=
## Is it worth it?

::::{figure}
:label: fig-ftm-wind-cone-looks

:::{anywidget} figures/wind_cone.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "The share of leaks found against the size of the leak, for the whole map with ten false pieces, and for one known place with a false alarm at 1 of 100 and at 1 of 10 empty places. At 221 kilograms an hour it is 49, 57 and 92 percent"
}
:::

The dashed line searches 282 km². The others ask about one place.
::::

With one false alarm in a hundred places, it's hardly better than the whole map: half of the leaks of 201 kg/h against 223. With one in ten it's **104**.

Why such a difference between two choices? Because the right line depends on *how many places you ask about*. Physicists call it the **look-elsewhere effect**. Say that you watch 10 stations. Then one false alarm in a hundred means one in ten pictures, and you could afford more. Say that you watch 10,000 wells. Then one in ten is a thousand false alarms a day, and you've gained nothing over the map.

**A prior is worth a lot if the list is short.**

(ftm-wind-cone-width)=
### How wide?

::::{figure}
:label: fig-ftm-wind-cone-width

:::{anywidget} figures/wind_cone.mjs
:css: figures/start.css

{
  "figure": "width",
  "alt": "The leak found half of the time against half the angle of the cone. At one false alarm in 100 places it is 191 kilograms an hour at 10 degrees, 187 at 30, 200 at 60 and 240 at 180. At one in 10 it is 104, 104, 111 and 146"
}
:::

At 180° the cone is a full circle: the source is known and the wind isn't. Each width has the best of four low lines.
::::

The wider the cone, the higher the low line has to be, or odd ground floods in. So here each width gets the best of four low lines, from 0.5 to 1.2. (We chose it on the same leaks, so the numbers are a little rosy.)

A cone of ±10° is no better than one of ±30°. Our plumes wander, and a narrow cone cuts them off. From ±45° on it gets worse, as more desert is let in.

And the wind itself? Look at 180°, where only the place is known. At one in ten it finds half at 146 kg/h, and the wind brings that down to 104. At one in a hundred it's 240 against 187. **So the wind is worth between a fifth and a third.** That's if the low line fits. Keep the 0.5 of the narrow cone on a full circle, and at one in a hundred you need 456 kg/h. Every patch of odd ground that touches the source gets in then.

(ftm-wind-cone-turned)=
## What if the wind is wrong?

Weather models have the direction wrong by 20 or 30° quite often, and in light wind they may have no idea.

::::{figure}
:label: fig-ftm-wind-cone-turned

:::{anywidget} figures/wind_cone.mjs
:css: figures/start.css

{
  "figure": "turned",
  "alt": "The leak found half of the time against the error of the wind, at one false alarm in 100 places. At 0, 30, 45 and 90 degrees the cone of 15 degrees needs 190, 230, 244 and 248 kilograms an hour, the cone of 30 degrees 187, 200, 216 and 233, and the cone of 60 degrees 200, 200, 202 and 264. The whole map is at 223"
}
:::

Above the dashed line you'd be better off with a search of the whole map. Each cone has the low line that is best with the right wind.
::::

- A cone of ±15° has nothing to offer. With the right wind it's as good as one of ±30°, 190 kg/h against 187. At 30° of error it needs 230, more than the whole map.
- A cone of ±30° hardly notices 20°. At 45° of error it still needs only 216, and at 60° it's 231.
- A cone of ±60° costs a little with the right wind, 200. But it stays there up to 45° of error.

So **make the cone at least as wide as the error of your wind**. Too narrow costs more than too wide. You may wonder why it doesn't fall to nothing at 180°. The brightest pixels of a leak are at the source, and we always let the first 3 pixels in. So a strong leak is found even if you look the wrong way.

(ftm-wind-cone-code)=
## The code

:::{dropdown} A cone, and what begins at its tip
```python
import numpy as np
from geoarray import GeoArray
from plumax.geo import WindAdvectionCone
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter, label

rng, touch, size = np.random.default_rng(5), np.ones((3, 3)), 40.0  # metres a pixel
n, source = 101, (50, 30)                                       # row and column
x, y = np.arange(n), np.arange(n)[:, None]
far = np.maximum(x - source[1], 0)
wide = 1.2 + 0.08 * far
plume = np.where(x >= source[1], np.exp(-0.5 * ((y - source[0]) / wide) ** 2) / wide * np.exp(-far / 40), 0)

grid = GeoArray(np.zeros((n, n)), transform=from_origin(0, 0, size, size), crs="EPSG:32637")
cone = np.asarray(WindAdvectionCone(
    source=((source[1] + 0.5) * size, -(source[0] + 0.5) * size),  # east and north, metres
    wind_u=3.0, wind_v=0.0, half_angle_deg=30.0, max_distance=2400.0,
)(grid)).astype(bool)
near = np.hypot(y - source[0], x - source[1]) <= 3


def brightest(size_of_leak):
    """The largest score of what begins at the source, and that of the whole map."""
    m = gaussian_filter(size_of_leak * plume + rng.normal(size=(n, n)), 1.25)
    names, _ = label((m > 0.4) & (cone | near), touch)
    here = np.isin(names, np.setdiff1d(names[near], [0]))
    return (m[here].max() if here.sum() >= 5 else 0.0), m.max()


empty = np.array([brightest(0) for _ in range(400)])
place, whole = np.quantile(empty, 0.95, axis=0)                 # wrong in 1 of 20 pictures
print(f"lines for 1 false alarm in 20: {place:.2f} at the place, {whole:.2f} for the whole map")
for leak in (0.5, 1, 2):
    got = np.array([brightest(leak) for _ in range(200)])
    print(f"leak {leak:3}: found {np.mean(got[:, 0] > place):4.0%} at the place, {np.mean(got[:, 1] > whole):4.0%} on the map")
```
:::

With one false alarm in 20 pictures, the line is at 0.61 noises if we look at the place, and at 1.11 for the whole map. A leak of size 1 is found 63 % of the time at the place, and 8 % on the map.

(ftm-wind-cone-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know the source | pipelines, old wells that nobody listed | leaks that you never look for | search the whole map as well |
| gas goes straight downwind | hills, a sea breeze, hours of old gas | the cone cuts the plume | a cone that is wide, or that bends |
| the source sits on clean ground | a station with metal roofs | something begins at every visit | compare with pictures of other days, [chapter 11](#ftm-ch11) |
| we drew the lines at similar places | empty desert, and stations in a town | too many false alarms | take the empty places near stations |

The third one is serious. Our empty places are random spots in the desert, and a compressor station isn't a random spot.

If you remember one thing: **what you know about a place lets you ask fewer questions, and who asks fewer questions may listen more closely.**

Next, in [17.9](#ftm-network-masks), the chapter goes back to the network, and turns its probabilities into masks.

(ftm-wind-cone-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{d}_i$ | the way from the source to pixel $i$ | $\mathbb{R}^2$ | m |
| $\hat{\mathbf{w}}$ | where the wind goes, of length one | $\mathbb{R}^2$ | — |
| $\alpha$ | half of the cone's angle | $(0°, 180°]$ | degrees |
| $R$ | how far the cone reaches | $\mathbb{R}_{>0}$ | m |

:::

:::{dropdown} Words

- **Prior**: what you know before you look at the map.
- **Look-elsewhere effect**: the more places you look at, the stranger the strangest one is, even if nothing is there.
:::

`WindAdvectionCone` is in `plumax.geo`. The fits use a small copy of it that works on thousands of windows, and we checked that the two differ by one pixel at most.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
