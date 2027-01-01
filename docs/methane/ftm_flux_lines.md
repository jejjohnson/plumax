---
title: "19.3 · Lines across the plume"
subtitle: "Follow the methane · how much?"
short_title: "19.3 Cross-sectional flux"
description: "Put a line across the plume and count what the wind carries over it. One line is off by 76 %, a stretch of 2.2 km by 15 %. The lines also show what a single mass hides: the gas moves slower than the wind near the leak, and faster further out."
label: "ftm-flux-lines"
date: "2027-01-01"
keywords: ["methane", "cross-sectional flux", "transects", "averaging", "wind profile", "wind direction", "Carbon Mapper"]
---

+++ {"part": "abstract"}

What a leak lets out must cross every line behind it. So add up the gas along a line, multiply by the wind, and you have the leak. For our leak of 1,500 kg/h the lines say anything from 250 to 4,040, since the plume comes in clumps. One line scatters by 76 %, and the mean over 2.2 km of plume by 15 %. Lines closer than 200 m mostly repeat each other. And the lines show that near the leak the gas lags behind the wind at 10 m, and further out it runs ahead, so there the plain wind reads 15 % too low. On four published plumes our lines and Carbon Mapper's rates agree within 8 % for three, and within 27 % for the fourth.

+++

(ftm-flux-lines-problem)=
## The problem

[19.2](#ftm-mass-enhancement) turned a whole plume into a single number. If that number is strange, you can't see why. Was it one thick clump? A piece of desert that got into the mask? A gust?

So open the plume up. Instead of weighing it all at once, cut it into slices.

You've seen this done at sea. To measure what a current carries, a ship steams across it, from shelf to shelf, and adds up speed times cross-section. One section is a snapshot with eddies in it. Ten sections downstream of each other tell you about the mean. Nobody would publish the transport of the Gulf Stream from a single crossing.

**How many crossings does a methane plume need?**

### Running example: a leak at a compressor station

The same leak: 1,500 kg/h in a wind of 3 m/s, over the real desert. For statistics we use the 400 simulated plumes of 19.2, and at the end four published ones.

(ftm-flux-lines-idea)=
## The idea

**ELI5: counting at the door.** Last time you had a photo of the whole corridor. Now paint a line on the floor. Count how many people stand on it, and multiply by how fast they walk. That's how many cross it. But people walk in groups! If your line happens to go through a group, you count too many, and between two groups you count nobody. So paint twenty lines and take the mean.

:::{prf:algorithm} The flux through lines
:label: ftm-flux-lines-alg

**Input:** a map of gas, a mask, the place of the leak, and the wind with its direction.

1. Put lines across the wind, from near the leak to the end of the mask.
2. Add up the gas along each line, and multiply by the wind ([Step 1](#ftm-flux-lines-step-1)).
3. Leave out the first few hundred metres ([Step 3](#ftm-flux-lines-step-3)).
4. Take the mean over as long a stretch as you have ([Step 2](#ftm-flux-lines-step-2)).
5. Look at the lines one by one. They should scatter and not drift ([Step 5](#ftm-flux-lines-step-5)).
:::

(ftm-flux-lines-one)=
## One line, many lines

(ftm-flux-lines-step-1)=
### Step 1: One line

Let $x$ be the distance downwind, and $y$ the way across. The extra gas along the line, $\int \Delta X(x, y)\,\mathrm{d}y$, is in kg per m: how much gas there is on each metre of way. Times the speed, it's kg per second:

$$
Q(x) = U \int \Delta X(x, y) \, \mathrm{d}y
$$

::::{figure}
:label: fig-ftm-flux-lines-line

:::{anywidget} figures/flux_lines.mjs
:css: figures/start.css

{
  "figure": "line",
  "alt": "A plume with a line across it, and below the flux through the line against its distance from the leak. The flux jumps between 250 and 4,000 kilograms an hour around the true leak of 1,500, and drops to zero where the mask ends at 3.3 kilometres"
}
:::

Move the line along the plume. Each line is one pixel wide.
::::

At 980 m the line says 1,750 kg/h. At 430 m it says over 4,000, and at 1,400 m less than 500. The leak is 1,500 all the time.

Where does it come from? Not from the camera: the blue curve uses the true gas and jumps just the same. The desert adds about 160 kg/h of noise to a line, and that's little. It's the wind. An eddy that blows against the mean wind makes the gas pile up, and one that blows with it thins it out. The line counts the gas on it, but it multiplies by the *mean* wind.

Take all lines together, from 300 to 2,500 m, and the mean is 1,400 kg/h.

And now compare. In 19.2, the circle of 2.5 km gave 1,400 kg/h too. That's no coincidence, though we left out the first 300 m here. Adding up all lines is adding up all pixels. So **the mean of the lines is mass over length**, if the lines cover the whole mask: it's the same estimate, cut into slices. You don't get a second opinion. You get to see inside the first one.

(ftm-flux-lines-step-2)=
### Step 2: How many lines?

::::{figure}
:label: fig-ftm-flux-lines-average

:::{anywidget} figures/flux_lines.mjs
:css: figures/start.css

{
  "figure": "average",
  "alt": "The typical error of the mean flux against the length of plume that the lines cover. It falls from 76 percent for one line to 39 percent over 800 metres and 15 percent over 2.2 kilometres"
}
:::

400 simulated plumes, with the true gas and no desert. The second button compares two lines.
::::

One line scatters by 76 %. The mean over 400 m of plume scatters by 54 %, over 800 m by 39 %, and over 2.2 km by 15 %. That's around the mean of all plumes. Whether *that* is right is Step 3.

It's the *length* that counts, and not the number of lines. Look at the second view. Two lines 50 m apart have nearly the same error: a correlation of 0.90. At 200 m it's 0.20, and at 300 m it's gone. So twenty lines within 200 m are nearly one line, drawn twenty times. **Never divide by the square root of the number of lines.**

Could you count one independent line every 300 m? That's too careful. It would promise 28 % over 2.2 km, and we find 15 %. Beyond 300 m the correlation is a little below zero. That makes sense: gas that's missing in one place sits in the next clump. So over a long stretch the errors cancel, and faster than independent ones would. There's no simple rule. Take the error bar from simulated plumes.

(ftm-flux-lines-wind)=
## What the lines know about the wind

(ftm-flux-lines-step-3)=
### Step 3: The gas starts slowly

Now average over plumes and not along one. Then the eddies cancel, and what's left is the speed of the gas itself:

::::{figure}
:label: fig-ftm-flux-lines-share

:::{anywidget} figures/flux_lines.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "The flux with the wind at 10 metres over the true leak, against the distance, averaged over 400 plumes. It starts at 1.5 at the leak, falls to 1 at 300 metres and stays between 0.7 and 0.9 from 400 metres on"
}
:::

The flux through a line if you use the wind at 10 m, over the true leak.
::::

Right at the leak, the lines say 1.5 times too much. At 300 m they're right, and from 400 m on they say 0.7 to 0.9 times the truth.

It's the height of the gas. The leak is on the ground, where the wind is slow: friction, as in any boundary layer. The gas first creeps along below 10 m, so it's slower than the wind that we multiply by. Then the eddies lift it. Higher up the wind is faster, and the gas with it. From the ground to the top of the mixed layer, our wind is about 1.25 times the wind at 10 m.

So **no single wind is right for all lines.** Leave out the first 300 m, where the wind at 10 m says too much. Further out it says too little: 0.85 of the leak, on average from 300 m to 2.5 km. Count that in, and the mean over 2.2 km is typically off by 20 % and not 15. And now you also see why the plain wind did so well with the whole plume in 19.2: too much near the leak, too little far out, and the sum is nearly right.

(ftm-flux-lines-step-4)=
### Step 4: Where does the wind come from?

Lines need the *direction* as well, to lie across the plume. The mass of 19.2 didn't care. What if the direction is wrong?

::::{figure}
:label: fig-ftm-flux-lines-turned

:::{anywidget} figures/flux_lines.mjs
:css: figures/start.css

{
  "figure": "turned",
  "alt": "The mean flux over that with the right wind, against the error of the direction. For the lines that meet the plume it is 1.04 at 20 degrees, 1.09 at 30 and 1.36 at 50, with a spread that grows. With the empty lines counted as zero it stays at 1.02"
}
:::

60 strong simulated plumes. We tell the method a wrong direction on purpose.
::::

At 20° it costs 4 %, at 30° 9 %, and at 50° 36 %. A slanted line cuts the plume at an angle, so its way through the gas is longer. For a straight, endless plume that's one over the cosine, the dashed line.

That's if you average only the lines that still meet the plume. Real plumes end, and slanted lines run off them earlier. If you count the empty lines as zero, the two effects cancel, and the error stays at 2 %.

So you have a lot of room, and you need it. In the weather reanalysis ERA5, the wind above this desert came from 305° at 7 o'clock, UTC, and from 281° at 9. That's 24° in two hours, and the satellite passed in between. Better take the direction from the plume itself.

(ftm-flux-lines-published)=
## Real plumes

(ftm-flux-lines-step-5)=
### Step 5: Four published ones

Four of the twelve plumes in the scene have an outline of their own and aren't tiny. We put a line every 50 m across each, with Carbon Mapper's wind and its direction. They're only about 1 km long, so here we do start near the leak:

::::{figure}
:label: fig-ftm-flux-lines-real

:::{anywidget} figures/flux_lines.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "The flux through twenty lines across published plume B. It jumps between 200 and 1,900 kilograms an hour around the published rate of 947"
}
:::

Our lines on our map. The band is Carbon Mapper's rate with the error that they give.
::::

| Plume | Mean of our lines | Carbon Mapper | One line varies by |
|---|---|---|---|
| A | 325 | 446 ± 86 | 72 % |
| B | 976 | 947 ± 170 | 37 % |
| D | 2,940 | 3,190 ± 390 | 47 % |
| G | 552 | 595 ± 78 | 43 % |

All in kg/h, from 50 m to the distance where Carbon Mapper stops counting. Three agree within 8 %, and A is 27 % lower. That's our lines and not the light: mass over length gives 416 for A. Almost a quarter of A's gas lies upwind of the leak or right on it, where no line goes. And if we start at 300 m, as Step 3 says, we get 272, 1,030, 2,730 and 533.

Don't read too much into the agreement either. It's the same light, the same outline and the same wind. If the wind is wrong, both are wrong in the same way.

What's new is the look inside. D runs at about 4,000 kg/h for 600 m and then falls to 1,000. So was there a burst a few minutes ago? Or did the gas behind get so thin that it's under the noise? Our simulated leaks are steady, and their lines look just like that. So you can't tell from one picture. In plume A there's hardly a trend at all, but the first line is almost four times as high as the rest.

(ftm-flux-lines-code)=
## The code

`CrossSectionalFlux` in plumax lays the lines. It wants the place of the leak in metres and the two parts of the wind, to the east and to the north.

:::{dropdown} Lines across a clumpy plume
```python
import numpy as np
from affine import Affine
from geoarray import GeoArray
from plumax.geo import CrossSectionalFlux

SIZE, WIND, RATE = 39.2, 3.0, 1500 / 3600                           # m, m/s, kg/s
rng = np.random.default_rng(3)
step = Affine(SIZE, 0, 0, 0, -SIZE, 0)
on_map = lambda v: GeoArray(v, transform=step, crs="EPSG:32637", fill_value=None, dims=("y", "x"))

# clumps: the gas on each metre of way goes up and down, with a memory of about 150 m
x, y = (np.arange(80) + 0.5) * SIZE, (np.arange(61) - 30)[:, None] * SIZE
alike = np.exp(-0.5 * ((x - x[:, None]) / 150) ** 2) + 1e-6 * np.eye(80)
clumps = np.exp(0.6 * np.linalg.cholesky(alike) @ rng.normal(size=80) - 0.18)
width = 40 + 0.08 * x
gas = RATE / WIND * clumps * np.exp(-0.5 * (y / width) ** 2) / (np.sqrt(2 * np.pi) * width)

lines = CrossSectionalFlux(source=(0.0, -30.5 * SIZE), wind_u=WIND, wind_v=0.0,
                           n_transects=50, transect_spacing_m=50.0)
table = lines(on_map(gas), on_map(np.ones_like(gas, bool)))
way, flux = table["distance_m"].to_numpy(), table["flux_kg_s"].to_numpy() * 3600
use = way >= 300                                                    # the gas is still low before
print("single lines, kg/h:", flux[use][::6].round().astype(int))
for reach in (500, 1000, 2500):
    part = use & (way <= reach)
    print(f"mean from 300 to {reach} m: {flux[part].mean():5.0f} kg/h   (true: 1500)")
```
:::

(ftm-flux-lines-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the gas moves with the mean wind | always wrong for one line | lines that jump by a factor of two | average over a long stretch |
| the line is long enough | the mask is too tight | every line a bit too low | wider masks for strong plumes, or lines without a mask on calm ground |
| the plume is straight | the wind turns on the way | lines far out cut it at a slant | follow the middle of the plume |
| the wind is known | in calm air, direction means nothing | lines along the plume | take the direction from the plume |

If you remember one thing: **one line tells you about one clump. The mean over two kilometres tells you about the leak, and it's nearly the same number that mass over length gives.**

Next: both methods wait for the right wind, and nobody measured it. [19.4](#ftm-effective-wind) finds out which wind that is, and what it costs not to know it.

(ftm-flux-lines-words)=
## Words and symbols

:::{dropdown} Words

- **$x$, $y$**: the way downwind of the leak, and the way across.
- **$Q(x)$**: the flux through the line at $x$, in kg/h.
- **Cross-sectional flux**: this method. Its other name is CSF.
- **$U_{10}$**: the wind at 10 m above the ground.
- **Mixed layer**: the lowest kilometre or so of air, which the sun-warmed ground keeps stirring.
- **ERA5**: a weather reanalysis, the best guess of the past weather on a grid of about 30 km.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-mass-balance/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-mass-balance). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes are by Carbon Mapper and come with Planet's scenes [@duren2025]. The reanalysis is ERA5, by the Copernicus Climate Change Service.
