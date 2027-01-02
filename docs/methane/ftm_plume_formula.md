---
title: "3.1 · From carrying and mixing to the plume"
subtitle: "Follow the methane · the gas in the wind"
short_title: "3.1 The plume formula"
description: "The Gaussian plume in three steps: the wind carries the gas, the eddies mix it, and nothing gets lost. Then we hold each step against 68 real releases of gas over a field in Nebraska."
label: "ftm-plume-formula"
date: "2027-01-02"
keywords: ["methane", "Gaussian plume", "advection", "diffusion", "mass conservation", "Project Prairie Grass"]
---

+++ {"part": "abstract"}

Many leak rates of methane go through one formula from the 1930s: the Gaussian plume. We build it from three ideas. The wind carries the gas, the eddies mix it, and no gas gets lost. Then we test each of them on Project Prairie Grass, 68 releases of a tracer over mown grass in the summer of 1956. The plume really is close to a bell across the wind: on average 3.6 % of the gas is in the wrong place. The gas adds up: in the 42 releases whose gas stayed below our towers, a wall of samplers finds 1.02 times what was let out in the middle case, and 0.91 to 1.14 in 8 of 10. But the second idea only half works. If the mixing were the same everywhere, the plume would be twice as wide four times as far away. By day it's more than three times as wide.

+++

(ftm-plume-formula-problem)=
## The problem

In [chapter 2](#ftm-ch2) we found the wind and how well the air mixes. Now gas comes out of a pipe. How much methane is there 500 m downwind?

You know this question from the ocean. Pour dye into a river mouth, and a current carries it while the eddies stir it. Oceanographers write that as an equation for a tracer, and then let a model solve it on a grid for a night. For one leak we can do it with a pencil, and the result is a formula that a satellite team can evaluate a million times.

We'll lean on this formula in most of the chapters to come. So let's see where it comes from and which part of it you can trust.

**What does the formula assume, and which of its assumptions does real air keep?**

### Running example: a compressor station

Our station leaks 1,000 kg/h of methane in a wind of 3 m/s. The leak is steady, and the land is flat and open.

Nobody has walked around that station with hundreds of samplers. But somebody did this for a pipe in a field near O'Neill in Nebraska, in July and August 1956 [@barad1958]. In each of 68 releases they let out sulphur dioxide for ten minutes, 46 cm above the mown grass. On five arcs, from 50 to 800 m away, samplers at 1.5 m caught the gas. At 100 m there were also six towers with samplers up to 17.5 m. It's called **Project Prairie Grass**, and plume models are still tested on it. Sulphur dioxide isn't methane, but over ten minutes the wind doesn't care which gas it carries.

(ftm-plume-formula-idea)=
## The idea

**ELI5: a paint roller that drips.** You walk along a wall and hold a brush to it. The paint runs out at a steady rate. Walk twice as fast, and there's half as much paint on each metre. And the paint spreads sideways while you walk on, so an old part of the line is wider and paler than a fresh one. Nothing is lost: the wide part holds as much paint as the narrow part. The wind is the walking, the eddies are the spreading, and that's the whole formula.

:::{prf:algorithm} The gas at one place
:label: ftm-plume-formula-alg

**Input:** the leak $Q$ in kg/s, the wind $U$, the height of the leak $H$, and a place: $x$ downwind, $y$ across, $z$ up.

1. How much gas is in each metre of the plume? $Q/U$ ([Step 1](#ftm-plume-formula-step-1)).
2. How wide and how tall is the plume at $x$? That's $\sigma_y$ and $\sigma_z$ ([Step 3](#ftm-plume-formula-step-3)).
3. Spread the gas over two bells, one across and one up ([Step 2](#ftm-plume-formula-step-2)).
4. Add what the ground sends back: the same bell from a leak at $-H$ ([Step 5](#ftm-plume-formula-step-5)).
:::

(ftm-plume-formula-build)=
## Building it

(ftm-plume-formula-step-1)=
### Step 1: The wind carries the gas

Forget the mixing for a moment. In each second $Q$ kilograms come out, and the wind moves them on by $U$ metres. So each metre of the plume holds

$$
\frac{Q}{U} \quad \big[\text{kg/m}\big]
$$

For our station that's 0.278 kg/s over 3 m/s: 93 g of methane in each metre, at 100 m and at 10 km. Twice the wind, half the gas per metre. This is the most useful line in this whole series. Every method that reads a leak from a picture measures $Q/U$ and multiplies by a wind.

(ftm-plume-formula-step-2)=
### Step 2: The eddies mix it

Now cut a thin slice out of the plume, across the wind, and travel with it. Eddies push some gas left and some right. The simplest thing to say about that is **diffusion**: gas flows from where there's much to where there's little, with a strength $K$ in m²/s. For the gas $c$ in the slice, at a time $t$ after it left the pipe,

$$
\frac{\partial c}{\partial t} = K \frac{\partial^2 c}{\partial y^2} + K \frac{\partial^2 c}{\partial z^2}
$$

If all the gas starts in one point, the solution is a bell in both directions, and its width grows as $\sigma^2 = 2Kt$. It's the random walk of a drunk: after four times as many steps you're twice as far from the pub.

The slice is at $x$ after the time $t = x/U$. So we can swap time for distance: $\sigma^2 = 2Kx/U$. Put the bells on the gas of Step 1 and we have the plume, for now without a ground:

$$
\begin{aligned}
c(x, y, z) = \frac{Q}{U} &\cdot \frac{1}{\sqrt{2\pi}\,\sigma_y} e^{-y^2 / 2\sigma_y^2} \\
&\cdot \frac{1}{\sqrt{2\pi}\,\sigma_z} e^{-(z - H)^2 / 2\sigma_z^2}
\end{aligned}
$$

Read it from left to right: the gas in a metre of plume, spread across, spread up. Each bell adds up to one, so it only moves gas around. Try the two knobs.

::::{figure}
:label: fig-ftm-plume-formula-mixing

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "mixing",
  "alt": "Gas across the wind at 50, 200 and 800 metres from a leak, for a mixing of 5 square metres a second and a wind of 4 metres a second. The bells are 11, 22 and 45 metres wide, and each is lower than the one before"
}
:::

A plume in air that mixes equally well everywhere. More mixing makes it wider, more wind makes it narrower.
::::

One thing we swept under the carpet: the eddies also mix *along* the wind, and the slice doesn't know about that. Is it a problem? You can solve the equation with that mixing in, and compare. For a plume whose width is a tenth of its distance, the difference is 0.4 % at the edge. For a fifth it's 1.5 %. In the 1956 data the middle plume is a tenth as wide as it is far away, and 9 of 10 are below 0.21. So the slice is fine, as long as the plume is slender. It's worst on a few sunny or still releases, where the widest plume was half as wide as its distance.

(ftm-plume-formula-test)=
## Testing it

(ftm-plume-formula-step-3)=
### Step 3: Is it a bell?

Now the field in Nebraska. Each dot is one sampler that sucked air for ten minutes. The line isn't fitted to the dots. It's the bell with the same gas and the same width.

::::{figure}
:label: fig-ftm-plume-formula-arcs

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "arcs",
  "alt": "Gas at the samplers of an arc 100 metres from the source, on a windy afternoon, with the bell of the same width. The samplers follow the bell, with a lump on the right side and a peak a bit left of the middle"
}
:::

Four of the 68 releases, on five arcs. Try the cold evening, and go outwards.
::::

It's a bell with bumps. To judge all of them at once, we stretch each arc so that its width is one, and lay them on top of each other. Five releases are left out, because part of their gas passed beside an arc.

::::{figure}
:label: fig-ftm-plume-formula-shape

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "shape",
  "alt": "The mean of 315 arcs, each scaled to the same width and the same gas, with the bell on top. The mean is a bit lower in the middle, 0.36 against 0.40, and a bit fuller at one width to either side"
}
:::

315 arcs on top of each other, and the bell.
::::

The mean arc is a bell to within a few per cent: to turn one into the other you'd have to move 3.6 % of the gas. It's a bit flat on top. A single arc is worse, and there it's 8 % in the middle case and 24 % in the worst tenth.

That's a good deal for a formula with one number in it. And note what made it possible: **ten minutes**. A snapshot of a plume isn't a bell at all. It's a torn ribbon that swings from side to side, and the bell is what's left when you wait. [3.4](#ftm-wavy-axis) is about that.

(ftm-plume-formula-step-4)=
### Step 4: How fast does it open?

Our slice said $\sigma_y = (2Kx/U)^{1/2}$: four times as far, twice as wide. Here are the widths of all releases.

::::{figure}
:label: fig-ftm-plume-formula-growth

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "growth",
  "alt": "The width of 63 plumes at five distances from 50 to 800 metres, by day and by night. Nearly all lines climb more steeply than the dashed line of a constant mixing. By day the middle plume grows from 9 to 92 metres, by night from 4 to 30"
}
:::

Each line is a release. The dashed line is what one mixing everywhere would give.
::::

Nearly every line is steeper than the dashed one. If we write $\sigma_y \propto x^p$, one mixing everywhere says $p = 0.5$. Measured:

| | By day | By night | One mixing everywhere |
|---|---|---|---|
| width across, $\sigma_y \propto x^p$ | $p$ = 0.84 | 0.70 | 0.50 |
| strongest gas on the arc, $\propto x^p$ | $p$ = −2.05 | −1.43 | −1 |
| mixing that you'd need, from 50 to 800 m | ×6.7 | ×3.0 | ×1 |

So by day the strongest gas falls with the square of the distance, and not with the distance. To get the width at 800 m you need a $K$ that's nearly seven times as large as at 50 m.

Why? The usual answer is that air has a memory, and a random walk has none. A bit of gas keeps the direction of its eddy for a while. Until it forgets it, it moves off in a straight line, so the mean plume opens like a cone. The biggest eddies remember longest. You know a cousin of this from dye in the sea, where a larger patch mixes faster, because more eddies fit into it [@okubo1971].

(The gas also climbs as the plume grows, into air with more wind and bigger eddies. Our samplers at 1.5 m can't tell the two reasons apart.)

So the equation of Step 2 is wrong about the *growth*, and right about the *shape*. People have taken the obvious way out. They keep the two bells, throw away $\sigma^2 = 2Kx/U$, and take the widths $\sigma_y(x)$ and $\sigma_z(x)$ from measurements. That's the **Gaussian plume** as everyone uses it: half physics, half curve fit. The curves are the topic of [3.2](#ftm-ground-and-lid).

(ftm-plume-formula-step-5)=
### Step 5: Is any gas lost?

The part that has to be true is $Q/U$. Put up a wall across the plume, take the gas at each place times the wind at that height, add it all up, and you must get the leak back:

$$
Q = \int\!\!\int c(y, z) \; U(z) \; dy \, dz
$$

At 100 m the field had such a wall: an arc of samplers, and six towers up to 17.5 m. For 48 releases enough of the tower samples survived, and we filled single lost ones from their neighbours. In 42 of them the gas stayed below the top of the towers.

::::{figure}
:label: fig-ftm-plume-formula-wall

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "wall",
  "alt": "The gas that went through a wall at 100 metres, as a share of the gas that was let out, for 48 releases. Most lie between 85 and 115 percent. The highest is at 141 percent and the lowest at 59"
}
:::

A dot for each release. The band is ±15 %.
::::

In the middle release the wall finds 1.02 times what was let out. 8 of 10 are between 0.91 and 1.14. Nobody tuned anything here. It's only samplers, towers and a wind profile. So with a dense wall you can weigh a leak to about 15 %, and that's the method behind the flights of [19.5](#ftm-flux-lines).

Now try the lazy version: one wind for all heights, the one at 2 m. In the middle that gives the same answer, since most of the gas is still close to the ground at 100 m. Don't count on it further away, where the gas is higher up and in more wind.

And the ground? Gas can't go into it. In the formula we get that with a mirror: a second leak at $-H$, whose bell reaches up through the floor. [3.2](#ftm-ground-and-lid) shows why that works. So here it is, the formula as plumax has it:

$$
\begin{aligned}
c = {} &\frac{Q}{2\pi \, U \sigma_y \sigma_z} \; e^{-y^2 / 2\sigma_y^2} \\
&\cdot \Big[ e^{-(z - H)^2 / 2\sigma_z^2} + e^{-(z + H)^2 / 2\sigma_z^2} \Big]
\end{aligned}
$$

(ftm-plume-formula-use)=
## Using it

(ftm-plume-formula-step-6)=
### Step 6: A nose and a satellite

Back to our station with its 1,000 kg/h. Two people look at the same plume. One stands in it with a sensor, 1.5 m above the grass. The other looks down from a satellite and sees all the gas over a pixel added up, whatever its height. That sum is the **column**, and since the upward bell adds up to one it simply drops out:

$$
\Omega(x, y) = \frac{Q}{U} \cdot \frac{1}{\sqrt{2\pi}\,\sigma_y} \; e^{-y^2 / 2\sigma_y^2}
$$

::::{figure}
:label: fig-ftm-plume-formula-above

:::{anywidget} figures/plume_formula.mjs
:css: figures/start.css

{
  "figure": "above",
  "alt": "Methane at 1.5 metres against the distance from a leak of 1,000 kilograms an hour. For a leak 20 metres up it is nearly nothing at 100 metres, highest near 250 metres with about 50 parts per million, and meets the curve of a leak on the ground at about two kilometres"
}
:::

The same plume twice, with letter D. Move the leak up and press both buttons.
::::

Put the leak on a stack of 20 m. Right behind it the nose smells nothing, since the gas passes overhead. At about 250 m it's strongest, and by 2 km you can't tell any more that there was a stack. The satellite sees the same picture for every height.

That's why this series likes pictures. **The column has no $\sigma_z$, no $H$ and no lid in it.** What's left is the width, which you can see in the picture, and the wind, which you can't.

(ftm-plume-formula-code)=
## The code

`plume_concentration` is the formula above. This builds the station, puts a wall across it, and weighs the gas.

:::{dropdown} The plume, and the wall
```python
import jax.numpy as jnp
from plumax.gauss_plume import get_dispersion_params, plume_concentration

LEAK = 1000 / 3600                     # kg/s
WIND = 3.0                             # m/s
PPM = 1e6 / 0.665                      # parts per million in a kg/m3 of methane


def plume(x, y, z, height=0.0, letter="D"):
    """Methane [kg/m3] of the station at (0, 0), the wind blows along x."""
    return plume_concentration(
        x, y, z, 0.0, 0.0, height, WIND, 0.0, LEAK, get_dispersion_params(letter)
    )


for height in (0.0, 20.0):
    smell = plume(jnp.array([100.0, 250.0, 1000.0, 5000.0]), 0.0, 1.5, height) * PPM
    print(f"leak at {height:2.0f} m, a nose smells", [f"{v:.1f}" for v in smell], "ppm")

# a wall across the plume: every place, times the wind
y, z = jnp.linspace(-900, 900, 601), jnp.linspace(0, 400, 401)
for x in (100.0, 1000.0, 3000.0):
    gas = plume(x, y[:, None], z[None, :], 20.0)
    through = jnp.trapezoid(jnp.trapezoid(gas * WIND, z, axis=1), y)
    print(f"{x:5.0f} m: {3600 * through:6.0f} kg/h go through the wall")

# the same, seen from above: no height in it
column = lambda h: jnp.trapezoid(plume(1000.0, 0.0, z, h), z)
print(f"column at 1 km: {column(0.0) * 1.515e6:.0f} and {column(20.0) * 1.515e6:.0f} ppm m")
```
:::

Every wall weighs 1,000 kg/h, as it should. If you build your own plume model, make this the first test.

(ftm-plume-formula-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the leak and the wind are steady | the wind turns, the valve opens | a plume with a kink | puffs, in [chapter 4](#ftm-ch4) |
| you look at a mean over ten minutes or more | a picture from space takes a second | a torn ribbon | [3.4](#ftm-wavy-axis), and [chapter 19](#ftm-ch19) |
| one wind for the whole plume | tall plumes, strong shear | a leak that's off by the ratio of two winds | the wind at the height of the gas, [2.1](#ftm-wind-profile) |
| the plume is slender | less than 1 to 2 m/s | gas upwind of the leak | don't use the formula |
| flat, open land | hills, tanks, towns | plumes that split or stick | [chapter 6](#ftm-ch6) |
| no gas is lost | the gas sticks to wet grass, as sulphur dioxide does | less gas far away | for methane it's safe for a day |

If you remember one thing: **$Q/U$ is physics, and the widths are a curve fit. When a leak rate looks wrong, doubt the wind first, then the widths, and the bell last.**

Next: the floor, the ceiling, and where the widths come from. That's [3.2](#ftm-ground-and-lid).

(ftm-plume-formula-words)=
## Words and symbols

:::{dropdown} Words

- **$Q$**: the leak, in kg/s (or kg/h in the text).
- **$U$**: the mean wind, in m/s.
- **$x, y, z$**: metres downwind, across and up.
- **$H$**: the height at which the gas comes out, in m.
- **$c$**: the gas in the air, in kg/m³. For methane, 1 ppm is 0.665 mg/m³ at 20 °C.
- **$K$**: the strength of the mixing, or eddy diffusivity, in m²/s.
- **$\sigma_y, \sigma_z$**: how wide and how tall the plume is, one standard deviation, in m.
- **$\Omega$**: the column, all gas over a square metre of ground, in kg/m² or ppm·m.
- **Advection**: what the wind carries. **Diffusion**: what the eddies mix.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-plume/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-plume). The releases are from the two printed volumes of Project Prairie Grass, in an open transcription, [prairie-grass-ocr](https://github.com/anderzzz/prairie-grass-ocr).
