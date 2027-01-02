---
title: "3.2 · Ground, lid and dispersion curves"
subtitle: "Follow the methane · the gas in the wind"
short_title: "3.2 Ground, lid and curves"
description: "Two mirrors keep the gas between the ground and the lid, and six curves say how fast a plume opens. We test the curves on 63 real releases: 71 % of the peaks are within a factor of two, and it depends on the letter and the distance."
label: "ftm-ground-and-lid"
date: "2027-01-02"
keywords: ["methane", "Gaussian plume", "Pasquill-Gifford", "Briggs", "dispersion coefficients", "mixing height", "reflection"]
---

+++ {"part": "abstract"}

The formula of 3.1 needs a floor, a ceiling and two widths. The floor and the ceiling are mirrors: extra leaks under the ground and above the lid, which send the gas back. Without the lid, and with letter C, the formula puts 28 % of the gas above a ceiling at 500 m, 10 km downwind. The widths come from six curves, one for each letter of 2.2. We hold them against 63 releases of Project Prairie Grass. The formula gets 71 % of the strongest readings within a factor of two, with a middle of 0.89 times the measured gas. It's best with C, where 97 % are within a factor of two, and worst on still nights, where it's half. And at 800 m it's a third too high by day, and finds only a third of the gas by night.

+++

(ftm-ground-and-lid-problem)=
## The problem

In [3.1](#ftm-plume-formula) we built the plume: $Q/U$ kilograms in each metre, spread over two bells. Two things were left open.

First, a bell has no end. It spreads gas up to the stars and down into the rock. But gas can't go into the ground, and on most days it can't go far above the mixed layer either. In the ocean you'd say: the dye stays between the surface and the thermocline.

Second, the widths. We saw that the plume doesn't open as simple mixing says it should. So people measured it, and drew curves of width against distance. Those curves sit in every permit for a chimney and in many leak rates of methane. Nearly all of them go back to a few summers of fieldwork in the 1950s.

**How do I keep the gas in, and how good are the curves?**

### Running example: the field in Nebraska, and a station

To test the curves we use Project Prairie Grass again: 68 releases of gas over a flat field, five arcs of samplers from 50 to 800 m, and six towers at 100 m [@barad1958]. We drop five releases whose gas went past the end of an arc. For the lid, we go back to our compressor station, and follow the plume for 10 km and more.

(ftm-ground-and-lid-idea)=
## The idea

**ELI5: a ball in a hallway.** Roll a ball at a wall and it comes back. If you only look at your side, you can't tell a wall from an open door with a twin behind it, who rolls a ball back at you at the same moment. That's the trick. We take the ground away, and put a second leak below it, upside down. Its gas comes up just where ours would have bounced. With a wall on both sides you get a hall of mirrors: twins of twins, further and further away.

:::{prf:algorithm} The full plume
:label: ftm-ground-and-lid-alg

**Input:** leak $Q$, wind $U$, height of the leak $H$, mixing height $h$, a letter, and a place.

1. Take $\sigma_y(x)$ and $\sigma_z(x)$ from the curves of the letter ([Step 3](#ftm-ground-and-lid-step-3)).
2. Add up the bells of the leak and of its twin under the ground ([Step 1](#ftm-ground-and-lid-step-1)).
3. Is $\sigma_z$ more than about half of $h$? Then add the twins above the lid, $2h$ apart ([Step 2](#ftm-ground-and-lid-step-2)).
4. Use the wind that the plume feels: the mean over the heights where the gas is ([Step 5](#ftm-ground-and-lid-step-5)).
5. Repeat with the letters next to yours. That's your error bar ([Step 6](#ftm-ground-and-lid-step-6)).
:::

(ftm-ground-and-lid-mirrors)=
## Two mirrors

(ftm-ground-and-lid-step-1)=
### Step 1: The ground

Put a twin of the leak at $-H$. At the ground the two are equally far away, so as much gas comes up as goes down, and nothing passes. That's exactly what a closed floor means. So the upward part of the plume becomes

$$
\begin{aligned}
D(z) = \frac{1}{\sqrt{2\pi}\,\sigma_z} \Big[ &e^{-(z - H)^2 / 2\sigma_z^2} \\
&+ e^{-(z + H)^2 / 2\sigma_z^2} \Big]
\end{aligned}
$$

For a leak on the ground the two are the same, and the gas is simply doubled.

::::{figure}
:label: fig-ftm-ground-and-lid-mirror

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "mirror",
  "alt": "Gas against height for a leak at 100 metres and a plume 300 metres tall, with a lid at 500 metres. The bell alone goes below the ground. With a mirror in the ground 11 percent of the gas is over the lid. With both mirrors all of the gas is between ground and lid, and it is more even"
}
:::

Gas against height, with no mirror, one and two. Push the height of the plume up to 800 m.
::::

With a leak at 100 m and a plume 300 m tall, the bare bell would put 37 % of the gas under the ground.

(ftm-ground-and-lid-step-2)=
### Step 2: The lid

The lid at $h$ is a second mirror. Now the twins have twins: the lid makes a copy of both, the ground makes a copy of those, and so on. The copies are $2h$ apart:

$$
\begin{aligned}
D(z) = \frac{1}{\sqrt{2\pi}\,\sigma_z} &\sum_{n=-\infty}^{\infty} \Big[ e^{-(z - H + 2nh)^2 / 2\sigma_z^2} \\
&\quad + e^{-(z + H + 2nh)^2 / 2\sigma_z^2} \Big]
\end{aligned}
$$

You don't need many, since a few plume heights away there's nothing left to add. And once $\sigma_z$ is larger than $h$, the sum is flat: $D = 1/h$. The gas is well mixed, and from there on it only gets wider.

When does it matter? plumax's `simulate_plume` has the ground but no lid, so let's see what that costs.

::::{figure}
:label: fig-ftm-ground-and-lid-lid

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "lid",
  "alt": "The share of the gas above a lid at 500 metres against the distance from the leak, for the letters B, C and D. At ten kilometres it is about 68 percent for B, 28 for C and nearly nothing for D"
}
:::

A lid at 500 m, as on a winter day, and a leak on the ground.
::::

At 10 km the formula without a lid has put 68 % of the gas above it with letter B, 28 % with C, and nothing with D. The second button shows what you'd measure at the ground. There the lid makes the gas 3 times as thick with B, and 1.2 times with C.

So the lid matters late. With C and 500 m it takes 5 km to push 8 % of the gas through. And as in 3.1, a satellite doesn't care. Its column holds all the gas, above the lid or below.

(ftm-ground-and-lid-curves)=
## Six curves

(ftm-ground-and-lid-step-3)=
### Step 3: How fast it opens

In the early 1960s Pasquill and Gifford put the field data of the time into six pairs of curves, one pair for each letter. In 1973 Gary Briggs wrote them as formulas [@briggs1973]. For letter D over open country they are

$$
\begin{aligned}
\sigma_y &= \frac{0.08\,x}{(1 + 0.0001\,x)^{1/2}} \\
\sigma_z &= \frac{0.06\,x}{(1 + 0.0015\,x)^{1/2}}
\end{aligned}
$$

Close to the leak the plume is a cone: 8 m wide and 6 m tall for every 100 m. Then it opens more slowly. By the other letters the cone is wider or narrower. Here are the curves, with each release on the letter that its own weather gives. We got that letter from the wind and temperature on the mast, and Golder's lines, as in [2.2](#ftm-six-letters-step-3).

::::{figure}
:label: fig-ftm-ground-and-lid-widths

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "The width of the releases with letter D against the distance, from 50 to 800 metres, with the six curves. The dots lie around the curve of D, from about a third of it to two and a half times"
}
:::

Each dot is a release on one arc. Pick a letter, and switch between across and up.
::::

Across, the curves do well: 84 % of the widths are within a factor of two. In the middle they're a bit narrow, 0.82 times the measured width. But see how far the dots spread for a single letter. The eleven releases with letter F were all on still nights. At 400 m ten of their plumes are between 8 and 49 m wide, and one is 188 m.

Nobody measured the height on the arcs. So we asked instead: how tall must the plume be, so that the formula gives the gas that the samplers found at 1.5 m? The curves say 1.29 times that, in the middle.

(ftm-ground-and-lid-step-4)=
### Step 4: Is it a bell with height?

Across the wind the mean plume was a bell. What about upwards? The towers at 100 m can tell. We scale every release by its own height again.

::::{figure}
:label: fig-ftm-ground-and-lid-floor

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "floor",
  "alt": "Gas against height at 100 metres from the source, each of 42 releases scaled by the height of its plume. The gas falls faster with height than the bell: at one plume height it is 44 percent of the gas at the ground, and the bell says 61"
}
:::

42 releases at 100 m, from the towers.
::::

It isn't a bell. The gas is packed closer to the ground, and has a longer tail on top. If you write the shape as $e^{-(z/a)^s}$, a bell has $s = 2$. The releases have 1.54 in the middle: 1.37 by day and 1.65 by night.

That makes sense if you think about what an eddy can do near a floor. At 10 cm there's only room for eddies of 10 cm. So the gas at the bottom mixes badly, and the gas that got up there mixes well. If you've fitted a log layer to currents above the sea bed, it's the same physics. (AERMOD, the newer model for permits, also leaves the bell on sunny days, for another reason: updrafts are strong and narrow, and downdrafts weak and wide.) We keep the bell, and remember the error.

(ftm-ground-and-lid-score)=
## How good is it?

(ftm-ground-and-lid-step-5)=
### Step 5: The score

Now the whole formula with nothing tuned: the known leak, the letter from the mast, the curves from 1973, and the wind. It should give the strongest reading on each arc.

One choice matters: which wind? We take the mean over the heights where the gas is. Close to the pipe that's the slow wind near the grass.

::::{figure}
:label: fig-ftm-ground-and-lid-score

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "The strongest gas on each arc by the formula against the measured one, 315 dots over four powers of ten. Most dots lie between the lines of half and twice the measured gas"
}
:::

63 releases on five arcs. Between the thin lines the formula is within a factor of two.
::::

| | Middle, formula over measured | Within a factor of two |
|---|---|---|
| strongest gas on the arc | 0.89 | 71 % |
| the same, with the wind at 10 m | 0.68 | 68 % |
| all gas on the arc | 0.77 | 85 % |

**Seven out of ten within a factor of two.** In this trade that counts as good. And it covers four powers of ten, from the 50 m arc on a still night to the 800 m arc in the sun.

It's a friendly test, though. Prairie Grass is one of the experiments that the curves were drawn from. In your hills, with your airport 30 km away, expect worse.

Now press the buttons for the distances. At 50 m the formula is 1.27 times the measured gas, and at 800 m it's 0.76 times. That looks fine, but it's two errors that cancel:

| At 800 m, formula over measured | By day | By night |
|---|---|---|
| strongest gas on the arc | 1.32 | 0.34 |
| all gas on the arc | 1.38 | 0.63 |
| within a factor of two (strongest) | 77 % | 18 % |

What does that do to a leak rate? Say you drive across the plume at 800 m, add up the gas, and divide by what the formula says for 1 kg/h. By day you'd find about 0.7 times the leak, and by night 1.6 times, in the middle case. **A mean error near one can hide two bad ones, so always split your scores.**

(ftm-ground-and-lid-step-6)=
### Step 6: Which letters work?

::::{figure}
:label: fig-ftm-ground-and-lid-byletter

:::{anywidget} figures/ground_and_lid.mjs
:css: figures/start.css

{
  "figure": "byletter",
  "alt": "Gas by the formula over measured gas for each letter. The bars are shortest for C, from 0.6 to 1.4, and longest for F, from 0.3 to 5.3"
}
:::

The middle case and 8 of 10 cases for each letter.
::::

C is the easy one: 97 % within a factor of two. F is the hard one, with 51 %. On a clear, still night the plume is thin. A little wind from a slope or a gravity wave makes it wider or sends it elsewhere, and nobody has that wind. A has only four releases, so don't read much into it.

And what if the letter is one off? At 400 m that moves the gas at your nose by a factor of 2.2 to 2.7. So **the letter alone costs about as much as everything else together**. That's why we said in 2.2: always run the neighbours.

One last comparison, for people who like learned models. Nothing stops you from fitting your own curves to these releases, or a network. You'd win here. But the curves have only a few numbers for each letter, and they've been carried to chimneys, tunnels and oil fields for sixty years. A network trained on one field in July would have a harder time in January.

(ftm-ground-and-lid-code)=
## The code

`simulate_plume` gives the plume on a grid, with the ground as a mirror. The lid is ours: a sum over twins.

:::{dropdown} The lid, and what it costs
```python
import jax.numpy as jnp
from plumax.gauss_plume import get_dispersion_params, simulate_plume
from plumax.gauss_plume.dispersion import calculate_briggs_dispersion

LEAK, WIND, LID = 1000 / 3600, 3.0, 500.0      # kg/s, m/s, m


def upright(z, tall, height=0.0, lid=None, twins=10):
    """The share of the gas in each metre of height [1/m]."""
    shifts = jnp.zeros(1) if lid is None else 2 * lid * jnp.arange(-twins, twins + 1)
    at = jnp.stack([sign * height + shifts for sign in (-1, 1)])[..., None]
    return (jnp.exp(-0.5 * ((z - at) / tall) ** 2) / (jnp.sqrt(2 * jnp.pi) * tall)).sum((0, 1))


z = jnp.linspace(0, 6000, 6001)
for letter in "BCD":
    _, tall = calculate_briggs_dispersion(10_000.0, get_dispersion_params(letter))
    free, held = upright(z, tall), upright(z, tall, lid=LID)
    over = jnp.trapezoid(jnp.where(z > LID, free, 0), z)
    inside = jnp.trapezoid(jnp.where(z <= LID, held, 0), z)
    print(f"{letter}: {tall:5.0f} m tall at 10 km, {100 * over:3.0f} % over the lid without a mirror,"
          f" {100 * inside:.0f} % below it with one, ground x{held[0] / free[0]:.2f}")

# the plume on a grid, and the gas in a slice of it
plume = simulate_plume(
    emission_rate=LEAK, source_location=(0.0, 0.0, 20.0), wind_speed=WIND, wind_direction=270.0,
    stability_class="C", domain_x=(0.0, 12_000.0, 61), domain_y=(-4000.0, 4000.0, 161),
    domain_z=(0.0, 2500.0, 126),
)
slice_ = plume.column_concentration.sel(x=10_000.0)
print(f"gas in a metre of plume: {float(slice_.integrate('y')) * 1000:.1f} g, and Q/U is {1000 * LEAK / WIND:.1f} g")
```
:::

(ftm-ground-and-lid-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground sends everything back | gases that stick or dissolve, such as ammonia | less gas far away | a mirror that's dimmer; methane is fine |
| the lid is closed | morning, when it rises; clouds | gas above the lid | two layers, or [chapter 6](#ftm-ch6) |
| a bell upwards | sunny days, close to the leak | more gas at your nose than you thought | a shape with $s$ of about 1.5 |
| the curves are for your land | towns, woods, water, a plant with tanks | a plume that's too narrow | Briggs' curves for towns, or $L$ and $z_0$ themselves |
| you average for ten minutes or so | a picture, or an hour | a plume that's narrower, or wider | [3.4](#ftm-wavy-axis) |
| 50 to 800 m is where it was tested | 20 km | nobody knows | a trajectory model |

If you remember one thing: **the mirrors are exact and the curves are a habit. With the right letter you're within a factor of two in seven cases out of ten, and a satellite needs neither the mirrors nor $\sigma_z$.**

Next: what if the gas is hot and climbs before it drifts? That's [3.3](#ftm-hot-gas).

(ftm-ground-and-lid-words)=
## Words and symbols

:::{dropdown} Words

- **$\sigma_y, \sigma_z$**: how wide and how tall the plume is, one standard deviation, in m.
- **$H$, $h$**: the height of the leak, and the height of the lid (the mixing height), in m.
- **$D(z)$**: the share of the gas in each metre of height, in 1/m.
- **Image source**: a twin of the leak behind a mirror, which stands for the gas that bounces.
- **Pasquill–Gifford curves**: widths against distance, for six letters. Briggs' formulas are fits to them and to some others.
- **Within a factor of two**: the formula says between half and twice of what was measured. Often called FAC2.
- **$s$**: the power in $e^{-(z/a)^s}$; 2 is a bell, 1 is an exponential.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-plume/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-plume). The releases are from the printed volumes of Project Prairie Grass, in an [open transcription](https://github.com/anderzzz/prairie-grass-ocr).
