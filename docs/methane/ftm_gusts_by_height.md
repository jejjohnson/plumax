---
title: "5.2 · Turbulence that changes with height (Hanna)"
subtitle: "Follow the methane · the gas in the wind"
short_title: "5.2 Gusts that change with height"
description: "Near the ground gusts are small and short, and higher up they are large and long. A particle model needs a recipe for that and a small push to go with it. We run the test that every such model must pass, and then a harder one, 63 real releases, which finds a mistake that the first test can't see."
label: "ftm-gusts-by-height"
date: "2027-01-02"
keywords: ["methane", "Lagrangian particles", "well-mixed condition", "Hanna 1982", "FLEXPART", "turbulent Schmidt number", "Project Prairie Grass"]
---

+++ {"part": "abstract"}

In real air a gust one metre above the grass is short, since it has no room. Higher up it's long. A particle model needs a recipe for how the gusts change with height, and the usual one is by Hanna (1982). If gusts change with height, each particle also needs a small push. Without it, a random walk takes air that's evenly mixed and packs 17 times too much gas into the lowest 10 m. That test is called the well-mixed condition, and every recipe on this page passes it. So we go on to a harder test, 63 real releases over a plain. There the recipe in plumax is good at night, and by day it says less than half of the measured gas. The reason is the memory of the gusts: it gives a gust two metres above the ground more than two minutes, where the mixing of the surface layer asks for about three seconds. With that memory, 93 % of the daytime samples are within a factor of two in place of 37 %. So passing the well-mixed test doesn't mean that the model is right.

+++

(ftm-gusts-by-height-problem)=
## The problem

In [5.1](#ftm-eddy-memory) a gust had one strength and one memory, the same everywhere. Across the wind that's fair. Up and down it isn't.

Think of the surface of the ocean, but upside down. Right at the wall an eddy can only be as big as the wall lets it. So near the ground the gusts up and down are weak and over in a moment. A hundred metres up, on a sunny day, warm air rises for minutes. A leak starts at the ground and a satellite looks at all of it, so the gas goes through both worlds.

**How do gusts change with height, and how do we know that our particles do the right thing with them?**

### Running example: an open plain

We stay in the field near O'Neill, Nebraska [@barad1958]. The gas comes out of a pipe 46 cm above the mown grass. Samplers at 1.5 m catch it on five arcs, 50 to 800 m away, and at 100 m six towers catch it up to 17.5 m. We take the 63 releases with gas on all arcs: 30 by day and 33 at night. What the weather was, we work out from the mast as in [3.2](#ftm-ground-and-lid).

(ftm-gusts-by-height-idea)=
## The idea

**ELI5: a crowd between a dance floor and a library.** People wander at random. On the dance floor they move fast, in the library slowly. Who wanders into the library takes long to get out again. So after a while the library is full, though nobody likes it better. That's what particles do in a computer. Real gas doesn't do it. If it's evenly mixed it stays so. So we must give each particle a small push out of the library.

```
 height
   ▲   ↕ ↕ ↕   large gusts that last
   │    ↕  ↕
   │    ↑        ← the push goes to
   │   ↕ ↕         where gusts are
   │   ↕ ↕         stronger
   │   ··  small gusts, soon over
 ──┴────────────── ground
```

:::{prf:algorithm} Particles in gusts that change with height
:label: ftm-gusts-by-height-alg

**Input:** $u_*$, $L$ and $h$ from the weather, and a recipe for $\sigma_w(z)$ and $\tau_w(z)$.

1. Look up strength and memory at the height of each particle ([Step 1](#ftm-gusts-by-height-step-1)).
2. Update its gust as in [5.1](#ftm-eddy-memory-step-1), and add the push ([Step 2](#ftm-gusts-by-height-step-2)).
3. Move it. If it hits the ground, turn it and its gust around ([Step 3](#ftm-gusts-by-height-step-3)).
4. Test: start with mixed air. Does it stay mixed ([Step 4](#ftm-gusts-by-height-step-4))?
5. Test: does it match real gas ([Step 5](#ftm-gusts-by-height-step-5))?
:::

(ftm-gusts-by-height-recipe)=
## A recipe for the gusts

(ftm-gusts-by-height-step-1)=
### Step 1: How strong, and how long?

Hanna collected measurements and wrote down curves for the strength $\sigma_w$ and the memory $\tau_w$ [@hanna1982]. They need three numbers about the weather, which you know from [chapter 2](#ftm-ch2): the friction velocity $u_*$, the Obukhov length $L$, and the height $h$ of the mixed air. FLEXPART, a particle model that's used all over the world, has them too [@stohl2005]. In plumax it's `HannaTurbulence`.

We want to see what the memory does. So all three recipes here get the same strength, plumax's, and differ only in $\tau_w$. (By day FLEXPART's own gusts are stronger, by a tenth at 2 m and by more higher up.)

- **plumax's:** $\tau_w = 0.15\,h/\sigma_w$ at every height. It's Hanna's value for the middle of the mixed air. This is the recipe of plumax up to version 0.7.2, and the one that this page tests. What we find here has changed it since ([see the code](#ftm-gusts-by-height-code)).
- **FLEXPART's memory:** shorter near the ground, but never less than 30 s.
- **The gradient's:** we ask what memory would give the mixing that the wind profile near the ground needs. From [5.1](#ftm-eddy-memory-step-1) we have $K = \sigma_w^2\,\tau_w$, and from [2.1](#ftm-wind-profile) we know $K$ near the ground. So

$$
\tau_w = \frac{K}{\sigma_w^2}, \qquad K = \frac{\kappa\,u_*\,z}{S\;\varphi_h(z/L)}
$$

We let $K$ fade out towards the top by $1 - z/h$, and by day the memory is never longer than plumax's. Here $\kappa = 0.4$, and $\varphi_h$ is the correction for warm or cold ground. $S$ is the **turbulent Schmidt number**, the mixing of momentum over the mixing of gas when the ground is neither warm nor cold. Below 1, gas mixes better. We take 0.64 and come back to it in [Step 7](#ftm-gusts-by-height-step-7).

::::{figure}
:label: fig-ftm-gusts-by-height-recipes

:::{anywidget} figures/gusts_by_height.mjs
:css: figures/start.css

{
  "figure": "recipes",
  "alt": "The memory of the gusts up and down against height on a sunny day. In plumax it is about 140 seconds from the ground up. By the gradient it is 3 seconds at 2 metres and grows with height until both meet near 50 metres. FLEXPART has 30 seconds near the ground"
}
:::

Three memories for one sunny day ($u_*$ = 0.4 m/s, mixed air 500 m high).
::::

| Memory at | 0.6 m | 2 m | 26 m | 90 m |
|---|---|---|---|---|
| plumax | 140 s | 137 s | 124 s | 117 s |
| FLEXPART | 30 s | 30 s | 30 s | 69 s |
| the gradient | 0.6 s | 2.9 s | 76 s | 117 s |

Try the numbers on an eddy. Two metres up the gusts have 0.55 m/s. If one lasts for 137 s, it carries gas over 75 m, up or down, and starts only 2 m above the ground. There's no room for such an eddy. With 2.9 s it's 1.6 m, and that fits.

(ftm-gusts-by-height-step-2)=
### Step 2: The push

With gusts that change with height, the rule for the gust $w'$ of a particle needs one more part. D. J. Thomson worked out in 1987 what it must be [@thomson1987]:

$$
\begin{aligned}
dw' = &-\frac{w'}{\tau_w}\,dt + \sigma_w \sqrt{\frac{2}{\tau_w}}\;dW \\
&+ \frac{1}{2}\Big(1 + \frac{w'^2}{\sigma_w^2}\Big) \frac{\partial \sigma_w^2}{\partial z}\,dt
\end{aligned}
$$

The first line is [5.1](#ftm-eddy-memory-step-1). The second line is the push. It points to where the gusts are stronger, and it's zero where they don't change. A walk needs a push as well, $\partial K / \partial z$ in m/s.

If you come from probability: the even mixture has to be the stationary distribution of the process. The push is exactly what makes it so, like the gradient of the log-density in Langevin sampling.

(ftm-gusts-by-height-step-3)=
### Step 3: At the ground

A particle that falls below the ground is put back above it, as far as it was below, and its gust is turned around, from down to up. If you forget to turn the gust, the particle hits the ground again and again.

We turn particles at 5 cm and not at zero. At zero the gradient's memory is zero too, and no time step would be short enough.

(ftm-gusts-by-height-tests)=
## Two tests

(ftm-gusts-by-height-step-4)=
### Step 4: Mixed air must stay mixed

Fill the mixed air evenly with 20,000 particles, wait, and count them by layer. Nothing should change. This is the **well-mixed condition**, and it's the cheapest test there is, since you need no data.

::::{figure}
:label: fig-ftm-gusts-by-height-mixed

:::{anywidget} figures/gusts_by_height.mjs
:css: figures/start.css

{
  "figure": "mixed",
  "alt": "The gas in each layer of 500 metres of mixed air, over an even mixture, after 20 minutes. With the push all layers stay near 1. Without it a walk has 17 times too much in the lowest 10 metres, and gusts with a memory have 1.8 times too much near the top"
}
:::

Evenly mixed air after up to 20 minutes. Take the push away and see.
::::

| Gas after 20 min, over an even mixture | Lowest 10 m | 50–100 m | Top 50 m |
|---|---|---|---|
| a walk with the push | 1.08 | 1.00 | 1.02 |
| a walk without it | 17 | 0.31 | 1.4 |
| gusts with a memory, with the push | 1.06 | 1.00 | 0.98 |
| gusts with a memory, without it | 0.95 | 0.67 | 1.8 |

(The lowest layer holds 400 particles, so a few percent up or down are only luck.)

The walk without a push is a disaster. Gas gathers at the ground, where the walk makes its smallest steps, 17 times too much of it. That's the library. With a memory the error is milder, and it has the other sign here: gas leaves the lower layers and gathers near the top.

Ocean modellers know the same trouble. Without the push, plankton in a model gathers where the water is calm, and you could take that for biology [@visser1997].

All three recipes of Step 1 pass this test, plumax's too. So are they all fine?

(ftm-gusts-by-height-step-5)=
### Step 5: Ask the plain

Now the harder test. For each of the 63 releases we let 3,000 particles go at the pipe, in the weather of that hour, and count the gas at 1.5 m on each arc. Nothing is fitted to the gas, except $S$.

::::{figure}
:label: fig-ftm-gusts-by-height-plain

:::{anywidget} figures/gusts_by_height.mjs
:css: figures/start.css

{
  "figure": "plain",
  "alt": "The gas at 1.5 metres, said over measured, on five arcs. By day plumax's recipe says 0.55, 0.44, 0.36, 0.44 and 0.55 of the measured gas. The gradient's recipe says 0.81 to 1.04. At night plumax has 1.05 to 1.44 and the gradient 0.90 to 1.04"
}
:::

Said over measured gas for five models, by day and at night.
::::

| By day | Middle of all arcs | Within a factor of two |
|---|---|---|
| plumax's recipe | 0.46 | 37 % |
| FLEXPART's memory | 0.57 | 61 % |
| the gradient's recipe | 0.88 | 93 % |
| the same as a walk | 0.71 | 91 % |
| Briggs' curves, [3.2](#ftm-ground-and-lid) | 0.79 | 89 % |

**By day plumax's recipe loses half of the gas.** With gusts that last for two minutes from the grass up, much of the gas flies straight up with its first gust, over the samplers. And it passed the well-mixed test with full marks. That test only asks if the push fits the strength. It can't ask if the memory is right, because mixed air stays mixed with any memory.

At night plumax's recipe is fine: 1.18 in the middle and 92 % within a factor of two, against 0.97 and 92 % for the gradient's. Hanna's memory for cold nights does get shorter near the ground.

FLEXPART's memory is short near the ground, but then its floor of 30 s wipes that out. So by day it's only a little better than plumax's, and at night, where the gradient asks for a few seconds, it says 0.45 of the gas. That's no fault if you use FLEXPART for what it was made for, gas that travels for hours and days. It's a warning if you take the same recipe to a fence line.

We picked $S$ with a look at this gas, and plumax had no such help. So take $S = 1$, where nothing is fitted. The gradient's recipe then has 1.28 in the middle by day, and 84 % within a factor of two. So it's the memory that makes most of the difference.

If you put day and night together, plumax's middle is 0.88, and nobody would worry. Two errors of opposite sign cancel. We had the same surprise with the curves in [3.2](#ftm-ground-and-lid-step-5).

(ftm-gusts-by-height-step-6)=
### Step 6: Look at the towers

Is it really the height? At 100 m we can look. The towers show where the gas is.

::::{figure}
:label: fig-ftm-gusts-by-height-towers

:::{anywidget} figures/gusts_by_height.mjs
:css: figures/start.css

{
  "figure": "towers",
  "alt": "Gas against height at 100 metres for three releases. In release 20, by day, the samplers have most of the gas near the ground and little above 10 metres. In release 25 they still have 40 percent of the lowest value there. plumax's recipe has too little near the ground and a tail far up, and the gradient's recipe follows the samplers"
}
:::

The gas on the towers at 100 m.
::::

These are three of the 48 releases with good towers, two by day and one at night. The numbers are gas over the leak in 0.001 s/m², scaled so that the towers agree with the samplers of the arc at 1.5 m. In release 20, by day, the lowest sampler at 0.5 m has 18.7. The gradient's recipe says 14.2 for the lowest metre, and plumax's 6.1. At 17.5 m it's the other way round: 0.4 on the tower, 0.4 by the gradient, and 1.2 by plumax. Take the middle of all 21 daytime releases, and plumax has 0.29 of the gas at the lowest sampler and 2.6 times the gas at the highest. The gradient has 0.86 and 1.1. So the gas that plumax misses at the ground is above our heads.

At night, in release 58, all the gas is below 5 m, and both recipes know that.

(ftm-gusts-by-height-step-7)=
### Step 7: The one number we picked

The Schmidt number $S$ is the only number that we took from the gas. We tried three, and let each half of the releases choose for the other half:

| $S$, day and night together | Middle | Within a factor of two | Typical factor |
|---|---|---|---|
| 1 | 1.26 | 87 % | 1.69 |
| 0.64 | 0.93 | 92 % | 1.47 |
| 0.5 | 0.79 | 94 % | 1.49 |

We took 0.64 from J. D. Wilson, who found it on this same plain with his own particle model [@wilson2015], and tried one value on each side. Both halves prefer it to 1. Between 0.64 and 0.5 the gas can hardly decide. So gas seems to mix up at least one and a half times as well as momentum does. But it's the same plain as Wilson's, so this isn't a second proof. And the gas was sulphur dioxide, which sticks to grass a little. Some of the "better mixing" could be gas that the grass took, though Wilson thinks that this is too little to explain it.

On the half that didn't choose, the typical factor is 1.47. Run as a walk, the same recipe gets 1.59. So the memory matters up and down too, but much less than the mixing $K$ does.

And sideways? Hanna's gusts across the wind give a plume that's 1.1 to 1.2 times as wide as the real one by day. At night it's only half as wide at 800 m. On cold nights the wind turns slowly to and fro, and no recipe with $u_*$ knows that. If you have a vane, use it, as in [5.1](#ftm-eddy-memory-step-5).

(ftm-gusts-by-height-code)=
## The code

After version 0.7.2, `HannaTurbulence` has the gradient's memory near the ground on a sunny day, without the fading towards the top, which changes almost nothing in this test (0.90 in the middle by day). `simulate_lagrangian` takes any object with a method `at(z)` that gives strengths and memories, so you can put the old memory back in a few lines and compare:

:::{dropdown} A memory that fits the ground
```python
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from plumax.lagrangian import HannaTurbulence, simulate_lagrangian

STAR, LENGTH, TOP, ROUGH = 0.3, -40.0, 1000.0, 0.008  # u*, L, top of the air, z0: a sunny day
LIFT = STAR * (TOP / (0.4 * -LENGTH)) ** (1 / 3)  # w*


class OneMemory(eqx.Module):
    """Hanna's gusts, with the memory of the mixed air at every height, as plumax had it."""

    hanna: HannaTurbulence

    def at(self, z):
        size, memory = self.hanna.at(z)
        return size, memory.at[..., 2].set(0.15 * TOP / size[..., 2])


def wind(t, place):
    """The wind over the plain: it grows with height, more slowly on a sunny day."""
    z = jnp.maximum(place[..., 2], 0.05)
    q = (1 - 16 * z / LENGTH) ** 0.25
    heat = 2 * jnp.log((1 + q) / 2) + jnp.log((1 + q**2) / 2) - 2 * jnp.arctan(q) + jnp.pi / 2
    u = STAR / 0.4 * (jnp.log(z / ROUGH) - heat)
    return jnp.stack([u, 0 * u, 0 * u], -1)


hanna = HannaTurbulence(STAR, TOP, LENGTH, LIFT, z_floor=0.05)
for name, air in {"up to 0.7.2": OneMemory(hanna), "plumax now": hanna}.items():
    gas = simulate_lagrangian(
        1.0, (0.0, 0.0, 0.5), air, (0, 420, 21), (-500, 500, 2), (0, 300, 100),
        n_particles=5000, t_end=300.0, dt=0.1, wind=wind, pbl_height=TOP,
    )["concentration"]
    wall = gas.sum("y") * 500  # kg/m2 over a leak of 1 kg/s: the gas across the wind
    low = [float(wall.sel(x=x, method="nearest")[0]) for x in (110.0, 210.0, 410.0)]
    print(f"{name:16s} 0 to 3 m up, at 110, 210 and 410 m:", np.round(1000 * np.array(low), 1))
    print(" " * 16, "memory at 2 m:", np.round(float(air.at(jnp.array([2.0]))[1][0, 2]), 1), "s")
```
:::

On this sunny day, which has 1,000 m of mixed air, the old memory at 2 m is 370 s and the new one 3.1 s. At 210 m downwind the lowest 3 m hold 6.0 against 13.4 (in 0.001 kg/m² for a leak of 1 kg/s).

**If your plumax is 0.7.2 or older, don't use its `HannaTurbulence` for a leak at the ground on a sunny day.** At night, or for the mixed air as a whole, it's fine. In newer versions take small steps near the ground: with a step of 1 s the new recipe says 0.79 of the gas on the plain, and with short ones 0.90.

(ftm-gusts-by-height-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| gusts up and down follow a bell | strong sun, when few warm columns rise fast and much air sinks slowly | a plume that touches down at the wrong place | a skewed recipe, or eddies, [chapter 6](#ftm-ch6) |
| flat land with one kind of ground | hills, a coast, a town | gusts that don't fit $u_*$ | measured gusts |
| we know $h$ | always a guess here | far away by day, gas that's too thin or too thick | a balloon, or ERA5, [2.3](#ftm-which-wind) |
| the ground takes no gas | gas that sticks or reacts | less gas far out | not a problem for methane |
| the same gusts all day | sunrise and sunset | a model that's wrong for an hour | weather that changes with time |

If you remember one thing: **particles in gusts that change with height need a push, or they gather where it's calm. Test that with mixed air. And then test again with real gas, because mixed air can't tell you that the memory is wrong.**

Next we ask how many particles all this takes: [5.3](#ftm-how-many-particles).

(ftm-gusts-by-height-words)=
## Words and symbols

:::{dropdown} Words

- **$w'$**: the gust up or down that a particle rides, in m/s.
- **$\sigma_w(z)$**: its strength at the height $z$, one standard deviation, in m/s.
- **$\tau_w(z)$**: its memory, in s.
- **$u_*$**: the friction velocity, how hard the wind rubs the ground, in m/s.
- **$L$**: the Obukhov length, in m. Negative over warm ground, positive over cold ground.
- **$h$**: the height of the mixed air, in m.
- **$K$**: the mixing, in m²/s.
- **$S$**: the turbulent Schmidt number, the mixing of momentum over the mixing of gas in neutral air.
- **The push**: the drift term that keeps mixed air mixed.
- **Well-mixed condition**: gas that is evenly mixed stays so.
- **Reflection**: a particle that hits the ground is turned around.
- **Typical factor**: $e$ to the root mean square of the error in logarithms.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-particles/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-particles). Project Prairie Grass is an open record.
