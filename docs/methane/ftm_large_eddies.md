---
title: "6.3 · A model that makes its own swirls"
subtitle: "Follow the methane · the gas in the wind"
short_title: "6.3 Large-eddy simulation"
description: "We heat the ground and let the air do the rest. Cubes of 25 m are enough to get rising columns of warm air, and a burst pipeline that looks like the pictures from space. Then we check it against aeroplanes and 134 real plumes."
label: "ftm-large-eddies"
date: "2027-01-02"
keywords: ["methane", "large-eddy simulation", "LES", "turbulence", "convective boundary layer", "Smagorinsky", "JAX"]
---

+++ {"part": "abstract"}

All models so far are told how the air swirls. This one isn't. We cut the air over the Permian Basin into cubes, warm the ground, and solve for the wind itself. It takes about a hundred lines of JAX. Within an hour of its own time, warm air gathers into columns that rise at up to 5 m/s, and cool air sinks between them. A burst pipeline in this air gives plumes with lumps, gaps and bends. We check the wind against a law that was measured from aeroplanes, and it holds to 6 % in the middle of the layer, but not close to the ground. Then we check the gas: 1 km away the plume in a picture is 155 m wide, 134 real plumes over landfills are 195 m, and the waving ribbon that we drew in [3.4](#ftm-wavy-axis) is 57. The price is high: 18 minutes on four cores for each hour of wind, where a plume formula needs less than a millisecond.

+++

(ftm-large-eddies-problem)=
## The problem

In [6.2](#ftm-closures) we learned that a recipe for the mixing works as long as the swirls are small. On a warm afternoon the largest ones are as tall as the whole warm layer, more than a kilometre. A plume that's 100 m wide doesn't get mixed by such a swirl. It gets carried away by it, as a whole.

A satellite sees exactly this. Its picture takes a fraction of a second. So it never sees the mean plume that chapters [3](#ftm-ch3) and 6.1 compute. It sees one throw of the dice.

It's the old story of ocean models. A coarse one needs a recipe for the rings of the Gulf Stream. Make the boxes small enough, and the rings are there, and you can count them on a map of sea level.

**What do we get if we let the model make its own swirls, and how do we know that they're real?**

### Running example: a burst pipeline

A gas pipeline in the Permian Basin has burst and lets go 10,000 kg/h. It's noon in the warm half of the year. For the weather we took the middle of all hours around noon at Midland, Texas, in 2024 when the wind blew with 2.5 to 3.5 m/s ([2.3](#ftm-which-wind) has the data): the sun puts 207 W/m² into the air, and the mixed layer is about 1.4 km deep. The mean wind in our box is 3.6 m/s.

(ftm-large-eddies-idea)=
## The idea

**ELI5: a pot of soup.** You want to know how the salt spreads in a pot of soup. You could look up "how well does soup mix". Or you put the pot on the stove and watch it boil. Bubbles rise here, cool soup sinks there, and the salt goes with them. You don't need to know anything about mixing, only how hot the stove is. You won't see the tiniest curls. But they don't carry the salt far anyway.

:::{prf:algorithm} A large-eddy simulation
:label: ftm-large-eddies-alg

**Input:** how warm the ground is, the mean wind, the depth of the layer, the cubes.

1. Start with still layers of air and a little noise.
2. In each step let the winds carry themselves, let warm air rise, and let the ground slow the lowest winds ([Step 1](#ftm-large-eddies-step-1)).
3. Give what is smaller than a cube to Smagorinsky's recipe ([6.2](#ftm-closures)).
4. Solve for the pressure, so that no air piles up anywhere.
5. Wait until the swirls don't depend on the start any more, about an hour. Then let go the gas.
6. Check the winds against measurements before you believe the gas, and check with larger cubes ([Step 2](#ftm-large-eddies-step-2), [Step 3](#ftm-large-eddies-step-3)).
:::

(ftm-large-eddies-air)=
## Air that swirls by itself

(ftm-large-eddies-step-1)=
### Step 1: Warm the ground

The unknowns are now the three winds $\mathbf{u}$ and the warmth $\theta$ in each cube:

$$
\begin{aligned}
\partial_t \mathbf{u} &= -\nabla \cdot (\mathbf{u}\, \mathbf{u}) - \nabla p \\
  &\quad + g\, \frac{\theta'}{\theta_0}\, \hat{\mathbf{z}} + \nabla \cdot (2 K \mathbf{S}) \\
\nabla \cdot \mathbf{u} &= 0
\end{aligned}
$$

Read it from the left. The wind changes because it carries itself along ($\mathbf{u}\,\mathbf{u}$), because the pressure pushes ($\nabla p$), because air that's warmer than its level by $\theta'$ rises, and because the swirls inside the cubes rub ($K\,\mathbf{S}$). The second line says that air can't pile up. The pressure is whatever it takes to make that true. Warmth and gas are then carried as in [6.1](#ftm-boxes).

Nothing in there says "make swirls of this size". We warm the ground and wait.

::::{figure}
:label: fig-ftm-large-eddies-sky

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "sky",
  "alt": "The air in a slice from the ground to 2 kilometres. Narrow orange columns of rising air reach from the ground to 1.3 kilometres, with wide blue areas of sinking air between them. Above 1.4 kilometres hardly anything moves"
}
:::

The wind up and down at one moment. From above you see how the columns hang together.
::::

The air rises in narrow columns and sinks slowly in between. From above, close to the ground, the rising air forms a net, and at 600 m only the knots of the net are left. Glider pilots live from these knots. Oceanographers know the same picture upside down: on a cold winter day in the Labrador Sea the surface loses its warmth, and cold water sinks in narrow plumes.

We typed in none of this. That's what a large-eddy simulation has and the other models don't.

(ftm-large-eddies-step-2)=
### Step 2: Ask the aeroplanes

Pretty pictures prove nothing. So how strong should the swirls be?

There's a natural speed for warm air in a layer of depth $h$. With a heat flow $H$ at the ground (in K m s⁻¹) it's

$$
w_* = \Big( \frac{g}{\theta_0}\, H\, h \Big)^{1/3}
$$

and here it's 2.1 m/s. Lenschow and his colleagues flew through such layers over the sea and found that the strength of the upward wind, its variance, follows one curve when you count heights in $h$ and speeds in $w_*$ [@lenschow1980]:

$$
\frac{\overline{w^2}}{w_*^2} = 1.8 \Big(\frac{z}{h}\Big)^{2/3} \Big(1 - 0.8\, \frac{z}{h}\Big)^2
$$

::::{figure}
:label: fig-ftm-large-eddies-heights

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "heights",
  "alt": "The strength of the upward wind at each height. The law rises from the ground to 2.0 square metres per square second at 450 metres and falls to the lid. Cubes of 25 and 50 metres follow it, and cubes of 100 metres stay below it near the ground"
}
:::

Our cubes against the law from the aeroplanes.
::::

From 350 to 850 m the finest run stays within 6 % of the law, and we never told it the law. Cubes of 50 m do just as well. Close to the ground we're short: 18 % at 100 m, and more further down, because swirls there are small. Near the lid we have too much, 10 to 25 %. With cubes of 100 m the whole lower half is too weak.

(ftm-large-eddies-step-3)=
### Step 3: What the cubes can't see

::::{figure}
:label: fig-ftm-large-eddies-sizes

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "How strong the swirls of each size are, halfway up, in powers of ten. All three runs agree for swirls of 500 metres and more. Below about six cubes each run falls off steeply, the 100 metre one first"
}
:::

Halfway up. The dashed line is how energy is handed down from large swirls to small ones.
::::

Large swirls break into smaller ones, and these into still smaller ones. Nature hands down the energy so that the strength at each size goes like size^(2/3). Our runs follow that line for a while. And then they drop, because of the cubes: the run with cubes of 100 m leaves the line at about 600 m, the one with 50 m at 300 m, and the one with 25 m at 150 m. That's six cubes each time. So "cubes of 25 m" doesn't mean that we see swirls of 25 m. We see those of 150 m and more.

It's the same with sea level maps. Altimeter maps on a grid of 25 km don't show rings of 25 km. What they really resolve is several times coarser.

Halfway up this doesn't matter, because nearly all the work is done by swirls that we see: the recipe for the small ones carries less than 1 % of the heat. At 25 m above the ground the recipe and the smoothing of our scheme together carry two fifths. There the swirls are as small as their height, and no cube sees them. **A large-eddy simulation is good in the middle of the layer and leans on its recipe at the ground.** And that's where the leak is.

(ftm-large-eddies-gas)=
## A pipeline bursts

(ftm-large-eddies-step-4)=
### Step 4: Look at it

::::{figure}
:label: fig-ftm-large-eddies-pictures

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "The plume of the burst pipeline from above, one picture a minute. It has thick lumps, thin places and bends, and its shape is new after a few minutes. The mean of 400 pictures is a smooth fan"
}
:::

30 minutes in cubes of 25 m. Then press "the mean".
::::

Move the slider. There are lumps where a column of warm air has pulled the gas together, and thin places where sinking air has pushed it apart. Some gas even goes upwind for a while. Real pictures look like this, and it's why a bell shape fits them so badly ([20.1](#ftm-fit-plume)).

Then press "the mean". 400 pictures make a smooth fan, and that one is the plume of chapter [3](#ftm-ch3). **Nobody has ever seen it.**

(ftm-large-eddies-step-5)=
### Step 5: Is it wide enough?

::::{figure}
:label: fig-ftm-large-eddies-widths

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "The width of the gas in one picture up to 3 kilometres. Large eddies give 155 metres at 1 kilometre, the middle plume over a landfill 195, and the waving ribbon of tutorial 3.4 only 57. In the second view the mean plume of the large eddies is wider than Briggs' curves A and B"
}
:::

One picture, and the mean.
::::

In [3.4](#ftm-wavy-axis) we needed plumes that wave, and we didn't have a model for the wind. So we drew random waves and hung a thin ribbon of gas on them. How good was that?

- **The waving was about right.** Draw a straight line to the middle of a plume's gas. At 1 km the ribbon strays from it by 199 m, a plume in the large eddies by 250 m, and the real plumes over landfills by 157 m.
- **The ribbon was much too thin.** It's 57 m wide at 1 km. In the large eddies it's 155 m, and over landfills 195.

The real ones aren't a perfect judge. A landfill is a few hundred metres wide itself: its plume is already 170 m wide after 300 m. And the satellite's software cuts off the faint edges. We took the 134 plumes that can be followed over 3 km, in winds of 2 to 6 m/s. Still, 57 m isn't what they look like, and 155 m is much closer.

If you train a network to find plumes in pictures ([chapter 16](#ftm-ch16)), this matters. Thin ribbons are easy to see, because their gas is so thick. Real plumes are wider, so they're fainter.

Now look at the mean. It's 327 m wide at 1 km, where Briggs' curve says 210 m for the sunniest letter, A, and 153 m for B. Golder's rule puts this afternoon on the border between the two. So the letters are too narrow for a day with a weak wind and a lot of sun. That fits what was seen in the field: at CONDORS, an experiment that followed plumes in such layers with radar and lidar, the sideways width grew about like $0.6\, w_*\, t$, and more slowly than that for gas from the ground [@briggs1993]. That's 345 m at 1 km, as an upper end.

Don't take the 327 too exactly, though. The run with cubes of 50 m says 257 m. That isn't the cubes' fault alone: 100 minutes hold only a handful of the largest swirls, and each run catches others. Both are wider than the letters.

(ftm-large-eddies-step-6)=
### Step 6: How often do you have to look?

::::{figure}
:label: fig-ftm-large-eddies-few

:::{anywidget} figures/large_eddies.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "How far the mean of a few pictures is from the mean of all, in percent. One picture is 156 percent off, 16 are 37 percent off, and it falls like one over the square root of the number"
}
:::

Pictures from different leaks, or ten minutes apart.
::::

One picture is 156 % off the mean plume. That isn't noise in the instrument, it's the air. 16 pictures are still 37 % off. In [4.3](#ftm-random-paths) random gusts gave 142 and 54 %. So whoever compares one overpass with a mean plume should expect to be off by more than the plume itself, pixel by pixel. That's why chapters [19](#ftm-ch19) and [20](#ftm-ch20) add up gas instead of comparing pixels.

(ftm-large-eddies-step-7)=
### Step 7: What it costs, and what it can't do

| Cubes | How many | One hour of wind takes |
|---|---|---|
| 100 m | 46,080 | 5 seconds |
| 50 m | 368,640 | 40 seconds |
| 25 m | 2,949,120 | 18 minutes |

(Four cores, no graphics card, in JAX, with one gas.) In theory each halving costs 16 times as much. From 50 to 25 m it's 27 times, because three million cubes don't fit into the processor's fast memory any more. Cubes of 12.5 m would take a night for each hour.

What it can't do:

- **It isn't your afternoon.** The swirls have the right size and strength, but not the right place. Start with other noise and the columns stand elsewhere. Use it for "what could a plume look like", and not for "where was the gas at 14:05".
- **It can't see the valve.** All gas starts in a cube of 25 m, and the first 100 or 200 m are the recipe's work and not the swirls'.
- **It knows one kind of weather.** On a clear night the largest swirls are a few metres. Then you'd need cubes of a metre or two.

(ftm-large-eddies-code)=
## The code

plumax has no model for this (`plumax.les_fvm` carries gas in a wind that you give it). So here's a whole one, with cubes of 100 m. It needs about 20 seconds on four cores. The run of this page does the same with more care: an exact drag in warm air, $K$ that knows the layers, and a gas step that never goes below zero.

:::{dropdown} A large-eddy simulation in JAX
```python
import jax
import jax.numpy as jnp
import numpy as np

SIZE, N, HIGH, STEP = 100.0, 48, 20, 8.0       # m, cubes along a side, cubes upwards, s
HEAT, WIND, ROUGH, LID = 0.19, 3.6, 0.05, 1300.0   # K m/s, m/s, m, m
WARM, KAPPA = 299.0, 0.4
# axes of an array [z, y, x]. The winds sit on the walls ahead of each cube. Everything is
# periodic, also upwards, but no wind goes through the wall between the top and the floor.
AXES = (2, 1, 0)
up, down = (lambda f, a: jnp.roll(f, -1, a)), (lambda f, a: jnp.roll(f, 1, a))
shut = lambda f: f.at[-1].set(0.0)
z = ((jnp.arange(HIGH) + 0.5) * SIZE)[:, None, None]


def pressure(wind):
    """Take away what makes the winds pile up: a Poisson equation, solved with waves."""
    gap = sum((w - down(w, a)) / SIZE for w, a in zip(wind, AXES))
    hat = jnp.fft.fft2(jax.scipy.fft.dct(gap, axis=0))
    k = lambda n, m: (2 - 2 * jnp.cos(np.pi * jnp.arange(n) * m / n)) / SIZE**2
    lam = -(k(HIGH, 1)[:, None, None] + k(N, 2)[:, None] + k(N, 2))
    hat = jnp.where(lam == 0, 0, hat / jnp.where(lam == 0, 1, lam))
    p = jax.scipy.fft.idct(jnp.fft.ifft2(hat).real, axis=0)
    u, v, w = (w - (up(p, a) - p) / SIZE for w, a in zip(wind, AXES))
    return u, v, shut(w)


def strain(wind):
    """How much the winds bend each cube: in its middle, and on its edges."""
    own = [(w - down(w, a)) / SIZE for w, a in zip(wind, AXES)]
    side = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        s = (up(wind[i], AXES[j]) - wind[i] + up(wind[j], AXES[i]) - wind[j]) / SIZE
        side[i, j] = shut(s) if j == 2 else s
    around = lambda f, a, b: (f + down(f, a) + down(f, b) + down(down(f, a), b)) / 4
    total = 2 * sum(s**2 for s in own) + sum(around(s**2, AXES[i], AXES[j]) for (i, j), s in side.items())
    return own, side, jnp.sqrt(total)


def carried(f, wind, k):
    """What the winds and the small swirls do to warmth or gas: no new highs or lows."""
    out = 0.0
    for w, a in zip(wind, AXES):
        step, back, on = up(f, a) - f, f - down(f, a), up(up(f, a), a) - up(f, a)
        bend = lambda p: jnp.where(p * step > 0, p * step / jnp.where(p * step > 0, p + step, 1), 0)
        mix = (k + up(k, a)) / 2
        flux = w * jnp.where(w > 0, f + bend(back), up(f, a) - bend(on)) - (shut(mix) if a == 0 else mix) * step / SIZE
        out = out - (flux - down(flux, a)) / SIZE
    return out


def change(state):
    *wind, warm, gas = state
    own, side, total = strain(wind)
    k = 1 / (1 / (0.18 * SIZE) ** 2 + 1 / (KAPPA * z) ** 2) * total          # Smagorinsky
    out = [0.0, 0.0, 0.0]
    for i, a in enumerate(AXES):
        push = ((wind[i] + down(wind[i], a)) / 2) ** 2 - 2 * k * own[i]
        out[i] = out[i] - (up(push, a) - push) / SIZE
        for j, b in enumerate(AXES):
            if i != j:
                mix = (k + up(k, a) + up(k, b) + up(up(k, a), b)) / 4
                flux = (wind[i] + up(wind[i], b)) * (wind[j] + up(wind[j], a)) / 4 - mix * side[min(i, j), max(i, j)]
                flux = shut(flux) if 0 in (a, b) else flux
                out[i] = out[i] - (flux - down(flux, b)) / SIZE
    lift = 9.81 / WARM * (warm - warm.mean((1, 2), keepdims=True))
    out[2] = out[2] + (lift + up(lift, 0)) / 2
    drag = (KAPPA / jnp.log(SIZE / 2 / ROUGH)) ** 2 * jnp.hypot(wind[0][0], wind[1][0]) / SIZE
    out[0], out[1] = (o.at[0].add(-drag * w[0]) for o, w in zip(out[:2], wind))
    calm = jnp.clip((z / SIZE / HIGH - 0.8) / 0.2, 0, 1) ** 2 / 60             # no waves under the top
    out = [o - calm * (w - w.mean((1, 2), keepdims=True)) for o, w in zip(out, wind)]
    warmer = carried(warm, wind, 3 * k).at[0].add(HEAT / SIZE)
    return *out, warmer, carried(gas, wind, 3 * k).at[0, N // 2, 4].add(1.0)


def tidy(s):
    u, v, w, warm, gas = s
    low = (z < 1600)
    u, v = (f - (f * low).sum() / low.sum() / N**2 + m for f, m in ((u, WIND), (v, 0.0)))
    return *pressure((u, v, shut(w))), warm, gas.at[:, :, -2:].set(0.0)        # gas leaves in the east


@jax.jit
def march(state):
    def one(s, _):
        now = s
        for a, b in ((0, 1), (0.75, 0.25), (1 / 3, 2 / 3)):
            now = tidy([a * p + b * (q + STEP * r) for p, q, r in zip(s, now, change(now))])
        return now, (now[2] ** 2).mean((1, 2))
    return jax.lax.scan(one, state, None, length=225)                          # half an hour


rng = np.random.default_rng(0)
warm = WARM + jnp.where(z > LID, 3 + 0.006 * (z - LID), 0.1 * rng.normal(size=(HIGH, N, N)))
state = [jnp.full(warm.shape, WIND), *jnp.zeros((2, *warm.shape)), warm, jnp.zeros(warm.shape)]
picture = []
for half in range(6):
    state, lively = march(tidy(state))
    picture.append(state[4].sum(0))

deep = 1400.0
fast = (9.81 / WARM * HEAT * deep) ** (1 / 3)
x = (np.arange(HIGH) + 1) * SIZE / deep
law = 1.8 * x ** (2 / 3) * (1 - 0.8 * x) ** 2
print("height, m     ", *(f"{int(v * deep):5d}" for v in x[[1, 3, 6, 9]]))
print("these cubes   ", *(f"{float(v):5.2f}" for v in (lively.mean(0) / fast**2)[jnp.array([1, 3, 6, 9])]))
print("the law       ", *(f"{v:5.2f}" for v in law[[1, 3, 6, 9]]))
w = np.asarray(state[2])[5]
print(f"600 m up, {100 * (w > 0).mean():.0f} % of the air goes up, by {w.max():.1f} m/s at most; down by {-w.min():.1f}")
y = (np.arange(N) - N // 2) * SIZE
for words, c in {"one picture": picture[-1], "the mean of 4": sum(picture[2:])}.items():
    c = np.asarray(c)[:, 14]                                                   # 1 km from the leak
    m = (c * y).sum() / c.sum()
    print(f"{words:14s} 1 km away: {np.sqrt((c * (y - m) ** 2).sum() / c.sum()):.0f} m wide, {m:.0f} m off the line")
```
:::

It prints

```text
height, m        200   400   700  1000
these cubes     0.29  0.37  0.35  0.25
the law         0.39  0.46  0.41  0.26
600 m up, 36 % of the air goes up, by 5.2 m/s at most; down by 3.0
one picture    1 km away: 281 m wide, 267 m off the line
the mean of 4  1 km away: 230 m wide, 114 m off the line
```

With cubes this large the upward wind is up to a quarter too weak in the lower half, and a picture is nearly twice as wide as with cubes of 25 m. So use it to see how such a model works, and not for its numbers.

(ftm-large-eddies-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the large swirls are several cubes wide | clear nights, strong wind near the ground | swirls that are too weak, or none | smaller cubes, or Monin and Obukhov ([6.2](#ftm-closures)) |
| the box is wider than the swirls | layers of 2 km and more | columns that line up with their own copies | a box of at least three times the depth |
| gas may leave to the sides | a box that repeats itself | the plume meets its own tail | take the gas out upwind of the leak, as we do |
| flat, even ground | hills, a lake, a town | nothing warns you | a model with a real surface |
| the sun doesn't change | runs of several hours | a layer that grows | heat and depth that follow the day |
| you need one throw of the dice | you need *the* plume of 14:05 | bends in the wrong places | the wind of that moment ([4.2](#ftm-film)) |

If you remember one thing: **a large-eddy simulation gives you pictures and not only means. Believe its winds after you've checked them against a measured law, and count on swirls of about six cubes and more.**

Next: one leak through all five models. That's [6.4](#ftm-five-models).

(ftm-large-eddies-words)=
## Words and symbols

:::{dropdown} Words

- **Large-eddy simulation**: a model that solves for the swirls that are larger than its cubes, and has a recipe for the rest.
- **$\mathbf{u}$, $w$**: the wind, and its part that goes up, in m s⁻¹.
- **$p$**: the pressure, divided by the density of the air, in m² s⁻².
- **$\theta$**: the warmth of the air, as if it were brought down to the ground, in K. $\theta'$ is how much warmer than its level it is, $\theta_0$ is 299 K.
- **$\hat{\mathbf{z}}$**: upwards.
- **$\mathbf{S}$**: how the wind differs between neighbouring cubes, in 1/s.
- **$K$**: the mixing by what is smaller than a cube, in m² s⁻¹.
- **$g$**: 9.81 m s⁻².
- **$h$**: the depth of the warm layer, in m.
- **$H$**: the heat that the ground gives to the air, in K m s⁻¹: 207 W m⁻² are 0.19.
- **$w_*$**: the natural speed of rising air, in m s⁻¹.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-large-eddies/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-large-eddies).
