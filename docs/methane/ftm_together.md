---
title: "15.3 · Methane, water and surface, fitted together"
subtitle: "Follow the methane · find the gas"
short_title: "15.3 All three at once"
description: "Methane, water vapour and the colour of the ground each darken the light near 2.3 µm, and each can pass for another. We fit all three in 89,000 pixels of Dutch farmland, on two days a week apart. Crops stop looking like gas, and the water agrees with the weather model on how much it rose."
label: "ftm-together"
date: "2027-01-01"
keywords: ["methane", "water vapour", "surface reflectance", "joint retrieval", "optimal estimation", "ERA5", "Tanager-1", "farmland", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

There's no leak in this scene. It's spring in Flevoland: potatoes, tulips, wheat, bare soil. But if you retrieve methane and nothing else, every green field seems to hold 8,000 ppm·m more than the bare soil beside it, half as much as all the air above it. Crops are dark where methane is dark. So we put the other suspects into the state: the water vapour, and five smooth shapes for the ground. Now crops and bare soil agree within 130 ppm·m. We do the same with a picture from a week later. The methane stays the same within 0.7 %, although the water rose by 48 %, and the weather model says 48 %, too. The price: the answer as a whole is 10 % too low, both times. We look for the reason, and find the same leftover in both pictures.

+++

(ftm-together-problem)=
## The problem

The desert was kind to us. Its ground is nearly one colour, and its air is dry. Most places aren't like that. A field of wheat holds water and sugars, and both absorb near 2.3 µm. The air above has water vapour, and that absorbs there, too.

A satellite sees one thing: less light. **Which part of it is methane, when three causes can each play the other two?**

It's like the sea level of an altimeter. Tides, air pressure and eddies all raise the water, and the altimeter only sees the sum. You can't measure the eddy and ignore the rest. You solve for all of them together, or the tide ends up in your eddy.

### Running example: farmland

| | |
|:--|:--|
| place | Flevoland in the Netherlands, 300 by 300 pixels of about 30 m |
| days | 26 April and 3 May 2025, both with a clear sky |
| satellite | Tanager-1, 57 channels from 2,110 to 2,390 nm |
| light | a quarter of the desert's, so the noise is 0.7 % of it, not 0.3 % |
| known leaks | none |

No leak is what we want. Methane mixes well, so over ten kilometres of open fields a correct map is flat. **Everything we see in it is a mistake.** And it's the same place a week later, so a mistake of the ground will come back.

(ftm-together-idea)=
## The idea

**ELI5: who ate the cake?** Three children were in the kitchen, and a third of the cake is gone. If you only ask about one of them, that one ate it all. So ask about all three together. One always takes the cherries, one leaves crumbs, one cuts straight slices. Look at what's missing *and how*, and you can say who had how much. If two of them eat in the same way, you can't, and you should say so.

:::{prf:algorithm} A joint retrieval
:label: ftm-together-alg

**Input:** the light of a pixel, its noise, and the light model of [chapter 9](#ftm-sun-to-sensor).

1. Put every cause into the state ([Step 1](#ftm-together-step-1)).
2. Solve as in [15.1](#ftm-optimal-estimation-alg), with wide guesses ([Step 2](#ftm-together-step-2)).
3. Let the ground bend enough, and not more ([Step 3](#ftm-together-step-3)).
4. Look at what's left ([Step 4](#ftm-together-step-4)).
:::

(ftm-together-causes)=
## Three causes

(ftm-together-step-1)=
### Step 1: Everything into the state

::::{figure}
:label: fig-ftm-together-causes

:::{anywidget} figures/together.mjs
:css: figures/start.css

{
  "figure": "causes",
  "alt": "How the light changes from 2110 to 2390 nanometres when there's more methane, more water, or when the ground bends. Methane and water both get stronger towards 2370 nanometres, with teeth in different places. The ground is a smooth curve. A thick line shows the sum"
}
:::

Make the methane zero, and try to fake it with the other two.
::::

Methane and water both take more at long wavelengths. Only the teeth are in different places. The ground has no teeth at all, because solids absorb in broad, smooth bands. That's what makes the problem solvable: **gases are ragged, and ground is smooth.**

So write the logarithm of the light as a sum:

:::{important} The model of a pixel

$$
\begin{aligned}
\ln y_b &= \underbrace{f_b(w, \Delta X)}_{\text{the air}} + \varepsilon_b
\\
&\quad + \underbrace{\textstyle\sum_{k=0}^{K-1} c_k \, P_k(\lambda_b)}_{\text{the ground}}
\\[0.4em]
\mathbf{x} &= (w, \, \Delta X, \, c_0, \dots, c_{K-1})
\end{aligned}
$$ (ftm-together-eq-model)

$w$ is the logarithm of the water, over that of the standard atmosphere. $\Delta X$ is the methane beyond today's 1.9 ppm, in ppm·m at the ground. $P_k$ are Legendre polynomials: flat, tilted, bent, and so on. $f_b$ is the full light model, with a white ground.
:::

With $K = 5$ shapes that's 7 unknowns for 57 channels. The logarithm of the water keeps the water positive.

**One trick for speed.** The full model sums over 72,000 colours, and we have 180,000 pixels with a handful of steps each. So we run it on a grid of water and methane once, and put a polynomial through the answers. It's off by 0.005 % at most, and JAX takes its slopes. That's the stand-in of [9.5](#ftm-slopes-emulator), with two inputs.

(ftm-together-step-2)=
### Step 2: Solve, with one cause and with three

The guesses are wide: the water give or take a factor of two, the methane 50,000 ppm·m, the ground anything. So the averaging kernel is 1 to two digits for every unknown, and the light decides. Now we leave out causes and see who gets the blame.

::::{figure}
:label: fig-ftm-together-ways

:::{anywidget} figures/together.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "A map of fields about five kilometres wide. With gas as the only unknown, every green field reads far more than the middle pixel, and every bare one less. With water it's paler but the fields still show. With five shapes for the ground the fields are gone and only noise and thin stripes are left"
}
:::

First look at the fields. Then switch from left to right.
::::

Each time the state holds the gas and the ground's brightness. The rest is added:

| The state also has | pixels scatter by | crops, against bare soil |
|:--|--:|--:|
| nothing | 4,380 ppm·m | +8,140 |
| water | 1,890 | +1,270 |
| the ground's shapes | 802 | −28 |
| **both** | **775** | **−63** |

That's 26 April. On 3 May the last column goes from +7,630 at the top to +127 at the bottom.

With gas alone each crop is a plume. And it's a *convincing* one: the next week it's still there, and the two maps have a correlation of 0.91. Looking twice doesn't help against a mistake that repeats.

If only water may help, the map gets paler, and the fields still show.

**What does the water do for us, then?** From this table, next to nothing. Look at the two days:

| The state also has | middle pixel, 26 April | 3 May | change |
|:--|--:|--:|--:|
| the ground's shapes | −1,710 ppm·m | −900 | **+815** |
| both | −1,650 | −1,760 | **−113** |

Without water in the state we have to assume some, and we took the standard atmosphere's. On 26 April that was right by luck. On 3 May the air held 43 % more, and the retrieval called it methane: 815 ppm·m everywhere, 5 % of the column. A map doesn't show that, because it's the same in every pixel. **The ground makes false plumes, and the water makes a false level.** To compare two days you need both.

The change that's left is 0.7 % of the column. And some change is right. The air pressure fell from 1,023 to 1,011 hPa between the two days, so there was 1.2 % less air, and about 200 ppm·m less methane with it.

**How much can water fake?** Move the water by 10 % in the model, and let the other unknowns explain it. With only a brightness for the ground, they make 470 ppm·m of methane out of it. With five shapes it's 210.

(ftm-together-water)=
### A check that we didn't plan

The retrieval gives us the water, too. Nobody asked for it, but we can check it. ERA5, the weather model's record of the past [@hersbach2020], has the water above every place for every hour:

| | 26 April | 3 May | change |
|:--|--:|--:|--:|
| our retrieval, middle pixel | 13.8 kg/m² | 20.4 kg/m² | +48 % |
| ERA5, the same hour | 12.2 kg/m² | 18.1 kg/m² | +48 % |

The two know nothing of each other, and they agree on the change. Ours has 13 % more on both days, so it follows the change and its scale is off. (Don't take 13 % as a fixed correction: over the desert of 15.2 it's 24 %.) A good change and a wrong level: that's the theme of the rest of this page.

(ftm-together-limits)=
## Where it stops

(ftm-together-step-3)=
### Step 3: How freely may the ground bend?

Five shapes is a choice. We tried one to twelve.

::::{figure}
:label: fig-ftm-together-bends

:::{anywidget} figures/together.mjs
:css: figures/start.css

{
  "figure": "bends",
  "alt": "The scatter of the pixels against the number of shapes that the ground may have. With two it's 8200 ppm m, with five 770, and from eight on about 900 to 1000. The error bar that the retrieval gives jumps from 230 to 420 at the second shape and then rises slowly to 470"
}
:::

Point at a number. Watch the misfit and the crops, too.
::::

- **Too few**, and the crops' colour has nowhere to go but into the gas. Two shapes are even worse than one: a tilt without a bend makes the fit lean the wrong way.
- **Five or seven** does best. Six has the same scatter, but crops read 770 ppm·m less than bare soil.
- **Too many**, and the crops read too little. With ten it's 1,240 less. Our guess is that the shapes begin to copy methane's own broad band near 2.3 µm, but we haven't shown that.

Now look at the misfit. It falls all the way, from 33 to 2.5. So from eight shapes on the fit still gets better while the methane gets worse. **A better fit isn't a better answer.** If you had chosen the number of shapes by the misfit, you'd have taken twelve. We could choose five because we know what the truth looks like here: flat.

(ftm-together-step-4)=
### Step 4: What's left

With five shapes the misfit is 4.2 on the first day and 5.3 on the second. Noise alone would give 1. Here's the leftover, averaged over all pixels:

::::{figure}
:label: fig-ftm-together-leftover

:::{anywidget} figures/together.mjs
:css: figures/start.css

{
  "figure": "leftover",
  "alt": "The light that arrived over the best fit, averaged over all pixels, for both days. The two curves lie on top of each other and wiggle by 1 percent up and down from 2110 to 2390 nanometres"
}
:::

Two days, different water, the same fields. Same curve.
::::

Noise would average out to nothing over 89,000 pixels. This doesn't. It's up to 1.7 % in a channel, and the two days have a correlation of 0.97. So it isn't the weather, and it isn't noise. It's something that was the same on both days: the list of lines, the Sun's spectrum, the calibration of the instrument, or something in the ground of these fields that five smooth shapes can't follow. We can't tell which from this alone. And it's only one part of the misfit, because the rest differs from pixel to pixel.

It has consequences:

- **The level is wrong.** Our middle pixel says −1,650 ppm·m, so 10 % less methane than the air has. Nothing like that is real. The line list can be blamed for about 2.7 % ([7.3](#ftm-line-by-line)), and the rest is open.
- **The error bar is too small.** It says 441, and the pixels scatter by 775. An old remedy is to multiply by the root of the misfit: $441 \times \sqrt{4.2} = 904$. That's crude, and much nearer to the truth.
- **Differences are good.** Crops against soil, one day against another, a plume against the field beside it: there the wrong zero cancels.

To test the last point we put 2,000 ppm·m into 4,000 pixels on the computer. The retrieval found 1,939 more than before, 97 %. Most of what's missing has to do with the wrong zero. A model that believes in 10 % less methane thinks that the lines are less dark than they are, so it needs less gas for the same step.

(ftm-together-filter)=
### And the matched filter?

It reads the same fields with a scatter of 679 ppm·m, a bit better than our 775. And it has no physics for the ground at all. It learned the fields, the water and even the leftover from the scene itself, as in [15.2](#ftm-flat-prior). Its map is flat, and its zero is right by definition. So for *finding* a plume in these fields, the filter is still the better tool.

But it can't tell you that the water rose by 48 %, or that the methane of 3 May is that of 26 April. If all the air had 5 % more methane, it wouldn't notice.

(ftm-together-code)=
## The code

`radtrax` has no joint retrieval yet; it's [planned](https://github.com/jejjohnson/radtrax/issues/110). Until then it's a page of JAX. The block runs as it is, with two made-up gases, and with crops that are dark where methane is.

:::{dropdown} Gas, water and ground, for many pixels at once
```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)

# two made-up gases with ragged lines, seen in 57 channels
fine = np.linspace(2100, 2400, 12_000)                          # nm
centres = np.linspace(2110, 2390, 57)
bands = np.exp(-4 * np.log(2) * ((fine - centres[:, None]) / 5.3) ** 2)
bands = jnp.asarray(bands / bands.sum(1, keepdims=True))        # (B, N)


def lines(count, middle, width, strength):
    at, s = rng.normal(middle, width, count), rng.exponential(strength, count)
    return jnp.asarray((s * 0.02 / ((fine[:, None] - at) ** 2 + 0.02**2)).sum(1) * 0.02)


methane, water = lines(400, 2340, 45, 2.0), lines(250, 2390, 90, 2.0)
u = (centres - 2250) / 140
P = jnp.asarray(np.polynomial.legendre.legvander(u, 4))         # (B, 5)


def F(x, shapes):                                               # x: ln(water), gas / 10,000 ppm m, ground
    depth = (1 + 0.6 * x[1]) * methane + jnp.exp(x[0]) * water
    return jnp.log(bands @ jnp.exp(-2.3 * depth)) + P[:, :shapes] @ x[2:]


def retrieve(y, sigma, shapes, s_a, steps=6):
    x_a = jnp.zeros(2 + shapes).at[2].set((y - F(jnp.zeros(2 + shapes), shapes)).mean())
    prior = jnp.diag(s_a[: 2 + shapes] ** -2.0)
    slope = jax.jacfwd(lambda x: F(x, shapes))

    def step(x, _):
        J = slope(x)                                            # (B, D)
        H = J.T @ J / sigma**2 + prior
        pull = J.T @ (y - F(x, shapes)) / sigma**2 - prior @ (x - x_a)
        return x + jnp.linalg.solve(H, pull), None

    x, _ = jax.lax.scan(step, x_a, None, length=steps)
    J = slope(x)
    S = jnp.linalg.inv(J.T @ J / sigma**2 + prior)
    misfit = (((y - F(x, shapes)) / sigma) ** 2).sum() / (len(y) - len(x))
    return x, jnp.sqrt(jnp.diag(S)), misfit


# 300 fields without extra methane: half are crops, dark near 2,300 nm; the water is 40 % up
crops = jnp.arange(300) % 2
ground = -1.0 - 0.5 * crops[:, None] - 0.15 * crops[:, None] * jnp.exp(-0.5 * ((centres - 2320) / 60) ** 2)
air = F(jnp.r_[jnp.log(1.4), 0.0, jnp.zeros(5)], 5)
y = air + ground + 0.007 * rng.normal(size=(300, 57))           # ln(light)           (M, B)

wide, dry = jnp.r_[0.7, 5.0, jnp.full(5, 5.0)], jnp.r_[1e-6, 5.0, jnp.full(5, 5.0)]
for name, shapes, s_a in (("gas only", 1, dry), ("+ water", 1, wide), ("+ ground", 5, dry), ("all three", 5, wide)):
    x, sd, misfit = jax.vmap(lambda v: retrieve(v, 0.007, shapes, s_a))(y)
    gas = 1e4 * x[:, 1]
    print(f"{name:10s} soil {gas[crops == 0].mean():7,.0f}, crops {gas[crops == 1].mean():7,.0f} ppm m, each ±"
          f" {1e4 * sd[:, 1].mean():4.0f}; water x {jnp.exp(x[:, 0]).mean():.2f}, misfit {misfit.mean():5.1f}")
```
:::

(ftm-together-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground is smooth | some roofs, plastics, minerals with narrow bands | "plumes" with sharp edges that stay | look at the picture, add that spectrum as a shape |
| five shapes fit this land | a desert, a city | fields or streets in the map | try again where you know that there's no gas |
| no light is scattered on its way | haze, dust | a wrong level, by the ground's brightness | [9.4](#ftm-haze) |
| the plume is at the ground | gas at some height | a few percent off | a layer of its own, [9.3](#ftm-slab-or-layers) |
| the air's temperature is the standard one | a heatwave, high ground | a small false level | take it from a weather model |
| the model is right | always a little | the same leftover in every scene | learn it where there's no gas, as the filter does |

If you remember one thing: **put every suspect into the state, and don't trust a fit because it fits.**

That's the end of the chapter. We have the gas now, pixel by pixel, with an error bar. In [chapter 16](#ftm-ch16) a network looks at the whole picture at once.

(ftm-together-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_b$ | the light of channel $b$ | $\mathbb{R}_{>0}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $f_b$ | the logarithm of the light over white ground, from the light model | $\mathbb{R}^2 \to \mathbb{R}$ | — |
| $w$ | the logarithm of the water over the standard atmosphere's 14.2 kg/m² | $\mathbb{R}$ | — |
| $\Delta X$ | methane beyond 1.9 ppm, as if at the ground | $\mathbb{R}$ | ppm·m |
| $P_k$, $c_k$ | shape $k$ of the ground, and how much of it | $\mathbb{R}$ | — |
| $K$ | how many shapes | 5 | — |
| $\mathbf{x}$ | the state: water, gas, ground | $\mathbb{R}^{2 + K}$ | as above |
| $\varepsilon_b$ | the noise of the channel | $\mathbb{R}$ | — |

:::

:::{dropdown} Words

- **Joint retrieval**: solve for everything that changes the light, and not just for what you want.
- **Scatter**, here: half of the range that holds the middle two thirds of the pixels.
- **Misfit**: the squared leftover over what the noise allows, per degree of freedom. Noise alone gives 1. It's also called the reduced $\chi^2$.
- **Column water vapour**: all the water in the air above a square metre. 14 kg/m² would be 14 mm of rain.
- **Legendre polynomials**: a set of smooth curves, each with one more bend than the last.
:::

A joint state with the ground, the water and the instrument is how the imaging spectrometers of NASA are processed, by Thompson and others [@thompson2018]. In radtrax the pieces are planned as [optimal estimation](https://github.com/jejjohnson/radtrax/issues/110), [water vapour](https://github.com/jejjohnson/radtrax/issues/243) and [the surface](https://github.com/jejjohnson/radtrax/issues/244). The fits and the drawing code are in GeoBench, in [`reports/ftm-retrieval/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-retrieval). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The water and the pressure contain modified Copernicus Climate Change Service information, 2025.
