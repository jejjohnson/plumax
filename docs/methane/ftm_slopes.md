---
title: "9.5 · Jacobians, and an emulator of the whole model"
subtitle: "Follow the methane · the light through the gas"
short_title: "9.5 Slopes and an emulator"
description: "Two questions to the full model. How much does each band move when one layer gets more methane? JAX answers in one pass, and it tells us that a kilogram near the ground counts up to three times as much as one at 20 km. And can a small network copy the model? Yes, and it needs ten times fewer runs if you show it the slopes too."
label: "ftm-slopes"
date: "2026-12-31"
keywords: ["methane", "Jacobian", "averaging kernel", "automatic differentiation", "emulator", "surrogate", "Sobolev training", "neural network", "JAX", "radtrax"]
abbreviations:
  JAX: a library for fast maths in Python that can also differentiate
---

+++ {"part": "abstract"}

A model tells you the light for a given gas. A retrieval wants the opposite, and to go backwards it needs the *slopes*: how much does each band move when one thing changes? We get them from JAX in one pass, and check them against a formula and against small steps. They show that satellites hear a kilogram near the ground better than one high up, 1.16 against 0.66 for EMIT and 1.23 against 0.40 for TROPOMI. Then we make the model fast. A network with 3,227 numbers copies ten layers and five gases for any plume, weather and Sun in a wide box. Taught with 30 runs *and their slopes*, it's as good at the plume as one taught with 300 runs without them. It runs in your browser, further down.

+++

(ftm-slopes-problem)=
## The problem

We have the full model now. Put in an atmosphere and get out the bands. But the satellite gives us the bands, and we want the gas. So we have to run it backwards, and that works in small steps: guess, look at the misfit, and move the gas so that it shrinks. For that you need to know **which way is down**.

That's a slope. Oceanographers who do data assimilation know the problem: 4D-Var needs the **adjoint** of the ocean model, and people have spent years writing adjoints by hand. We won't write any.

The second problem is time. An image has a million pixels, and each needs several runs. Even with ten layers a run takes us about 10 ms, so an image would take nearly three hours for each step. **Can we have the model and its slopes for next to nothing?**

### Running example: a desert scene

The desert of [9.2](#ftm-sun-to-sensor), with the Sun at 35° and a satellite straight above. For the slopes we take the bands of the satellites, and for the emulator eleven bands like EMIT's, from 2,280 to 2,354 nm.

(ftm-slopes-idea)=
## The idea

**ELI5: a hill in the fog.** You're on a hill in thick fog, and you want to go down. You could walk ten steps in every direction and compare the heights. Or you feel with your foot how the ground tilts, and you know at once. The second way is a slope.

And if a friend wants to draw a map of the hill from what you tell them? "It's 300 m high here" helps. "It's 300 m high here, *and it falls steeply to the east*" helps a lot more. That's the trick of the second half.

:::{prf:algorithm} Slopes, and a copy that knows them
:label: ftm-slopes-alg

**Input:** the model $\mathbf{F}$ from the state of the air to the bands.

1. Differentiate $\ln y_b$ by the methane in each layer, in one backward pass ([Step 1](#ftm-slopes-step-1)).
2. Check it against the formula and against small steps ([Step 2](#ftm-slopes-step-2)).
3. Run the model for some hundred states, and keep the values and the slopes ([Step 3](#ftm-slopes-step-3)).
4. Fit a small network to both ([Step 4](#ftm-slopes-step-4)).
5. Test it on states it hasn't seen, inside and outside the box ([Step 5](#ftm-slopes-step-5)).
:::

(ftm-slopes-jacobian)=
## The slopes

(ftm-slopes-step-1)=
### Step 1: One pass of JAX

The **Jacobian** is the table of all slopes, one row for each band and one column for each layer:

$$
\begin{aligned}
J_{bl} &= \frac{\partial \ln y_b}{\partial X_l}
\end{aligned}
$$ (ftm-slopes-eq-jacobian)

We take the logarithm of the light, so $-J_{bl}$ is the *share* of band $b$'s light that one more kg m⁻² in layer $l$ would take.

There are 49 layers and only a few bands. So we go backwards through the model: start at one band, and ask what it depended on. One backward pass gives a whole row, all 49 layers at once. It's called **reverse mode**, and it's what trains neural networks. In JAX it's `jax.jacrev`.

::::{figure}
:label: fig-ftm-slopes-kernels

:::{anywidget} figures/slopes.mjs
:css: figures/start.css

{
  "figure": "kernels",
  "alt": "How much a kilogram of methane counts at each altitude, against its mean over the column, for four satellites and a colour between the lines. All curves are above 1 near the ground and below it above 9 kilometres. TROPOMI falls to 0.3 at 26 kilometres, Sentinel-2 only to 0.67. The colour between the lines falls fastest at first, from 1.47 at the ground to half at 16 kilometres"
}
:::

Point at an altitude.
::::

| 1 kg at … | S2 B12 | EMIT | GHGSat | TROPOMI | Between |
|--:|--:|--:|--:|--:|--:|
| the ground | 1.18 | 1.16 | 1.24 | 1.23 | 1.47 |
| 5 km | 1.04 | 1.05 | 1.06 | 1.10 | 1.02 |
| 10 km | 0.88 | 0.91 | 0.86 | 0.89 | 0.71 |
| 20 km | 0.70 | 0.66 | 0.56 | 0.40 | 0.48 |

*The numbers are relative: 1 is a kilogram that's spread over the whole column. S2 B12 is Sentinel-2's band 12, and the last column a colour between the lines.*

It's 9.1 in one picture. High up the lines are needles, and their colours are black already. More gas there finds nothing to take. Near the ground collisions spread the same gas over fresh colours. Between the lines nothing is black, and the curve falls for the other half of the reason: in thin air the feet of a line are narrow, and don't reach that far.

That's good news for us. **Leaks are at the ground, where satellites hear best.** It also explains the reader of [9.4](#ftm-haze-step-4), who found 125 ppb for a plume of 113. It thought that the new gas was spread over the whole column, and this gas counted more than that.

(ftm-slopes-step-2)=
### Step 2: Can you trust it?

Never believe a slope that you haven't checked. For light without scattering there's a formula for it. Differentiate the mean of $e^{-A\tau}$ under the integral:

:::{important} The slope of a band, by hand

$$
\begin{aligned}
J_{bl} &= -A \, \frac{\left\langle k_l \, E \, e^{-A \tau} \right\rangle_b}{\left\langle E \, e^{-A \tau} \right\rangle_b}
\end{aligned}
$$ (ftm-slopes-eq-hand)

It's the mean absorption of layer $l$, weighed with **the light that's left**. A colour that's black has no vote.
:::

Two checks, in all bands. The formula covers all layers, and the steps four of them:

| JAX against … | Largest difference |
|:--|--:|
| the formula | 1 part in 10¹⁴ |
| a step of ±0.1 % in a layer's methane | 4 parts in 10⁹ |

The steps are the test that always works, also when there's no formula. Get into the habit.

(ftm-slopes-emulator)=
## The copy

(ftm-slopes-step-3)=
### Step 3: Runs to learn from

An **emulator** is a cheap function that gives the same answers as an expensive one, in the places where you need them. So first we say where that is. Six numbers describe a pixel:

| Number | From | To |
|:--|--:|--:|
| plume at the ground | 0 | 10,000 ppm·m |
| methane of the air | 1.71 | 2.09 ppm |
| water vapour, over the standard atmosphere's | 0.2 | 3 |
| air warmer than the standard by | −15 °C | +15 °C |
| pressure at the ground | 0.80 | 1.02 atm |
| the Sun, from straight up | 10° | 65° |

We put 1,000 points into that box, spread evenly with a Sobol sequence, and run the full model at each. It has ten layers, because [9.3](#ftm-slab-or-layers-step-3) says that's enough. The ground isn't in the list. It's a factor in front, and we can multiply by it afterwards.

At each point we also keep the six slopes, from JAX's **forward mode**. They aren't free: a run with all six slopes takes us about as long as four runs. With small steps to both sides it would be twelve runs more.

(ftm-slopes-step-4)=
### Step 4: Fit the values and the slopes

The network is tiny. Six numbers go in, two layers of 48 `tanh` follow, and eleven bands come out. That's 3,227 weights. The usual way is to fit the values. We add the slopes to the loss. Each value counts over its spread $\sigma$, and each slope over its usual size $s$:

:::{important} Teach it both

$$
\begin{aligned}
\mathcal{L}(\boldsymbol\theta) &= \underbrace{\overline{\left( \frac{f_{\boldsymbol\theta}(\mathbf{x}) - \mathbf{F}(\mathbf{x})}{\sigma} \right)^2}}_{\text{values}} \\
&+ \underbrace{\overline{\left( \frac{\nabla f_{\boldsymbol\theta}(\mathbf{x}) - \nabla \mathbf{F}(\mathbf{x})}{s} \right)^2}}_{\text{slopes}}
\end{aligned}
$$ (ftm-slopes-eq-loss)

It has a name, **Sobolev training** [@czarnecki2017]. Each run now teaches 7 numbers for each band, and not 1.
:::

Here it is. The network below runs in your browser, with the weights from our fit:

::::{figure}
:label: fig-ftm-slopes-network

:::{anywidget} figures/slopes.mjs
:css: figures/start.css

{
  "figure": "network",
  "alt": "Six sliders and the light that the air takes in eleven bands from 2280 to 2354 nanometres. On an ordinary day the bands take between 13 and 37 percent. With a plume of 5000 parts per million metre and warmer air every band takes more, the most beyond 2340 nanometres"
}
:::

Move the sliders. Each time the copy is worked out anew.
::::

In a batch it takes less than a microsecond for each pixel, so a million of them take under a second. That's some ten thousand times faster than the model.

(ftm-slopes-step-5)=
### Step 5: How good is it, and where does it fail?

We test it on 300 states that it hasn't seen. We compare it with two others: the same network taught with values only, and a quadratic, which is what you'd try first.

::::{figure}
:label: fig-ftm-slopes-learn

:::{anywidget} figures/slopes.mjs
:css: figures/start.css

{
  "figure": "learn",
  "alt": "The typical error against the number of runs, 30 to 1000, both in powers of ten. For the light, the quadratic stops at 0.2 percent, the network with values only goes from 0.4 to 0.02 percent, and the one with slopes from 0.02 to 0.008 percent. For the plume's slope the order is the same. In air that is too warm all of them are worse, and more runs no longer help"
}
:::

Switch between the light and the plume's slope, and between the box and air that's too warm.
::::

| Runs | Taught with | The light is off by | The plume's slope is off by | A plume is misread by |
|--:|:--|--:|--:|--:|
| 30 | values only | 0.39 % | 11 % | 419 ppm·m |
| 30 | **values and slopes** | **0.02 %** | **0.8 %** | **19 ppm·m** |
| 300 | values only | 0.02 % | 1.0 % | 19 ppm·m |
| 300 | values and slopes | 0.009 % | 0.4 % | 8 ppm·m |
| 1,000 | a quadratic | 0.2 % | 3 % | 239 ppm·m |

*Typical errors (medians). The last column is the plume that you'd find in a scene without one, only because the copy isn't perfect.*

Read the second and the third row together. **Thirty runs with slopes are as good as three hundred without.** With their slopes the thirty cost about as much as 120 plain ones, so you still save more than half of the time.

And look at the first row. The light was right to 0.4 %, which sounds fine. The slope was off by 11 %, and the plume by 419 ppm·m. An emulator can be good at the values and bad at the slopes, and a retrieval lives on the slopes. So **always test the slopes too**.

::::{figure}
:label: fig-ftm-slopes-said

:::{anywidget} figures/slopes.mjs
:css: figures/start.css

{
  "figure": "said",
  "alt": "The error of the plume's slope at 2347 nanometres for 300 test states, for two networks that learned from 1000 runs. The one that saw values only scatters by up to 4 percent. The one that saw the slopes too stays mostly within 1 percent"
}
:::

Both networks learned from 1,000 runs.
::::

**Outside the box it's worse, and it doesn't say so.** We tried air that's 15 to 30 °C warmer than the standard. The network was never shown such air, and its light is off by 0.13 % in place of 0.01 %. That's fifteen times worse, and more runs inside the box don't help. No warning comes with it. So check that a pixel is inside the box before you ask.

(ftm-slopes-code)=
## The code

First the slopes by layer, then a small emulator with two inputs. The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page.

:::{dropdown} Slopes from JAX, and a copy that learns them
```python
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from radtrax import ForwardModel
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard
from radtrax.instrument import BandInstrument
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table
from radtrax.surface import Lambertian

jax.config.update("jax_enable_x64", True)

air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)
opacity = TableOpacity.from_datasets({"CH4": synthetic_table().isel(wavenumber=slice(None, None, 10))})
centres = jnp.linspace(2305.0, 2345.0, 6)                       # nm
bands = jnp.exp(-4 * jnp.log(2) * ((1e7 / opacity.nu_cm - centres[:, None]) / 8.8) ** 2)
model = ForwardModel(opacity, BeerLambert(), BandInstrument(opacity.nu_cm, bands / bands.sum(1, keepdims=True)))
ground, angles = Lambertian(0.5), ViewingGeometry.from_angles(35.0, 0.0)


# 1. how much each band moves when a layer gets 1 % more methane
def log_light(times):                                           # (L,) -> (B,)
    return jnp.log(model(air.with_vmr("CH4", air.vmr["CH4"] * times), ground, angles))


J = jax.jit(jax.jacrev(log_light))(jnp.ones(air.n_layers))      # (B, L)
per_kg = J / air.air_column()                                   # the same, for the same amount of gas
print("a kilogram at 0, 10 and 20 km, against the ground:", (per_kg[1] / per_kg[1, 0])[jnp.array([0, 10, 20])].round(2))


# 2. a small network that copies the model for two numbers: methane, and heat
def slow(x):                                                    # x in -1 ... 1
    hot = air.t_k + 10 * x[1]                                   # the same gas takes more room
    state = eqx.tree_at(lambda s: (s.t_k, s.dz_m), air, (hot, air.dz_m * hot / air.t_k))
    return jnp.log(model(state.with_vmr("CH4", 1.9e-6 * (1.5 + x[0])), ground, angles))


x = jax.random.uniform(jax.random.key(0), (40, 2), minval=-1.0, maxval=1.0)
y, dy = jax.jit(lambda x: (jax.lax.map(slow, x), jax.lax.map(jax.jacfwd(slow), x)))(x)
mean, spread = y[:30].mean(0), y[:30].std(0)
net = eqx.nn.MLP(2, len(centres), 24, 2, jnp.tanh, key=jax.random.key(1))
copy = lambda net, x: mean + spread * net(x)


def loss(net):                                                  # values, and slopes
    v = (jax.vmap(lambda x: copy(net, x))(x[:30]) - y[:30]) / spread
    s = (jax.vmap(jax.jacfwd(lambda x: copy(net, x)))(x[:30]) - dy[:30]) / spread[:, None]
    return (v**2).mean() + (s**2).mean()


tool = optax.adam(3e-3)
state = tool.init(eqx.filter(net, eqx.is_array))


@eqx.filter_jit
def step(net, state):
    change, state = tool.update(eqx.filter_grad(loss)(net), state)
    return eqx.apply_updates(net, change), state


for _ in range(3000):
    net, state = step(net, state)
error = jnp.exp(jax.vmap(lambda x: copy(net, x))(x[30:]) - y[30:]) - 1
print(f"on 10 runs it hasn't seen, the light is off by {100 * jnp.abs(error).max():.3f} % at worst")
```
:::

(ftm-slopes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pixel is inside the box | hot days, high plateaus, a low Sun, a huge leak | an error that nobody reports | test the inputs, or make the box larger |
| the model we copied is right | haze, water between the lines | a fast copy of the same mistake | copy the model of [9.4](#ftm-haze). It's slower, so it pays more |
| six numbers describe the air | the methane has another profile | the kernels above, times what you missed | add numbers for the profile |
| slopes don't change much | thick plumes, where lines go black | a step that's too long | take the slope anew at each step |

If you remember one thing: **a model in JAX gives you its slopes for the price of a few runs. Use them to go backwards, and use them to teach.**

That's the end of chapter 9. You have a reference now, 49 layers with haze and the water between the lines if you want them, and a copy that's quick enough for images. [Chapter 12](#ftm-ch12) uses both to turn light back into gas.

(ftm-slopes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_b$ | the light in band $b$ | $\mathbb{R}_{>0}$ | W m⁻² nm⁻¹ sr⁻¹ |
| $X_l$, $k_l$ | the methane in layer $l$, and its absorption there | $\mathbb{R}_{\geq 0}$ | kg m⁻², m² kg⁻¹ |
| $J_{bl}$ | the slope of $\ln y_b$ with the methane in layer $l$ | $\mathbb{R}^{B \times N_L}$ | m² kg⁻¹ |
| $\langle \cdot \rangle_b$ | the mean over the colours of band $b$ | | |
| $\mathbf{x}$ | the six numbers of a pixel | $\mathbb{R}^{6}$ | |
| $\mathbf{F}(\mathbf{x})$ | the full model, $-\ln$ of the light that the air leaves | $\mathbb{R}^{11}$ | — |
| $f_{\boldsymbol\theta}$ | the network that copies it, with weights $\boldsymbol\theta$ | $\mathbb{R}^{6} \to \mathbb{R}^{11}$ | — |
| $s$ | the usual size of a slope over the runs | $\mathbb{R}_{>0}^{11 \times 6}$ | |
| $\sigma$ | the spread of a band over the runs | $\mathbb{R}_{>0}^{11}$ | |

:::

:::{dropdown} Words

- **Jacobian**: the table of all slopes of a function with many inputs and many outputs.
- **Reverse mode**: slopes from the output back to all inputs. Good for few outputs. In ocean modelling it's the adjoint.
- **Forward mode**: slopes from one input to all outputs. Good for few inputs.
- **Finite differences**: move the input a little and look at the change.
- **Emulator**, or surrogate: a cheap function that copies an expensive one.
- **Sobolev training**: teach a network the values and the slopes.
- **Averaging kernel**: what a retrieval makes of gas at each height. The curves of Step 1 are where it comes from.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-full-light/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light).
