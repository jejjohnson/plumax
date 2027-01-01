---
title: "14.5 · Simulate, then learn: pretrain and fine-tune"
subtitle: "Follow the methane · find the gas"
short_title: "14.5 Simulate, then learn"
description: "A network learns the background on 40,000 simulated pixels first, and on a few real pixels of Buenos Aires after. Does the simulation help? With 30 real pixels from all over the city it doesn't. With 30 from one corner it does: the miss falls from 8.2 % to 3.2 %, and to 2.5 % if the real pixels may only correct the mean of each band."
label: "ftm-pretrain"
date: "2027-01-01"
keywords: ["methane", "transfer learning", "pretraining", "fine-tuning", "simulation", "sim-to-real", "neural network", "Tanager-1", "Buenos Aires", "background"]
---

+++ {"part": "abstract"}

A simulator has as many pixels as you like, and they're a bit wrong. The real scene is right, but it has few pixels that you can trust. So let a network learn from both, the simulated ones first. That's how weather models are emulated today, and it sounds like it can't lose. We try it on Buenos Aires and compare it with the simplest thing that could work. The answer depends on *which* real pixels you have. If thirty of them are spread over the city, the simulation adds nothing. If they all come from one corner, it cuts the error by more than half. And then the best thing to learn from them is surprisingly little: one number for each band.

+++

(ftm-pretrain-problem)=
## The problem

We have two teachers now. In [14.2](#ftm-other-bands) the clean pixels of the scene were the teacher. They're real, but near a large plume there may be few of them. In [14.3](#ftm-simulated-ground) it was physics. It makes any number of pixels, and they were 7 % off until we corrected the camera's own errors.

You know this pair from sea ice or from plankton. A model gives you maps for every day since 1950, with a bias. The ships give you forty good stations in one bay. **Can a network learn the shape of the problem from the model, and the truth from the ships?**

It's called **pretraining** and **fine-tuning**, and large weather networks do it with decades of reanalysis first. But does it help *here*? Only a fair comparison can tell.

### Running example: the other half of Buenos Aires

The east of the city on 13 March 2025, as in [14.3](#ftm-simulated-ground): 40,984 clean pixels. The network gets the 41 bands between 1,558 and 2,186 nm where methane takes next to nothing and the light model knows the lines. It has to say the 36 bands that methane darkens. We test on 8,000 pixels from hidden squares of 600 m.

(ftm-pretrain-idea)=
## The idea

**ELI5: a flight simulator.** A pilot learns in a simulator first. They crash a hundred times, and nobody gets hurt. Then they sit in the real aircraft, and it takes them a few hours to get used to the pedals, because these are stiffer than in the simulator. Nobody would give them the aircraft first. But nobody would let them fly passengers after the simulator alone, either.

:::{prf:algorithm} Simulated pixels first, real ones after
:label: ftm-pretrain-alg

**Input:** the simulator of [14.3](#ftm-simulated-ground), and $n$ clean real pixels.

1. Make thousands of pixels that never were ([Step 1](#ftm-pretrain-step-1)).
2. Train the network on them, for long ([Step 2](#ftm-pretrain-step-2)).
3. Go on with the $n$ real pixels, in small steps ([Step 3](#ftm-pretrain-step-3)).
4. Compare with a network that has never seen a simulation, and with a straight line ([Step 4](#ftm-pretrain-step-4)).
:::

(ftm-pretrain-how)=
## Two schools

(ftm-pretrain-step-1)=
### Step 1: Pixels that never were

For each simulated pixel we draw three surfaces from the library of [14.3](#ftm-simulated-ground-step-2), mix them in random shares, and put them under the Sun and the air of that day. We don't know how bright or how humid the real pixels are, so we draw that too, and wide: half to 1.2 times the brightness, and 0.6 to 1.8 times the standard water vapour. At the end comes the camera's noise.

::::{figure}
:label: fig-ftm-pretrain-mixer

:::{anywidget} figures/pretrain.mjs
:css: figures/start.css

{
  "figure": "mixer",
  "alt": "The light of a simulated pixel between 2,060 and 2,375 nanometres, made of two surfaces with sliders for their shares, the brightness and the water vapour. Behind it, a grey band holds nine tenths of the real pixels of the city. A mix of something dark and built with green leaves lies at the lower edge of it"
}
:::

Mix two surfaces. Can you make a pixel that the city doesn't have?
::::

That's easy, and it's on purpose. We make the simulated world *wider* than the real one, so that the real one is somewhere inside. People call it **domain randomization**. A network that has seen every kind of light isn't surprised by this one.

(ftm-pretrain-step-2)=
### Step 2: The first school

The network is small, two layers of 128. We help it in one way. Before it sees a pixel we take out its mean brightness, and we put it back afterwards. So it doesn't have to learn that a roof in the shade is still a roof. The brightness itself is one more number that it gets, because dark pixels do behave a bit differently.

It trains on 40,000 simulated pixels. A second network goes to another school: the fields of Flevoland, real pixels from the *same camera*, but with other grounds and other air.

(ftm-pretrain-step-3)=
### Step 3: The second school

Then both get $n$ real pixels of Buenos Aires. The start is the network that we already have, and the steps are three times smaller:

:::{important} Fine-tuning

$$
\begin{aligned}
\boldsymbol{\theta}_0 &= \arg\min_{\boldsymbol{\theta}} \; \sum_{\text{simulated}} \left\lVert \mathbf{y} - g_{\boldsymbol{\theta}}(\mathbf{x}) \right\rVert^2 \\
\boldsymbol{\theta}_{s+1} &= \boldsymbol{\theta}_s - \eta \, \nabla_{\boldsymbol{\theta}} \sum_{\text{real}} \left\lVert \mathbf{y} - g_{\boldsymbol{\theta}}(\mathbf{x}) \right\rVert^2
\end{aligned}
$$ (ftm-pretrain-eq-tune)

$\mathbf{x}$ are the bands without methane, and $\mathbf{y}$ those with it. The second line starts at $\boldsymbol{\theta}_0$. It stops early, when a fifth of the real pixels that we keep aside says that it no longer helps.
:::

Starting there and stopping early is a prior. The network may leave what it learned, but not far.

There's an even stronger prior: don't touch the network at all. Look at how far off it is on average in each band, on the $n$ real pixels, and add that. It's 36 numbers, and it's what an oceanographer would call a bias correction.

(ftm-pretrain-score)=
## Does it help?

(ftm-pretrain-step-4)=
### Step 4: A fair race

Before any real pixel, the network from the simulation is off by 4.7 %, and the one from the fields by 3.1 %. Now we give them pixels from the city. The rivals are the same network with real pixels alone, the straight line of [14.2](#ftm-other-bands-step-2), and both taught networks with nothing but the bias correction. Every race is run five times, with other pixels.

::::{figure}
:label: fig-ftm-pretrain-curves

:::{anywidget} figures/pretrain.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "The miss against the number of real pixels, for six ways to learn. With pixels from all over the city, all ways lie between 2.2 and 2.6 percent with 30 pixels and fall to about 1.8 to 2.0 percent with 10,000, except the two corrections of the mean alone, which stay at 2.3 and 2.5. Only with 10 pixels are the simulated ones clearly better. With pixels from one corner the network that starts from nothing misses 10.7 percent with 10 pixels and 8.2 with 30, the simulated one 4.8 and 3.2, and its correction of the mean alone 3.1 and 2.5. The network from another place with its mean corrected misses 3.2 and 2.7"
}
:::

Each dot is one race. Switch between the two kinds of real pixels.
::::

**First, pixels from all over the city.** With ten of them the simulation helps, 2.5 % against 4.0 %. But from thirty on it's gone. Thirty pixels, drawn at random from a whole city, are enough for a network to start from nothing. That's less than 0.1 % of the scene. In the long run the simulation doesn't help at all: with 10,000 pixels the network lands near 1.8 % from any start.

That's disappointing if you've just built a simulator. But it's also unrealistic. Who has thirty clean pixels spread evenly over a scene? If you know that pixels everywhere are clean, you have thousands of them.

**Now pixels from one corner.** That's the real case. The plume lies over the city, and you trust one block upwind of it.

| The miss in %, with real pixels from one corner | 10 | 30 | 100 | 300 | 1,000 |
|:--|--:|--:|--:|--:|--:|
| real pixels alone | 10.7 | 8.2 | 4.0 | 3.1 | 2.4 |
| a straight line on them | 4.3 | 4.7 | 4.4 | 3.4 | 2.7 |
| another place first | 3.8 | 3.2 | 3.4 | 2.8 | **2.2** |
| simulated first | 4.8 | 3.2 | 2.9 | 3.1 | 2.3 |
| another place, then only the mean error | 3.2 | 2.7 | 2.8 | 2.8 | 2.7 |
| **simulated, then only the mean error** | **3.1** | **2.5** | **2.5** | **2.4** | 2.4 |

Now the simulation is worth a lot. With thirty pixels the error falls from 8.2 to 3.2 %. A hundred pixels from one corner are worth less than thirty from everywhere. They show you one roof, one street and one park, and the network that knows nothing else thinks that's the world.

::::{figure}
:label: fig-ftm-pretrain-starts

:::{anywidget} figures/pretrain.mjs
:css: figures/start.css

{
  "figure": "starts",
  "alt": "The miss before any real pixel: 4.7 percent after the simulation and 3.1 percent after another place. After 100 real pixels from one corner: 2.5 percent if only the mean error of the simulated network is learned, 2.8 if only that of the network from another place, 2.9 after the simulation, 3.4 after another place, 4.0 from real pixels alone and 4.4 with a straight line"
}
:::

Before and after a hundred pixels from one corner.
::::

**And look at the last row of the table.** It never retrains the network. It learns 36 numbers, and up to 300 pixels it beats everything else. Why? Think of what's wrong with the simulation. In [14.3](#ftm-simulated-ground-step-3) it was mostly the same in every pixel: the camera and the light model disagree in some bands. One corner is enough to see that. How roofs differ from streets, one corner can't tell you, and the simulation already knows. So let the real pixels teach only what they can know.

Look also at "another place first". It went to school on Dutch fields, and it does about as well in a South American city as the network from the simulation. The camera is the same, and its errors came along. If you have an old clean scene from the same camera, it's worth nearly as much as a simulator. Correct its mean too: that alone takes it from 3.1 to 2.7 % with thirty pixels.

(ftm-pretrain-choose)=
**So what should you do?**

- **Many clean pixels, from everywhere**: no simulation. Take the straight line or the process of [14.2](#ftm-other-bands).
- **Few, all alike**: simulate first, then correct the mean of each band.
- **None**: simulate, or take another scene from the same camera, and expect 3 to 5 %.
- **Always**: race it against something simple. Without the last row we'd have told you to fine-tune.

(ftm-pretrain-code)=
## The code

A made-up ground with a curve, a simulator that's wrong by an offset and a bit more, and the two schools. It runs in less than a minute.

:::{dropdown} Pretrain and fine-tune a small network
```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

rng = np.random.default_rng(0)
free, feel = 20, 6                                            # bands without and with methane
A, B, C = rng.normal(size=(4, free)), rng.normal(size=(4, feel)), rng.normal(size=(4, feel))


def pixels(n, off=0.0):
    """Grounds of 4 numbers. The bands of methane follow them along a curve; `off` is what the simulator has wrong."""
    z = rng.normal(size=(n, 4))
    y = z @ B + np.tanh(z) @ C + off * (1 + 0.3 * z @ C)
    return z @ A / 2 + 0.02 * rng.normal(size=(n, free)), y + 0.02 * rng.normal(size=(n, feel))


def train(net, x, y, steps, rate):
    tool = optax.adam(optax.cosine_decay_schedule(rate, steps))
    state = tool.init(eqx.filter(net, eqx.is_array))
    loss = lambda net, x, y: jnp.mean((jax.vmap(net)(x) - y) ** 2)

    @eqx.filter_jit
    def step(net, state, x, y):
        change, state = tool.update(eqx.filter_grad(loss)(net, x, y), state)
        return eqx.apply_updates(net, change), state

    for _ in range(steps):
        some = rng.integers(0, len(x), min(256, len(x)))
        net, state = step(net, state, x[some], y[some])
    return net


new = eqx.nn.MLP(free, feel, 64, 2, jnp.tanh, key=jax.random.key(0))
x, y = pixels(5000)                                           # real pixels that nobody trains on
miss = lambda net: float(jnp.sqrt(jnp.mean((jax.vmap(net)(x) - y) ** 2)))

first = train(new, *pixels(20000, off=0.5), 3000, 3e-3)       # the simulator, with its error
print(f"simulated pixels only: {miss(first):.2f}")
for n in (10, 30, 100, 1000):
    real = pixels(n)
    print(f"{n:5d} real pixels: alone {miss(train(new, *real, 1000, 3e-3)):.2f}, after the simulated ones {miss(train(first, *real, 1000, 3e-4)):.2f}")
```
:::

After the simulated pixels alone it misses 0.57. With ten real ones it's 0.13, and with the same ten alone 1.02. At a hundred it's 0.05 against 0.24, and at a thousand 0.04 against 0.09. Here the simulation helps for longer than in the city, because the made-up simulator is right in everything but one thing.

(ftm-pretrain-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the real world lies inside the simulated one | surfaces that no library has: plastic, solar panels, tulips | a large miss on those pixels only | add them to the library, or learn them |
| the simulation is wrong by the same amount everywhere | haze in one half of the scene | the mean correction isn't enough | fine-tune the last layer, or the whole network |
| the corner is clean | the plume reaches into it | too little gas everywhere | look upwind, and far away |
| the small kept-aside part says when to stop | it comes from the same corner | the network stops too late | stop early anyway, or learn less |
| one camera | another one, with other bands | everything is off | simulate for that camera, it costs nothing |

If you remember one thing: **let the simulation teach the shape, and let a few real pixels teach only what they can know.**

Next, in [14.6](#ftm-error-into-gas), we take what the background still gets wrong, and follow it into the kilograms.

(ftm-pretrain-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | the logarithm of the light in the bands without methane | $(41,)$ | — |
| $\mathbf{y}$ | the same in the bands that feel it | $(36,)$ | — |
| $g_{\boldsymbol{\theta}}$ | the network | $\mathbb{R}^{41} \to \mathbb{R}^{36}$ | — |
| $\boldsymbol{\theta}_0$, $\boldsymbol{\theta}_s$ | its weights after the simulation, and after $s$ steps on real pixels | $(D_\theta,)$ | — |
| $\eta$ | the size of a step | scalar | — |
| $n$ | the number of real pixels | scalar | — |

:::

:::{dropdown} Words

- **Pretraining**: learning first on many examples that are easy to get.
- **Fine-tuning**: going on from there, with small steps, on the few that count.
- **Transfer learning**: both together.
- **Domain randomization**: making the simulated world wider than the real one, on purpose.
- **Bias correction**: adding the mean error, band by band, and changing nothing else.
- **Early stopping**: ending the training when pixels that were kept aside stop getting better.
- **The miss**: the typical difference between the guessed and the measured light, over all methane bands.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scenes are Tanager-1 open data, © Planet Labs PBC, CC BY 4.0. The library of surfaces is the one of [14.3](#ftm-simulated-ground).
