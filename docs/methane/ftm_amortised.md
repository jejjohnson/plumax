---
title: "20.5 · Train once, answer at once"
subtitle: "Follow the methane · how much?"
short_title: "20.5 Train once, answer at once"
description: "A satellite sees thousands of plumes, and a sampler wants twenty seconds for each. Train a network on simulated plumes to give the whole posterior at once. It's faster and, in the simulation, better. Then we find out what it takes for granted."
label: "ftm-amortised"
date: "2027-01-01"
keywords: ["methane", "amortised inference", "simulation-based inference", "mixture density network", "calibration", "distribution shift"]
---

+++ {"part": "abstract"}

We simulate thousands of leaks, and train a network to go from the picture straight to the posterior. It then needs 0.03 ms for a picture where the sampler takes 22 s. In the simulation it's also better: with a wind that's 30 % off it's off by 20 %, where the fit is off by 36 % (or 30 %, if it also knows which winds there are), and its bars hold. That's because it knows things that our fit doesn't: how plumes tear, and how the wind shows in that. But it learned them from *our simulation*. Train it on smooth plumes, and it's no better than the fit, with bars that are too short. Show it a leak larger than any it has seen, and it's sure of a wrong answer. And on four published plumes it says between a bit under a half and nine tenths of what the other methods say.

+++

(ftm-amortised-problem)=
## The problem

The sampler of [20.3](#ftm-posterior) needs 22 seconds for one small picture. That's fine for one plume. But a satellite like Tanager-1 brings new scenes every day, each with many candidates, and next year somebody will want to run ten years of archive again.

You know this trade from weather and climate. Solving the equations each time is slow, so people run the slow model *many* times in advance, and train a fast one on it.

**Can we pay once, and then get the whole posterior for each new picture for free?**

### Running example: a compressor station

The same leak of 1,500 kg/h as in [20.1](#ftm-fit-plume). And for the score, the 200 test leaks of that page, with a told wind that's 30 % off.

(ftm-amortised-idea)=
## The idea

**ELI5: a doctor.** A student with a textbook can work out what you have, step by step, in an hour. A doctor who has seen ten thousand patients looks at you and says "flu, probably. Might be something else, one in five". The hour was paid long ago, at the university. That's what **amortised** means: the cost is spread over all later patients. The catch: if you bring a disease that the doctor has never seen, you still get a quick answer.

Our network sees a picture $\mathbf{y}$ and the told wind $U_0$. It doesn't say one number. It says a whole distribution $q$, made of four bell curves added up, over the leak and the wind together.

To train it, we make up leaks where we know the truth, and ask for one thing: put much probability where the truth is.

$$
\min_{\boldsymbol{\phi}} \;
\mathbb{E}\big[ -\ln q_{\boldsymbol{\phi}}(\boldsymbol{\theta} \mid \mathbf{y}, U_0) \big]
$$

That's all. With enough pictures and a flexible enough $q$, the best you can do is the true posterior *of the simulation*. We never write down a likelihood or an error model. The simulation has them built in. People call this **simulation-based inference** [@cranmer2020].

:::{prf:algorithm} Train once, answer at once
:label: ftm-amortised-alg

**Input:** a simulation that you trust, and a range of leaks and winds.

1. Draw leaks and winds, and make their pictures, clumps and ground included ([Step 1](#ftm-amortised-step-1)).
2. Train a network to put probability on the truth ([Step 2](#ftm-amortised-step-2)).
3. Check on leaks that it hasn't seen: how far off, and do the bars hold ([Step 3](#ftm-amortised-step-3))?
4. Ask where the skill comes from ([Step 4](#ftm-amortised-step-4)).
5. Show it things that it can't know ([Step 5](#ftm-amortised-step-5), [Step 6](#ftm-amortised-step-6)).
:::

(ftm-amortised-train)=
## Train it

(ftm-amortised-step-1)=
### Step 1: Make up pictures

We simulate 3,000 plumes, each in its own wind and its own eddies, the same way as the 400 of [chapter 19](#ftm-ch19). They're new ones, so no test plume is among them. In each step of the training we take 128 of them, draw a leak between 300 and 20,000 kg/h, pick a piece of real desert, sometimes flip the picture, and tell the network a wind that's 30 % off.

And we train a second kind of network, on *smooth* plumes, the ones from our drawing in [20.1](#ftm-fit-plume-step-1). Everything else is the same. That one will show us what the clumps are worth.

(ftm-amortised-step-2)=
### Step 2: Learn

The network has four layers of small filters, like the U-Net's way down in [16.2](#ftm-unet), and then the head with the four bell curves. We train each kind three times, from different random starts, to see what's luck.

::::{figure}
:label: fig-ftm-amortised-learn

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "learn",
  "alt": "How surprised the networks are by the truth, over 4,000 steps. Both kinds fall fast in the first thousand steps and then slowly, those with smooth plumes a bit lower"
}
:::

Lower is better. Each network is judged on its own kind of plume here, so you can't compare the colours.
::::

4,000 steps, half a million pictures. That takes a few minutes on a laptop.

(ftm-amortised-check)=
## Check it

::::{figure}
:label: fig-ftm-amortised-clouds

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "clouds",
  "alt": "The picture of the compressor station, and below the draws of leak and wind. The sampler: 2,010 kg/h in the middle, 8 of 10 between 1,390 and 2,830. The network: 1,770, between 1,290 and 2,340. True: 1,500"
}
:::

All three are told the right wind of 3 m/s, and that it may be 30 % off.
::::

It looks like a posterior: the same ridge of leak against wind as in [20.2](#ftm-rate-or-wind-step-2). Only, it's shorter. The network seems to know something about the wind. (Here it's led astray a bit: we told it the right wind of 3 m/s, and it says 3.4.)

(ftm-amortised-step-3)=
### Step 3: Does it keep its promises?

::::{figure}
:label: fig-ftm-amortised-held

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "held",
  "alt": "How often bars of 50 to 95 percent hold on 200 test leaks. The network with ragged plumes and the fit lie on the dashed line, the network with smooth plumes below it"
}
:::

Mean of the three networks of each kind.
::::

::::{figure}
:label: fig-ftm-amortised-ranks

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "ranks",
  "alt": "Where the truth falls among the draws, for 200 pictures. Flat for the network with ragged plumes, with too many at the upper end for the one with smooth plumes"
}
:::

The second check. Sort the draws of each picture, and see where the truth lands. If the posterior is right, each place is as likely, and the bars are all equally high.
::::

The network that knows ragged plumes does well on both. Bars of 80 % hold in 81 % of the pictures, and the truth lands everywhere alike. (This second check has a name, **simulation-based calibration** [@talts2018].)

The one that only knows smooth plumes promises 95 % and holds 89 %. At 80 % it holds 76. It has never seen a clump, so it's too sure.

One worry: the networks have trained on the same piece of desert that lies under the test plumes. Did they learn the ground by heart? So we turned the ground of the test pictures around, the left side to the right. They've never seen it like that. The error stays at 20 %.

::::{figure}
:label: fig-ftm-amortised-race

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "Time for a picture and how far off the leak is. Networks 0.03 ms, off by 20 percent with ragged plumes and 37 with smooth ones. The fit 3.3 s and 36 percent, or 30 if it knows which winds exist. The sampler 22 s"
}
:::

Times are on the same four processors, and the networks get 2,000 pictures at once. One at a time they'd be slower. The axis goes up by factors of ten.
::::

Now the surprise. With a wind that's 30 % off, the fit is off by 36 %. The smooth network by 37 %. And the ragged one by **20 %**, in all three trainings. It's better than the wind it was given!

Is that fair? Not quite. The network knows one thing that we never told the fit: which winds there are in our simulation. If somebody tells it 12 m/s, it knows that there's no such day. So give the fit the same knowledge. It gets better, from 36 to 30 %. The rest of the way, from 30 to 20, the network must have from the pictures.

(ftm-amortised-trust)=
## Where does the skill come from?

(ftm-amortised-step-4)=
### Step 4: It doesn't quite believe you

In [20.2](#ftm-rate-or-wind-step-4) we saw that the look of a plume gives the wind away, a bit. We had to think up the features ourselves. The network found them on its own: it's told a wind that's 30 % off, and gives back one that's 21 % off. (Just knowing which winds there are gives 25 %.)

To see it happen, tell it the wrong wind on purpose, the same mistake in all 200 pictures.

::::{figure}
:label: fig-ftm-amortised-told

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "told",
  "alt": "The network's answers when it's told 0.5 to 2 times the true wind. Told half the wind, it says 0.72 times the wind and 0.74 times the leak. Told twice the wind, 1.35 and 1.27"
}
:::

An answer that believed the wind would follow the dashed line.
::::

Told *half* the wind, the fit would say half the leak. The network says 0.74. It looks at the plume, sees that it doesn't look like a calm day, and goes half of the way back. (A small part of that is only knowing which winds there are. That alone would give 0.56. The rest comes from the picture.)

Great, if the eddies of our simulation are the eddies of the world. If not, it corrects you towards *our* world. A weather forecaster who has worked in Norway for 30 years also has a feeling for the clouds. Don't send them to the Sahara.

(ftm-amortised-step-5)=
### Step 5: A leak that's too large

::::{figure}
:label: fig-ftm-amortised-beyond

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "beyond",
  "alt": "Estimated over true leak for the station. About right at 1,500 and 5,000 kg/h, 0.95 at 15,000, then 0.49 at 40,000 and 0.24 at 100,000"
}
:::

The orange line is the largest leak in the training.
::::

Up to 15,000 kg/h it's right or nearly. At 40,000 it says half, and at 100,000 a quarter. It has never seen an answer above 20,000, so it doesn't give one. The worst part: it doesn't *say* that it's lost. Of its 80 % bars, none holds. (That's from 24 pictures and one network.)

The fit of [20.1](#ftm-fit-plume) has no such edge. In its drawing, twice the leak is twice the gas. That's physics, and it holds beyond the data. (We haven't tried it on leaks this large. There the filter itself begins to saturate, and that may be a part of what you see here, too.) A network only has what you showed it. (You can build that rule in: divide the picture by its total gas, and multiply the answer. But then you have to get the noise right.)

(ftm-amortised-step-6)=
### Step 6: And real plumes?

The four published plumes of [20.3](#ftm-posterior-step-5) again.

::::{figure}
:label: fig-ftm-amortised-real

:::{anywidget} figures/amortised.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "The three networks with ragged plumes say 392 to 401 kg/h for plume A, where Carbon Mapper says 446 and our posterior 506. For plume D about 1,450 against 3,189 and 3,090. The smooth network lies above both"
}
:::

Carbon Mapper, our posterior of 20.3, the three ragged networks and a smooth one. Press the letters.
::::

| | Carbon Mapper | 20.3 | three ragged networks | three smooth networks |
|---|---|---|---|---|
| A | 446 | 506 | 392 to 401 | 577 to 597 |
| B | 947 | 921 | 603 to 656 | 1,010 to 1,093 |
| D | 3,189 | 3,090 | 1,413 to 1,525 | 3,567 to 3,840 |
| G | 595 | 619 | 415 to 437 | 595 to 619 |

All in kg/h. The best network of our simulation is the odd one out. It says less for each plume, and for D less than half. All three trainings agree on that, so it isn't the luck of one start. And its bars for D are short: 1,130 to 1,810.

Is it right? Nobody measured these four leaks at the ground, so we can't say. But we can ask *why* it says less. Look at D in [20.3](#ftm-posterior-step-5): its gas stops after about 800 m. In our simulation that never happens. Each of the 200 test plumes has at least 61 % of its gas beyond the first kilometre.

So let's make one that stops. We take the same 200 plumes with a leak of 3,000 kg/h each, and wipe out all gas beyond 800 m, as if the leak had just begun. The leak itself is the same. Before, the ragged networks read 0.96 to 0.98 of the truth in the middle. After, **0.34 to 0.36**. They've learned that a leak fills the whole picture, and so they count what's missing. The smooth networks drop too, but only to 0.87 to 0.92.

So that may be a part of D. But there's a second cause, and it holds for all four. Show the ragged networks a *smooth* plume with a known leak, and they read only three quarters of the truth. And on our own drawings from 20.3, which are smooth and don't stop, they read between 0.54 and 0.75 of what we drew. So they take a smooth plume for a smaller leak. For A, B and G that's as much as we need, and for D it's most of it.

In both cases it's the same story as the 40,000 kg/h of Step 5: a picture from outside the simulation, a wrong answer, and bars that don't tell you.

The simple fit, which knows nothing of clumps, lands close to Carbon Mapper on all four. That's no proof either. But when the fancy method and the simple one disagree, and the truth isn't known, don't pick the one with the shorter bar.

(ftm-amortised-code)=
## The code

The whole idea on a small scale: plumes that swing, a network with two outputs (a middle and a width), and a test on days that look like the training and days that don't.

:::{dropdown} Train once
```python
import equinox as eqx
import jax
import jax.numpy as jnp
import optax

SIZE, NOISE, UNIT = 236.0, 60.0, 6.6e-7                   # m, ppm m, kg m-2 in 1 ppm m
x, y = (jnp.arange(24) - 1.0) * SIZE, (jnp.arange(20)[:, None] - 9.5) * SIZE


def simulate(key):
    """One made-up day: a leak over a wind [kg/m], and the picture of its bent plume."""
    k = jax.random.split(key, 6)
    line = jnp.exp(jax.random.uniform(k[0], minval=jnp.log(0.03), maxval=jnp.log(1.5)))
    turn, swing = 0.15 * jax.random.normal(k[1]), 150 * jax.random.normal(k[2])
    width = 120 * jnp.exp(0.4 * jax.random.normal(k[3]))
    bend = swing * jnp.sin(x / 700 + 6.28 * jax.random.uniform(k[4]))
    wide = width * (jnp.maximum(x, SIZE) / 1000) ** 0.75
    shape = jnp.exp(-0.5 * ((y - turn * x - bend) / wide) ** 2) / (2.507 * wide) * (x > 0)
    return jnp.log(line), line / UNIT * shape + NOISE * jax.random.normal(k[5], shape.shape)


class Net(eqx.Module):
    """From a picture to a bell curve over ln(leak / wind)."""

    layers: eqx.nn.MLP

    def __call__(self, picture):
        middle, log_width = self.layers(jnp.arcsinh(picture / 200).ravel())
        return middle, log_width


def unlikely(net, true, picture):
    middle, log_width = net(picture)
    return 0.5 * ((true - middle) / jnp.exp(log_width)) ** 2 + log_width   # -ln q, up to a constant


def train(simulate, steps=3000, batch=128):
    net = Net(eqx.nn.MLP(480, 2, 128, 2, key=jax.random.key(0)))
    tool = optax.adam(optax.cosine_decay_schedule(1e-3, steps))

    @eqx.filter_jit
    def step(net, state, key):
        days = jax.vmap(simulate)(jax.random.split(key, batch))            # new pictures each time
        slope = eqx.filter_grad(lambda n: jax.vmap(unlikely, (None, 0, 0))(n, *days).mean())(net)
        change, state = tool.update(slope, state)
        return eqx.apply_updates(net, change), state

    state = tool.init(eqx.filter(net, eqx.is_array))
    for key in jax.random.split(jax.random.key(1), steps):
        net, state = step(net, state, key)
    return net


def test(net, simulate, count=5000):
    true, pictures = jax.vmap(simulate)(jax.random.split(jax.random.key(2), count))
    middle, log_width = jax.vmap(net)(pictures)
    off = true - middle
    print(f"off by a factor of {jnp.exp(jnp.sqrt((off**2).mean())):.2f}, "
          f"bars of 8 in 10 hold {100 * (abs(off) < 1.2816 * jnp.exp(log_width)).mean():.0f} %")


net = train(simulate)
print("days like in training:   ", end=""), test(net, simulate)


def torn(key):
    """The same day, but the plume has a hole of a kilometre."""
    true, picture = simulate(key)
    return true, picture * ~((x > 1000) & (x < 2000))


print("days with torn plumes:   ", end=""), test(net, torn)
```
:::

On days like in the training, the bars hold: 81 % for a promised 80. Then we tear a hole of a kilometre into each plume. The error grows from 8 % to 21 %, and the bars hold in 58 % only. Nothing in the output tells you.

plumax has no such network yet ([plumax#87](https://github.com/jejjohnson/plumax/issues/87)), so the page brings its own. The bell curves come from geonnax's `MixtureOfGaussiansDenseHead`, and the networks of this page are in the report.

(ftm-amortised-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the simulation looks like the world | always a bit | nothing. The bars look fine | compare with the fit, and look at the pictures where they disagree |
| the leak is in the trained range | a blowout | answers that pile up at the edge | train wider, or use the fit |
| the leak has run for hours | it began ten minutes ago | a short plume, an answer that's far too low | put young leaks into the simulation |
| plumes as torn as ours | calm air, a smooth plume | a leak that reads a quarter too low | put smoother plumes into the simulation |
| the same camera and ground | another satellite, a city | bias that depends on the scene | train with that ground, as in [16.1](#ftm-implant) |
| the wind's error is 30 % | a good anemometer | bars that are too long | give the network the error as an input |
| one leak | a gas field | one large leak | [20.4](#ftm-two-leaks) |

If you remember one thing: **a trained network gives you the posterior of its simulation, in no time.** Whether that's the posterior of the world is a question for the simulation, and for the few leaks that somebody really measured.

That's the end of the chapter. We fitted plumes to *maps of gas*. But the map itself came out of a retrieval, with errors of its own, and we've treated it as if it were the data. [Chapter 21](#ftm-ch21) goes the whole way, from the light to the leak in one model.

(ftm-amortised-words)=
## Words and symbols

:::{dropdown} Words

- **Amortised**: the work is done once, in the training, and shared by all later pictures.
- **$q_{\boldsymbol{\phi}}$**: the network's posterior. $\boldsymbol{\phi}$ are its weights.
- **Mixture density network**: a network whose output is a few bell curves, added up.
- **Simulation-based inference**: learn the posterior from simulated pairs of truth and picture, without writing down a likelihood.
- **Simulation-based calibration**: where does the truth land among the draws? It should land everywhere alike.
- **Distribution shift**: the world isn't what you trained on.
:::

The networks, the fits and the drawing code are in GeoBench, in [`reports/ftm-plume-inversion/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-plume-inversion). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes, with their winds and rates, are Carbon Mapper's.
