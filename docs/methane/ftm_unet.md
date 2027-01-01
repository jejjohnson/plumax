---
title: "16.2 · Train a U-Net on simulated plumes in real scenes"
subtitle: "Follow the methane · find the gas"
short_title: "16.2 Train a U-Net"
description: "A filter asks every pixel on its own. A plume is a shape: it starts at a point, widens and follows the wind. We put thousands of simulated plumes into real deserts, so that the right answer is known for every pixel, and let a small network learn the shape."
label: "ftm-unet"
date: "2027-01-01"
keywords: ["methane", "U-Net", "simulated plumes", "segmentation", "calibration", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A filter asks each pixel on its own whether it looks like methane. A plume is more than that: it hangs together, it widens, it follows the wind. We put 1,600 simulated plumes into the light of eight real deserts and let a small U-Net learn what plumes look like. Then it reads a ninth desert. At ten false finds it's hardly better than the filter it reads from: half of the leaks of 205 kg/h are found, against 231. At thirty it's much better, 120 against 188. At three it's worse, and the reason is the most interesting part. Its surest "false" finds are two huge clouds, so faint that no single pixel shows them, on the side to which the published plumes drift. We think they're real gas.

+++

(ftm-unet-problem)=
## The problem

Look at the filter's map in [12.1](#ftm-matched-filter) from across the room. You see the plumes at once. Look at one pixel of a plume through a straw, and you see a number like 1.3 noises, which could be anything.

The filter looks through the straw. It asks each pixel on its own how much it looks like methane. So do all the detectors of [chapter 13](#ftm-ch13). None of them knows that gas hangs together, starts at a point, and drifts off with the wind.

You could write that down as rules. Chapter 17 does. Here we try the other way: **show a network many plumes, and let it find out what they look like.**

It needs examples with the right answer for each pixel. Real ones are few, and nobody knows the right answer. But in [16.1](#ftm-implant) we put plumes into real pictures. There we know every pixel of gas, because we put it there.

### Running example: eight deserts to learn from, one to test

The network learns from Tanager-1 pictures of eight deserts, in Nevada, Arizona, Mexico, Sudan, Senegal, South Africa, Niger and Egypt. We test it in a ninth, the Syrian desert of chapter 12, which it never sees.

(ftm-unet-idea)=
## The idea

**ELI5: the picture book.** You don't teach a child what a cat is with a definition. You point at cats. After a while the child finds cats in pictures that you've never seen yourself. It also finds out *on its own* that ears matter and carpets don't, as long as the book has enough carpets in it.

:::{prf:algorithm} A plume detector from simulated gas and real ground
:label: ftm-unet-alg

**Input:** pictures of real ground without known leaks, and a way to make plumes.

1. Put plumes into the light and run the filter. Keep the answer ([Step 1](#ftm-unet-step-1)).
2. Cut tiles, and let a U-Net guess the answer ([Step 2](#ftm-unet-step-2)).
3. Make its error small ([Step 3](#ftm-unet-step-3)).
4. Read a whole new scene with it ([Step 4](#ftm-unet-step-4)).
5. Check its probabilities and its finds ([Step 5](#ftm-unet-step-5)).
:::

(ftm-unet-learn)=
## The picture book

(ftm-unet-step-1)=
### Step 1: Tiles with answers

We take a desert, put ten ragged plumes into its light as in [16.1](#ftm-implant-step-1), and run the filter again. We do that 20 times for each of the eight deserts, with leaks from 50 to 3,000 kg/h and winds from 1.5 to 8 m/s. That's 1,600 plumes.

What does the network get to see? Not the 56 or 57 channels. We give it three maps that the filter makes anyway:

- **how much a pixel looks like methane**, in noises;
- **how strange it is**, the distance of [13.6](#ftm-heavy-tails);
- **how bright it is.**

The chemistry is already in the first map. So the network doesn't have to learn what methane looks like. It only learns what *plumes* look like, and that takes far fewer examples.

The answer is one where the plume's gas is more than a fifth of the filter's noise, and zero elsewhere. No single pixel can show a fifth of a noise. But 200 of them together can.

::::{figure}
:label: fig-ftm-unet-tiles

:::{anywidget} figures/unet.mjs
:css: figures/start.css

{
  "figure": "tiles",
  "alt": "Five training tiles of 64 by 64 pixels. For each, four small pictures: the filter's map, how strange each pixel is, how bright it is, and the mask of the gas that was put in"
}
:::

Look at the filter's map first and guess where the plume is. Then look at the answer.
::::

(ftm-unet-step-2)=
### Step 2: A U-Net

A network that looks at one pixel can't see a shape. A network that looks at a wide piece at once loses the details. The **U-Net** [@ronneberger2015] does both:

```text
maps (3, 64, 64)                                        probability (64, 64)
   │                                                        ▲
   ├─ 16 channels at 64 × 64 ───── passed across ───────────┤   sees details
   ▼                                                        │
   ├─ 32 channels at 32 × 32 ───── passed across ───────────┤
   ▼                                                        │
   └─ 64 channels at 16 × 16 ───────────────────────────────┘   sees the whole plume
```

On the way down the picture gets smaller, so a small window covers a large piece of ground: one step at the bottom is 160 m. On the way up it gets large again. The links across carry the details that were lost on the way down.

If you've used multigrid to solve a Poisson equation, you've met this shape before. Coarse grids carry the long waves, fine grids the short ones.

Ours is small: 259,617 weights. What comes out is a number $z_i$ for each pixel, and the logistic curve turns it into a probability.

(ftm-unet-step-3)=
### Step 3: What counts as wrong

:::{important} The loss

$$
\begin{aligned}
\mathcal{L} = -\frac{1}{N}\sum_i \big[\,& m_i \ln p_i \\
& + (1 - m_i) \ln(1 - p_i)\big]
\end{aligned}
$$ (ftm-unet-eq-entropy)

$$
\;+\; 1 - \frac{2 \sum_i p_i m_i + 1}{\sum_i p_i + \sum_i m_i + 1}
$$ (ftm-unet-eq-dice)

$m_i$ is the answer, 0 or 1, and $p_i$ is the network's probability.
:::

The first part is the **cross-entropy**. It's the same score that you'd give a rain forecast, and it wants honest probabilities.

The second is the **Dice loss**. It's needed because plumes are rare. In a tile where 3 % of the pixels are plume, a network that always says "no plume" is right 97 % of the time, and the cross-entropy is already small. The Dice loss isn't fooled. It asks how much the guessed plume and the true one overlap, and "no plume" overlaps with nothing.

We train for 1,500 steps of 16 tiles. That's ten minutes on two cores of a processor, and no graphics card.

(ftm-unet-read)=
## A desert it has never seen

(ftm-unet-step-4)=
### Step 4: Read the scene

The scene is larger than a tile. So we cut it into tiles that overlap by a quarter, ask the network about each one, and blend them. A pixel near the edge of a tile counts less, because there the network can't see what's next to it.

::::{figure}
:label: fig-ftm-unet-says

:::{anywidget} figures/unet.mjs
:css: figures/start.css

{
  "figure": "says",
  "alt": "A piece of the Syrian desert, 210 by 300 pixels, with the sources of published plumes marked. The filter's map is full of speckles with plumes in between. The network's map is empty except for connected patches. Most look like the published outlines, and two large ones to the right of plume B have no outline"
}
:::

Switch between the filter and the network. Then compare with what Carbon Mapper published.
::::

At 50 %, the network marks 10 of the 12 published plumes in the whole scene. It misses C and L, the two smallest. It calls 9,629 pixels plume and the published outlines hold 9,190, and 6,203 are in both. It has learned to draw a plume from our puffs alone.

But 50 % isn't the line of the filter, so don't compare them yet. With ten false finds for each, the filter finds 11 of the 12, the heavy tails of [13.6](#ftm-heavy-tails) 10, and the network only 8. On the published plumes it's the *worst* of the three. (The list isn't neutral: the plumes on it were found in a map much like the filter's.)

Now look at the middle of the picture, to the right of plume B. The network is sure about two clouds that nobody published, of 1,031 and 816 pixels. In the filter's map their average score is 0.7 noises. No pixel there would catch your eye. But 1,000 pixels that all lean the same way by 0.7 noises are hard to get by chance. Go back to the filter's map: with half-closed eyes you can see an orange haze there, on the side to which the plumes around it drift.

(ftm-unet-step-5)=
### Step 5: Can you trust its probabilities?

When a forecast says 70 % rain, it should rain on 7 of 10 such days. We can check that here. We put new leaks into the Syrian desert, of the same mix of sizes as in training, and look at all pixels where the network says about 70 %.

::::{figure}
:label: fig-ftm-unet-trust

:::{anywidget} figures/unet.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "What the network says against the share of pixels that have our gas. In all clean ground the curve lies far below the line of an honest forecast, with 28 percent at 75 and 65 percent at 99. Without the places that it marks anyway it is closer, with 52 percent at 75 and 92 percent at 99"
}
:::

The dashed line is an honest forecast.
::::

It isn't honest. Blue counts all clean ground: where the network says 75 %, only 28 % of the pixels have our gas, and where it says 99 %, 65 %.

But the two clouds are in there, and if they're real gas, we blame the network for being right. So orange leaves out every place that it marks *without* our leaks. Now 99 % means 92 %, which is fine, and 75 % still means 52 %. This is too kind, since it also leaves out its real mistakes. The truth is between the two curves.

**In both, it's too sure from about 55 % on.** That's common for networks, and the Dice loss is one of the reasons people give: it rewards a clean yes or no. We haven't tested that here. So use the map to sort and to draw, and don't multiply the gas by it.

(ftm-unet-better)=
## Is it better, and why?

Now the test of [16.1](#ftm-implant-step-3): 72 ragged leaks of each size, which are new to all detectors, and for each detector the line that leaves the same number of false finds in the clean ground.

::::{figure}
:label: fig-ftm-unet-needs

:::{anywidget} figures/unet.mjs
:css: figures/start.css

{
  "figure": "needs",
  "alt": "The leak that is found half of the time by seven detectors. At ten false finds the filter needs 231 kilograms an hour, the network 205, the network with the filter's map alone 186, trained on one desert 277, on three 232, on smooth plumes 223 and on made-up noise 763"
}
:::

Blue is the filter with a line, orange the network, green the same network with something taken away.
::::

At **ten false finds** the network finds half of the leaks of 205 kg/h, and the filter 231. That's a small gain for ten minutes of training. At **thirty** it's 120 against 188, a third less gas. At **three** it's 778 against 285, and the network loses badly.

What did it need? Read the green dots:

- **Real ground.** Trained on made-up noise with a desert's covariance, it finds half at 763 kg/h. That's three times worse than the filter it reads from. It has never seen a hill, a track or a wadi, and we think that it takes them for plumes.
- **More than one desert.** With one it's 277, with three 232, with eight 205. We trained each of these once, so don't trust the small steps.
- **Ragged plumes?** With smooth ones it's 223, which isn't a difference that we can trust.
- **Strangeness and brightness?** Not in this desert, at ten false finds: with the filter's map alone it's 186. At thirty they help, 120 against 156. And in a city they matter a lot, as [16.4](#ftm-fair-step-5) shows.

So most of the work is done by the filter's map and by real ground.

(ftm-unet-turned)=
### Are the false finds false?

We call a find false if it's in ground without a published plume. But this is an oil field. What if some of them are leaks that nobody has published?

There's a neat way to check. Turn the filter's map upside down, so that minus becomes plus, and search again. **There's no gas below zero.** So whatever we find in the upside-down map is surely false. If false finds are only noise and odd ground, which is as often above zero as below, both maps should have the same number.

::::{figure}
:label: fig-ftm-unet-turned

:::{anywidget} figures/unet.mjs
:css: figures/start.css

{
  "figure": "turned",
  "alt": "The number of finds in clean ground against the line, for the ground as it is and upside down. For the network, 30 finds as it is against 8 upside down at 50 percent. For the filter there are 11 and 12 at its line of 2.6 noises"
}
:::

Each line on the network's probability, or on the filter's map, gives two counts.
::::

For the filter, with its line at 2.6 noises, there are 11 finds as it is and 12 upside down. That fits with false finds that are really false. Higher up there are even more upside down: this desert has a few things on the ground that look like the strong opposite of methane.

For the network it's the other way round. At 50 % there are **30 finds as it is, and 8 upside down.** Two more trainings of the same network give 30 against 17, and 35 against 10. And the finds aren't alike. The two clouds have 1,031 and 816 pixels. The largest find upside down has 142.

There are two ways to read this. Either many of the 30 are gas that nobody published: tails of the known plumes, or small leaks in an oil field. Or this ground leans to the methane side in wide, faint patches. The trick can't tell the two apart, and we don't have another look at the same place. We think it's gas, because the two clouds lie on the side to which the plumes drift.

It matters for the score. To get down to three false finds, the line has to climb almost to the top of the two clouds, to a probability of 99.999 %. There they break into pieces, and the pieces use up all three. That's why it loses at three. If we count the false finds upside down instead, and allow ten, the network finds half at 106 kg/h and the filter at 272.

**When a detector gets better than its answer sheet, the answer sheet starts to punish it.**

(ftm-unet-code)=
## The code

The block trains a tiny U-Net on a made-up map in half a minute. At the end, all three detectors may be wrong in 1 of 100 clean pixels.

:::{dropdown} Train a U-Net on plumes in noise
```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from geonnax.unet import UNet
from scipy.ndimage import gaussian_filter

rng, S = np.random.default_rng(0), 32


def tiles(n):
    """A filter's map with plumes in it, (n, 1, S, S), and the answer, (n, S, S)."""
    ground = rng.normal(size=(n, S, S))
    gas = np.zeros((n, S, S))
    for g in gas:
        r, c = rng.integers(6, S - 6), rng.integers(0, S // 2)
        x = np.arange(1, S - c + 1)
        y = np.arange(S)[:, None] - r - np.cumsum(rng.normal(0, 0.3, x.size))  # a wandering wind
        wide = 0.6 + 0.12 * x
        g[:, c:] = rng.uniform(0, 6) * np.exp(-0.5 * (y / wide) ** 2) / wide
    return jnp.array(ground + gas, "float32")[:, None], jnp.array(gas > 0.5, "float32")


def loss(net, x, m):
    z = jax.vmap(net)(x)[:, 0]                                 # (n, S, S), a logit for each pixel
    p = jax.nn.sigmoid(z)
    dice = 1 - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
    return optax.sigmoid_binary_cross_entropy(z, m).mean() + dice


@eqx.filter_jit
def step(net, state, x, m):
    value, slope = eqx.filter_value_and_grad(loss)(net, x, m)
    change, state = tool.update(slope, state)
    return eqx.apply_updates(net, change), state, value


net = UNet.init(8, key=jax.random.key(0), channels=1, out_channels=1, dim_mults=(1, 2), groups=4,
                attn_heads=1, attn_dim_head=8, weight_standardize=False)
net = jax.tree.map(lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a, net)
tool = optax.adam(3e-3)
state = tool.init(eqx.filter(net, eqx.is_inexact_array))
for i in range(301):
    net, state, value = step(net, state, *tiles(16))           # new plumes at every step
    if i % 100 == 0:
        print(f"step {i:3d}  loss {value:.2f}")

x, m = tiles(200)
m = np.array(m) > 0
maps = {"one pixel at a time": np.array(x[:, 0]), "blurred": gaussian_filter(np.array(x[:, 0]), (0, 1, 1)),
        "the network": np.array(jax.lax.map(net, x)[:, 0])}
for name, v in maps.items():
    line = np.quantile(v[~m], 0.99)                            # the same false pixels for all: 1 in 100
    print(f"{name:20s} finds {np.mean(v[m] > line):.0%} of the plume's pixels")
```
:::

It prints that the network finds 91 % of the plume's pixels, against 65 % for a blurred map and 19 % for single pixels. Here the ground is plain noise, so the network has an easy life.

(ftm-unet-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground looks like the training ground | a desert network in a city | false finds on roofs | train on both, [16.3](#ftm-labels) |
| plumes look like our puffs | wide, patchy, old plumes | it misses them, or finds only the core | real shapes, [16.3](#ftm-labels) |
| the training ground has no leaks | oil fields | the network learns that gas is *not* gas | choose ground without industry |
| large leaks are like medium ones | tens of tonnes an hour | the filter nulls them before the network looks | two passes, [13.4](#ftm-two-passes) |
| $p$ is a probability | another mix of plumes, rarer ones | it's too sure | check it again on your own mix |

If you remember one thing: **a network doesn't know what methane is. It knows what we showed it.**

Next, in [16.3](#ftm-labels), we show it the wrong things on purpose.

(ftm-unet-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{X}$ | a tile of the three maps | $\mathbb{R}^{3 \times 64 \times 64}$ | noises, —, — |
| $m_i$ | the answer: is there gas in pixel $i$? | $\{0, 1\}$ | — |
| $z_i$ | what the network gives for pixel $i$ (a logit) | $\mathbb{R}$ | — |
| $p_i$ | its probability, $1 / (1 + e^{-z_i})$ | $(0, 1)$ | — |
| $N$ | the pixels of all tiles in a step | $\mathbb{N}$ | — |
| $\mathcal{L}$ | the loss, what training makes small | $\mathbb{R}$ | — |

:::

:::{dropdown} Words

- **U-Net**: a network that shrinks a picture, grows it again, and passes the details across.
- **Mask**: a picture of zeros and ones, one where the plume is.
- **Cross-entropy**: a score for probabilities. Being sure and wrong costs most.
- **Dice loss**: one less the overlap of two masks.
- **Calibrated**: what it calls 70 % happens 7 times in 10.
:::

Others have trained detectors on simulated plumes in real pictures before us, for PRISMA [@joyce2023] and for Sentinel-2 [@rouetleduc2024].

`UNet` is in geonnax. The fits and the drawing code are in GeoBench, in [`reports/ftm-learned-detectors/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-learned-detectors). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their outlines are by Carbon Mapper and come with Planet's scenes.
