---
title: "17.9 · From a U-Net's probabilities to masks"
subtitle: "Follow the methane · draw the plume"
short_title: "17.9 Network masks"
description: "A U-Net gives each pixel a probability, and then somebody has to draw the line. At one half the masks are good, and there are 30 false pieces. A strict line keeps the promise and shrinks the masks. Two lines give both: the best masks of the chapter up to 1 t/h."
label: "ftm-network-masks"
date: "2027-01-01"
keywords: ["methane", "U-Net", "calibration", "threshold", "segmentation", "Dice"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

A network doesn't draw masks. It gives each pixel a probability, and we choose where to cut. We take the U-Net of chapter 16, and first ask whether its probabilities are honest. They aren't: where it says 55 %, it's 28 %, and that's without the places it's wrongly sure about. Two numbers repair that. Then we cut. At one half we get good masks and 30 false pieces. With a line at 99.91 % we get ten false pieces, and lose more than half of a middling plume's pixels. With two lines we get both: an overlap of 0.52 at 311 kg/h and 0.69 at 548, against 0.38 and 0.59 for the best method without a network. Above 1.7 t/h total variation is still better.

+++

(ftm-network-masks-problem)=
## The problem

In [16.2](#ftm-unet) we trained a small U-Net on leaks that we had put into real scenes. It found more than the matched filter did. But finding was all we asked. We took a piece of five sure pixels as a find, and never looked at its shape.

Now we want the shape, since the gas is added up over it. Where do you cut? Most people write `p > 0.5` and don't think about it again. We'll see that this 0.5 mixes up two questions: **is there a plume at all, and how far does it reach?**

### Running example: the network of chapter 16

Same network, same weights, same three maps as input. Our leaks in the Syrian desert are new to it. And the promise is that of the whole chapter: at most ten false pieces in 282 km² of clean ground.

(ftm-network-masks-idea)=
## The idea

**ELI5: a shy and a bold friend.** One friend says "I'm absolutely sure" about everything. Another one says "maybe, 60 %" when it's as good as certain. Before you bet on what they say, you learn how each of them talks. A network is usually the first friend.

Once you know how it talks, you can decide. And deciding "is this a plume?" needs more certainty than deciding "does the plume go on to this pixel?"

:::{prf:algorithm} From probabilities to a mask
:label: ftm-network-masks-alg

**Input:** the network's logits, leaks with a known truth, and empty ground.

1. Learn a slope and a shift that make the probabilities honest ([Step 1](#ftm-network-masks-step-1)).
2. Choose the cut for the question that you have: the best overlap ([Step 2](#ftm-network-masks-step-2)), or few false pieces ([Step 3](#ftm-network-masks-step-3)).
3. Or take two cuts, one for each question ([Step 4](#ftm-network-masks-step-4)).
:::

(ftm-network-masks-honest)=
## Are the probabilities honest?

(ftm-network-masks-step-1)=
### Step 1: Cool it down

Take all pixels where the network says about 70 %. If it's honest, 70 % of them have gas. That's the same test as for a rain forecast.

::::{figure}
:label: fig-ftm-network-masks-trust

:::{anywidget} figures/network_masks.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "Share of pixels with our gas against what the network says. As it comes, the curve lies far under the diagonal: at 55 percent it is 28, and at 93 percent 49. Cooled, it follows the diagonal"
}
:::

Below the dashed line the network is too sure of itself.
::::

It talks like the first friend. A likely reason is half of its loss in training: a Dice loss rewards sure answers, right or wrong. We didn't test that.

We left something out of this figure: the 30 places that the network marks even when none of our leaks is there, 3,364 pixels. Most of them lie in two large clouds next to published plumes, which are probably real gas that nobody listed ([16.2](#ftm-unet)). If you count them all as wrong, 55 % is only 16 %.

To repair it, change the logit $z$, the number before the sigmoid:

$$
q = \sigma(a\,z + b)
$$ (ftm-network-masks-eq-cool)

On the practice leaks the best fit is $a = 0.51$ and $b = -1.27$. It's called **Platt scaling**, and with $b = 0$ it's **temperature scaling** [@guo2017]. The mean gap between said and true shrinks from 0.7 % to 0.1 %. Most pixels are empty and the network knows it, so look at the curve more than at this mean. And with the 30 places back in, the cooled curve sags too: where it says 55 %, it's 31 %. No slope and no shift can repair a mistake that the network is sure of.

Does cooling change any mask? No. It moves each probability, but it never swaps two. **Calibration changes what a number means, not which pixels come first.** You need it when somebody else reads the number, or when you compute with it, as we do now.

(ftm-network-masks-cut)=
## Where to cut

(ftm-network-masks-step-2)=
### Step 2: The best cut isn't one half

Say that the probabilities $q_i$ are honest, and that you want the best overlap. We take Dice here, since its rule is simple:

:::{important} The best cut for Dice

Keep the pixels with

$$
q_i \;\geq\; \tfrac{1}{2}\, D^{\star}
$$ (ftm-network-masks-eq-cut)

where $D^{\star}$ is the best Dice that you can expect.
:::

So if the plume is clear and you expect a Dice of 0.9, cut at 0.45. But if it's faint and you can't expect more than 0.3, cut at **0.15** [@lipton2014]. Play with it:

::::{figure}
:label: fig-ftm-network-masks-toy

:::{anywidget} figures/network_masks.mjs
:css: figures/start.css

{
  "figure": "toy",
  "alt": "Expected Dice against how many pixels are drawn, for a plume with 40 sure pixels and a rim of 400 pixels in doubt. With a chance of 30 percent for each pixel of the rim, the core alone gives 0.40, and core and rim 0.53"
}
:::

The rim is more likely empty than not, and still it pays to draw it.
::::

Why? Dice doesn't count empty pixels that you left empty. If you draw too little, you lose for sure. If you draw a doubtful rim, you win a bit on average.

For our leaks, if someone tells us where to look, the best cut is at 0.16 for 100 kg/h, 0.31 at 176, and 0.46 from 1 t/h on. It helps the small ones: at 176 kg/h the Dice goes from 0.35 to 0.42. But the network expected 0.59 there. It's honest on average over all pixels, and too hopeful about faint leaks.

(ftm-network-masks-step-3)=
### Step 3: One line that keeps the promise

Now nobody tells us where to look. At one half the network draws **30** pieces in the clean ground, three times what we allow. To get down to ten, the line has to go up to 99.91 %.

::::{figure}
:label: fig-ftm-network-masks-says

:::{anywidget} figures/network_masks.mjs
:css: figures/start.css

{
  "figure": "says",
  "alt": "A leak in the desert with the probabilities of the network in orange, the true outline, and the mask for a line of your choice. At 548 kilograms an hour a line at 99.9 percent keeps 225 of 364 pixels"
}
:::

Move the first slider down and the mask fills the plume. Then the false pieces come, elsewhere.
::::

And what does that line do to the shape? It keeps the core, where the network is surest, and throws away the rim. At 548 kg/h the overlap falls from 0.70 to 0.42, and the mask holds 57 % of the gas. It's the same trap as in [17.2](#ftm-one-threshold): one number can't answer two questions.

(ftm-network-masks-step-4)=
### Step 4: Two lines, again

So we do what we did in [17.3](#ftm-two-thresholds). A piece counts if its **surest pixel** is above 99.92 %. It's drawn down to **90 %**, which was best on the practice leaks.

::::{figure}
:label: fig-ftm-network-masks-sizes

:::{anywidget} figures/network_masks.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "Overlap against the size of the leak. Two lines on the network reach 0.52 at 311 kilograms an hour and 0.83 at 3,000. One strict line reaches 0.23 and 0.76. Total variation with two lines reaches 0.38 and 0.91"
}
:::

The dashed curve breaks the promise: it has 30 false pieces.
::::

- Half of the leaks from **181** kg/h on are found. With one line it's 206.
- The overlap at 548 kg/h is **0.69**, as good as the cut at one half, with a third of its false pieces.
- The mask holds 87 % of the gas there.

Against the best method without a network, total variation with two lines from [17.7](#ftm-level-sets-exact), the network wins up to 1 t/h. Above that it loses: 0.83 against 0.91 at 3 t/h. A strong plume has a sharp edge in the map itself. Our guess is that the network, which looks at it through layers that halve the picture, blurs that edge.

You may ask why the surest pixel, and not the mean of a piece, or its size. We tried. The mean finds half at 178 kg/h, so it's the same. The size and the sum of the probabilities need 200.

### Do other trainings agree?

Chapter 16 taught us to train more than once. Two more networks, from the same recipe and other random starts, find half of the leaks at 181 and 176 kg/h with two lines. Their overlaps differ by 0.03 at most. With one strict line they spread a little more, from 189 to 206, and the line itself moves from 99.91 to 99.96 %. So **look up the line anew for each training.**

(ftm-network-masks-code)=
## The code

:::{dropdown} An overconfident forecast, cooled and cut
```python
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import expit

rng = np.random.default_rng(3)


def scene(leaks):
    """True gas of some round leaks, and logits that shout."""
    truth = np.zeros((256, 256), bool)
    y, x = np.indices(truth.shape)
    for r, c in rng.integers(20, 236, (leaks, 2)):
        truth |= np.hypot(y - r, x - c) < rng.uniform(4, 9)
    view = gaussian_filter(1.0 * truth, 1.5) + rng.normal(size=truth.shape)
    return truth, 28 * gaussian_filter(view, 1.5) - 9


def gap(p, m, groups=10):
    at = np.minimum((p * groups).astype(int), groups - 1)
    return abs(np.bincount(at.ravel(), (p - m).ravel(), groups)).sum() / p.size


def dice(on, truth):
    return 2 * (on & truth).sum() / (on.sum() + truth.sum())


truth, z = scene(12)                                             # practice
wrong = lambda w: np.mean(np.logaddexp(0, w[0] * z + w[1]) - truth * (w[0] * z + w[1]))
a, b = minimize(wrong, [1.0, 0.0], method="Nelder-Mead").x
truth, z = scene(12)                                             # new ground
q = expit(a * z + b)
print(f"slope {a:.2f}, shift {b:.2f}: gap {gap(expit(z), truth):.3f} -> {gap(q, truth):.3f}")

s = np.sort(q.ravel())[::-1]                                     # the surest first
hoped = 2 * np.cumsum(s) / (np.arange(1, s.size + 1) + s.sum())
cut = s[hoped.argmax()]
print(f"best cut {cut:.2f}, half of the Dice it hopes for, {hoped.max():.2f}")
print(f"real Dice: {dice(q >= cut, truth):.2f}, at one half {dice(q > 0.5, truth):.2f}")
```
:::

The cooling finds its two numbers, and the gap falls from 0.062 to 0.001. The best cut is at 0.40, half of the 0.80 that it hopes for, and the real Dice is 0.81. At one half it's 0.80, so for a clear plume it hardly matters.

(ftm-network-masks-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the scene is like the practice | another desert, another season | the two numbers of the cooling are off | put leaks into the new scene and fit again |
| leaks are as common as in the practice | always: we pasted in 24 a scene | the probabilities are too high by far | read them as a ranking, not as a chance |
| a plume's surest pixel tells a plume | a bright roof | a false piece with 99.99 % | look at it, [17.10](#ftm-one-each) and chapter 18 |
| plumes look like those in training | other winds, other pixels | soft or missing rims | train on shapes like yours, [16.3](#ftm-labels) |

The second row is easy to forget. Our probabilities are honest *for scenes with 24 leaks in them*. In a real desert with one leak, or none, the same 90 % means much less.

If you remember one thing: **decide first whether, and then how far, and use a line for each.**

Next, in [17.10](#ftm-one-each), the network learns to tell two plumes apart.

(ftm-network-masks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $z$ | the network's logit | $\mathbb{R}^{N_y \times N_x}$ | — |
| $\sigma$ | the sigmoid, from a logit to a probability | $\mathbb{R} \to (0, 1)$ | — |
| $a, b$ | the slope and the shift of the cooling | $\mathbb{R}$ | — |
| $q_i$ | the cooled probability of pixel $i$ | $(0, 1)$ | — |
| $D^{\star}$ | the best expected Dice | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Dice**: twice the shared pixels over the sum of both masks. With the overlap $J$ it's $2J/(1+J)$.
- **Calibration**: making a probability mean what it says.
- **Logit**: $\ln \frac{p}{1-p}$. It's 0 at one half, and about 7 at 99.9 %.
:::

The network, its training and its weights are those of [16.2](#ftm-unet).

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
