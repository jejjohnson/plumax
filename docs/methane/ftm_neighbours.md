---
title: "17.12 · Graph cuts and MRFs: neighbours agree"
subtitle: "Follow the methane · draw the plume"
short_title: "17.12 Graph cuts"
description: "Say that neighbouring pixels tend to agree, and write that down as a model. Then the single best mask can be found exactly, by cutting a network of pipes. It beats a pixel-by-pixel line, though most of the gain comes from judging whole pieces, and it loses to total variation. Its probabilities are far off."
label: "ftm-neighbours"
date: "2027-01-01"
keywords: ["methane", "Markov random field", "graph cut", "Ising", "Gibbs sampling", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

All the tricks so far, blurs, pieces, two lines, say one thing: gas sits next to gas. A Markov random field says it openly. Each pixel has a reward for being plume, and each pair of neighbours that disagree costs $\beta$. The best of all masks is then a minimum cut, and we compute it in 0.06 s for a whole scene. One line on each pixel has an overlap of 0.19 at 548 kg/h. If we choose whole pieces by their evidence it's 0.46, and with the neighbours 0.52. Total variation with two lines still has 0.59. The model also gives a probability for each pixel, and that's where it fails: where it says 55 %, it's 10 %. It doesn't know that gas is rare, and if we tell it so, it errs the other way.

+++

(ftm-neighbours-problem)=
## The problem

Look at a pixel with 1.5 noises. Is it gas? Alone you can't say. But if all eight pixels around it read 1.5 as well, you'd bet on it.

We've used that again and again. A blur does it, a piece of five touching pixels does it, hysteresis does it. Each was a trick that worked. Now we want one *model* that contains the thought, so that we can ask it questions: what's the best mask? What are other good masks? How sure are you about this pixel?

### Running example: the same desert

We have the matched filter's map of the Syrian desert, without a blur, and our leaks. The promise is the same: at most ten false pieces.

(ftm-neighbours-idea)=
## The idea

**ELI5: a class trip.** Each child may choose between the zoo and the museum. Each has a wish of their own, strong or weak. But sitting apart from your friends is no fun. So children with a weak wish go where their friends go, and only those who really want something else leave the group. The teacher looks for the plan with the least grumbling.

The wishes are the readings. The friends are the four neighbours.

:::{prf:algorithm} The best mask when neighbours agree
:label: ftm-neighbours-alg

**Input:** a map in noises, a reward for gas, and a price $\beta$ for neighbours that disagree.

1. Turn each reading into a reward for being plume ([Step 1](#ftm-neighbours-step-1)).
2. Add a price for each pair of neighbours that disagree ([Step 2](#ftm-neighbours-step-2)).
3. Find the mask with the most reward, as a minimum cut ([Step 3](#ftm-neighbours-step-3)).
4. Keep the pieces with enough evidence ([Step 4](#ftm-neighbours-step-4)).
:::

(ftm-neighbours-model)=
## The model

(ftm-neighbours-step-1)=
### Step 1: What a reading is worth

Empty ground reads 0, give or take 1. For gas we say 1.5, give or take 1.2. That's roughly what plumes of 300 to 500 kg/h read. Small ones read less and large ones far more, so it's a crude choice. Then a reading $s$ speaks for gas by

$$
r(s) = \ln \frac{\mathcal{N}(s;\, 1.5,\, 1.2^2)}{\mathcal{N}(s;\, 0,\, 1)}
$$ (ftm-neighbours-eq-reward)

It's in nats. Above zero it votes for gas, under zero against. On top there's a price $\lambda$ for each plume pixel, since gas is rare.

(ftm-neighbours-step-2)=
### Step 2: Neighbours

:::{important} A Markov random field

$$
\begin{aligned}
\ln p(\mathbf{m} \mid \mathbf{s}) ={}& \sum_i m_i\,(r_i - \lambda) \\
&- \beta \sum_{i \sim j} [m_i \neq m_j]
\end{aligned}
$$ (ftm-neighbours-eq-mrf)

$m_i$ is 1 for plume and 0 for ground. The second sum runs over pairs of neighbours, left and right, up and down.
:::

"Markov" means: if you know a pixel's four neighbours, the rest of the map tells you nothing more about it.

What does this prior like, on its own? Take the map away, and let pixels only look at each other. It's the **Ising model**, which physicists use for magnets:

::::{figure}
:label: fig-ftm-neighbours-ising

:::{anywidget} figures/neighbours.mjs
:css: figures/start.css

{
  "figure": "ising",
  "alt": "A square of pixels that only want to agree with their neighbours. With a wish of 0.5 it stays a salt-and-pepper pattern in which 64 percent of the neighbours agree. Above about 0.9 large patches of one kind grow"
}
:::

Press "run it", then raise the wish above 0.9 and watch.
::::

At $\beta = 0$ it's noise. At 0.5 there are crumbs. And above about 0.88 [@onsager1944], patches grow until one side wins the whole picture. There's no value that gives *a few plume-sized patches*. So as a picture of plumes this prior is poor. It only knows that neighbours agree.

(ftm-neighbours-cut)=
## The best mask

(ftm-neighbours-step-3)=
### Step 3: Cut the pipes

A scene of 194,240 pixels has $2^{194240}$ masks. We can't try them. But there's a wonderful trick [@greig1989]. Build a network of pipes:

- a pipe from the **source** to each pixel with a positive reward, as wide as the reward,
- a pipe from each pixel with a negative one to the **sink**, as wide as the loss,
- a pipe of width $\beta$ between neighbours.

Now cut pipes until no water gets from source to sink, and cut as little width as you can. The pixels still wet are the plume. Each way to cut is a mask, and its width is what that mask loses. So **the cheapest cut is the best mask**, not a good one, the best.

And the cheapest cut is easy to find, since it's as wide as the largest flow that gets through. SciPy has that. For our scene it takes 0.06 s. We checked it against all 4,096 masks of a 3 by 4 map.

::::{figure}
:label: fig-ftm-neighbours-agree

:::{anywidget} figures/neighbours.mjs
:css: figures/start.css

{
  "figure": "agree",
  "alt": "A leak of 548 kilograms an hour with the best masks for five strengths of agreement, a random draw, and the chance of each pixel. At zero the mask is dust, at 1 it is 10 pieces and the plume in one of them"
}
:::

Press from β = 0 to 3. The dust goes first, and in the end the thin parts of the plume go too.
::::

If this reminds you of [17.7](#ftm-level-sets-exact), you're right. There we paid for the length of an edge and collected what lay above a line. It's the same bargain, pixel by pixel.

(ftm-neighbours-step-4)=
### Step 4: Choose the pieces by their evidence

Now the promise. With one price $\lambda$ for both jobs we fall into the trap of this chapter again: to get down to ten false pieces, it has to be high, and then only cores are left. The overlap at 548 kg/h goes from 0.19 without neighbours to 0.34 at $\beta = 3$, which is better, and not good.

So: no price, $\lambda = 0$, and let the cut draw wide masks. Then add up the reward in each piece. That's its **evidence**, in nats. Keep those with more than 116, where ten false ones are left.

::::{figure}
:label: fig-ftm-neighbours-sizes

:::{anywidget} figures/neighbours.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "Overlap against the size of the leak for a line on each pixel alone, for neighbours with pieces chosen by evidence, and for total variation with two lines. At 548 kilograms an hour it is 0.19, 0.52 and 0.59"
}
:::

β = 0.5 was best on the practice leaks.
::::

At 548 kg/h the overlap is **0.52**, and at 3 t/h 0.84. Half of the leaks from 305 kg/h on are found.

How much of that is the neighbours? Less than we'd hoped. Choose pieces by their evidence with $\beta = 0$, so without any agreement, and the overlap at 548 kg/h is already 0.46, with half found at 336 kg/h. At 3 t/h it's the same 0.84. **Most of the gain comes from judging pieces as a whole, and the neighbours add a little.**

 Total variation with two lines has 0.59, 0.91 and 207 kg/h. Why is the proper model worse than the trick? Our guess is that evidence adds up, so a large weak stain of odd ground collects more than a small strong plume does. Two lines ask for one really bright pixel, which such a stain seldom has.

(ftm-neighbours-sure)=
## How sure is it?

A model can do what a trick can't: give **many** masks. Gibbs sampling [@geman1984] draws them. Visit a pixel, look at its four neighbours, and toss a coin whose odds are

$$
\ln\frac{p}{1-p} = r_i - \lambda + \beta\,(n_1 - n_0)
$$ (ftm-neighbours-eq-gibbs)

where $n_1$ of the neighbours are plume and $n_0$ ground. Go over the map many times. In how many of the draws is a pixel plume? That's its probability. So we can ask, as we asked the network in [17.9](#ftm-network-masks-step-1): is it honest?

::::{figure}
:label: fig-ftm-neighbours-honest

:::{anywidget} figures/neighbours.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "Share of pixels with our gas against the chance that the samples give. Without a price the curve is far below the diagonal: at 55 percent it is 10. With a high price it is far above: at 15 percent it is 61"
}
:::

One is too sure that there is gas, the other too sure that there is none.
::::

No. (The first has β = 0.5 and no price, the second β = 1 and the price of 1.85 that keeps the promise.) Without a price, where the samples say 50 to 60 %, 10 % of the pixels have gas. With the high price it's the other way round. And the mass is worse. We took the middle 90 % of the draws for each leak, from 311 to 1,700 kg/h. The true gas lies in there for **17 % of the leaks at best**, and for none of 1,700 kg/h.

The draws don't differ enough. Their masses spread by 2 to 12 %, while they're 10 to 14 % off. Several things are wrong:

- **The price.** With $\lambda = 0$ the model believes, before it looks, that plume is as common as ground. In truth about 2 % of the pixels are plume. With the high price it believes that plume is rarer than it is. One number can't say how rare gas is *here*.
- **The map.** It reads 7 to 10 % low in these plumes, even under the true mask. No choice of mask can repair that, and the model knows nothing of it.
- The noise hangs together over many pixels. Our reward takes each reading as news, and the tenth reading of the same dark field isn't. We guess that this matters too, but we haven't separated it.
- The gas reads 1.5 everywhere, in the model. A faint tail at 0.4 noises is simply ground to it, in every draw.

So use the cut for a mask, and don't sell its probabilities. In [17.14](#ftm-excursion) we build a model whose noise does hang together.

(ftm-neighbours-code)=
## The code

:::{dropdown} A minimum cut, and Gibbs samples
```python
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

rng = np.random.default_rng(1)
y, x = np.indices((60, 80))
truth = (abs(y - 30 - 4 * np.sin(x / 9)) < 1 + x / 14) & (x > 8) & (x < 68)
s = rng.normal(size=truth.shape) + 1.5 * truth
reward = 0.5 * s**2 - 0.5 * ((s - 1.5) / 1.2) ** 2 - np.log(1.2)


def best_mask(reward, beta):
    """The mask with the most reward, less beta for each pair that disagrees."""
    n, name = reward.size, np.arange(reward.size).reshape(reward.shape)
    a = np.r_[name[:, :-1].ravel(), name[:-1].ravel()]
    b = np.r_[name[:, 1:].ravel(), name[1:].ravel()]
    r = np.round(1000 * reward.ravel()).astype(int)             # flows are whole numbers
    up, down = np.flatnonzero(r > 0), np.flatnonzero(r < 0)
    rows = np.r_[a, b, np.full(up.size, n), down]
    columns = np.r_[b, a, up, np.full(down.size, n + 1)]
    width = np.r_[np.full(2 * a.size, round(1000 * beta)), r[up], -r[down]]
    pipes = coo_matrix((width, (rows, columns)), (n + 2, n + 2)).tocsr().astype("int32")
    left = pipes - maximum_flow(pipes, n, n + 1).flow
    left.eliminate_zeros()
    wet = breadth_first_order(left, n, return_predecessors=False)
    return np.isin(name, wet)


def gibbs(mask, reward, beta, sweeps):
    m = np.pad(mask.astype(float), 1)
    some = np.pad(np.ones_like(reward), 1)
    add = lambda v: v[:-2, 1:-1] + v[2:, 1:-1] + v[1:-1, :-2] + v[1:-1, 2:]
    for _ in range(sweeps):
        for colour in (0, 1):                                   # a chess board, so neighbours stand still
            p = 1 / (1 + np.exp(-(reward + beta * (2 * add(m) - add(some)))))
            m[1:-1, 1:-1] = np.where((y + x) % 2 == colour, rng.random(p.shape) < p, m[1:-1, 1:-1])
        yield m[1:-1, 1:-1] > 0


overlap = lambda m: (m & truth).sum() / (m | truth).sum()
for beta in (0.0, 0.5, 1.0, 2.0):
    print(f"beta {beta}: overlap of the best mask {overlap(best_mask(reward, beta)):.2f}")
draws = list(gibbs(best_mask(reward, 1.0), reward, 1.0, 300))[50:]
size = np.array([m.sum() for m in draws])
low, high = np.quantile(size, [0.05, 0.95])
print(f"size: {low:.0f} to {high:.0f} pixels in 90 % of the draws, {truth.sum()} in truth")
```
:::

The best mask goes from an overlap of 0.25 without neighbours to 0.91 at $\beta = 1$, and a stronger wish makes it worse. The draws have 535 to 600 pixels in 90 % of the cases, and the truth has 439. It's the missing price again: 9 % of these pixels are plume, and the model expects half.

(ftm-neighbours-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| each pixel's noise is its own | stripes, fields, a blurred map | much too sure, large false pieces | a model of the noise, [17.14](#ftm-excursion) |
| gas reads 1.5 noises | faint tails, bright cores | tails are cut off | a reward that depends on the distance to the core |
| four neighbours | slanted edges | edges like stairs | eight neighbours, the slanted ones at a lower price |
| plumes are blobs | thin plumes | a high $\beta$ eats them | a small $\beta$ |

If you remember one thing: **a model that finds the best mask needn't know how good it is.**

Next, in [17.13](#ftm-ensemble), we ask eight networks and see whether their quarrel tells us more.

(ftm-neighbours-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m_i$ | 1 for plume, 0 for ground | $\{0, 1\}$ | — |
| $s_i$ | the reading of pixel $i$ | $\mathbb{R}$ | noises |
| $r_i$ | its reward for being plume | $\mathbb{R}$ | nats |
| $\lambda$ | the price of a plume pixel | $\mathbb{R}$ | nats |
| $\beta$ | the price of a pair that disagrees | $\mathbb{R}_{\geq 0}$ | nats |
| $i \sim j$ | pixels that share a side | pairs | — |

:::

:::{dropdown} Words

- **Nat**: a unit of evidence. One nat makes the odds 2.7 times better.
- **Minimum cut**: the cheapest set of pipes whose removal parts source and sink.
- **Gibbs sampling**: drawing one unknown at a time, given all others.
:::

There's no graph cut in our libraries yet. The one on this page is short, and it's the one that the fits use.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
