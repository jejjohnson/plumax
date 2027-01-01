---
title: "13.2 · How many clusters? Size, shrinkage, soft or hard"
subtitle: "Follow the methane · find the gas"
short_title: "13.2 How many clusters?"
description: "More clusters fit a city better, and a small cluster swallows the plume that lies in it. We find the law for what's swallowed, watch the usual score for the number of clusters ask for far too many, and let pixels belong to several clusters at once."
label: "ftm-how-many-clusters"
date: "2027-01-01"
keywords: ["methane", "matched filter", "clusters", "BIC", "sample size", "soft clustering", "shrinkage", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
  BIC: Bayesian information criterion, a score for how many parameters a fit deserves
---

+++ {"part": "abstract"}

Each new cluster makes the ground simpler, and leaves fewer pixels to learn it from. If a plume of 45 pixels lies in a cluster of 150, more than half of its gas disappears. A short law says how much: $(1 - n/N)(1 - D_b/N)$. Over Buenos Aires the big step is from one cluster to two, from 449 to 341 kg/h. After that a hard sorting gains next to nothing, though BIC goes on asking for more clusters, up to 24. If every pixel may belong to several clusters, more of them keep helping a little: 298 kg/h with 32.

+++

(ftm-how-many-clusters-problem)=
## The problem

[13.1](#ftm-clusters) gave each of four kinds of ground its own filter. Why four? With forty kinds, each would be even simpler.

But a filter learns from the pixels it has, and the plume is among them. In a small cluster the plume is a big part of what the filter calls normal.

**How many clusters should a scene have, and how small may one get?**

It's the old trade of bias and variance. If you've ever binned altimeter data, you know it: small bins follow the eddies, and each has too few passes in it.

### Running example: Buenos Aires

The same 97,000 clean pixels as in [13.1](#ftm-clusters), in 57 channels. To fit as many as 32 clusters we sort the pixels by their six strongest patterns (the first six EOFs, each scaled to the same spread). The filters still use all the channels. For the plume in the small cluster we draw pixels of the same city at random.

(ftm-how-many-clusters-idea)=
## The idea

**ELI5: the song in the small room.** You learn the noise of each room by listening for a while. If a song plays in one corner of the big hall, it hardly changes what you call normal. If it plays in half of a tiny room, you'll think the song **is** the noise. Then you cancel it, and hear nothing.

:::{prf:algorithm} Choose the number of clusters
:label: ftm-how-many-clusters-alg

**Input:** a scene, the size of the plumes you look for, and a few numbers $K$ to try.

1. Work out how small a cluster may be before it eats the plume ([Step 1](#ftm-how-many-clusters-step-1)).
2. Don't trust a score that has never heard of gas ([Step 2](#ftm-how-many-clusters-step-2)).
3. Put leaks in, and take the smallest $K$ after which nothing improves ([Step 3](#ftm-how-many-clusters-step-3)).
4. If you want more clusters, share the pixels out ([Step 4](#ftm-how-many-clusters-step-4)).
:::

(ftm-how-many-clusters-small)=
## How small is too small?

(ftm-how-many-clusters-step-1)=
### Step 1: The law of the eaten plume

Put a plume of $n$ pixels into a cluster of $N$, learn the mean and the covariance from all $N$, and read the plume. Two things are lost.

**The mean moves.** The plume's own gas is in the cluster's mean, $n/N$ of it, and gets subtracted.

**The covariance remembers.** Each pixel helped to make the covariance that judges it. With $D_b$ channels and $N$ pixels, the filter can bend itself to cancel a part of about $D_b / N$ of what's special in any of them.

:::{important} What is left of the gas

$$
\begin{aligned}
\frac{\hat\alpha}{\alpha} &\approx \Big(1 - \frac{n}{N}\Big) \Big(1 - \frac{D_b}{N}\Big)
\end{aligned}
$$ (ftm-how-many-clusters-eq-law)

$n$ is the number of pixels with gas, $N$ the number in the cluster, and $D_b$ the number of channels. It needs $N > D_b + 1$. We found this by reasoning and checked it with the runs below. It isn't a theorem from a book.
:::

::::{figure}
:label: fig-ftm-how-many-clusters-eaten

:::{anywidget} figures/how_many_clusters.mjs
:css: figures/start.css

{
  "figure": "eaten",
  "alt": "The share of the gas that is left against the size of the cluster, from 80 to 10,000 pixels. With a covariance from the cluster itself it rises from 21 percent at 80 to 77 percent at 300 and 99 percent at 10,000, right on the dashed line of the law. With the covariance of the whole city it is 81 percent at 80"
}
:::

Try the larger plume. The dots are the median of 60 draws, and the dashed line is the law.
::::

**Check the number.** For 45 pixels in a cluster of 150: $(1 - 45/150)(1 - 57/150) = 0.70 \times 0.62 = 0.43$. The runs say 0.43. In a cluster of 300 it's 0.69, in one of 1,000 it's 0.90, and in one of 10,000 it's 0.99.

Most methods would show you the plume anyway, only too weak. That's worse than missing it, because you'd turn it into kilograms.

**The second loss has a repair.** Take the cluster's *mean* and the whole city's *covariance*. The mean needs few pixels and the covariance needs many, as in [12.3](#ftm-covariance). In the cluster of 150 that leaves 70 %, which is the first factor alone. Statisticians call it partial pooling.

(ftm-how-many-clusters-choose)=
## Choosing the number

(ftm-how-many-clusters-step-2)=
### Step 2: The score that asks for too many

The usual way to choose $K$ is BIC. It rewards a good fit and charges for each parameter. Lower is better. We compute it on pixels that the mixture wasn't fitted to.

::::{figure}
:label: fig-ftm-how-many-clusters-number

:::{anywidget} figures/how_many_clusters.mjs
:css: figures/start.css

{
  "figure": "number",
  "alt": "BIC against the number of clusters. It falls steeply from 552,000 with one to 456,000 with four, and slowly on to 436,000 with 24. The second view shows the noise on other pixels, which falls from 318 with one to 295 with two and 276 with 32"
}
:::

Switch to the noise on other pixels. That's closer to what we want.
::::

BIC falls until 24 clusters. It isn't wrong. The city really isn't a sum of four bell curves, and with the 32,000 pixels that we score even a small misfit is worth a new one. But BIC answers "what describes this ground?" and we ask "what shows the gas?"

The noise on rows that weren't used is a better hint. We take the spread of the middle half of the pixels here, so that a few wild ones don't decide. That's why it's smaller than the 441 of [13.1](#ftm-clusters). It drops from 318 ppm·m with one cluster to 295 with two, 287 with four and 280 with eight, and then hardly moves: 276 with 32.

(ftm-how-many-clusters-step-3)=
### Step 3: Ask the leaks

::::{figure}
:label: fig-ftm-how-many-clusters-leak

:::{anywidget} figures/how_many_clusters.mjs
:css: figures/start.css

{
  "figure": "leak",
  "alt": "The leak that is found half of the time against the number of clusters. It drops from 449 kilograms an hour with one to about 341 with two. With hard clusters it stays between 335 and 353 after that. With pixels that are shared out it goes on down to 298 with 32"
}
:::

Pick a way of sorting. The band holds 8 of 10 redraws of the leaks.
::::

| Clusters | A filter for each | Small ones lean on the rest | Pixels shared out |
|--:|--:|--:|--:|
| 1 | 449 | | |
| 2 | 341 | 341 | 338 |
| 4 | 341 | 341 | 324 |
| 8 | 335 | 331 | 321 |
| 16 | 353 | 380 | 314 |
| 32 | 335 | 350 | **298** |

These are kg/h, at ten false finds in the clean city. The bands are 20 to 50 kg/h wide, and the numbers come from one start of the mixture. So with hard clusters **everything after two is a tie**. The sorting matters as much as the number, by the way: the four clusters of [13.1](#ftm-clusters) were sorted by all 57 channels, and got 313.

"Lean on the rest" mixes each cluster's covariance with the common one, as if 300 more pixels of average ground were in it. On this scene it doesn't help, and with 16 and 32 clusters it's even a little worse: a small cluster is small because it's *unlike* the rest, so the rest is a poor teacher. At least that's our reading. Keep it for scenes where a cluster has fewer than a few hundred pixels.

(ftm-how-many-clusters-step-4)=
### Step 4: Ask every filter

At 30 m, a pixel can be half roof and half tree. Often the mixture can't decide about such a pixel. It doesn't say "roof". It says "roof, with a chance of 70 %". (That's how sure it is, and not how much roof there is.) Hard sorting throws that away. So read the pixel with every filter, and average:

:::{important} Shared out

$$
\begin{aligned}
\hat\alpha_i &= \frac{\sum_k r_{ik} \, \hat\alpha_{ik} / \sigma_k^2}{\sum_k r_{ik} / \sigma_k^2},
&
\sum_k r_{ik} &= 1
\end{aligned}
$$ (ftm-how-many-clusters-eq-soft)

$r_{ik}$ is the chance that pixel $i$ is of kind $k$, $\hat\alpha_{ik}$ is its reading with the filter of kind $k$, and $\sigma_k$ is the noise of that filter. A quiet filter counts for more.
:::

Now extra clusters do no harm, and bring a little each time. At 32 it's 298 kg/h, with 8 of 10 redraws between 288 and 310. With hard clusters it's 335. The jumps along the edges between two kinds are gone. We think that's where the gain comes from, because a jump can look like a plume's edge, but we didn't test it.

**What would we do?** Start with four, shared out. Check that the smallest cluster has at least twenty times as many pixels as there are channels *and* as the plume has. Then the law promises at least 90 % of the gas. Go higher only if leaks that you put in say so.

(ftm-how-many-clusters-code)=
## The code

The block runs as it is. It tests the law with a plume of 45 pixels.

:::{dropdown} How much gas does a small cluster leave?
```python
import numpy as np

rng = np.random.default_rng(0)
B, plume = 56, 45
t = -2e-5 * np.abs(np.sin(np.linspace(0, 9, B)))
gas = 1000 * t                                                 # what the plume adds to ln(light)

print("pixels  gas that is left   the law")
for N in (150, 300, 1000, 10000):
    left = []
    for _ in range(40):
        x = rng.normal(size=(N, B)) * 0.005                    # (N, B), a ground of noise
        y = x.copy()
        y[:plume] += gas
        w = np.linalg.solve(np.cov(y.T), t)
        w = w / (w @ t)                                        # learned with the plume in it
        v = np.linalg.solve(np.cov(x.T), t)
        v = v / (v @ t)                                        # and without
        read = (y[:plume].mean(0) - y.mean(0)) @ w - (x[:plume].mean(0) - x.mean(0)) @ v
        left.append(read / 1000)
    print(f"{N:6d}  {np.median(left):16.2f}  {(1 - plume / N) * (1 - B / N):8.2f}")
```
:::

(ftm-how-many-clusters-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| all gas pixels hold the same gas | real plumes, strong in the middle | the law is right for the average only | use it as a warning, not as a correction |
| the plume spreads over the clusters | it lies on one small field | the field eats it | leave the plume out, [13.4](#ftm-two-passes) |
| the leaks look like ours | other wind, other ground | another best $K$ | put leaks into your own scene |
| one start of the mixture is enough | many clusters | another sorting each time | take the median of a few starts |

If you remember one thing: **a cluster must be much bigger than the plume, and much bigger than the number of channels.**

Next, in [13.3](#ftm-local-windows), we sort by place: windows, and detector columns.

(ftm-how-many-clusters-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $K$ | how many clusters | $\mathbb{N}$ | — |
| $N$ | pixels in a cluster | $\mathbb{N}$ | — |
| $n$ | pixels of the plume in it | $\mathbb{N}$ | — |
| $D_b$ | how many channels | 57 | — |
| $\alpha$, $\hat\alpha$ | the gas that's there, and the gas that's read | $\mathbb{R}$ | ppm·m |
| $r_{ik}$ | the chance that pixel $i$ is of kind $k$ | $[0, 1]$ | — |
| $\sigma_k$ | the noise of the filter of kind $k$ | $\mathbb{R}_{>0}$ | ppm·m |

:::

:::{dropdown} Words

- **BIC**: the Bayesian information criterion. Minus twice the log-likelihood, plus a charge for each parameter.
- **Hard**: a pixel belongs to one cluster. **Soft**, or shared out: it belongs a little to each.
- **Partial pooling**: small groups borrow from what all groups have in common.
:::

`gmm_cluster_background` and `apply_cluster_mf` are in radtrax. The shared and the soft clusters are in the report. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
