---
title: "18.7 · The connected-area score"
subtitle: "Follow the methane · is it real?"
short_title: "18.7 Connected-area score"
description: "You have 500 scenes and time to look at 20. Which ones? The brightest pixel picks the scenes with broken pixels. The highest line that still leaves a connected piece of 20 pixels picks the ones with plumes. It takes one pass over the sorted pixels."
label: "ftm-area"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "connected components", "max-tree", "union-find", "scene ranking", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Which scene should an analyst open first? If you sort by the strongest pixel, a scene without any plume comes second out of 23. Here's a better score: raise the line on the filter's map, and note the height at which the last connected piece of 20 pixels breaks apart. We put one leak at a time into 16 clean scenes. With the strongest pixel, a scene with a leak of 1,190 kg/h ranks above a clean one in 80 % of the pairs, with the new score in 93 %. Small leaks of 186 kg/h hardly change the rank of a scene, with any size that we tried. We bring the code, 20 lines, because plumax doesn't have it yet.

+++

(ftm-area-problem)=
## The problem

A satellite like Tanager-1 takes more scenes in a week than somebody can look at. So you want a list: most promising scene first. That means one number per scene.

The obvious number is the maximum of the map. You may know how that ends from sea surface temperature. Sort your images by their warmest pixel, and on top you find a sun glint, a dead pixel and a ship. The warm eddy you were after is on page three.

**Which single number puts the scenes with plumes on top?**

### Running example: one desert, then 23 scenes

We start with a piece of the Syrian desert around plume D. Then we take all the scenes of this chapter: 16 in which nobody published a plume ([16.2](#ftm-unet) used them for training), and the seven of [18.5](#ftm-shape).

(ftm-area-idea)=
## The idea

**ELI5: islands at high tide.** Look at a map of mountains under rising water. Single rocks stick out to the very end, but they're tiny. Now ask: how high can the water get until there's no island left that's large enough for a house? A landscape with a real mountain keeps its house-sized island for a long time. One with a few sharp rocks loses it at once.

:::{important} The connected-area score

$$
\begin{aligned}
L(\tau) &= \max_{C \in \mathcal{C}(P \ge \tau)} |C| \\
s(P) &= \max \{ \tau : L(\tau) \ge A_\text{min} \}
\end{aligned}
$$ (ftm-area-eq-score)

$P$ is the map, $\mathcal{C}(P \ge \tau)$ are its connected pieces above the line $\tau$, $L(\tau)$ is the size of the largest one, and $A_\text{min}$ is the smallest area that counts.
:::

With $A_\text{min}$ of one pixel it's the old maximum. So the maximum is a special case, and we only add one question: how large?

::::{figure}
:label: fig-ftm-area-slide

:::{anywidget} figures/area.mjs
:css: figures/start.css

{
  "figure": "slide",
  "alt": "A piece of the filter's map with a line that can be raised, and a curve of the size of the largest piece above the line. Plume D keeps 20 pixels up to 23 noises, crushed stone up to 2.5, plume C up to 2.1, empty ground up to 1.4"
}
:::

Raise the line with the slider. The largest piece is orange, the others are purple.
::::

Look at **crushed stone** first. Its strongest pixel reads 7.5 noises, which would be a fine plume. But it breaks apart at once, and keeps 20 pixels only up to 2.5. Plume D keeps them up to 23.2. And plume C shows the limit. It's a small one, 174 kg/h. Its strongest pixel has 5.3 noises, and it keeps 20 pixels only up to 2.1. That's *less* than crushed stone. So this score finds large things, and a small leak isn't one.

(ftm-area-fast)=
## One pass is enough

You could try 100 lines and count pieces each time. There's a nicer way, and it's exact. Turn it around: let the water **fall**.

:::{prf:algorithm} Pixels that join
:label: ftm-area-alg

**Input:** a map, and a smallest area $A_\text{min}$.

1. Sort all pixels from the strongest to the weakest.
2. Take the next one. It starts as a piece of size 1.
3. If a neighbour came out before it, join the two pieces and add up their sizes.
4. If the new piece has $A_\text{min}$ pixels, stop. The value of this pixel is the score.
:::

Each piece must know its size, and two pieces must join fast. That's a job for *union-find*: every pixel points to a parent, and following the parents leads to the one that holds the size. Image people know the full tree of these joins as the **max-tree** [@salembier1998].

After the sort, this takes about one step per pixel, and you usually stop early. One pass also gives the score for every $A_\text{min}$ at once: just write down the value whenever the largest piece passes the next size.

(ftm-area-rank)=
## Does it rank scenes?

We take the 16 scenes without published plumes, and put **one** ragged leak into the light of each, at 24 places, one at a time. The filter learns everything again each time. Then we compare each scene with a leak to each *other* scene without one. How often does the one with the leak have the higher score?

::::{figure}
:label: fig-ftm-area-ranking

:::{anywidget} figures/area.mjs
:css: figures/start.css

{
  "figure": "ranking",
  "alt": "The chance that a scene with one leak ranks above a clean one, by the smallest area, for four sizes of leak. For 1,190 kilograms an hour it's 80 percent with one pixel, 92 to 93 with 5 to 20 pixels and 57 with 160. For 186 it stays near 50 percent"
}
:::

50 % is a coin. On the far left is the plain maximum.
::::

There's a wide hill between 5 and 20 pixels. With one pixel you rank by accidents. With 160 you ask for a piece that's larger than the plume, and the leak doesn't count any more. So $A_\text{min}$ should be a bit smaller than the plumes you care about, and the exact value doesn't matter much.

Look at blue, too. A leak of 186 kg/h moves nothing, with any size. The filter does find some of these leaks, if you tell it where to look. But every scene has false finds that are just as strong. **If a plume is no louder than the false finds of other scenes, this score can't bring its scene up, at any size that we tried.**

(ftm-area-scenes)=
## Twenty-three scenes

Now without any leak of ours. Here are all the scenes as they are:

::::{figure}
:label: fig-ftm-area-scenes

:::{anywidget} figures/area.mjs
:css: figures/start.css

{
  "figure": "scenes",
  "alt": "Twenty-three scenes sorted by score, for pieces of 1, 5, 20 and 40 pixels. With one pixel Rochester, which has no published plume, comes second. With 40 pixels the first five places are four scenes with published plumes and the city with the landfill, and the fields of Flevoland are sixth"
}
:::

Go from 1 pixel to 40.
::::

With one pixel, Rochester is second, because of a single pixel at 65 noises. With five pixels it falls to the lower half. With 40, the first five places go to four scenes with published plumes and to the city with its landfill.

Then come the fields of Flevoland, *above* a scene with a real plume off Brazil. Who is it? Our old friend, the solar park. It's large, it's connected, and it's not gas. This score can't see that, because it only knows the map. So it's good for deciding **what to look at first**, and it can't tell you **what it is**.

:::{warning} Use square metres
20 pixels of Tanager-1 are about 30,000 m² in the desert scene. With EMIT's pixels of 60 m, the same area has 8 pixels. If you compare scenes from two instruments, fix the area in m² and let the pixels follow.
:::

(ftm-area-code)=
## The code

⚒ plumax doesn't have this score yet, it's [issue #496](https://github.com/jejjohnson/plumax/issues/496). So here it is, in NumPy. The block compares it with the slow way, and then ranks a broken pixel against a weak plume.

:::{dropdown} The score in one pass
```python
import numpy as np
from scipy.ndimage import label


def connected_area_score(m, pixels):
    """The highest line above which one connected piece of `m` has so many pixels."""
    wide = m.shape[1] + 2
    flat = np.pad(m.astype(float), 1, constant_values=-np.inf).ravel()
    parent, size = np.full(flat.size, -1), np.ones(flat.size, int)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]                        # shorten the way up
            i = parent[i]
        return i

    for i in np.argsort(-flat, kind="stable")[: m.size]:
        parent[i] = here = i
        for step in (-wide - 1, -wide, -wide + 1, -1, 1, wide - 1, wide, wide + 1):
            if parent[i + step] >= 0 and (other := root(i + step)) != here:
                here, other = (here, other) if size[here] >= size[other] else (other, here)
                parent[other] = here                             # the smaller joins the larger
                size[here] += size[other]
        if size[here] >= pixels:
            return flat[i]
    return -np.inf


def slow(m, pixels):
    for line in np.sort(m.ravel())[::-1]:
        names, _ = label(m >= line, np.ones((3, 3)))
        if np.bincount(names.ravel())[1:].max() >= pixels:
            return line


rng = np.random.default_rng(0)
small = rng.normal(size=(20, 25))
print("same as the slow way:", all(connected_area_score(small, a) == slow(small, a) for a in (1, 4, 12)))

broken = rng.normal(size=(100, 120))
broken[30, 40] = 20                                              # one broken pixel
plume = rng.normal(size=(100, 120))
plume[50:54, 30:45] += 3                                         # a weak plume, 60 pixels
for a in (1, 5, 20, 60):
    print(f"{a:3d} pixels: broken {connected_area_score(broken, a):5.1f}, "
          f"plume {connected_area_score(plume, a):5.1f}")
```
:::

(ftm-area-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| noise is patchy, plumes are connected | stripes, clouds, large roofs | a high score without gas | take the stripes out first, then look at the spectrum |
| the map is in noises | scenes with different noise, in ppm·m | noisy scenes on top | divide by each scene's own noise |
| one size fits | a tiny strong leak | it's gone | keep two scores, for 5 and for 40 pixels |
| all scenes are equally large | a strip against a small cut | the larger one has more chances | compare equal areas |
| a high score means gas | solar parks | see above | vet the winner, [18.3](#ftm-ratio) |

If you remember one thing: **ask how high, and in the same breath ask how large.** The strongest pixel alone tells you about your worst pixel.

Next, in [18.8](#ftm-forest), we stop choosing between strength, size and shape, and let a forest use all of them.

(ftm-area-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $P$ | the map, in noises | $\mathbb{R}^{D_y \times D_x}$ | — |
| $\tau$ | the line | $\mathbb{R}$ | — |
| $\mathcal{C}(\cdot)$ | the connected pieces of a mask | set of sets | — |
| $A_\text{min}$ | the smallest area that counts | $\mathbb{N}$ | pixels, or m² |
| $L(\tau)$ | the size of the largest piece | $\mathbb{N}$ | pixels |
| $s$ | the score of the scene | $\mathbb{R}$ | — |

:::

:::{dropdown} Words

- **Connected**: two pixels touch if they share a side or a corner. A piece is connected if you can walk through it without leaving.
- **Union-find**: a list in which every pixel points to another one of its piece, so that two pieces join in one step.
- **Max-tree**: all pieces at all lines, and which one swallows which.
:::

A score with a smallest connected area ranks the scenes of a detector for multispectral satellites [@mateogarcia2026]. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes are by Carbon Mapper and come with Planet's scenes.
