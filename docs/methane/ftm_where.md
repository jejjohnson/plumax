---
title: "22.4 · Where exactly? Centres and boxes"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.4 Centres and boxes"
description: "A network that puts a small hill on the middle of every well pad and a box round it. We train it on the open map of an oil field in New Mexico, test it on ground it has never seen, and then look at its mistakes by eye. Most of its 'false' finds are real pads that nobody has drawn."
label: "ftm-where"
date: "2027-01-01"
keywords: ["methane", "object detection", "heatmap", "focal loss", "average precision", "well pad", "Sentinel-2"]
abbreviations:
  IoU: intersection over union, the overlap of two boxes
  AP: average precision
---

+++ {"part": "abstract"}

We want coordinates, not an answer like "somewhere in this tile". So a small U-Net learns to draw a hill on the middle of each well pad, and to say how high and wide its box is. On 450 km² that it has never seen it finds 77 % of the 583 pads on the open map, and 75 % of its finds are on that map. Bright patches, without any network, reach 55 % and 70 %. Then we look at 40 finds that the map doesn't have: 26 of them are plainly pads that nobody has drawn, and two are plainly wrong. So the score on the map is too low, and the looking was worth more than another training.

+++

(ftm-where-problem)=
## The problem

In [22.3](#ftm-tile) the question was: what is in this tile? The answer is a word. But a plume starts at a place, and the tile is 640 m wide. In the Delaware Basin it may hold five pads.

So now we ask for a *place* and a *size*. That's called object detection. It's harder in two ways. The number of answers isn't fixed: a tile can have none or twelve. And nearly all of the picture is "nothing".

### Running example: pads in the Delaware Basin

The 40 by 40 km of [22.1](#ftm-from-above), with 2,993 pads on the open map. We cut the ground into squares of 5 km and give each one job:

- 40 squares to **learn** from, in the west,
- 6 squares to **practise** on, in the south-east: here we choose lines and settings,
- 18 squares for the **test**, 15 by 30 km in the north-east, with 583 pads. Nothing is chosen there.

The labels are those of [22.2](#ftm-open-maps). They're about one pixel off, and some pads are missing. The network has to live with that, and so do our scores.

(ftm-where-idea)=
## The idea

**ELI5: pins on a map.** You ask a friend to mark every swimming pool on an aerial photo. They don't write a list of coordinates. They push a pin into each pool. Then you go over the map and read off where the pins are.

The network does the same. Its pins are small round *hills* on an empty map. A map has as many hills as it needs, so the number of answers takes care of itself. And each hill's top tells us one more thing: how large the pad is.

If you've ever tracked eddies, you've done the second half. You take a map of sea surface height, find its local maxima, and give each one a radius. Here we let a network draw the map first.

:::{prf:algorithm} Find the centres and boxes
:label: ftm-where-alg

**Input:** a picture with six bands, and a list of boxes to learn from.

1. Turn the list into a map with a hill on each centre ([Step 1](#ftm-where-step-1)).
2. Train a network to draw that map, and the size of the box at each top ([Step 2](#ftm-where-step-2)).
3. On new ground, read off the tops, and drop doubles ([Step 3](#ftm-where-step-3)).
4. Match finds with pads, and count ([Step 4](#ftm-where-step-4)).
5. Look at the mistakes ([Step 5](#ftm-where-step-5)).
:::

(ftm-where-how)=
## A map of hills

(ftm-where-step-1)=
### Step 1: Put a hill on every centre

:::{important} The map to learn

$$
M(\mathbf{x}) = \max_j \; \exp\!\left( - \frac{\Vert \mathbf{x} - \mathbf{p}_j \Vert^2}{2 s^2} \right)
$$ (ftm-where-eq-hill)

$\mathbf{x}$ is a pixel, $\mathbf{p}_j$ the middle of pad $j$, and $s$ the width of the hills. We take $s = 1.5$ pixels.
:::

Why not a single 1 on the middle, and 0 everywhere else? Because then the pixel next door would be as wrong as one in the next county. The hill says: nearly right is nearly fine. That's fair here, since the labels themselves are a pixel off.

::::{figure}
:label: fig-ftm-where-hills

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "hills",
  "alt": "A piece of the Delaware Basin, 1.2 km wide, with an orange hill on the middle of each of its 13 pads. A slider makes the hills wider, until neighbours run together"
}
:::

Make the hills wide. At 6 pixels neighbours start to merge, and then two pads would become one.
::::

With hills of 1.5 pixels about 1 % of this picture is hill. In emptier ground it's far less. That's the real trouble: a network that says "nothing, anywhere" is right 99 % of the time.

(ftm-where-step-2)=
### Step 2: Learn to draw it

The network is the U-Net of [16.2](#ftm-unet), from `geonnax`. It gets six bands and gives five maps. Here we need three: the hills, and the height and width of the box.

For the hills we take the loss of *Objects as Points* [@zhou2019objects], which builds on the focal loss [@lin2017focal]:

:::{important} A loss for rare hills

$$
\begin{aligned}
\mathcal{L} &= -\frac{1}{N} \sum_{\mathbf{x}} e(\mathbf{x}) \\
e_{M = 1} &= (1 - \hat{M})^2 \ln \hat{M} \\
e_{M < 1} &= (1 - M)^4\, \hat{M}^2 \ln(1 - \hat{M})
\end{aligned}
$$ (ftm-where-eq-focal)

$\hat{M}$ is the network's map, $M$ the one to learn, and $N$ the number of pads.
:::

The middle line is for the pixel on a centre, and the last line for all others. Read the last one from the left. $(1 - M)^4$ is small near a centre, so a near miss costs little. $\hat{M}^2$ is tiny where the network already says "nothing", so the endless empty ground goes quiet. Say it says 0.01 there. Then that pixel counts $0.01^2 = 1/10{,}000$ of what a plain loss would give it. What's left are the pads, and the things that look like pads.

The size is only asked at the centres. We take its logarithm, and the loss is the plain difference. So being 10 % off costs the same for a small pad and a large one.

It learns from 900 batches of eight tiles, each 1.28 km wide, turned and brightened at random. That took about eleven minutes on a laptop-sized machine. We did it three times, from other starts.

(ftm-where-step-3)=
### Step 3: Read off the tops

On new ground the network draws its map. Each pixel that's higher than its eight neighbours is a find, its height is the *score*, and the other two maps give the box. If two boxes overlap by more than 0.3, the one with the lower score goes.

Now somebody must say: how high is high enough?

::::{figure}
:label: fig-ftm-where-finds

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "finds",
  "alt": "Three pieces of the test ground, 1.2 km wide, with the boxes that the network finds above a line you can move. At the line chosen on practice it finds 11 of 13, 7 of 9 and 12 of 15 pads"
}
:::

Slide the line down and watch the orange boxes come. Then look at what's *in* them, in the third place for example.
::::

(ftm-where-score)=
## How good is it?

(ftm-where-step-4)=
### Step 4: Match and count

A find is right if its box overlaps a pad's box well enough, and each pad can be found only once. Overlap means: the area that both cover, over the area that either covers (IoU).

::::{figure}
:label: fig-ftm-where-overlap

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "overlap",
  "alt": "A pad and a box that lies a little off, on a grid of 10 metre pixels. For a pad of 80 metres, a box that is 10 metres off and a tenth wider overlaps by 0.72"
}
:::

Shrink the pad to 30 m and leave the box 10 m off. The overlap falls to 0.43, though the box is no further off than before.
::::

That's why we ask for an overlap of 0.3 only. Much work on photos asks for 0.5. But a photo of a cat isn't made of 8 by 8 pixels, and its label isn't a pixel off.

With that we can count two things:

- **Recall**: of the pads on the map, how many did we find?
- **Precision**: of our finds, how many are on the map?

Every line on the score gives one pair. Together they're a curve:

::::{figure}
:label: fig-ftm-where-curve

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "Precision against recall on the test ground for the network, trained three times, and for bright patches without a network. At the lines chosen on practice the network finds 74 to 80 percent of the pads with 74 to 76 percent of its finds on the map, and bright patches find 55 percent with 70 percent on the map"
}
:::

The large dots are the lines that were best on practice. The three trainings are so close that you can hardly tell them apart.
::::

The **average precision** is the height of this curve, averaged over all pads, with zero for the ones that are never found.

| | found | right | F1 | average precision |
|---|---|---|---|---|
| network, mean of three trainings | 77 % | 75 % | 0.76 | 75 % |
| bright patches | 55 % | 70 % | 0.62 | 48 % |

F1 is the harmonic mean of the first two, so it's only high if both are. *Bright patches* is a rival without any learning: a pixel that's much paler than the 410 m around it belongs to a patch, and a patch that fills its box is a pad. We chose its settings on practice too.

So the rival isn't bad at all. In this desert a pale rectangle usually *is* a pad. Where does the network win? Not on the small pads, where the two are almost level. It wins on the large ones:

::::{figure}
:label: fig-ftm-where-sizes

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "The share of pads that are found, by their width. The network finds 64 percent of those under 50 metres and 90 percent of those between 100 and 150 metres. Bright patches find about 60 percent of the small ones and 38 percent of the largest"
}
:::

Each group has 61 to 192 pads.
::::

And when it finds a pad, how well does the box sit? The middles are 8 m apart, for the typical pad, and the sides are off by 14 %. That's less than a pixel, so about as good as the map itself. The bright patches that are right sit just as well. Measuring isn't the hard part, telling is.

Why do the patches lose the large pads? They need one connected patch that fills its box. We haven't taken it apart, but in the pictures you can see that tanks and dark equipment cut large pads into pieces. The network looks past those.

(ftm-where-look)=
## Look at the mistakes

(ftm-where-step-5)=
### Step 5: Before you train again, look

Three quarters is fine, but not great. What's wrong with the rest? A usual next step would be a larger network. Ours was to look. We took 40 random finds of the first training that the map doesn't have, and 40 pads of the map that it missed, and looked at each in the same Sentinel-2 picture.

::::{figure}
:label: fig-ftm-where-looked

:::{anywidget} figures/where.mjs
:css: figures/start.css

{
  "figure": "looked",
  "alt": "What we saw at 40 finds that the map doesn't have: 26 pads, 5 parts of a pad that the map has, 2 that are no pad, 7 unclear. And at 40 pads that the network missed: 22 plain to see, 6 joined with a neighbour, 12 gone"
}
:::

One example of each kind. The buttons say how many there were.
::::

**Of 40 "false" finds, 26 are pads.** Nobody has drawn them yet. Only two are plainly nothing: a crossing of roads and a patch of bare soil.

Let's put numbers on it. The network had 591 finds at its line, 442 on the map and 149 not. If 26 in 40 of the 149 are pads, that's 97 more. So $(442 + 97) / 591 = 91$ % of its finds are pads, and not 75 %. (With 40 samples the 26 could as well be 20 or 32, so call it 87 to 95 %.) We judged by eye at 10 m, with no second opinion.

So the map has more holes here than in [22.2](#ftm-open-maps), where it had 94 % of the experts' pads. Here about one pad in seven is missing. The two checks use different ground and different pictures, so we can't say which is typical.

The misses are more mixed. 22 are plain to see, and the network should have had them. Six it found together with a neighbour, in one box. And at twelve there's nothing left to see.

**So the score was low partly because the *map* is wrong.** This will follow you through all of remote sensing: when the labels are as bad as the model, the score measures both.

(ftm-where-code)=
## The code

Here's the reading part, which you need for any map of hills: tops, boxes, doubles. It runs on a made-up map with a double in it.

:::{dropdown} From a map of hills to a list of boxes
```python
import numpy as np
from scipy.ndimage import maximum_filter

rng = np.random.default_rng(0)
y, x = np.mgrid[:60, :80]
pads = np.array([[12, 15, 8, 8], [14, 45, 6, 10], [40, 30, 12, 12], [44, 62, 5, 5]], float)   # middle, height, width
hills = np.max([np.exp(-((y - r) ** 2 + (x - c) ** 2) / 2 / 1.5**2) for r, c, *_ in pads], 0)
hills[40, 34] = 0.6                                                # a second top on the same pad
hills = np.clip(hills * 0.9 + 0.03 * rng.normal(size=hills.shape), 0, 1)
high, wide = np.full(hills.shape, 12.0), np.full(hills.shape, 12.0)
for r, c, h, w in pads:                                            # what the other two maps say near each middle
    near = (abs(y - r) < 4) & (abs(x - c) < 4)
    high[near], wide[near] = h, w


def overlap(a, b):
    """The shared area of two boxes over the area of both."""
    low, top = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    both = np.prod(np.clip(top - low, 0, None))
    return both / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - both)


def read(hills, high, wide, line=0.3, double=0.3):
    """Boxes (top, left, bottom, right) and scores, the strongest first."""
    at = np.argwhere((hills == maximum_filter(hills, 3)) & (hills > line))
    at = at[np.argsort(-hills[tuple(at.T)])]
    half = np.stack([high[tuple(at.T)], wide[tuple(at.T)]], 1) / 2
    boxes, kept = np.concatenate([at + 0.5 - half, at + 0.5 + half], 1), []
    for k in range(len(boxes)):
        if all(overlap(boxes[k], boxes[j]) <= double for j in kept):
            kept.append(k)
    return boxes[kept], hills[tuple(at[kept].T)], len(at)


boxes, scores, tops = read(hills, high, wide)
print(f"{tops} tops, {len(boxes)} boxes")
for b, s in zip(boxes, scores):
    print("middle", (b[:2] + b[2:]) / 2, "size", b[2:] - b[:2], f"score {s:.2f}")
```
:::

Five tops, four pads: the second top on the third pad had a lower score, and its box lay on the same ground. So it went. The middles come out to the pixel, and the sizes are what the other two maps said.

(ftm-where-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| two pads have two middles | pads that share a fence | one large box round both | split the outline, [22.5](#ftm-count-tanks) |
| a box is a good shape | pads that lie at an angle | boxes with a lot of desert in them | outlines, [22.5](#ftm-count-tanks) |
| what isn't on the map isn't there | a young oil field | real pads that count as mistakes | look at a sample, and say what you saw |
| the test ground is like the training ground | another basin, another country | a flood of finds, or none | [22.7](#ftm-new-country) |
| a find is a pad of today | the picture is old | plumes from pads that we don't have | a newer picture |

There's no such head in our libraries yet. The one here is a few lines on top of `geonnax`'s U-Net, in the report's `finder.py`. If more chapters need boxes, it should move into the library.

If you remember one thing: **look at forty mistakes before you train a larger network.** It takes ten minutes. Here it changed 75 % into about 91 %, and no training could have done that.

Next, in [22.5](#ftm-count-tanks), we trade the boxes for outlines, and try to count tanks that are smaller than a pixel.

(ftm-where-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | a pixel's place | $\mathbb{R}^2$ | pixels |
| $\mathbf{p}_j$ | the middle of pad $j$ | $\mathbb{R}^2$ | pixels |
| $s$ | width of a hill | scalar | pixels |
| $M$, $\hat{M}$ | the map to learn, the network's | $[0, 1]^{N_y \times N_x}$ | — |
| $N$ | pads in the batch | $\mathbb{N}$ | — |

:::

:::{dropdown} Words

- **Heatmap**: a map whose height says how likely a thing's middle is here.
- **Focal loss**: a loss that turns down the easy pixels, so that the rare ones are heard.
- **Overlap (IoU)**: shared area over joint area. 1 is a perfect box, 0 is a miss.
- **Recall, precision**: the share of pads found, and the share of finds that are right.
- **Average precision (AP)**: precision, averaged along the curve over all pads.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The pictures contain modified Copernicus Sentinel data, 2026. The outlines are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0.
