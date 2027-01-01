---
title: "17.10 · One mask for each plume: instance segmentation"
subtitle: "Follow the methane · draw the plume"
short_title: "17.10 Instance segmentation"
description: "Ask a network not only whether a pixel is plume, but whose. Each pixel says which way its source lies, and then all of them walk there. It's how biologists count cells. On plumes that touch, our small network does no better than a simple flood. With perfect directions it would be far ahead, so that's what it still has to learn."
label: "ftm-one-each"
date: "2027-01-01"
keywords: ["methane", "instance segmentation", "U-Net", "Cellpose", "touching plumes", "watershed"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

The network of 17.9 says where there's gas, but not whose it is. Here we train one that also points each pixel towards its source. The pixels then walk there, and we count the crowds. On pairs of leaks of 1 t/h that are 12 pixels apart, it tells 61 % apart. Touching pixels of its own mask tell 9 % apart, and the flood of 17.6 tells 63 % or 95 %, depending on how high its peaks must be. It cuts 14 to 18 % of the single plumes, and lets a fifth of them share a part with a neighbour, which the flood hardly ever does. If we hand it the true directions, it tells 93 % apart. So the directions are its weak spot.

+++

(ftm-one-each-problem)=
## The problem

Two pads leak side by side, and their plumes touch. In [17.6](#ftm-touching) a flood from the peaks told such pairs apart. But it also cut single plumes into pieces, since a puff looks like a second leak. Somebody had to choose how far a peak must stand out, and each choice was wrong for some.

Could a network learn the difference? It has seen thousands of plumes. It may know what a puff looks like, and that a plume starts sharp and gets wide.

This has a name. **Semantic segmentation** asks what each pixel is. **Instance segmentation** asks which *one* it belongs to.

### Running example: the pairs of 17.6

The same pairs of leaks in the same desert: two sources 4 to 48 pixels apart, in one wind. And the single leaks of the other tutorials, which should stay whole.

(ftm-one-each-idea)=
## The idea

**ELI5: find your teacher.** Two school classes stand mixed up in a square. You can't see who belongs to which. So you don't ask "which class are you?" You say: "Walk to your teacher." After a minute there are two crowds, and you can count them.

Each pixel is a child, and the source is the teacher. The pixel needn't know how many teachers there are. It only needs to know which way to go.

Why not let the network number the plumes, one, two, three? Because the numbers mean nothing. Swap them, and the picture is the same, but the network gets punished. A direction has no such trouble.

If you've ever traced surface drifters back in time to see which river they came from, you've done the same thing in the sea.

:::{prf:algorithm} Walk to the source
:label: ftm-one-each-alg

**Input:** the three maps of [16.2](#ftm-unet).

1. For each pixel let a network give a logit for plume, and a step towards its source ([Step 1](#ftm-one-each-step-1)).
2. Let each plume pixel follow the steps ([Step 2](#ftm-one-each-step-2)).
3. Find the places where many arrive. Each is a source, and who arrives there is its plume ([Step 3](#ftm-one-each-step-3)).
:::

(ftm-one-each-how)=
## Three maps from one network

(ftm-one-each-step-1)=
### Step 1: What the network learns

It's the U-Net of [16.2](#ftm-unet), with three maps at the end in place of one. The first is the logit. The other two are a step, down and right:

:::{important} A step towards the source

$$
\mathbf{d}_i = \frac{\mathbf{c}_{n(i)} - \mathbf{x}_i}{\max(\|\mathbf{c}_{n(i)} - \mathbf{x}_i\|,\; 8)}
$$ (ftm-one-each-eq-step)

$\mathbf{x}_i$ is the pixel, $n(i)$ the leak that gives it the most gas, and $\mathbf{c}_{n(i)}$ that leak's source.
:::

So far from the source it's only a direction, of length one. Nearer than 8 pixels the step gets shorter, so that nobody runs past.

Cellpose [@stringer2021] made this idea famous for cells under a microscope. There the steps lead to the middle of a cell. Ours lead to the source, which lies at one end.

We tried it differently first: give the whole way to the source, 50 pixels to the right, say. The network got the direction about right, but only half of the length. So now it has to learn directions only.

For training we put pads with one to four leaks into the eight deserts, 4 to 40 pixels apart and in one wind. The loss is that of 16.2 for the mask, plus the error of the step where there's plume.

(ftm-one-each-step-2)=
### Step 2: Walk

Each pixel takes 24 steps. At each one it looks at the map where it stands *now*, and goes on from there, 0.7 of 8 pixels at a time.

At the edge of the mask the steps end abruptly, so we smooth them a little first. Careful: a blur of 1.5 pixels, which looked harmless to us, also mixes the steps of two plumes along their border. In our first try it cost even *true* directions many of the pairs. So we let practice leaks choose the blur as well, and they want 0.3 and 0.5 pixels for the two trainings.

::::{figure}
:label: fig-ftm-one-each-follow

:::{anywidget} figures/one_each.mjs
:css: figures/start.css

{
  "figure": "follow",
  "alt": "A made-up mask with two sources at its left end, 12 pixels apart. With each step the pixels move towards their own source, until two small crowds are left"
}
:::

Here each pixel knows its way. Slide the steps, and watch one mask turn into two crowds.
::::

(ftm-one-each-step-3)=
### Step 3: Count the crowds

Count how many pixels end near each place. Each peak of this map is a source, if it stands out by enough of them. On practice leaks 10 pixels worked best for both trainings. Pixels that end nowhere near a peak join the part that they touch.

::::{figure}
:label: fig-ftm-one-each-pair

:::{anywidget} figures/one_each.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "A piece of desert with two plumes 16 pixels apart. Short lines show where the network sends each pixel: along the plume, towards the two sources. Buttons show the parts that come out, and those with the true steps"
}
:::

Look at the lines first. Most of them point the right way. Then look at the parts, and slide the sources together.
::::

The lines look good. They run up the plume, against the wind, and bend with it. Near the border between the two they have to decide, and that's where it gets hard.

(ftm-one-each-worth)=
## Does it beat the flood?

::::{figure}
:label: fig-ftm-one-each-apart

:::{anywidget} figures/one_each.mjs
:css: figures/start.css

{
  "figure": "apart",
  "alt": "The share of 40 pairs of leaks of 1 ton an hour that are told apart, against the distance. At 12 pixels the flood with low peaks reaches 95 percent, the flood with high peaks 63, the network 61, and the network with true steps 93. At 24 pixels it is 100, 80, 84 and 88"
}
:::

The network is the mean of two trainings. The flood's peaks must stand out by 1.5 or by 3 noises.
::::

Not really. It separates far more pairs than touching pixels do: 61 % against 9 % at 12 pixels. But that's what a flood does too, if you ask its peaks to stand out by 3 noises: 63 %. With 1.5 noises the flood is far ahead. (There are 40 pairs at each distance, so a few points more or less mean little. And the touching pixels here are those of the network's own mask. In the mask of 17.6 they told 15 % apart.)

And what about plumes that are alone?

::::{figure}
:label: fig-ftm-one-each-cuts

:::{anywidget} figures/one_each.mjs
:css: figures/start.css

{
  "figure": "cuts",
  "alt": "The share of single plumes that are cut, against their size. At 3,000 kilograms an hour the flood with low peaks cuts 28 percent, the flood with high peaks 7 and the network 14. At 311 it is 3, 0 and 18"
}
:::

A part counts from 5 pixels on, so the numbers are a little lower than in 17.6, and these are the test leaks.
::::

The network cuts 14 to 18 % of them, at all sizes. The bold flood cuts 28 % of the plumes of 3 t/h, and the careful one 7 %. So did it learn what a puff is? Not well enough. And it has a fault of its own: about 20 % of the single plumes share a part with a *neighbour*, where the flood has 0 to 3 %. We think that's because its masks are wider, so more of them meet.

You could ask for larger crowds, and it would cut fewer. But then it also tells fewer pairs apart. It's the same bargain as with the flood's peaks.

**So a network with 260,000 weights is no better than a flood with one well-chosen number.**

### Where does it lose?

We can find out, since we know the truth. Keep the network's mask, and repair one thing after the other. For pairs that are 12 pixels apart:

| The mask is the network's, and | told apart | pixels that end within 8 pixels of their own source |
|---|---|---|
| its steps | 61 % | 26 % |
| the **true** steps, and the same walk | 93 % | 78 % |
| each pixel is put on its own source, without a walk | 100 % | all |

So the mask is good enough: it holds pixels of both plumes, each time. The walk costs a little, since a pixel that crosses its neighbour's ground takes the neighbour's steps. **Most is lost in the directions.** Only a quarter of the pixels come home.

When the second leak is three times as strong it's the same: 53 % with the network's steps at 12 pixels, and 95 % with the true ones.

Nothing helps when the sources are very close. At 4 pixels two crowds are one, even if each pixel stands on its own source. (The network still tells 41 % of these pairs apart. Its crowds are scattered, and sometimes two of them happen to lie well.) And our counting is fussy: even with true steps, fewer than half of the pairs at 12 pixels give *exactly* two parts. The others have crumbs.

One thing may be unfair to the network. It trained on plumes that end 40 pixels from their source, and the pairs here go on for 60.

And as a plain detector? With ten false pieces it finds half of the leaks of 219 and 228 kg/h, where the networks of [17.9](#ftm-network-masks) need 189 to 206 with one line. It had the same number of weights and steps of training, and two jobs in place of one.

(ftm-one-each-code)=
## The code

How good do directions have to be? The block takes a made-up pair, gives each pixel the true step, and then turns the steps by a wrong angle, in patches.

:::{dropdown} Walk to the source, with a bad compass
```python
import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates
from skimage.morphology import h_maxima

rng, touch = np.random.default_rng(0), np.ones((3, 3))
y, x = np.indices((90, 110))


def plume(row, column):
    """A plume that blows to the right, (90, 110), in noises."""
    far = np.maximum(x - column, 0)
    wide = 1.2 + 0.08 * far
    return np.where(x >= column, 9 * np.exp(-0.5 * ((y - row) / wide) ** 2) / wide, 0)


def split(mask, steps, pull=10):
    """Each pixel of the mask follows the steps, (2, rows, columns); count where they end."""
    at = np.array(np.nonzero(mask), float)                     # (2, pixels)
    for _ in range(24):
        at += 0.7 * np.stack([map_coordinates(s, at, order=1, mode="nearest") for s in steps])
    came = np.zeros(mask.shape)
    r, c = np.round(at).astype(int)
    np.add.at(came, (np.clip(r, 0, 89), np.clip(c, 0, 109)), 1)
    came = gaussian_filter(came, 2) * 2 * np.pi * 4              # pixels that arrive nearby
    tops, many = label(h_maxima(came, pull), touch)
    return many


sources = [(38, 12), (50, 12)]
gas = np.stack([plume(*s) for s in sources])
mask, owner = gas.sum(0) > 0.3, gas.argmax(0)
way = np.stack([np.choose(owner, [s[k] for s in sources]) - v for k, v in enumerate((y, x))])
true = way / np.maximum(np.hypot(*way), 8) * 8                  # at most 8 pixels long
print("pieces that touch:", label(mask, touch)[1])
for off in (0, 5, 10, 15, 20):                                  # directions that are wrong, in patches
    counts = []
    for _ in range(20):
        turn = gaussian_filter(rng.normal(size=mask.shape), 6)
        turn = np.deg2rad(off) * turn / turn.std()
        turned = np.stack([np.cos(turn) * true[0] + np.sin(turn) * true[1], np.cos(turn) * true[1] - np.sin(turn) * true[0]])
        counts.append(split(mask, turned * mask))
    print(f"directions wrong by {off:2d} degrees: {np.mean(counts):.1f} plumes on average, two in {np.mean(np.array(counts) == 2):.0%}")
```
:::

This is what held our network back. With true directions there are two crowds, each time. If the compass is off by 5° it's still two in three of four cases. At 10° it's 3.6 plumes on average, and at 20° nearly six. Errors that come in patches make small places where all steps meet, and each looks like a source. So this method needs good directions, or a demand for large crowds, and a large crowd is what small plumes don't have.

(ftm-one-each-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pixel belongs to one leak | plumes that mix | a border through mixed gas | share the gas between both, [chapter 19](#ftm-ch19) |
| the source is in the picture | a plume that enters from outside | pixels that walk to the edge | leave pieces at the edge out |
| pairs are common | most plumes are alone | single ones get cut | train with as many pads as there are in life |
| one wind for the pad | two layers of wind | crossing plumes | nothing here; train on it |

And when is it worth the trouble? When you've no height to choose for the flood, or many kinds of scenes. If you have a list of wells, a flood from the wells still beats it, with every pair at 12 pixels told apart.

If you remember one thing: **before you train a network for a job, find out how good the simple way is, and how good a perfect network would be.** Here that says: don't give up, teach it better directions.

Next, in [17.11](#ftm-score-masks), we ask how to score a mask at all.

(ftm-one-each-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_i$ | the place of pixel $i$ | $\mathbb{R}^2$ | pixels |
| $n(i)$ | the leak that gives it the most gas | $\mathbb{N}$ | — |
| $\mathbf{c}_n$ | the source of leak $n$ | $\mathbb{R}^2$ | pixels |
| $\mathbf{d}_i$ | the step towards the source | $\mathbb{R}^2$ | 8 pixels |

:::

:::{dropdown} Words

- **Semantic segmentation**: what is each pixel?
- **Instance segmentation**: which one does it belong to?
- **Told apart**: the two leaks of a pair lie mostly in two different parts.
:::

There's no such network in our libraries yet. The one here, its training and the counting are in the report's `crowd.py`, and the U-Net inside it is geonnax's.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
