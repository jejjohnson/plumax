---
title: "17.11 · Scoring masks: IoU, panoptic quality, and the kg/h it costs"
subtitle: "Follow the methane · draw the plume"
short_title: "17.11 Scoring masks"
description: "One number for a mask? There are at least five, and they disagree about who is best. Over a city, total variation is the worst of five ways by leaks found and the second best by panoptic quality and by gas. And for strong plumes the overlap says little about the gas."
label: "ftm-score-masks"
date: "2027-01-01"
keywords: ["methane", "segmentation", "IoU", "Dice", "panoptic quality", "evaluation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

We have ten ways to draw a mask by now. Which one is the best? It depends on what you count. We score five of them over Buenos Aires with five measures. The network wins with all of them, but the places behind it change hands: total variation with two lines is last by leaks found, third by pixels, and second by pieces (panoptic quality) and by gas. We also see how touchy an overlap is: move the *true* mask by one pixel, and a plume of 100 kg/h scores 0.48. And we ask what we really want to know, the gas. For small leaks a better overlap means a better mass. For the strongest it hardly does.

+++

(ftm-score-masks-problem)=
## The problem

Somebody shows you a mask and says "IoU 0.43". Is that good?

You can't know. Over what? All pixels of the scene in one pot, or each plume for itself? What about the plumes that were missed, do they count as zero or not at all? And the false pieces? If you score ocean eddies or cloud masks you know this trouble. For methane there's one more question: does the number say anything about kilograms per hour?

### Running example: five ways over Buenos Aires

We take the city scene, 104 km² of clean ground with roofs and roads, and put in 24 leaks at a time, 144 of each size. Five ways draw them: one line on the raw map, one line on a blur ([17.2](#ftm-one-threshold)), two lines on a blur ([17.3](#ftm-two-thresholds)), two lines on total variation ([17.7](#ftm-level-sets)), and the network of [16.3](#ftm-labels) that learned from eight other cities. Each one may draw ten false pieces.

(ftm-score-masks-idea)=
## The idea

**ELI5: marking a dictation.** You can count the wrong letters, or the wrong words, or ask whether one still understands the letter. One pupil has a few wrong letters in every word. Another one skipped a whole sentence and wrote the rest without a mistake. Who is better depends on how you count.

Pixels are letters, plumes are words, and the gas is the meaning.

:::{prf:algorithm} Score a mask
:label: ftm-score-masks-alg

**Input:** drawn pieces, true plumes, and the gas in each.

1. Compare the pixels: overlap or Dice ([Step 1](#ftm-score-masks-step-1)).
2. Decide whose pixels: of the scene, or plume by plume ([Step 2](#ftm-score-masks-step-2)).
3. Match pieces with plumes, and count ([Step 3](#ftm-score-masks-step-3)).
4. Add up the gas, and compare that ([Step 4](#ftm-score-masks-step-4)).
:::

(ftm-score-masks-pixels)=
## Count pixels

(ftm-score-masks-step-1)=
### Step 1: Overlap and Dice

:::{important} Two measures, one order

$$
J = \frac{|A \cap B|}{|A \cup B|}, \qquad
D = \frac{2\,|A \cap B|}{|A| + |B|}
$$ (ftm-score-masks-eq-iou)

$A$ is the true mask and $B$ the drawn one. $J$ is the overlap, IoU, and $D$ is Dice.
:::

They're the same thing in two coats: $D = 2J / (1 + J)$. For one mask they never disagree. But Dice looks nicer, since 0.67 is an overlap of 0.5. **So never compare a Dice with an IoU from another paper.**

Neither says *how* a mask is wrong. For that there's precision, the share of the drawn pixels that are right, and recall, the share of the true ones that are drawn.

::::{figure}
:label: fig-ftm-score-masks-moved

:::{anywidget} figures/score_masks.mjs
:css: figures/start.css

{
  "figure": "moved",
  "alt": "The true mask of a plume, moved or grown by some pixels, and its scores. Moved by two pixels, a plume of 364 pixels has an overlap of 0.72"
}
:::

Here the mask is perfect, only a little off. Which scores notice?
::::

How touchy is it? Take the true mask and move it by *one pixel*, 33 m:

::::{figure}
:label: fig-ftm-score-masks-rims

:::{anywidget} figures/score_masks.mjs
:css: figures/start.css

{
  "figure": "rims",
  "alt": "Overlap of the true mask with itself when moved, against the size of the leak. By one pixel it is 0.48 at 100 kilograms an hour and 0.75 at 3,000. By three pixels it is 0.12 and 0.44"
}
:::

Nothing is wrong with these masks but their place.
::::

A plume of 100 kg/h has 46 pixels, and most of them lie at its edge. One pixel to the side and it scores **0.48**. For a strong one it's 0.75. So an overlap of 0.7 for a faint plume would be superb, and for a big one it's so-so. **Compare overlaps only between plumes of the same size.** And keep in mind that two people who outline the same plume by hand seldom agree to the pixel.

(ftm-score-masks-step-2)=
### Step 2: One pot, or plume by plume?

Put all pixels of the scene in one pot, and big plumes make the score. A leak of 3 t/h has four times as many pixels as one of 100 kg/h. Take the mean over the plumes instead, with zero for the missed ones, and each leak has one vote.

In one pot our network has 0.43, plume by plume 0.39. For total variation with two lines it's the other way round, 0.19 and 0.26. Why? It may draw ten false pieces, like all the others. But one of its ten covers 5,700 pixels, 6 % of the city. That hurts it in the pot, and the mean over the plumes doesn't see it at all. (The blur with two lines has such a piece as well, of 4,800 pixels.) We hadn't noticed these pieces ourselves before we compared the two scores.

(ftm-score-masks-pieces)=
## Count plumes

(ftm-score-masks-step-3)=
### Step 3: Match the pieces

Match each true plume with at most one drawn piece, the one with the largest overlap. If that overlap is above a limit, it's a find. What's left are missed plumes and false pieces. **Panoptic quality** [@kirillov2019] puts it in one number:

$$
\text{PQ} = \frac{\sum_{\text{finds}} J}{\tfrac{1}{2}\,(\text{plumes} + \text{pieces})}
$$ (ftm-score-masks-eq-pq)

It's the mean overlap of the finds, times the F1 score of finding. So it asks both: did you find it, and how well did you draw it?

::::{figure}
:label: fig-ftm-score-masks-pieces

:::{anywidget} figures/score_masks.mjs
:css: figures/start.css

{
  "figure": "pieces",
  "alt": "The city scene with 24 true plumes as outlines and the pieces that a method draws, green for finds and orange for false ones. The network finds 19 of 24 at 548 kilograms an hour, with 14 false pieces"
}
:::

Move the slider up: a find becomes harder, and a badly drawn plume turns orange.
::::

The limit matters. For street scenes it's 0.5, as then no two pieces can match the same plume. For our thin plumes that's harsh. At 0.5 the network's F1 is 0.45, at 0.25 it's 0.59, and at 0.1 it's 0.66. These are the same masks. So say the limit, always.

One thing that this score can't see: it also counts a plume in two parts as one find and one false piece. Whether that's right depends on whether you care about *how many leaks there are*.

### Who wins?

::::{figure}
:label: fig-ftm-score-masks-order

:::{anywidget} figures/score_masks.mjs
:css: figures/start.css

{
  "figure": "order",
  "alt": "Bars for five ways under five measures. The network is first in all. Total variation with two lines is fifth by leaks found, third by pixels and leak by leak, and second by panoptic quality and by gas"
}
:::

Press through the questions and watch the places change.
::::

The network is first five times out of five. Behind it:

| Measure | 2nd | 3rd | last |
|---|---|---|---|
| half of the leaks found | blur, two lines (519 kg/h) | no blur (570) | total variation (781) |
| pixels in one pot | blur, two lines (0.22) | total variation (0.19) | no blur (0.09) |
| panoptic, limit 0.25 | total variation (0.29) | blur, two lines (0.28) | no blur (0.05) |
| error of the gas, 965 kg/h | total variation (15 %) | blur, two lines (18 %) | no blur (64 %) |

The last row counts only the leaks that all five found, 58 % of them. Otherwise whoever finds only the easy ones would look good.

Total variation finds the fewest leaks, but what it draws, it draws well. Is it the worst or the second best? **That's not a question about the method. It's about you:** do you want to hear of every leak, or measure the big ones?

(ftm-score-masks-step-4)=
## Step 4: Count the gas

In the end we want kilograms an hour. So let's look at it directly: what does the mask read, over the true gas?

::::{figure}
:label: fig-ftm-score-masks-gas

:::{anywidget} figures/score_masks.mjs
:css: figures/start.css

{
  "figure": "gas",
  "alt": "Each leak as a dot, its overlap against the gas that the mask reads over the true gas. Small leaks with a poor overlap read too little or much too much. Strong leaks lie near one whatever their overlap"
}
:::

Press through the sizes. Where does a better overlap help?
::::

For leaks of 548 kg/h a better overlap does mean a better mass: the rank correlation is 0.57. At 965 kg/h it's 0.43, at 1.7 t/h 0.10, and at 3 t/h -0.16.

Part of that isn't the masks' fault. Over this city even the *true* mask reads only 88 to 92 % of the gas, since the map itself reads a little low. So a better mask can't come nearer to one. If we ask instead who comes nearest to the typical reading of that size, the correlations are 0.47, 0.43, 0.33 and 0.18 from 548 kg/h on. They still fall as the leaks grow. (At 311 kg/h it's 0.32, so the order isn't perfect.)

Our reading is that gas isn't spread evenly. A strong plume has most of its gas in its core, so a mask that misses the thin rim loses many pixels and little gas. And a mask that draws too much adds clean ground, whose noise mostly cancels. **An overlap treats each pixel the same, and the gas doesn't.**

So report both: the overlap for the shape, and the error of the gas for the gas. Chapter 19 turns that gas into an emission rate, and there the length of the mask comes back in.

(ftm-score-masks-code)=
## The code

:::{dropdown} Two masks, five numbers
```python
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.optimize import linear_sum_assignment

touch = np.ones((3, 3))
y, x = np.indices((90, 120))
gas = np.zeros(x.shape)
for row, strength in ((15, 12.0), (45, 3.0), (72, 0.9)):        # a strong, a fair and a faint plume
    far = np.maximum(x - 15, 0)
    wide = 1.5 + 0.06 * far
    gas += np.where(x >= 15, strength * np.exp(-0.5 * ((y - row) / wide) ** 2 - far / 35), 0)
truth = gas > 0.2


def scores(drawn, limit=0.25):
    a, many = label(truth, touch)
    b, drawings = label(drawn, touch)
    both = np.bincount((a * (drawings + 1) + b).ravel(), None, (many + 1) * (drawings + 1)).reshape(many + 1, -1)
    union = both.sum(1)[:, None] + both.sum(0) - both
    j = (both / union)[1:, 1:]                                  # each plume with each piece
    i, k = linear_sum_assignment(-j)
    hit = j[i, k] > limit
    pq = j[i, k][hit].sum() / (0.5 * (many + drawings))
    pot = (truth & drawn).sum() / (truth | drawn).sum()
    return pot, 2 * pot / (1 + pot), hit.sum() / (0.5 * (many + drawings)), pq, gas[drawn].sum() / gas.sum()


masks = {
    "core of the big ones": gas > 1.5,
    "all, one pixel too fat": binary_dilation(truth, touch),
    "all, moved by 2 pixels": np.roll(truth, 2, 0),
}
print("                         IoU   Dice  F1    PQ    gas")
for name, mask in masks.items():
    print(f"{name:24s}", "  ".join(f"{v:.2f}" for v in scores(mask)))
```
:::

The core of the big ones has an overlap of 0.21 and still holds 56 % of the gas. One pixel too fat all round, and the overlap is 0.86. Shifted by two pixels it's 0.75, though the gas hardly changes.

(ftm-score-masks-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the truth is known | real plumes, outlined by hand | a score of how alike two people are | score the gas against a known release |
| the leaks are as common as in life | 24 leaks in a scene, many strong | a score that's too rosy | weight the sizes by how common they are |
| all false pieces are equal | one large false piece, ten small ones | the pot and the count disagree | give both |
| one limit fits all sizes | faint plumes never reach 0.5 | "not found", though you see it | a lower limit, and say which |

If you remember one thing: **choose the score before you look at who wins.**

Next, in [17.12](#ftm-neighbours), we go back to drawing, and let pixels ask their neighbours.

(ftm-score-masks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $A, B$ | the true and the drawn mask | $\{0, 1\}^{N_y \times N_x}$ | — |
| $J$ | overlap, intersection over union | $[0, 1]$ | — |
| $D$ | Dice | $[0, 1]$ | — |
| $\text{PQ}$ | panoptic quality | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Precision, recall**: the share of the drawn that's true, and of the true that's drawn.
- **F1**: twice the finds over plumes plus pieces. It's Dice, for plumes.
- **Panoptic**: seeing everything. The word comes from street scenes, where each pixel belongs to some thing.
:::

The table of overlaps, each plume with each piece, is `mask_iou_matrix` in `xrops.metrics`, of xrtoolz. The fits use a faster way to count it, and we checked that both give the same.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
