---
title: "22.2 · Labels from open maps: shifted, missing, out of date"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.2 Labels from open maps"
description: "OpenStreetMap has thousands of well pads, free to take. Before we train on them, we check them: how far off are the outlines, how many pads are missing, and how old is it all? Then we spoil the map on purpose to see which error hurts. It isn't the one we expected."
label: "ftm-open-maps"
date: "2027-01-01"
keywords: ["methane", "OpenStreetMap", "Overture Maps", "label noise", "missing labels", "well pad", "training data"]
---

+++ {"part": "abstract"}

A network learns from examples, and the cheapest examples are on the open map that volunteers draw. We take it apart for nine oil fields. It's wrong in three ways. *Shifted*: in most fields the middle outline is off by a pixel of 10 m or less. *Out of date*: some pads are gone from the ground but not from the map. *Missing*: of the pads that experts drew in test pictures, 6 to 26 % aren't on the map. Which one hurts? We would have said the missing ones, since they teach a network that pads are empty ground. So we spoil the map on purpose and train on it. With half of the outlines left out, a detector still finds as many pads, once we accept finds with a lower score. With the outlines moved by 30 m, three pixels, more than half of its finds are wrong, and at 60 m it's lost.

+++

(ftm-open-maps-problem)=
## The problem

In [22.1](#ftm-from-above) we learned to spot a pad by eye. Now we want a network to do it, and it needs examples: pictures with the answer next to them. A few thousand would be good.

You could draw them yourself. At ten seconds each, 3,000 pads take a whole working day, and a second person should check. Or you take a map that exists. OpenStreetMap is the free map of the world that volunteers draw, like Wikipedia for places. In many oil fields somebody has already drawn the pads, one by one, over an aerial photo.

So are these labels good enough? That's the question of this page. It's less exciting than a network, and it decides more.

### Running example: nine oil fields

The gas field of [22.1](#ftm-from-above) in the Permian, and eight smaller pieces on four continents. In all of them together the map has 7,796 pads. We hold them against Sentinel-2 pictures from 2026. And for three of the fields we have something better to compare with: pads that experts drew for a study of well pads and tanks [@ramachandran2024].

(ftm-open-maps-idea)=
## The idea

**ELI5: an old treasure map.** Your grandfather left you a map with twenty crosses. You start digging. At some crosses the chest lies two steps to the left: the map is *shifted*. At one there's nothing, since somebody has dug it out: *out of date*. And one day you fall over a chest that has no cross at all: *missing*.

The first is annoying, but you learn to dig a bit around. The second costs you an afternoon. The third looks like the nasty one, because you'd never know: nobody looks where there's no cross. Keep that guess in mind. At the end we'll test it, and it's wrong.

It's the same with any gridded product you've ever validated. A buoy whose position is rounded, a buoy that was pulled out last year, and a storm that no buoy saw.

:::{prf:algorithm} Check a map before you train on it
:label: ftm-open-maps-alg

**Input:** outlines from a map, and a picture of the same ground.

1. Look at some ([Step 1](#ftm-open-maps-step-1)).
2. Slide each outline until it fits best, and note how far it went ([Step 2](#ftm-open-maps-step-2)).
3. Count what's missing, against something better ([Step 3](#ftm-open-maps-step-3)).
4. Work out how many "empty" examples aren't empty ([Step 4](#ftm-open-maps-step-4)).
5. Spoil the map on purpose, and see what breaks ([Step 5](#ftm-open-maps-step-5)).
:::

(ftm-open-maps-how)=
## Check the map

(ftm-open-maps-step-1)=
### Step 1: Look at some

::::{figure}
:label: fig-ftm-open-maps-outlines

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "outlines",
  "alt": "Five pieces of oil fields, 1 km wide, with the outlines of the open map on a Sentinel-2 picture: outlines that fit, outlines that are shifted, pads without an outline, an outline in the wrong place, and an outline of a pad that is gone"
}
:::

Hide the outlines first and find the pads yourself. Then show them again.
::::

(ftm-open-maps-step-2)=
### Step 2: Shifted?

How far off is an outline? We can measure it. A pad is paler than its ground (that was Step 4 of [22.1](#ftm-from-above)). So we slide each outline around, pixel by pixel, until the ground inside it is as pale as possible against a ring around it. If the best place is two pixels to the left, the outline was two pixels off.

This only works where the pad stands out clearly, which is the case for 4,517 of them.

::::{figure}
:label: fig-ftm-open-maps-shift

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "shift",
  "alt": "For each of nine fields, how far and in which direction the outlines lie from the pads. Most lie within one pixel of 10 metres. In the Midland Basin 13 percent are more than 25 metres off, in the Delaware Basin 1 percent"
}
:::

The square in the middle is one pixel. Compare the two halves of the Permian.
::::

In six of the nine fields the typical outline is off by 10 m or less. In the other three it's 14 m, one pixel down and one across. That's as good as we could hope for, and about as well as we can measure. In the Midland Basin and in Algeria 13 % are further than 25 m off.

Is a pixel much? [Step 5](#ftm-open-maps-step-5) will tell. But had we trained on photos with pixels of 30 cm, the same outline would be off by thirty pixels.

(ftm-open-maps-step-3)=
### Step 3: Missing?

Here we need something better than the map. The study has pictures in which people marked *every* pad they saw. We ask for each of them: does the map have an outline there?

::::{figure}
:label: fig-ftm-open-maps-missing

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "missing",
  "alt": "Share of the pads that the open map has. Of the pads that people drew: 94 percent in the Delaware Basin, 74 percent in the Midland Basin, 87 percent in Colorado. Of the pads that a published network found: 79, 60 and 59 percent"
}
:::

The lower bar is a second check, against a published network that looked at the whole field. It makes mistakes of its own, so read it as a rough guide.
::::

| | pads that people drew | on the open map |
|---|---|---|
| Delaware Basin | 225 | 212 (94 %) |
| Midland Basin | 42 | 31 (74 %) |
| Colorado | 807 | 703 (87 %) |

It works the other way round too. Of the map's pads in those same pictures, the experts have marked 87 % in the Delaware Basin. So two careful groups of people don't agree on what a pad is, or the pictures were taken in different years. There's no perfect list, only several imperfect ones.

### Out of date?

Each outline says when it was last edited.

::::{figure}
:label: fig-ftm-open-maps-age

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "age",
  "alt": "Years in which the outlines were last edited, for nine fields. In the Midland Basin 1,689 of 1,754 date from 2023; in the Delaware Basin they are spread over 2023 to 2026; in North Dakota more than half date from 2012"
}
:::

In most fields the last edits came in one or two big campaigns. In North Dakota more than half of them date from 2012.
::::

But careful. The last edit isn't the day when somebody looked. A person may have changed a tag and never opened the photo. And the photo itself can be years older than the edit. So an old date is a warning, and a young date isn't a promise.

(ftm-open-maps-step-4)=
### Step 4: What's in an empty tile?

Training needs both kinds of examples: tiles with a site, and tiles without. The second kind comes from "nothing on the map here". How often is that a lie?

Say a share $p$ of all tiles really holds a site, and the map knows a share $\pi$ of those. Then there are two sorts of tiles that look empty: the truly empty ones, $1 - p$, and the forgotten ones, $(1 - \pi)\, p$. So among the tiles that look empty, the share of lies is:

:::{important} How many empty tiles aren't empty

$$
P(\text{site} \mid \text{looks empty}) = \frac{(1 - \pi)\, p}{1 - \pi p}
$$ (ftm-open-maps-eq-holes)
:::

::::{figure}
:label: fig-ftm-open-maps-holes

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "holes",
  "alt": "Share of the empty-looking tiles that hold a site, against the share of sites on the map. With 40 percent of tiles holding a site and three quarters of them on the map it is 14 percent. Points from real tiles with pads rubbed out lie on the curve or under it"
}
:::

Pull the first slider down to 1 %, as for landfills. Then hardly any empty tile is a lie, even with a poor map.
::::

The points are a test. We took the Delaware field, cut it into 3,844 tiles of 640 m, and rubbed out pads at random. If whole tiles are forgotten, the points lie on the curve. If single pads are forgotten they lie below it, since about half of the tiles with a pad hold several, and the map has to forget all of them to call the tile empty.

So the lies are most common where sites are *dense*. With 40 % of the tiles full and a quarter of them forgotten, one "empty" example in seven shows a pad. For rare things, like landfills, the same hole is nothing to worry about.

(ftm-open-maps-worse)=
## Does it matter?

(ftm-open-maps-step-5)=
### Step 5: Spoil the map and see

Counting errors is one thing. What do they *do*? We train the detector of [22.4](#ftm-where) again and again, in the Delaware Basin, each time from a worse list. In three lists we move every outline by 30, 60 or 120 m, each in its own direction. In two others we leave out 50 or 75 % of them. And we test them all on the same ground, with the map as it is.

::::{figure}
:label: fig-ftm-open-maps-worse

:::{anywidget} figures/open_maps.mjs
:css: figures/start.css

{
  "figure": "worse",
  "alt": "What a detector finds on the test ground after learning from worse maps, each with its own best line. With outlines moved by 0, 30, 60 and 120 metres it finds 77, 66, 20 and 8 percent of the pads. With 0, 50 and 75 percent of the outlines left out it finds 77, 77 and 72 percent, but with one line for all only 74, 41 and 5 percent"
}
:::

Blue lets each network pick its own line on practice ground. Orange uses one line, 0.3, for all. The difference is the lesson.
::::

Press *missing outlines* first. We threw away half of the map, and **the detector hardly noticed**: it finds 77 % of the pads, as before, and 74 % of its finds are right. Its average precision falls a little, from 75 to 70 %. Even with a quarter of the outlines it finds 72 %, with 71 % right. But look at the orange line. Keep the old line of 0.3, and it finds 41 % and then 5 %.

What happened? Think of a pale rectangle that is a pad. In the full map nearly all such rectangles are marked. In the half map every second one is, and the two kinds look the same. So the best the network can say is "fifty-fifty". All scores sink, but pads still get higher scores than everything else. The *order* survives, and only the line has to move. (To find the new line we used practice ground with the full map. You'd need a small, well-drawn piece for that.)

Now press *moved outlines*.

| each outline moved by | pads found | finds that are right | average precision |
|---|---|---|---|
| 0 m | 77 % | 75 % | 75 % |
| 30 m | 66 % | 45 % | 43 % |
| 60 m | 20 % | 12 % | 3 % |
| 120 m | 8 % | 1 % | 0 % |

This one no line can repair. The network must say *where*, and each example tells it something else: a bit left, a bit up. A typical pad is 77 m wide. So at 60 m the middle that it should learn often lies next to the pad, on bare ground.

Our own guess was the other way round. Missing labels sounded worse. We were wrong, and that's why you spoil a map on purpose before you believe a story about it.

Two warnings:

- We left out pads *at random*. If the map forgets one *kind* of pad, say all the small ones, the network has never seen that kind marked. Then the order can break too. We haven't tested that.
- We moved each pad in its own direction. If a whole map is shifted the same way, as in the second picture of Step 1, the network can simply learn the shift, and then all its finds are off by as much.

Where does that leave the real map? The typical outline is at most 14 m off, and at 30 m we already pay a lot. So we're on the good side, but not by far.

(ftm-open-maps-code)=
## The code

Both checks in a few lines: slide an outline until it fits, and count the lies in empty tiles.

:::{dropdown} How far off, and how many empty tiles aren't
```python
import numpy as np
from scipy.ndimage import binary_dilation

rng = np.random.default_rng(0)


def slide(picture, inside, far=6, ring=3):
    """The move (down, right) that puts an outline on the palest ground."""
    near = binary_dilation(inside, iterations=ring) & ~binary_dilation(inside)
    best = {}
    for down in range(-far, far + 1):
        for right in range(-far, far + 1):
            look = np.roll(picture, (-down, -right), (0, 1))        # move the picture, not the outline
            best[down, right] = look[inside].mean() - look[near].mean()
    return max(best, key=best.get)


ground = rng.normal(0.20, 0.03, (40, 40))
ground[16:24, 14:23] += 0.08                                        # the pad
outline = np.zeros((40, 40), bool)
outline[14:22, 17:26] = True                                        # drawn 2 pixels too high, 3 too far right
print("move the outline by", slide(ground, outline), "pixels")

for p, known in [(0.40, 0.75), (0.40, 0.94), (0.01, 0.75)]:         # share of tiles with a site, share on the map
    site = rng.random(1_000_000) < p
    on_map = site & (rng.random(len(site)) < known)
    print(f"p = {p:.2f}, known {known:.0%}: counted {site[~on_map].mean():.2%}, equation {(1 - known) * p / (1 - known * p):.2%}")
```
:::

The sliding finds the error again: two pixels down and three to the left. And the million made-up tiles agree with [](#ftm-open-maps-eq-holes), up to chance. With the Delaware Basin's 94 % it's only one empty tile in 26.

(ftm-open-maps-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pad is paler than its ground | other ground, such as Algeria in the infrared | outlines that "fit" somewhere else | slide on the edges, not on the brightness |
| the map forgets at random | one corner was never mapped | whole blocks without outlines next to full ones | leave such a corner out of training |
| experts are right | they used an older picture | pads "missing" that weren't built yet | compare the dates of the pictures |
| one list is enough | sites that hardly anybody draws, such as small compressors | nearly no labels | public registers, or your own eyes |

If you remember one thing: **a missing label makes a network shy, and a shifted label makes it lost.** Shy you can repair with a lower line. So check first that the outlines lie on the pads.

And don't throw the map away. It gives you 3,000 pads for the price of a download. Next, in [22.3](#ftm-tile), we start to learn from it: what's in this tile?

(ftm-open-maps-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $p$ | share of tiles that hold a site | scalar | — |
| $\pi$ | share of those that the map has | scalar | — |

:::

:::{dropdown} Words

- **Open map**: OpenStreetMap, drawn by volunteers. We take it from Overture Maps, which collects open maps into files that are easy to read.
- **Label**: the answer that goes with an example.
- **Label noise**: everything that's wrong with the labels.
- **Tile**: a small square cut from a picture, here 64 by 64 pixels or 640 m.
- **Line**: the score above which a find counts.
:::

The checks and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The outlines are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0. The experts' pads are from Ramachandran et al. (2024), CC BY 4.0. The pictures contain modified Copernicus Sentinel data, 2026.
