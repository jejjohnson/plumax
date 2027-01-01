---
title: "23.1 · One site seen many times: merge, match, deduplicate"
subtitle: "Follow the methane · from detections to a map"
short_title: "23.1 One site seen many times"
description: "Eight pictures of one oil field give 6,239 finds of well pads, and most of them are the same pads again. We turn them into one list with a row for each site: how close is close enough, which finds to join first, what eight pictures add to one, and how a site keeps its name next year."
label: "ftm-one-site"
date: "2027-01-01"
keywords: ["methane", "deduplication", "clustering", "matching", "record linkage", "well pad", "Sentinel-2"]
---

+++ {"part": "abstract"}

A detector works picture by picture, so it finds the same well pad again on every clear day. Eight pictures of one oil field give 6,239 finds. We want one row for each site. Two finds are the same site if they lie close together, and the good news is that "close" is an easy choice here: anything from 30 to 100 m gives nearly the same list, about 925 sites. Methane plumes wander more and need a wider radius, about 80 to 300 m. How you join matters more than the radius once sites stand close: joining neighbours of neighbours strings whole rows of pads together. And then a surprise. Eight pictures are hardly better than one, 76.7 against 75.2 % in average precision, because the network finds the same places every day, and each day they meet the same map. At the end we match our list with two others, and give each site a name that survives until next year.

+++

(ftm-one-site-problem)=
## The problem

In [22.4](#ftm-where) we built a network that puts a box around every well pad in a satellite picture. A satellite comes back every few days. So run the network on eight pictures, and you have eight lists of the same pads.

The next chapter asks "which site did this gas come from?". It needs *one* list, with one row for each site. If a pad has eight rows, it looks eight times as guilty.

So when are two finds the same site? And which box, which score and which name does the site get?

### Running example: eight days over the Permian

Our ground is a piece of the Permian Basin in New Mexico, 40 by 15 km, that the network of [22.4](#ftm-where) never learned from. We use its eight clearest Sentinel-2 pictures between 17 August and 11 October 2026. The network finds between 738 and 808 pads in each, 6,239 in all. Nobody has 6,239 pads there.

On 30 of the 40 km we'll count how good a list is. We call that piece the test ground, and the open map of volunteers has 583 pads on it. The other 10 km are for choosing settings.

::::{figure}
:label: fig-ftm-one-site-days

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "One square kilometre with the boxes that the network draws on each of eight days. Most of the 14 places are found every time, with boxes that hardly move, and a few come and go"
}
:::

Move the slider through the eight days. Most boxes don't move at all. Some are there only now and then.
::::

(ftm-one-site-idea)=
## The idea

**ELI5: counting trees with friends.** Five friends walk through a park, and each marks every tree on a map. In the evening you lay the five maps on top of each other. Around each tree there's a little cloud of five crosses. A cloud is one tree. Two clouds are two trees, unless the trees stand so close that the clouds touch.

So you need a distance: closer than that is the same tree. Choose it too small, and one tree becomes two. Too large, and two trees become one.

Oceanographers do this all the time. An eddy tracker sees an eddy in Monday's map of sea level and another one in Tuesday's, and has to decide: is it the same eddy? It has one advantage that we share. In one map an eddy can't be there twice. So two finds from the *same* picture are never the same site, however close they are.

:::{prf:algorithm} From many finds to one list
:label: ftm-one-site-alg

**Input:** finds from several pictures, each with a place, a box and a score; a radius $d_0$.

1. Take the strongest find that is left.
2. Look for the closest site within $d_0$ that has no find from this picture yet.
3. If there is one, add the find to it, and move the site's middle to the mean of its finds. If there's none, start a new site.
4. Repeat until no find is left.
5. Write one row per site: the median box, the mean score over *all* pictures, and the number of pictures that saw it.
:::

(ftm-one-site-merge)=
## Merge

(ftm-one-site-step-1)=
### Step 1: How close is the same?

The rule is one line. Two finds at $\mathbf{p}_i$ and $\mathbf{p}_j$ are the same site if

:::{important} The same site

$$
\Vert \mathbf{p}_i - \mathbf{p}_j \Vert < d_0
$$ (ftm-one-site-eq-same)

and they come from two different pictures.
:::

Don't guess $d_0$. Measure it. Take all pairs of finds from two different days. For most of them the map tells us whether they are the same pad.

::::{figure}
:label: fig-ftm-one-site-apart

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "apart",
  "alt": "Histogram of the distance between two finds of different pictures. Pairs of the same pad lie nearly all within 20 metres; pairs of two different pads begin at 100 metres. For methane plumes the pairs thin out slowly and there is no such gap"
}
:::

The scale goes in steps of ten, or the small bars would vanish. Green is one pad seen twice, purple is two pads.
::::

Look at the empty stretch in the middle. Two finds of one pad are nearly always within 10 m of each other, a single pixel. And two *different* pads are never closer than 100 m. Any radius in the gap does the job.

Now press *methane plumes*. These are all 1,422 plumes, doubtful ones too, that an aircraft reported over the basin in the spring of 2024 [@cusworth2026]. The place of a plume is where the gas seems to begin, and that depends on the wind and on the edge of the cloud. There's still a pile of pairs on the left, but no empty gap. So with plumes you have to choose, and you'll make some mistakes.

(ftm-one-site-step-2)=
### Step 2: What to join first

There are two ways to use the same radius.

- **Chains.** Join any two finds closer than $d_0$, and their neighbours, and the neighbours of those. It's simple, and it's what you get from most clustering tools.
- **Strongest first.** The algorithm above. A site has a middle, and a find must be close to *that*. And a picture can give a site only one find.

::::{figure}
:label: fig-ftm-one-site-radius

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "radius",
  "alt": "The same square kilometre with all finds of eight days, joined to sites for a radius you choose. At 50 metres both ways give 14 sites. The chains still give 14 at 200 metres, then 12 at 250 and a single one at 300, while the strongest-first sites stay apart"
}
:::

Press *chains* and pull the radius slowly from 200 to 300 m. Watch the sites swallow each other.
::::

To see which mistakes we make, we count two things. A pad is *split* if its finds end up in several sites. It's *lumped* if it shares a site with another pad.

::::{figure}
:label: fig-ftm-one-site-mistakes

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "mistakes",
  "alt": "Share of 606 pads that are split or lumped, against the radius from 10 metres to 1 kilometre, for both ways of joining, and the number of sites that come out. Both mistakes are near zero from 30 to 100 metres. At 300 metres chains lump 377 pads, and strongest first lumps 68"
}
:::

The last button shows how many sites come out. A flat stretch is a good sign: there the radius doesn't matter.
::::

Each cell has *strongest first* and then *chains*:

| radius | sites | pads split | pads lumped |
|---|---|---|---|
| 10 m | 1,502 / 992 | 315 / 38 | 0 / 0 |
| 50 m | 927 / 926 | 3 / 3 | 0 / 0 |
| 100 m | 923 / 920 | 2 / 2 | 0 / 0 |
| 150 m | 923 / 877 | 4 / 1 | 2 / 41 |
| 300 m | 926 / 509 | 79 / 0 | 68 / 377 |

All of that is for the 606 pads that were found at least twice. From 30 to 100 m nothing changes. We take 50 m.

Above 120 m the two ways part. In this field pads stand in neat rows, 150 to 300 m apart, and a chain walks along the row. Strongest first has its own trouble at 300 m, but it keeps the rows apart far longer.

Look at the count of sites too. At 300 m strongest first has 926 sites, just as many as at 50 m, and still it's wrong for more than a hundred pads. So a right *number* doesn't prove a right *list*.

The plumes level off later. At 10 m they make 945 sites, at 80 m 598, and from 100 to 300 m the count falls only from 586 to 573. A radius of 50 m would cut some leaks in two. (That flat stretch is a hint, not a proof, since here no map tells us the truth.)

(ftm-one-site-step-3)=
### Step 3: One row, one score

The box is easy: take the median of the boxes. Each side is then a typical one, and a single odd box doesn't pull it.

The score needs a decision. Say a site is found in two of eight pictures with a score of 0.8. Is its score 0.8? That would forget the six pictures in which nobody saw anything. So we add up the scores and divide by *all* pictures, and a picture without the site counts as zero: $2 \times 0.8 / 8 = 0.2$.

(ftm-one-site-step-4)=
### Step 4: Are eight pictures better than one?

You'd think so. If one look is right three times out of four, then eight looks should be nearly perfect.

::::{figure}
:label: fig-ftm-one-site-worth

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Average precision of each list on the test ground. Eight single pictures: 74.2 to 75.8 percent. The merged list with the mean score: 76.7 percent. The mean of the eight maps: 76.5. The best score of the eight: 75.3. The number of days, with the score for ties: 76.5"
}
:::

Average precision is the score of a whole list, from [22.4](#ftm-where). The axis begins at 69 %, so the differences look larger than they are.
::::

They aren't. One picture has an average precision of 74 to 76 %, and the merged list 76.7 %, against 75.2 % for the middle one of the eight. Any way of joining lands within two points. At its best line the merged list isn't better at all: it scores 0.751 in F1, and the single pictures 0.713 to 0.756.

Why? The mean of eight readings is only better if their errors are *different*. Average eight readings of a thermometer that is 2 °C too warm, and you get a very precise wrong number. Our network has the same problem. What it calls a pad on Monday it calls a pad on Thursday, and what it overlooks stays overlooked. And if the *map* lacks a pad, all eight pictures are marked wrong for it in the same way.

::::{figure}
:label: fig-ftm-one-site-votes

:::{anywidget} figures/one_site.mjs
:css: figures/start.css

{
  "figure": "votes",
  "alt": "Of the sites seen in all eight pictures 81 percent are on the map. Of those seen in one picture 21 percent, and the share rises in between"
}
:::

The number over each bar is how many sites it has. Most sites are seen every time.
::::

Still, the count says something. Of the sites that were seen on all eight days, 406 of 502 are on the map. Of those that were seen on one day only, 9 of 42. So we keep the number of days in the row. But 96 sites were seen *every time* and aren't on the map. Are those mistakes, or does the map lack them? That's the question of [23.2](#ftm-how-complete).

So why merge at all? Because we want one row for each site, not because it finds more. And because of clouds: on another day a cloud could hide a pad, and then another picture has it.

(ftm-one-site-match)=
## Match

(ftm-one-site-step-5)=
### Step 5: Three lists, one table

Our list isn't the only one. There's the open map, and there's the list of a published network [@ramachandran2024]. We match them like this:

1. Two boxes that overlap by at least 0.3 are the same place.
2. Of those that are left, two whose middles are closer than 50 m are the same place too. A large pad may be half drawn in one list.
3. Each box is used once.

On the test ground the map has 583 pads, our list 637 and the published one 521. Together that isn't 1,741 but **857 places**, and 315 of them are on all three lists. For each place we write down *who* has it. You'll see in [23.2](#ftm-how-complete) how much that tells.

(ftm-one-site-step-6)=
### Step 6: A name that lasts

A row needs a name, or nobody can say "look at that one again". A popular trick is to make the name from the place: round the coordinates to three decimals, about 100 m, and call the site `32.412_-103.604`. Then you don't need any list to know the name.

We tried it on three pictures of 2025 and three of 2026. Of the sites, 623 are on both lists, and nearly all lie at exactly the same spot. Still, 20 of them change their name, since they lie next to a rounding edge. A move of 10 m is enough to go from `32.412` to `32.413`.

So do it the other way round. Give a site a number once, and never change it. When next year's list comes, *match* it to the old one with Step 1. What matches keeps its number, and what doesn't gets a new one. Never use a number again, even if the site is gone.

(Our own table is young: its numbers still change whenever we run everything again. The rule starts with the first list that somebody else uses.)

Here are three rows of the result, which has 1,083 places on the whole 40 by 15 km. Each row also has the longitude and latitude:

| id | size | who has it | days | score |
|---|---|---|---|---|
| site-0001 | 50 × 78 m | the map, ours | 8 | 0.36 |
| site-0002 | 66 × 49 m | all three | 8 | 0.62 |
| site-0003 | 87 × 78 m | ours | 8 | 0.42 |

(ftm-one-site-code)=
## The code

Here is the whole merge, with a made-up field to try it on: pads in rows, 150 m apart, seen on eight days.

:::{dropdown} Join finds, strongest first, and compare with chains
```python
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def gather(at, score, picture, near):
    """The site of each find. `at` is (find, 2) in metres."""
    site = np.full(len(at), -1)
    members = []                                                     # the finds of each site
    for k in np.argsort(-score):                                     # the strongest first
        best, far = None, near
        for s, some in enumerate(members):
            gap = np.hypot(*(at[some].mean(0) - at[k]))
            if gap < far and picture[k] not in picture[some]:        # a picture sees a site once
                best, far = s, gap
        if best is None:
            best = len(members)
            members.append([])
        members[best].append(k)
        site[k] = best
    return site


def chains(at, near):
    """Any two finds closer than `near` are joined, and so are their neighbours."""
    a, b = cKDTree(at).query_pairs(near, output_type="ndarray").T
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(at), len(at))))[1]


rng = np.random.default_rng(0)
pads = np.stack(np.meshgrid(np.arange(6) * 150.0, np.arange(4) * 600.0), -1).reshape(-1, 2)
pad, picture = np.nonzero(rng.random((len(pads), 8)) < 0.8)          # each picture finds 8 pads in 10
at = pads[pad] + rng.normal(0, 6, (len(pad), 2))
score = rng.random(len(pad))

print(f"{len(pads)} pads, {len(pad)} finds")
for near in (10, 50, 140, 250):
    print(f"{near:4d} m: {len(set(gather(at, score, picture, near))):3d} sites strongest first, {len(set(chains(at, near))):3d} in chains")
```
:::

At 50 m both find the 24 pads. At 140 m, which is *less* than the distance between two pads, the chains already run together.

(ftm-one-site-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| finds of one site lie closer than sites do | plumes, or tanks on one pad | no empty gap in the histogram | choose the radius for the mistake that costs you less |
| a picture sees a site once | the network cuts a big pad in two | two rows for one pad, in every picture | join boxes that overlap first |
| all pictures lie on the same grid | older pictures, or another satellite | the whole list is shifted by a pixel or two | measure the shift between the lists, and take it out |
| a site stays where it is | a pad that grows on one side | its middle moves | match on overlap, not only on the middle |
| more looks help | the looks agree, right or wrong | the same places, eight times | another kind of witness: [23.2](#ftm-how-complete) |

If you remember one thing: **merging gives you one row for each site, but eight looks by the same eyes aren't eight witnesses.**

Next, in [23.2](#ftm-how-complete): what is still missing from this list?

(ftm-one-site-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{p}_i$ | place of find $i$, the middle of its box | $(2,)$ | m |
| $d_0$ | the radius: closer finds are one site | scalar | m |

:::

:::{dropdown} Words

- **Find**: one box that the network draws in one picture, with a score.
- **Site**: a place on the ground. It can have many finds.
- **Deduplicate**: throw out the doubles.
- **Split and lumped**: one pad in several sites, and several pads in one site.
- **Average precision**: one number for a list that is sorted by score, high if the real pads come first. It was made in [22.4](#ftm-where).
- **F1**: one number for a list that is cut at a line. It's high only if most finds are right *and* most pads are found.
:::

The code, the list and the figures are in GeoBench, in [`reports/ftm-site-map/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-site-map). The map's pads are © OpenStreetMap contributors, from the Overture Maps Foundation, release 2026-12-16.0. The published pads are from Ramachandran et al. (2024), CC BY 4.0. The plumes are from Cusworth et al. (2026). The pictures contain modified Copernicus Sentinel data, 2018 to 2026.
