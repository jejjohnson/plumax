---
title: "23.3 · New since last year: changes on the ground"
subtitle: "Follow the methane · from detections to a map"
short_title: "23.3 New since last year"
description: "Compare this year's list of well pads with last year's, and two of three differences are noise. We follow 1,248 places through nine years of satellite pictures, try four ways to say what is new, and check them by eye. The cure: go back to the same place, and ask for a clear change there."
label: "ftm-since-last-year"
date: "2027-01-01"
keywords: ["methane", "change detection", "hidden Markov model", "time series", "well pad", "Sentinel-2", "abandoned wells"]
---

+++ {"part": "abstract"}

An oil field is never finished. New pads are scraped every month, and now and then one is cleared. So last year's map is already wrong. The obvious way to update it is to make a new list and compare. We do that for nine years of the Permian, and check 110 places by eye. Of the "new" pads that the comparison reports only 36 % are new. Most of the others were there all along and just crossed the line of the detector. Two things cure it, and you need both. Go back to the same *place* in every year. And there ask for a clear *change*, not for a crossing of the line. Then about 90 % of the calls are right, and 90 % of the new pads are found. It hardly matters what you measure. The network's score works, a model with two states works, and so does the plain brightness of the ground. Cleared pads are the hard part, since the scar stays visible for years, and there our sample is too small to crown a winner.

+++

(ftm-since-last-year-problem)=
## The problem

In [23.1](#ftm-one-site) we made one list of sites, and in [23.2](#ftm-how-complete) we learned what it misses. It holds for September 2026. But in this field pads come and go, and the map gets old while you look at it.

Two kinds of change matter:

- **New pads.** A plume over bare desert is a mystery, until you learn that there's been a pad since March. And much happens at a well in its first weeks, while it's being finished.
- **Pads that go quiet.** People often say that old, abandoned sites leak the most. What is well measured is a bit different: it's the sites that *still* pump, but hardly anything. In the US they are four sites out of five, they make 6 % of the oil and gas, and about half of the methane of all well sites [@omara2022]. A picture can't tell you which pad that is. But it can tell you which pads are old, and which are gone.

So: what has changed since last year, and how do you know that it's a real change?

### Running example: one field, nine autumns

The same 40 by 15 km of the Permian as before. For each year from 2018 to 2026 we take three clear Sentinel-2 pictures from September and October, 27 in all, and run the network of [22.4](#ftm-where) on them.

(ftm-since-last-year-idea)=
## The idea

**ELI5: who is new in class?** You take a photo of the class every year. This year you see a face that wasn't in last year's photo. Is it a new child? Maybe. Or the child was there last year too, behind a tall friend. Before you say "new", go back to the old photo and look at *exactly that spot*. Is the chair empty, or can you see an ear?

Most mistakes come from skipping that second look.

It's the same when you measure sea level rise. You could make a map from this year's satellite tracks and one from last year's, and subtract them. But each map has its own gaps and its own errors, and the difference has both. Altimeters do something smarter. They fly along the *same* tracks again and again, and compare each point with itself. What's odd about that point is odd both times, and it cancels.

:::{prf:algorithm} What is new?
:label: ftm-since-last-year-alg

**Input:** pictures from several years, and a detector that gives a score everywhere.

1. Make one list of all places that were found in *any* year ([Step 2](#ftm-since-last-year-step-2)).
2. For each place ask for the score in *every* year, found or not ([Step 2](#ftm-since-last-year-step-2)).
3. Call a pad new when its score jumps, not when it crosses the detector's line ([Step 2](#ftm-since-last-year-step-2)), or let a model weigh all years together ([Step 3](#ftm-since-last-year-step-3)).
4. Look at a sample, and count what's right ([Step 4](#ftm-since-last-year-step-4)).
:::

(ftm-since-last-year-how)=
## Find what is new

(ftm-since-last-year-step-1)=
### Step 1: Compare two lists

The obvious way first. A pad goes on a year's list if at least two of the three pictures have it. What's on this year's list and not on last year's is new. What was on last year's and isn't now is gone.

::::{figure}
:label: fig-ftm-since-last-year-changes

:::{anywidget} figures/since_last_year.mjs
:css: figures/start.css

{
  "figure": "changes",
  "alt": "New and gone places for each year from 2019 to 2026. Comparing lists gives 60 to 118 new places a year and 50 to 99 gone. The model with two states gives 33 to 59 new and 1 to 9 gone"
}
:::

Press *gone*. Does an oil field really lose 99 pads in one year?
::::

Look at 2026. By the lists 79 pads are new and 99 are gone. So the field is shrinking? No. Hardly any of those 99 are really gone. Most had a score just above the line last year, and just below it now.

That's the trouble with a line. A pad with a score of 0.31 is on the list, and with 0.27 it isn't. The picture was a bit hazier, the sun a bit lower, and a pad that stood there for ten years "disappears". With 800 pads on the list, you only need one in ten to sit near the line.

(ftm-since-last-year-step-2)=
### Step 2: Go back to the same place

So we don't compare lists. We take every place that the network has found in any of the 27 pictures, 1,248 of them. And for each one we go back to *all* pictures and read the score right there, also where it was too low for a find. We take its logit, so that the step from 0.01 to 0.1 counts as much as the one from 0.5 to 0.9, and call the mean of a year's three pictures $y_t$.

::::{figure}
:label: fig-ftm-since-last-year-film

:::{anywidget} figures/since_last_year.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "Four places in each year from 2018 to 2026: a pad that is new in 2024, one that is new in 2026, one that was cleared in 2022 and one that was cleared in 2026, with the network's score and the brightness of each year"
}
:::

Slide through the years. Then press *cleared in 2022*, and look at the blue line: the pad is gone, and the network still half believes in it.
::::

Now what do we ask? If we use the old line of 0.29 again, nothing is won: a pad that wobbles around the line still wobbles around it. But look at the scores of a new pad.

The score doesn't creep up. It jumps, from nearly nothing to something. So here is the simplest rule:

:::{important} New, if the score jumps

$$
y_t - y_{t-1} > c
$$ (ftm-since-last-year-eq-jump)
:::

There's no line on the score itself any more, only on the *change*. A faint pad that's faint in both years makes no jump.

There's a second way. Bare ground has a score of about 0.02, and a typical pad about 0.4. So put the line into the gap between them, say at 0.10. On a whole list you can't do that. So low a line lets in every pale spot of the desert, and two such lists would differ by 4,925 "new" finds in eight years. Only 519 of these are at our 1,248 places. But if a place must reach 0.29 *once* to be one of ours, then there a low line is fine. Image people call this *hysteresis*, and you may know it from tracing ocean fronts: start where the gradient is strong, and follow the front as far as it's at least moderate.

And we can do the same with something much simpler than a network. A pad is paler than its ground ([22.1](#ftm-from-above)). So take the brightness inside the box, compare it with a ring around it, and see if *that* jumps.

(ftm-since-last-year-step-3)=
### Step 3: Let all years speak

A jump looks at two years. But if the score is high in 2021 and low again in 2022, 2023 and 2024, you wouldn't believe 2021. A pad doesn't come for one year. Can we use that?

Say that each place is in one of two states, *bare* or *pad*. We don't see the state, $z_t$. We see the score, which is noisy. Three sorts of numbers describe this:

- What does a score look like on bare ground, and on a pad? A normal distribution for each.
- How often does bare ground become a pad within a year? Call it $u$.
- How often is a pad cleared? Call it $d$.

Then we go through the years once. From last year's chance $p_{t-1}$ of a pad we guess this year's, and then we correct the guess with what we see:

:::{important} One year further

$$
\begin{aligned}
&\text{guess:} \\
&\quad \tilde p_t = p_{t-1} (1 - d) + (1 - p_{t-1})\, u \\[1ex]
&\text{correct:} \\
&\quad p_t = \frac{\tilde p_t\, f_1(y_t)}{\tilde p_t\, f_1(y_t) + (1 - \tilde p_t)\, f_0(y_t)}
\end{aligned}
$$ (ftm-since-last-year-eq-filter)
:::

Here $f_0(y)$ says how likely the score $y$ is on bare ground, and $f_1(y)$ on a pad. If you know the Kalman filter, this is the same forecast and update, with two states in place of a number. Then we go backwards through the years in the same way, so that 2024 can tell us about 2021. It's called a *hidden Markov model* [@rabiner1989].

::::{figure}
:label: fig-ftm-since-last-year-chance

:::{anywidget} figures/since_last_year.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "Nine made-up scores of one place, one of which you can move, and the chance of a pad in each year. A single high score between low ones gets a small chance; from the year on in which the scores stay high the chance is near one"
}
:::

Drag the score of 2021 up. How high must it be before the model believes in a pad for one year? Then make clearing more common, and try again.
::::

Where do the numbers come from? Nobody has to label anything. The model starts with a guess, works out the chances, takes new numbers from them, and repeats that 60 times. It learns that a pad appears with a chance of 21 % a year, and is cleared with 0.4 %. (The 21 % is so high because a place is only among our 1,248 if it was found at some time.)

(ftm-since-last-year-step-4)=
### Step 4: Who is right?

Now we need the truth, and only our eyes can give it. We picked 110 places. We took more of those where something seemed to happen, and weighed them back afterwards. For each we looked at nine pictures in a row and wrote down the year in which a pad came or went. In 11 cases we couldn't tell.

A call counts as right only if the *year* is right too.

::::{figure}
:label: fig-ftm-since-last-year-judged

:::{anywidget} figures/since_last_year.mjs
:css: figures/start.css

{
  "figure": "judged",
  "alt": "Share of calls that are right against share of real changes found. For new pads: comparing lists 36 and 77 percent, the model 86 and 95, the same place with a line of 0.29 on its score 35 and 74, with a line of 0.10 83 and 97, a jump of the score by more than 2 92 and 92, a jump of the brightness by more than 0.4 at 92 and 95. For cleared pads there are only three real cases"
}
:::

The best corner is at the top right. A pale bar shows what 9 of 10 redraws of our places give.
::::

| way to find new pads | of its calls, right | of the new pads, found |
|---|---|---|
| compare two lists | 36 % (27–45) | 77 % (65–88) |
| same place, its score crosses 0.29 | 35 % (27–45) | 74 % (63–86) |
| same place, its score crosses 0.10 | 83 % (72–93) | 97 % (93–100) |
| the score jumps by more than 2 | 92 % (84–98) | 92 % (85–100) |
| the brightness jumps by more than 0.4 | 92 % (85–98) | 95 % (88–100) |
| the model with two states | 86 % (77–94) | 95 % (88–100) |

Comparing lists is wrong in two of three calls: 54 in our sample. Of these places 30 had their pad before 2018, 12 got it in another year, and 12 never had one.

Look at the second row. We go back to the same place, keep the line, and win *nothing*. That surprised us. It's not the list that hurts, it's the line that cuts through the middle of the faint pads. Once we ask for a clear change, or put the line into the gap, everything gets better. The last four rows are close together, and our sample can't rank them. Even brightness, with no network in it, keeps up.

So the clever part isn't the clever model. **Go back to the same place, and ask for a clear change.** The place lets you use a low line, or none. The clear change does the rest.

One thing isn't fair in this table. We chose the 2, the 0.4 and the 0.10 with the answers in front of us. Near them it doesn't matter much: a jump of 1.5 gives 88 and 97 %, and one of 2.5 gives 97 and 90 %. Further away it gets worse. The model had no such help: it never saw a label, and we cut its chance at one half. That's its real advantage. And it gives you a chance, not just a yes.

There's a limit to what we tested. We only looked at places that the network had found at some time. A new pad that it never saw, in any year, isn't among them.

(ftm-since-last-year-gone)=
## The pads that went

Now press *cleared pads* in the figure above. It's a sad picture, and first of all because there's so little to see: among our 99 clear cases only **three** pads were cleared. Three cases can't decide anything, so take this as a story and not as a result.

- Comparing lists makes 56 calls in our sample, and two are right.
- The model finds none of the three.
- The brightness, with a fall of more than 0.3, finds all three, with 11 false alarms. (We picked the 0.3 after seeing the answers, so don't count on it.)

Why does the model fail? There are two reasons, and the film shows both.

Press *cleared in 2022*. When a pad is taken out, they scrape off the pale rock and leave bare earth in the same shape. The score sinks slowly, over five years. The brightness falls at once.

Now press *cleared in 2026*. Here the score does fall, from 0.61 to 0.07. But the model has learned that pads are almost never cleared, 0.4 % a year, and it has seen only *one* low year. So it says "bad pictures", and still gives the pad 99 %. Give it a 2027 that is low too, and it may change its mind. That's the price of a model that isn't fooled by one odd year: it's slow to believe a real change at the end of the record.

So to know what's gone, ask a different question than "does this look like a pad?". And let somebody look at the few dozen candidates. That's an hour's work.

(ftm-since-last-year-map)=
## The map, year by year

With a first year for each place, the list becomes a history.

::::{figure}
:label: fig-ftm-since-last-year-place

:::{anywidget} figures/since_last_year.mjs
:css: figures/start.css

{
  "figure": "place",
  "alt": "Map of 40 by 15 kilometres with 1,191 places that the model gives a pad in 2026, coloured by whether they were there in 2018 or came since. The old ones fill a dense block in the north-east, and the new ones line up in rows in the south"
}
:::

Move the slider from 2018 to 2026. Where does the field grow?
::::

The old pads sit close together in the north-east, a small one for each well. The new ones come in rows further south. That's modern drilling: several wells start from one pad and then run sideways underground for miles.

The pace changes too. By the model 52 to 59 pads a year came from 2019 to 2022, and 33 to 39 since. But don't read the total of 1,191 as a count of pads. Some of these places are no pads at all: of the 99 that we could tell, 17 were pale ground in every year. For a count, use [23.2](#ftm-how-complete).

So our table gets one more column, the first year. In the list of [23.1](#ftm-one-site) 659 of 1,083 places have been there since 2018, 287 came later, and for 137 we have no history, mostly because only another list has them.

(ftm-since-last-year-code)=
## The code

Here is a field that we make up, so we know when each pad came. We compare two lists, ask for a jump, and run the model.

:::{dropdown} Three ways to find what is new
```python
import numpy as np

rng = np.random.default_rng(0)
sites, years = 2000, 9
came = np.where(rng.random(sites) < 0.7, 0, rng.integers(1, 14, sites))   # 0: always there; 9 and more: not yet
pad = np.arange(years) >= came[:, None]
faint = rng.normal(0, 0.8, (sites, 1))                                    # some pads are always faint
y = np.where(pad, -0.4 + faint, -4.0) + rng.normal(0, 0.5, pad.shape)


def smooth(y, mean=(-4.0, -0.4), sd=(0.6, 0.95), first=0.7, up=0.1, down=0.004):
    """The chance of a pad in each year, from all years."""
    f = np.exp(-0.5 * ((y[..., None] - mean) / sd) ** 2) / sd             # (site, year, state)
    step = np.array([[1 - up, up], [down, 1 - down]])                     # from, to
    ahead, back = np.empty_like(f), np.ones_like(f)
    ahead[:, 0] = f[:, 0] * [1 - first, first]
    for t in range(1, y.shape[1]):
        ahead[:, t] = f[:, t] * (ahead[:, t - 1] @ step)                  # guess, then correct
        ahead[:, t] /= ahead[:, t].sum(1, keepdims=True)
    for t in range(y.shape[1] - 2, -1, -1):
        back[:, t] = (f[:, t + 1] * back[:, t + 1]) @ step.T
        back[:, t] /= back[:, t].sum(1, keepdims=True)
    both = ahead * back
    return both[..., 1] / both.sum(-1)


new = ~pad[:, :-1] & pad[:, 1:]
on_list, chance = y > -0.9, smooth(y)                                     # a score of 0.29 is a logit of -0.9
ways = {
    "two lists": ~on_list[:, :-1] & on_list[:, 1:],
    "a jump": np.diff(y, axis=1) > 2,
    "the model": (chance[:, :-1] < 0.5) & (chance[:, 1:] > 0.5),
}
print(f"{new.sum()} pads are new")
for name, says in ways.items():
    hit = (says & new).sum()
    print(f"{name:10s} {says.sum():5d} calls, {hit / says.sum():4.0%} right, {hit / new.sum():4.0%} of the new pads found")
```
:::

In this field nothing is ever cleared. Still, comparing lists finds some 200 "new" pads every year, and five of six were there before.

(ftm-since-last-year-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| all pictures are processed alike | an archive changes its processing between two years | the whole field jumps at once | use one version for all years. We have that for 2018 to 2021, and didn't check the later ones |
| the same season every year | spring against autumn | changes wherever something grows | compare autumn with autumn |
| a place changes at most now and then | a mine, where the ground moves every week | the model trusts last year too much | more pictures a year, and larger $u$ and $d$ |
| the three pictures of a year are enough | clouds, or a pad that came between them | the right pad in the wrong year | look for the month in all pictures |
| what was cleared looks cleared | a scar that stays pale for years | pads that never go | brightness, registers, or your eyes |

If you remember one thing: **to see what has changed, go back to the same place, and ask for a clear change, not for a crossing of the line.**

That's the end of Part VII. We have a list of sites with one row each, we know about how many are missing, and we can say since when each has been there. In [24.1](#ftm-footprint) the detective work begins: a plume, a wind and a list of suspects.

(ftm-since-last-year-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the score of a place in year $t$, as a logit, mean of three pictures | scalar | — |
| $c$ | the smallest jump that counts | scalar | — |
| $z_t$ | the state of the place: 0 bare, 1 pad | scalar | — |
| $u$, $d$ | chance that a pad appears, or is cleared, within a year | scalar | — |
| $f_0, f_1$ | how likely a score is on bare ground, and on a pad | scalar | — |
| $\tilde p_t$, $p_t$ | chance of a pad, before and after seeing year $t$ | scalar | — |

:::

:::{dropdown} Words

- **Candidate**: a place that was found in at least one picture of any year.
- **Logit**: $\ln\big(q / (1 - q)\big)$, which stretches a number between 0 and 1 over the whole line.
- **Brightness, here**: the logarithm of the light from inside the box minus that of a ring around it. A jump of 0.4 means half as bright again.
- **State**: what a place really is, which we can't see directly.
- **Hidden Markov model**: a model in which a state we can't see changes now and then, and each year gives a noisy hint of it.
- **Cleared pad**: a pad whose pale rock has been taken away. Whether the well below was closed properly, a picture can't say.
:::

The code, our labels and the figures are in GeoBench, in [`reports/ftm-site-map/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-site-map). The pictures contain modified Copernicus Sentinel data, 2018 to 2026.
