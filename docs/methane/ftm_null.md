---
title: "18.4 · The scene null"
subtitle: "Follow the methane · is it real?"
short_title: "18.4 The scene null"
description: "Is a misfit of 0.6 good? Put copies of the candidate's outline all over the scene, where there's no gas, and count how many do as well. That's a p-value. We check if it's honest, and it isn't: 5 % turns out to be 33 to 60 %. Then we repair it."
label: "ftm-null"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "permutation test", "p-value", "selection bias", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

To find out if a score is good, you need to know what nothing scores. We place 100 copies of a candidate's outline in the same scene, away from all gas, and test them in the same way. The share that does as well is a p-value. It keeps nearly every leak that the filter found: 93 to 96 % have a p of at most 0.05. But so do 33 % of the false finds in the fields, 37 % in the city and 60 % in the desert, where 5 % were promised. The reason is the filter. It *chose* these places because they look like methane, and the copies lie in places that nobody chose. If we compare with places that the filter **nearly** chose, it's 0 to 13 %, and we keep 56 to 80 % of the leaks.

+++

(ftm-null-problem)=
## The problem

The test of [18.3](#ftm-ratio) gives a number between 0 and 1. Plume A has 0.41. Is that good? The line that people use is 0.3, and it was made for another instrument.

You have the same question if somebody finds a trend of 0.02 °C a year in a short SST record. You don't look up a table. You ask how often a record *without* any trend shows one like that, with this noise and this length. So you shuffle years or make surrogates, and count.

**How often does a piece of this scene without any gas look as much like methane as the candidate?**

### Running example: seven candidates

From the desert we take plume A, plume C, the larger of the two faint clouds of [16.2](#ftm-unet), and crushed stone. From the city there's dark water and a bright roof, and from the fields the solar park.

(ftm-null-idea)=
## The idea

**ELI5: the rabbit in the clouds.** You see a cloud that looks like a rabbit. Is it special? Look at the next 100 clouds. If one of them looks like a rabbit too, your cloud is rare. If 30 do, you've only learned that clouds look like rabbits.

:::{important} A p-value from the scene

$$
\hat{p} = \frac{1 + \#\{ s : D_s \le D \}}{1 + S}
$$ (ftm-null-eq-p)

$D$ is the misfit of the candidate, and $D_1, \dots, D_S$ are those of $S$ copies of its outline in places without gas.
:::

Why the extra ones? The candidate itself is one way that the outline can lie in the scene, so it counts too. Without them you could get $\hat{p} = 0$, and nothing is impossible just because 100 tries didn't show it [@phipson2010].

:::{prf:algorithm} The scene null
:label: ftm-null-alg

**Input:** one candidate, and the outlines of all the others.

1. Turn the outline by a random angle.
2. Move it to a random place where it touches no candidate.
3. Choose seeds and a pool there, make pairs, divide, and fit, just like for the candidate.
4. Repeat $S$ times, and count.
:::

`null_masks` in `plumax.vetting` makes the copies. `null_pvalue` counts them, and returns the plain share without the ones, so add them yourself.

::::{figure}
:label: fig-ftm-null-copies

:::{anywidget} figures/null.mjs
:css: figures/start.css

{
  "figure": "copies",
  "alt": "Above, 300 copies of an outline over its scene. Below, how their misfits are spread, and the misfit of the candidate. For plume A, 0.41, no copy does as well. For plume C, 0.94, 15 percent do. For crushed stone 32 percent"
}
:::

Purple dots are copies that do as well as the candidate.
::::

For plume A none of 300 copies comes near: $\hat{p} = 0.003$, the smallest that 300 copies can give. Its 0.41 is far from EMIT's line, and for this scene it's excellent.

Dark water has 27 %, crushed stone 32 %, the solar park 23 %. Gone. But plume C is at 15 %, and it's a published plume. It's small, 174 kg/h, and this test can't tell it from the ground.

And the bright roof? It has 0.36 and $\hat{p} = 0.003$. It's as good as plume A. We don't know of any gas on that roof. Keep it in mind. The larger cloud gets 0.003 as well, with a misfit of 0.63.

(ftm-null-honest)=
## Is it honest?

A p-value makes a promise: among candidates with no gas, 5 % have $\hat{p} \le 0.05$. That's easy to check, because we have 90 false finds from three scenes.

::::{figure}
:label: fig-ftm-null-honest

:::{anywidget} figures/null.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "The share of false finds with a p-value below x. An honest p-value lies on the diagonal. Copies in random places give 37 percent at 0.05 in the city, 33 in the fields and 60 in the desert. Places that the filter nearly chose give 13, 0 and 7 percent"
}
:::

The dashed line is the promise. Look at the blue line near 0.05.
::::

It breaks the promise badly. 37 % of the false finds in the city are "significant", 33 % in the fields, and **60 %** in the desert.

What went wrong? The copies are in *random* places. The candidates aren't. The filter went over nearly 200,000 pixels in the desert and gave us the few that look most like methane. Then we ask if they look like methane, in the same light, and of course they do a bit. It's the lucky pixels of [18.2](#ftm-seeds) again, one floor up.

If you've ever found the "most significant" grid point on a map of correlations, and then tested that one point, you've made the same mistake.

### Compare with places that were nearly chosen

So we need copies that went through the same choice. Here's a cheap way. Lower the filter's line by a fifth, to 80 %. New places appear that **nearly** made it: 86 in the desert, 35 in the city and 56 in the fields. They were chosen for the same reason, and most of them have no gas. Test them, and count again.

That's the orange line. Now 7 % of the false finds pass in the desert, 13 % in the city and 0 % in the fields. With 30 false finds per scene, one more or less is 3 %, so 7 is as good as 5. In the city 13 is probably still too many. The repair is good there, not perfect.

:::{warning} What we had to know
The nearly chosen places come from the scene as it was before we put leaks in, and we left out places near published plumes. In a new scene you don't know where the gas is. Real gas among the nearly chosen makes the test stricter than it should be, so you'd lose leaks, and you wouldn't get more false alarms.
:::

(ftm-null-price)=
## What does honesty cost?

::::{figure}
:label: fig-ftm-null-passes

:::{anywidget} figures/null.mjs
:css: figures/start.css

{
  "figure": "passes",
  "alt": "The share of candidates with a p-value of at most 5 percent, in the city. Leaks of 1,190 kilograms an hour pass with 98 and 92 percent, of 639 with 93 and 81, of 186 with 71 and 43. False finds 37 and 13"
}
:::

Blue: against random places. Orange: against places that the filter nearly chose.
::::

Strong leaks notice it least. Of 1,190 kg/h, 93 % still pass in the desert, 92 % in the city and 74 % in the fields. Weak ones pay more. At 344 kg/h it was 99, 88 and 81 %, and now it's 65, 60 and 12 %.

Is that bad? Those weak leaks "passed" a test that a third to more than half of the false finds pass too. So passing meant little.

How does it compare with the fixed line at 0.3? In one scene, the p-value is only another line on the same misfit. Here 5 % means a misfit of 0.55 to 0.59. So in the desert it keeps 71 % of the finds of leaks, and the line at 0.3 keeps 39 %, but the line at 0.3 also lets fewer false ones through. You can't have both. What you gain is that you *know* what you ordered: **the scene tells you what a line costs.**

The bright roof, by the way, still passes. Its $\hat{p}$ is 0.028, the smallest that 35 places can give. That can be plain luck, since one in 20 may pass. Or something on it absorbs a bit like methane, or there's gas. And the larger cloud goes from 0.003 to 0.08, so it just misses. From one picture you can't know. You look again on another day.

(ftm-null-how-many)=
## How many copies?

::::{figure}
:label: fig-ftm-null-fewer

:::{anywidget} figures/null.mjs
:css: figures/start.css

{
  "figure": "fewer",
  "alt": "How many clear candidates still pass 5 percent with fewer copies. With 10 none, since the smallest possible p is 0.091. With 20 nearly all, with 50 and 100 all"
}
:::

The smallest possible p-value is 1 over the copies plus one.
::::

With 10 copies nobody can pass, because the best possible p is 0.091. With 20 it just works. 100 is comfortable for a level of 5 %. If you test 100 candidates and want to be sure about each one, you need a much smaller level, and thousands of copies.

(ftm-null-code)=
## The code

It's the whole argument in 30 lines. There's no gas at all in this block. We choose the strongest places and test them twice.

:::{dropdown} An honest p-value, and one that isn't
```python
import numpy as np

rng = np.random.default_rng(0)


def p_value(score, null):
    """The share that does as well or better, with the candidate itself counted."""
    return (1 + np.sum(null >= score)) / (1 + null.size)


random_, chosen_ = [], []
for _ in range(300):                                     # scenes without any gas
    light = rng.normal(size=4000)                        # what filter and test share
    filter_ = light + 0.5 * rng.normal(size=4000)        # the map that chooses
    test = light + 1.0 * rng.normal(size=4000)           # the score, higher is better here
    line = np.sort(filter_)[-10]
    found = filter_ >= line                              # ten candidates
    nearly = (filter_ >= 0.8 * line) & ~found
    others = test[rng.choice(np.flatnonzero(~found), 100, replace=False)]
    random_ += [p_value(s, others) for s in test[found]]
    chosen_ += [p_value(s, test[nearly]) for s in test[found]]

print(f"p of at most 0.05, should be 5 %: random places {100 * np.mean(np.array(random_) <= 0.05):.0f} %, "
      f"nearly chosen {100 * np.mean(np.array(chosen_) <= 0.05):.0f} %")
print("the smallest p from 20 copies:", round(p_value(9.0, rng.normal(size=20)), 3))
```
:::

It also shows that "nearly chosen" isn't perfect. Places that nearly made it are a little less lucky than those that did, so a few too many still pass.

(ftm-null-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| ground is ground | half sea, half city | copies on water, a candidate on a roof | compare with places on the same kind of ground |
| places nearly chosen have no gas | an oil field full of leaks | real leaks get large p-values | mask the known sources, or borrow a calm scene |
| there are enough of them | small scenes, a high line | p-values in large steps | lower the line a bit more |
| one test | 100 candidates | five false alarms at 5 % | a smaller level, more copies |
| a small p means methane | a material that always looks like it | maybe the bright roof | another day, another instrument |

If you remember one thing: **compare the winner with the runners-up.** Everybody else didn't even enter the race.

Next, in [18.5](#ftm-shape), we forget the light and look at the outline.

(ftm-null-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $D$ | the misfit of the candidate, [18.3](#ftm-ratio) | $\mathbb{R}_{\ge 0}$ | — |
| $D_s$ | the misfit of copy $s$ | $\mathbb{R}_{\ge 0}$ | — |
| $S$ | the number of copies | $\mathbb{N}$ | — |
| $\hat{p}$ | the p-value from the scene | $(0, 1]$ | — |

:::

:::{dropdown} Words

- **Null**: what the score looks like if there's nothing to find.
- **p-value**: how often nothing does at least as well. It's *not* the chance that the candidate is false.
- **Honest**: among candidates without gas, 5 % get a p-value of 0.05 or less. Statisticians say *calibrated*.
- **Selection bias**: you test what you chose because it looked good.
:::

Copies of a mask as a null are part of EMIT's vetting [@xiang2024; @ruzicka2026]. An older notebook shows them on [a small simulated scene](../notebooks/vetting/01_vetting_one_scene.ipynb). The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes are by Carbon Mapper and come with Planet's scenes.
