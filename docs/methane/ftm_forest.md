---
title: "18.8 · A false-plume classifier"
subtitle: "Follow the methane · is it real?"
short_title: "18.8 False-plume classifier"
description: "Size, strength, shape, ground: each tells a little about a candidate. A random forest weighs them all. We train one on 3,206 finds of our own leaks and 478 false finds in 16 scenes, and test it where it has never been."
label: "ftm-forest"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "random forest", "feature importance", "logistic regression", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

We measure 21 numbers of each candidate, and let a random forest learn which mixtures of them mean gas. It learns from leaks that we put into 16 scenes, and is tested in seven others. In the city it ranks a leak above a false find in 94 % of the pairs, and the number of pixels alone does it in 74 %. That's good. But one number does most of the work: how *unusual* the ground is. A plain straight line does nearly as well over the seven scenes, 91 % against 93 % on average. And in Pakistan the forest gets only 62 % for the published plumes, which is no better than counting pixels.

+++

(ftm-forest-problem)=
## The problem

We have a drawer full of weak clues by now. The candidate is large, or strong, or long, or it sits on a dark roof. None of them decides alone. An analyst looks at all of them at once and says "I don't like this one", often without being able to say why.

It's how people sort eddies from noise in sea level maps too: amplitude, radius, lifetime, all a bit. You can write rules by hand, with a limit for each number. Or you let a machine find the rules from examples.

**Can a classifier that learned from leaks we made tell real plumes from false finds, in a scene it has never seen?**

### Running example: 16 scenes to learn from, 7 to test

The scenes to learn from are the ones without published plumes: eight deserts and eight cities. We draw a low line, 2 noises, so that there are many candidates. In each scene we put leaks at 48 places, one after the other in four sizes, from 186 to 1,190 kg/h. A leak can break into several pieces, and each piece is a find. That gives **3,206 finds of leaks** and **478 false finds**.

The seven test scenes are the desert, the city and the fields of [18.1](#ftm-fools), and four more. We put leaks into all seven, and five of them also have published plumes. The forest sees them once, at the end.

(ftm-forest-idea)=
## The idea

**ELI5: twenty questions, asked by 400 people.** One person plays twenty questions with a candidate. "More than 12 pixels? Yes. On dark ground? No." After a few questions they shout "plume!" One person is easily wrong. So you ask 400 people. Each has seen a different part of the examples, and each may only use a few of the questions. Then you count hands.

:::{important} A forest

$$
\hat{p}(\mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T} p_t(\mathbf{x})
$$ (ftm-forest-eq-vote)

$\mathbf{x}$ are the numbers of a candidate, $p_t$ is the share of gas among the examples that end up in the same leaf of tree $t$, and $T$ is 400.
:::

It's Breiman's random forest [@breiman2001], from scikit-learn. We ask for at least five examples in each leaf, and weigh the two groups so that they count the same.

(ftm-forest-numbers)=
## Twenty-one numbers

Some come from `PlumeQNDFeatures` in `plumax.geo`. It's a port of what MethaneSAT's detector uses against false plumes [@perezcarrasco2026]. Its main idea: take the readings inside the mask, and describe how their distribution differs from a bell curve, with the coefficients of a polynomial. It does the same with the brightness of the ground.

The rest is simple:

- **size and strength**: pixels, the strongest pixel, the mean,
- **shape**: stretch and width from [18.5](#ftm-shape), and how filled the outline is,
- **ground**: how bright it is, if it's brighter than the ring around it, and how **strange** it is. That's the distance of the pixel's light from the average light, in units of the scene's covariance, as in [16.2](#ftm-unet).

Two warnings about the operator. Its defaults are made for plumes of thousands of pixels: it counts clumps of 50 pixels, and most of ours have 5 to 50 in total. So we set smaller numbers. And its *contrast* divides by the mean of the background. Our map has a background of zero, so we left that one out.

(ftm-forest-test)=
## The test

::::{figure}
:label: fig-ftm-forest-against

:::{anywidget} figures/forest.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "How well six scores rank plumes above false finds in seven scenes. In the city the forest reaches 94 percent, the forest with eight plain numbers 95, a straight line 95, pixels alone 74, the strongest pixel 60 and ordinary ground 86"
}
:::

Go through the scenes, then switch to the second row of buttons.
::::

Start in the city, which is Buenos Aires. The forest ranks a leak above a false find in 94 % of the pairs. If one false find in ten may pass, it keeps 72 % of the leaks, and a rule on pixels keeps 38 %. So yes, it learned something, and it works in a place it has never seen.

Now look at the other rows.

- **Eight numbers are enough.** Without the polynomials and the clumps, the forest does as well: 95 %, and 93 % on average over the seven scenes, as with all numbers.
- **A straight line is nearly enough.** Logistic regression on the same 21 numbers gets 95 % here, 96 % in the desert and 96 % in the fields. The forest gets 94, 95 and 95 %, and three more forests with other random numbers don't change that by a point. The line is also better in Pakistan. But the forest is clearly better in both scenes off Brazil, 94 % against 73 % in the second. On average it's 93 % against 91 % for our leaks, and 77 % against 75 % for published plumes.

If you've done machine learning for a while you won't be surprised. With a few good numbers and a few hundred rare examples, the model often matters less than the numbers.

(ftm-forest-matters)=
## What does it look at?

Shuffle one number among all test candidates, so that it means nothing, and see how much worse the forest gets:

::::{figure}
:label: fig-ftm-forest-matters

:::{anywidget} figures/forest.mjs
:css: figures/start.css

{
  "figure": "matters",
  "alt": "The loss of each number when it's shuffled. How strange the ground is loses 13 percentage points, stretch one, and all the others less than one"
}
:::

Ten of the 21 numbers, the most important one on top.
::::

One number carries it. Shuffle the strangeness, and the forest loses 13 points. Shuffle the stretch, and it loses one. All others lose less. That doesn't make the others useless, because pixels, width and stretch can stand in for each other. We also didn't train a forest without the strangeness, so we can't say how far the others would get alone. But **the forest as it is leans on one number: is the ground unusual?**

That makes sense for false finds. They *are* unusual ground, as the gallery of [18.1](#ftm-fools) showed. And our leaks? We put them in random places, so most lie on ordinary ground. Real leaks don't choose their places at random. They sit on well pads, tanks and landfills.

So the forest learned a true thing about false finds, and maybe a wrong thing about leaks: that they avoid unusual ground. In our test scenes it's half true. The pieces of published plumes lie on stranger ground than our leaks in Syria and in the first scene off Brazil, and on about the same in the three others.

(ftm-forest-real)=
## Real plumes

::::{figure}
:label: fig-ftm-forest-sample

:::{anywidget} figures/forest.mjs
:css: figures/start.css

{
  "figure": "sample",
  "alt": "Every test candidate by its size and the share of trees that say gas. In the city leaks are mostly above 75 percent and most false finds below 40, though a few reach 90. In Pakistan both are mixed"
}
:::

Each dot is a candidate. Compare the city with Pakistan.
::::

In Siberia it works as well for published plumes as for our leaks: 98 % in rank. In Syria it's 81 %, and 95 % for our leaks. In Pakistan it's 62 %, and in the second scene off Brazil 53 %, though there are only eight false finds there, so don't lean on that one. The leaks that we put into Pakistan do badly too, 74 %. So it isn't only about real plumes.

What's wrong in Pakistan? The false finds there lie on quite ordinary ground, and there are 89 of them. So the forest's best question has no answer. Some of the 89 may also be gas that nobody published.

(ftm-forest-honest)=
## Four ways to ask the same forest

::::{figure}
:label: fig-ftm-forest-optimism

:::{anywidget} figures/forest.mjs
:css: figures/start.css

{
  "figure": "optimism",
  "alt": "The chance to rank right: 99.8 percent on the candidates that it learned from, 97 percent out of bag, 96 percent in a scene that was left out, and 93 percent on average in the seven new scenes"
}
:::

Blue bars are from scenes that the forest learned from.
::::

If you ask the forest about its own examples, it gets 99.8 %. That number means nothing. The usual repair is to ask each tree only about examples that it didn't draw, and that gives 97 %. It's still flattering, because the *other* candidates of the same scene were in the training. Leave out whole scenes and it's 96 % on average, and 89 % in the worst one. In the seven new scenes it's 93 %, and 74 % in the worst. And for published plumes it's anything between 53 and 98 %.

All five numbers are "the accuracy of the classifier". **When somebody gives you one, ask who was left out.**

(ftm-forest-code)=
## The code

The block trains a forest on made-up candidates whose leaks never sit on strange ground, and then tests it on leaks that do.

:::{dropdown} A forest that learns the wrong lesson
```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)


def candidates(n, strange_leaks):
    """(pixels, strongest pixel, strangeness) of n leaks and n false finds."""
    leak = np.c_[rng.lognormal(3.0, 0.7, n), rng.normal(5.0, 1.5, n),
                 rng.normal(1.0 if strange_leaks else 0.0, 0.5, n)]
    false = np.c_[rng.lognormal(2.3, 0.6, n), rng.normal(4.0, 1.5, n), rng.normal(1.0, 0.5, n)]
    return np.r_[leak, false], np.r_[np.ones(n), np.zeros(n)]


x, y = candidates(1000, strange_leaks=False)              # leaks in random places
trees = RandomForestClassifier(300, min_samples_leaf=5, oob_score=True, random_state=0).fit(x, y)
rank = lambda x, y: roc_auc_score(y, trees.predict_proba(x)[:, 1])
print(f"its own examples   {rank(x, y):.2f}")
print(f"out of bag         {roc_auc_score(y, trees.oob_decision_function_[:, 1]):.2f}")
print(f"new, same kind     {rank(*candidates(1000, False)):.2f}")
x2, y2 = candidates(1000, strange_leaks=True)             # leaks on well pads
print(f"leaks on well pads {rank(x2, y2):.2f}, "
      f"with pixels alone {roc_auc_score(y2, x2[:, 0]):.2f}")
```
:::

(ftm-forest-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| leaks sit anywhere | they sit on pads, tanks and landfills | real plumes on unusual ground are called false | put the training leaks where wells are |
| false finds are labelled right | nobody checked them | the forest learns that faint gas is false | look at the "false" finds that it's sure about |
| a new scene is like the old ones | snow, rice fields, sea | 74 % where you expected 96 % | leave out whole regions in your test |
| importance is influence | two numbers say the same | both look useless | shuffle them together |
| 400 trees beat one line | few examples, good numbers | little difference | use the line: you can read it |

If you remember one thing: **a classifier learns how you made your examples.** Ours learned where we put the leaks.

Next, in [18.9](#ftm-decide), we go back to the absorption test and ask how to turn a score into a yes or no.

(ftm-forest-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | the numbers of a candidate | $\mathbb{R}^{21}$ | mixed |
| $p_t(\mathbf{x})$ | what tree $t$ says | $[0, 1]$ | — |
| $T$ | the number of trees | $\mathbb{N}$ | — |
| $\hat{p}(\mathbf{x})$ | what the forest says | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Feature**: one number that describes a candidate.
- **Chance to rank right**: how often a plume scores higher in a random pair of a plume and a false find. Also called AUC.
- **Out of bag**: each tree draws its own examples. The ones it didn't draw can test it.
- **Strange ground**: light that lies far from the scene's average, in units of the covariance.
:::

`PlumeQNDFeatures` is in `plumax.geo`. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes are by Carbon Mapper and come with Planet's scenes.
