---
title: "16.3 · Simulated or real labels: mixing and domain shift"
subtitle: "Follow the methane · find the gas"
short_title: "16.3 Simulated or real labels"
description: "A network trained in the desert goes to the city. A network that learned from simulated plumes meets real ones, and real plumes come with outlines that somebody had to draw. Three gaps between the book and the world, and what each of them costs."
label: "ftm-labels"
date: "2027-01-01"
keywords: ["methane", "domain shift", "label noise", "simulated data", "transfer", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A network knows the ground you showed it, the plumes you showed it, and what you told it about them. We change each of the three. At ten false finds, a network trained on deserts needs leaks almost twice as large in Buenos Aires as one trained on eight other cities: 355 kg/h against 190 to 220. Trained on sixteen grounds of both kinds, it does well on both, and on fields that it has never seen. Trained on 16 published plumes alone, it's no better than the filter without any training. A strict teacher, who marks only what's easy to see, changes the outline more than the finds. A forgetful one, who leaves out half of the plumes, costs finds. With more or fewer false finds allowed, some of this looks different, and we say where.

+++

(ftm-labels-problem)=
## The problem

In [16.2](#ftm-unet) everything was friendly. The network learned on deserts and was tested on a desert. The plumes were ours, and so were the answers.

The world differs from the book in three ways, and each has a name:

- **The ground is different.** This is *domain shift*.
- **The plumes are different.** Ours are simulated, the real ones aren't.
- **The answers are wrong.** Somebody draws the outline of a real plume, and another person would draw it somewhere else. This is *label noise*.

If you've trained a model for sea surface height on a simulation and then run it on altimeter tracks, you know all three. The model's ocean has the wrong eddies, the wrong noise, and a truth that the real ocean never gives you.

### Running example: Buenos Aires

It's the city of [13.1](#ftm-clusters), 104 km² of clean ground: roofs, roads, trees, water. Nothing in this page learned from it. The training cities are Ho Chi Minh City, Portland, Nagoya, Oakland, Jacksonville, Rochester, Thessaloniki and Detroit.

(ftm-labels-idea)=
## The idea

**ELI5: the driving school.** You learn to drive on an empty car park. That's cheap, safe, and you can practise parking a thousand times. Then you drive downtown. What you learned about the steering wheel still holds. What you learned about *other cars* is that there aren't any.

So practise on the car park, but go downtown a few times before the test. The question is how often, and with which teacher.

:::{prf:algorithm} Find out which gap you have
:label: ftm-labels-alg

**Input:** a detector that learned in one world and has to work in another.

1. Test it on each kind of ground, with the same leaks ([Step 1](#ftm-labels-step-1)).
2. See if its line can travel with it ([Step 2](#ftm-labels-step-2)).
3. Look at the published outlines before you learn from them ([Step 3](#ftm-labels-step-3)).
4. Change the teacher and see what the network learns ([Step 4](#ftm-labels-step-4)).
5. Mix simulated and published plumes ([Step 5](#ftm-labels-step-5)).
:::

(ftm-labels-ground)=
## Another ground

(ftm-labels-step-1)=
### Step 1: Trained here, tested there

We train the network of 16.2 four times, and change only the ground: plain noise with the same covariance as a desert, eight deserts, eight cities, or all sixteen. Then we test each of them in a desert, a city and on fields. Nobody has trained on fields.

::::{figure}
:label: fig-ftm-labels-places

:::{anywidget} figures/labels.mjs
:css: figures/start.css

{
  "figure": "places",
  "alt": "The leak that is found half of the time, by what a network was trained on and where it is tested. In the city the filter needs 581 kilograms an hour, a network trained on noise 1,190, on deserts 355, on cities 190 and on both 228. In the desert and on fields the three networks trained on real ground are close to each other"
}
:::

Every detector gets the line that leaves ten false finds in the ground that it's tested on.
::::

Start in the **city**. The network that grew up in deserts finds half of the leaks of 355 kg/h. The one that grew up in cities, none of which is Buenos Aires, 190, and two more trainings of it 211 and 220. Same plumes, same number of weights. **The right kind of ground is worth a third to a half of the leak.**

That holds at ten false finds. At thirty the gap is gone: 157 for the desert network, 150 to 173 for the city ones. At three it's all luck. So the desert network *sees* the plumes in the city just as well. What it gets wrong is a handful of things on the ground, and it's sure about them.

In the **desert** it's the other way round, but the difference is small: 205 for the desert network and 245 for the city one. Our guess is that a city has hard ground of every kind in it, so a desert holds few surprises for a city network.

**Both** is never far from the best: 194 in the desert, 228 in the city. And look at the **fields**, which none of them knew: 317, 295 and 308. The filter there needs 668.

**Made-up noise** is the worst teacher everywhere, and worse than no network at all. In the city it takes 1,190 kg/h. Don't let a good score on simulated noise fool you.

(ftm-labels-step-2)=
### Step 2: Take the line with you

In Step 1 we helped. We gave each network a new line for each ground. On a new scene you can't do that so easily, since somebody has to go through the finds and say which ones are false. So people write "we call it a plume above 50 %", and use that everywhere.

::::{figure}
:label: fig-ftm-labels-carried

:::{anywidget} figures/labels.mjs
:css: figures/start.css

{
  "figure": "carried",
  "alt": "The number of false finds against the line, for four networks. In the city with the line at 50 percent they leave between 10 and 22, in the desert between 21 and 57, and on fields between 6 and 8"
}
:::

Move the line, and change the ground.
::::

Put the line at 50 %. The desert network leaves 30 false finds in the desert, 22 in the city and 8 on the fields. The city network 21, 10 and 6. The scenes don't have the same size, but that explains only part of it.

Or ask the other way round. For ten false finds in the city, the city network needs its line at 27 %, and the desert network at 99 %. The line doesn't even carry over from one training to the next: the other two city networks need theirs at 23 % and 4 %. **The network travels better than its line.** The filter has the same problem, by the way: 2.6 noises leave 11 false finds in the desert and about 21 in the city.

So on new ground, set the line again. You don't need to know any plumes for that. You only need some ground where you're fairly sure that nothing leaks.

(ftm-labels-teacher)=
## Another teacher

(ftm-labels-step-3)=
### Step 3: The published outlines

Planet publishes Carbon Mapper's outlines with its scenes. We took four scenes with plumes: one in Pakistan, one in Siberia and two off Brazil. An outline is a yes or no for each pixel, just what our loss wants.

But where does a plume stop? It gets fainter and fainter, and there's no edge. So we walked away from the outline, one pixel at a time, and averaged the filter's map along the way:

::::{figure}
:label: fig-ftm-labels-rim

:::{anywidget} figures/labels.mjs
:css: figures/start.css

{
  "figure": "rim",
  "alt": "The mean of the filter's map against the distance from the published outline. Three pixels inside, it is between 2 and 4 noises, and at the edge between 0.4 and 1.6. In Siberia it falls to zero within three pixels outside. In Pakistan it is still 1.2 noises just outside and fades over ten pixels. Off Brazil it is in between"
}
:::

Clean ground is at zero.
::::

**Siberia** has a generous outline: just inside it the map reads only 0.4 noises, and three pixels outside there's nothing left. In **Pakistan** the map still reads 1.2 noises just outside the line, and the gas fades over ten pixels. Off **Brazil** it also seems to go on. In the ten pixels around the outlines lie 1 % of all the signal in Siberia, 6 % in Pakistan, and 20 to 23 % in the two scenes off Brazil. (Be careful with Brazil. In one of its two scenes the map doesn't fade with the distance, so that may be an uneven sea and not a tail.)

It's nobody's mistake. An outline is drawn for a purpose, mostly to add up the gas, and there you'd rather leave out a faint pixel than take in a wrong one. But our loss doesn't know that. It tells the network: *this pixel, with 1.2 noises of gas next to a plume, is not plume.* And in Siberia it tells it the opposite.

(ftm-labels-step-4)=
### Step 4: Give the network a bad teacher

With simulated plumes we can play the bad teacher ourselves, because we know the truth. We train three times on the same plumes in the same cities:

- **generous**: a pixel is plume if it has more gas than a fifth of a noise. That's 16.2.
- **strict**: only if it has more than a whole noise. That's someone who marks what they can see.
- **forgetful**: generous, but half of the plumes aren't marked at all.

And once more on the published plumes alone, and once on half of each.

::::{figure}
:label: fig-ftm-labels-masks

:::{anywidget} figures/labels.mjs
:css: figures/start.css

{
  "figure": "masks",
  "alt": "One leak as five networks mark it. The generous one marks a wide plume, the strict one a narrow one, and the one that learned from published plumes only a part near the source"
}
:::

One leak of 1,000 kg/h in Buenos Aires, as five networks see it. All five get the same filter's map.
::::

The network does what it's told. Here are all 24 leaks of 1,000 kg/h, with the line at 50 %. A pixel counts as plume by the generous rule:

| Teacher | Pixels of plume it marks, of 5,456 | Others that it marks | Share of our gas in its mask |
|---|---|---|---|
| generous | 4,332 | 1,684 | 92 % |
| strict | 2,169 | 289 | 73 % |
| forgetful | 3,434 | 1,187 | 85 % |
| published only | 1,602 | 1,612 | 49 % |
| half and half | 3,796 | 1,611 | 88 % |

The strict one isn't wrong. It draws tight outlines, as it was taught, and misses a quarter of the gas. If you add up the gas inside the outline, you get that as an error in the leak. So **before you compare two detectors by the overlap of their masks, ask how each of them was told to draw.**

(ftm-labels-step-5)=
### Step 5: Mix

The loss of a mixture is roughly a weighted sum:

$$
w\, \mathcal{L}_{\text{sim}} + (1 - w)\, \mathcal{L}_{\text{pub}}
$$ (ftm-labels-eq-mix)

$w$ is the share of tiles with simulated plumes. We try 1, 0.9, 0.5 and 0. Half of the tiles from the published scenes are cut around a plume, and half at random. The test leaks have the shapes of the seven Syrian plumes, which no network has seen.

::::{figure}
:label: fig-ftm-labels-mixtures

:::{anywidget} figures/labels.mjs
:css: figures/start.css

{
  "figure": "mixtures",
  "alt": "The leak that is found half of the time in the city. With published shapes and ten false finds the filter needs 1,187 kilograms an hour, simulated plumes alone 353, one published in ten 489, half and half 402, published alone 1,142, strict masks 402, and half of the plumes unlabelled 511"
}
:::

Test them first on leaks with published shapes, then on ragged ones. Ten false finds.
::::

**Simulated plumes alone** find half at 353 kg/h with published shapes, although the network has never seen a published plume. Two more trainings of it give 363 and 337.

**Published plumes alone** need 1,142. That's no better than the filter, with 1,187. But be careful with the reason. There are only 16 plumes, in four scenes, and none of these scenes is a city. So this network has too few plumes *and* the wrong ground, and we can't say from this which of the two hurts more.

**Mixing** doesn't help here at ten false finds: 489 with one published tile in ten, and 402 with half and half. With thirty it makes no difference that we could trust, 263 and 295 against 261 to 292. With three the mixtures are ahead, 581 and 554 against 700 to 1,445. That may be real or luck. We trained each mixture only once, and at three false finds the three trainings without a mixture are far apart already.

**The teachers**, each trained once. This is where you see how much the answer depends on the promise:

| Published shapes, kg/h | 3 false finds | 10 | 30 |
|---|---|---|---|
| generous, three trainings | 700 to 1,445 | 337 to 363 | 261 to 292 |
| strict | 656 | 402 | 382 |
| forgetful | 538 | 511 | 344 |

At ten, the forgetful teacher costs the most: 511, and 349 with ragged leaks, where the generous ones have 190 to 220. The strict one costs little there. At thirty it's the strict one that falls behind with these wide, patchy shapes. And at three the bad teachers look *better* than the good one. We think that's because they made the network less sure of everything, also of its worst mistakes, but we haven't tested it.

So there's no such thing as "the cost of bad labels". There's a cost at the number of false finds that you can live with.

(ftm-labels-code)=
## The code

The block shows the first and the last gap with a detector of four weights, so that it runs in a second. The "desert" has a few roofs, the "city" has many.

:::{dropdown} Trained here, tested there
```python
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit

rng, S = np.random.default_rng(0), 300


def scene(roofs, plumes=30):
    """The filter's score and the strangeness of a made-up ground with plumes in it, and the truth."""
    gas, odd = np.zeros((2, S, S))
    for r, c in rng.integers(5, S - 25, (plumes, 2)):
        gas[r - 3 : r + 4, c : c + 20] = 2.5
    for r, c in rng.integers(0, S - 4, (roofs, 2)):
        odd[r : r + 4, c : c + 4] = rng.normal(0, 4)           # a roof looks like gas, or the opposite
    score = gas + odd + rng.normal(size=(S, S))
    strange = np.abs(odd) + rng.normal(0, 0.3, (S, S))
    return np.stack([gaussian_filter(score, 1), strange, strange**2, np.ones((S, S))]), gas > 0


def learn(x, y, label_loss=0.0):
    """Logistic regression by Newton's steps. Some of the plumes' pixels lose their label."""
    X, y = x.reshape(4, -1).T, (y & (rng.random(y.shape) >= label_loss)).ravel()
    w = np.zeros(4)
    for _ in range(25):
        p = expit(X @ w)
        w += np.linalg.solve((X.T * (p * (1 - p))) @ X + 1e-3 * np.eye(4), X.T @ (y - p) - 1e-3 * w)
    return w


kinds = {"desert": 5, "city": 700}
train, test = ({k: scene(v) for k, v in kinds.items()} for _ in range(2))
both = tuple(np.concatenate([train[k][i] for k in kinds], axis=-1) for i in (0, 1))
models = {"desert": learn(*train["desert"]), "city": learn(*train["city"]), "both": learn(*both),
          "city, half the labels lost": learn(*train["city"], 0.5)}
x, y = test["city"]
print("tested in the city            false above 50 %   found at 1 false pixel in 1,000")
for name, w in models.items():
    p = expit(np.tensordot(w, x, 1))
    line = np.quantile(p[~y], 0.999)
    print(f"  {name:28s} {np.mean(p[~y] > 0.5):10.2%} {np.mean(p[y] > line):24.0%}")
```
:::

It prints this:

```text
tested in the city            false above 50 %   found at 1 false pixel in 1,000
  desert                            2.55%                      22%
  city                              0.48%                      28%
  both                              0.81%                      29%
  city, half the labels lost        0.05%                      26%
```

The first column is the trap. Judged by it, the forgetful teacher looks like the best one. It has the fewest false alarms because it has learned to say "no plume".

(ftm-labels-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one test city stands for all | another city has other roofs | our numbers don't carry over | test on several, leave one out at a time |
| ten false finds can be counted | nobody knows which finds are false | you can't set the line | the upside-down map of [16.2](#ftm-unet-turned) |
| four scenes with plumes are enough | always too few | one scene decides | more scenes, and weigh the scenes, not the pixels |
| published plumes have all shapes | faint ones were never found | the network learns to ignore faint ones | simulated faint ones beside them |

If you remember one thing: **when a network fails, ask which gap it is: the ground, the plumes, or the teacher. More data of the wrong kind closes none of them.**

Next, in [16.4](#ftm-fair), the filter and the network meet on equal terms.

(ftm-labels-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathcal{L}$ | the loss of a batch, from [16.2](#ftm-unet-step-3) | $\mathbb{R}$ | — |
| $\mathcal{L}_{\text{sim}}$, $\mathcal{L}_{\text{pub}}$ | its average over tiles with simulated and with published plumes | $\mathbb{R}$ | — |
| $w$ | the share of simulated tiles | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Domain shift**: the test data come from another world than the training data.
- **Label noise**: the answers that you learn from are wrong, sometimes or always in the same way.
- **Simulated label**: the answer for a plume that we put in ourselves.
- **Published outline**: the edge of a real plume, as somebody decided it.
:::

The plan for a full training set is in [the methane campaign](https://jejjohnson.github.io/geoknowledge/campaign-methane-training/) on geoknowledge. STARCOP is an open set of real plumes, whose authors refined the outlines by hand and made the tails longer [@ruzicka2023].

The fits and the drawing code are in GeoBench, in [`reports/ftm-learned-detectors/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-learned-detectors). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their outlines are by Carbon Mapper and come with Planet's scenes.
