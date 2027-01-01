---
title: "17.13 · Ensembles: eight networks and their quarrel"
subtitle: "Follow the methane · draw the plume"
short_title: "17.13 Ensembles"
description: "Train the same network eight times and you get eight masks. Their mean finds smaller leaks than any one of them, and keeps its promise with fewer surprises. It's tempting to read their disagreement as an error bar. For the gas that fails: on large leaks the eight agree to within a few percent, and all of them are 7 % off."
label: "ftm-ensemble"
date: "2027-01-01"
keywords: ["methane", "deep ensembles", "uncertainty", "calibration", "U-Net", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

We train the U-Net of 16.2 eight times, from other starting weights and on other simulated leaks, and ask all eight. The mean of their probabilities finds half of the leaks of 155 kg/h, where the single networks need 167 to 190. Two networks already bring most of that, and the drawing hardly improves. Their disagreement is a good warning: where the eight masks differ most in size, they also tend to be worst. But it isn't an error bar. At 965 kg/h the eight readings of a plume's gas span 2 % of it, and the truth lies between them for 6 % of the leaks. They agree with each other, and all of them trust the same map, which reads 7 % low.

+++

(ftm-ensemble-problem)=
## The problem

A network gives you one mask. Train it again, from another random start, and it gives you another one. Which is right? In [16.4](#ftm-fair) we saw that two trainings can differ a lot when few false finds are allowed.

[17.12](#ftm-neighbours-sure) tried to get many masks out of one model, and its probabilities were far off. Here's the other way to get many: **many models**. If they agree, we believe them. If they quarrel, we're careful. Weather services have worked like that for decades.

But does their quarrel tell us how wrong they are?

### Running example: eight U-Nets over the desert

Three networks are those of [16.2](#ftm-unet), and we trained five more with the same recipe. Each starts from its own random weights and sees its own simulated leaks, in the same eight desert scenes. Then all look at the Syrian desert, which none has seen, with the leaks of this chapter in it.

(ftm-ensemble-idea)=
## The idea

**ELI5: guess the beans.** Ask one person how many beans are in the jar, and the answer is poor. Ask eight and take the mean: it's better, since some guess too high and others too low. But if the jar has a false bottom, all eight are wrong in the same way. They agree nicely, and no mean will save you.

Each network's mistake has two parts. One is its own, from its random start. That part cancels in a mean. The other is shared, from the same data, the same recipe and the same map. It stays.

:::{prf:algorithm} Ask a team
:label: ftm-ensemble-alg

**Input:** $K$ networks from the same recipe, and a picture.

1. Take the mean of their probabilities ([Step 1](#ftm-ensemble-step-1)).
2. Find the lines for the mean anew, on clean ground ([Step 2](#ftm-ensemble-step-2)).
3. Look at their spread, as a warning ([Step 3](#ftm-ensemble-step-3)).
4. Check whether the spread covers the error, before you call it an error bar ([Step 4](#ftm-ensemble-step-4)).
:::

(ftm-ensemble-mean)=
## The mean of eight

(ftm-ensemble-step-1)=
### Step 1: Average the probabilities

:::{important} A deep ensemble

$$
\bar p_i = \frac{1}{K} \sum_{k=1}^{K} p_{ik}
$$ (ftm-ensemble-eq-mean)

$p_{ik}$ is what network $k$ says about pixel $i$.
:::

That's all there is to it [@lakshminarayanan2017]. Most people use five or so. The only cost is training and asking $K$ times.

::::{figure}
:label: fig-ftm-ensemble-members

:::{anywidget} figures/ensemble.mjs
:css: figures/start.css

{
  "figure": "members",
  "alt": "A leak in the desert with the true outline, and either the mean of eight networks, the number of networks that say plume, or one network. At 311 kilograms an hour the eight masks have between 84 and 541 pixels in this frame, and the truth has 295"
}
:::

Press through the numbers 1 to 8. They agree near the source and quarrel about the tail.
::::

At 311 kg/h the eight masks differ by a factor of six in size. All of them find the source. Where the tail ends is a matter of taste. (The smudge at the left edge isn't a leak of ours. It's probably one of the faint clouds of real gas from [16.2](#ftm-unet).)

(ftm-ensemble-step-2)=
### Step 2: What does a team win?

Each team gets its own lines, so that it draws ten false pieces as everyone else. As in [17.9](#ftm-network-masks-step-4), one line finds and the other one, at 90 %, draws.

::::{figure}
:label: fig-ftm-ensemble-teams

:::{anywidget} figures/ensemble.mjs
:css: figures/start.css

{
  "figure": "teams",
  "alt": "A dot for each team of one, two, four or eight networks. Half of the leaks are found from 167 to 190 kilograms an hour on with one network, 158 to 167 with two, 152 to 167 with four, and 155 with all eight. The mean overlap is 0.55 for one and 0.56 for eight"
}
:::

Two networks bring most of the gain.
::::

- **Finding** gets better: 155 kg/h in place of 167 to 190. Two networks already give 158 to 167.
- **Surprises** get rarer. With one network you may draw a lucky or an unlucky one. Two differ less.
- **Drawing** hardly changes. The mean overlap over all sizes is 0.55 for one network and 0.56 for eight.

If you have only *one* line, the team wins more: half of the leaks from 176 kg/h on, against 183 to 236. Recall from [17.9](#ftm-network-masks) that one strict line sits far out at the end of a network's scale. A single network shouts 99.9 % at some odd piece of ground. It's rare that all eight shout at the same one. So the mean pulls false pieces down, and the line may sink.

(ftm-ensemble-quarrel)=
## What is the quarrel worth?

(ftm-ensemble-step-3)=
### Step 3: Is the mean more honest?

::::{figure}
:label: fig-ftm-ensemble-trust

:::{anywidget} figures/ensemble.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "Share of pixels with our gas against what is said, for one network and for the mean of eight. Where one network says 55 percent it is 31, and where the mean says 55 it is 33. Both lie far below the diagonal"
}
:::

The mean is hardly more honest. It's still far too sure.
::::

Hardly. Where one network says 75 %, 38 % of the pixels have our gas. Where the mean of eight says 75 %, it's 42 %. The mean can't be surer than the surest of the eight, and one that doubts pulls it down. But all eight learned to shout in the same school. You still need the cooling of [17.9](#ftm-network-masks-step-1).

For this we left out the places that any of them marks without a leak of ours, since we don't know what's there. If we count these places as wrong, 75 % means 21 % for one and 20 % for the mean. Only at the top, where they say 90 % or more, does the mean stay the more honest one.

You can also count votes. Where all eight say plume, 88 % of the pixels have our gas. Where seven do, it's 48 %, and with four of them 33 %. **If even one of eight disagrees, be careful.**

And the sizes of the eight masks? We took the spread of the sizes over their mean, leak by leak. It goes with a poor overlap: among leaks of 176, 311, 548 and 965 kg/h the rank correlation is −0.66, −0.53, −0.44 and −0.41. So if the eight differ a lot, expect a poor mask, without knowing the truth. That's the best use of a team that we've found. At the two ends it says less: −0.29 among the few leaks of 100 kg/h that are found, and −0.11 at 3 t/h, where all masks are good.

(ftm-ensemble-step-4)=
### Step 4: Is it an error bar for the gas?

Now each network adds up the gas in its own pieces that touch the plume, and we get eight readings per leak. Does the truth lie between the least and the most?

::::{figure}
:label: fig-ftm-ensemble-gas

:::{anywidget} figures/ensemble.mjs
:css: figures/start.css

{
  "figure": "gas",
  "alt": "The share of leaks whose true gas lies between the eight readings. It is 22 percent at 311 kilograms an hour and 3 to 6 percent from 965 on. What the map reads under the true mask lies between them for 46 percent at 311, 52 at 548, 39 at 965 and 15 at 3,000"
}
:::

The eight agree with each other, and the map reads too little for all of them.
::::

No. For leaks of 311 kg/h it does for 22 % of them, and at 965 kg/h for 6 %. The eight readings of a leak of 965 kg/h span 2 % of its gas. It looks like a wonderful measurement. And it's 7 % off.

Why? Ask what the *true* mask would read from the same map. That's 93 % of the gas at 965 kg/h. Probably the plume has pulled up its own zero a little, as in [17.5](#ftm-morphology-step-2), and a mask can't repair that. The middle one of the eight reads 93 % as well. So the networks are about right about what they can see, and wrong about what nobody showed them.

**A spread tells you how much the models differ. It says nothing about what they have in common.** Climate modellers know it well: forty models that share a cloud scheme aren't forty opinions.

(ftm-ensemble-code)=
## The code

Eight small random networks learn a wave, once from an honest sensor and once from one that reads too low. Half of the axis has data, and there's a gap.

:::{dropdown} A team, a gap, and a sensor that reads low
```python
import numpy as np

rng = np.random.default_rng(0)
truth = lambda x: np.sin(3 * x)
x = np.r_[rng.uniform(-2, 0, 150), rng.uniform(1, 2, 150)]      # no data between 0 and 1


def member(x, y, seed):
    """A small random network: 60 random waves, and weights that fit the data."""
    r = np.random.default_rng(seed)
    w, b = r.normal(0, 3, 60), r.uniform(0, 2 * np.pi, 60)
    f = lambda x: np.cos(np.outer(x, w) + b)
    a = np.linalg.solve(f(x).T @ f(x) + 0.1 * np.eye(60), f(x).T @ y)
    return lambda x: f(x) @ a


for name, offset in {"an honest sensor": 0.0, "a sensor that reads 0.15 low": -0.15}.items():
    y = truth(x) + offset + rng.normal(0, 0.1, x.size)
    team = [member(x, y, seed) for seed in range(8)]
    print(name)
    for where, at in {"with data": np.linspace(-1.8, -0.2, 200), "without": np.linspace(0.3, 0.7, 200)}.items():
        says = np.stack([f(at) for f in team])
        between = (says.min(0) < truth(at)) & (truth(at) < says.max(0))
        print(f"  {where:10s} spread {says.std(0).mean():.3f}   error of the mean {abs(says.mean(0) - truth(at)).mean():.3f}"
              f"   truth between the eight {between.mean():4.0%}")
```
:::

In the gap the eight quarrel, and that's right: the truth lies between them everywhere if the sensor is honest. Where there's data they agree to 0.003. But even with an honest sensor the truth lies between them only 20 % of the time, since all eight learned from the same noisy points. And if the sensor reads low, they agree just as well there, and never include the truth.

(ftm-ensemble-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| mistakes are each network's own | same data, same recipe, same map | firm agreement on a wrong answer | members with other data, other inputs |
| disagreement means danger | a roof that all eight take for gas | a confident false piece | a look at the shape and the place, [chapter 18](#ftm-ch18) |
| eight are affordable | a satellite's whole archive | eight times the bill | two, or one network taught by the eight |
| the spread is an error bar | the map itself is off | bars far too short | add the error of the map, [chapter 19](#ftm-ch19) |

If you remember one thing: **a team is better at finding, and its quarrel is a warning. Its agreement is no proof.**

Next, in [17.14](#ftm-excursion), we ask for a region that we can be sure of as a whole.

(ftm-ensemble-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $K$ | the number of networks | $\mathbb{N}$ | — |
| $p_{ik}$ | what network $k$ says about pixel $i$ | $(0, 1)$ | — |
| $\bar p_i$ | their mean | $(0, 1)$ | — |

:::

:::{dropdown} Words

- **Deep ensemble**: several networks from one recipe and different random starts, whose answers are averaged.
- **Rank correlation**: whether two lists put things in the same order, from −1 to 1.
- **Bias**: an error that all members share.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
