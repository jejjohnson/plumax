---
title: "18.9 · The decision"
subtitle: "Follow the methane · is it real?"
short_title: "18.9 The decision"
description: "A fixed cut, a p-value, or a likelihood ratio? We put three rules to 533 finds of our own leaks and 90 false ones. The textbook's best test loses clearly in two of three scenes. A few odd places are enough for that."
label: "ftm-decide"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "likelihood ratio", "threshold", "generalized least squares", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

At some point somebody has to say yes or no. We compare three ways in a desert, a city and fields. A fixed cut at 0.3 lets no false find through and keeps 39, 41 and 22 % of the leaks. A p-value against random places keeps 93 to 96 %, and lets 33 to 60 % of the false finds through. A famous theorem speaks for the likelihood ratio. But if one false find in ten may pass, it keeps 19 % of the leaks in the city, and the simple misfit 77 %. A few false finds are neither gas nor noise, and the theorem isn't about them. If you divide the two misfits where theory subtracts them, you get 78 %.

+++

(ftm-decide-problem)=
## The problem

We have scores now: a misfit $D$ from [18.3](#ftm-ratio), a p-value from [18.4](#ftm-null). But an operator who gets an e-mail about a leak doesn't want a score. They want to know if they should send a truck.

It's what you do when you turn a chlorophyll map into a bloom warning. The map is the easy part. Where you draw the line decides how many beaches close for nothing, and how many stay open when they shouldn't.

**Which rule keeps the most real leaks for the false alarms that you can bear?**

### Running example: every candidate of three scenes

The desert, the city and the fields, each with our ragged leaks of 186 to 1,190 kg/h. That makes 533 finds of leaks, and 30 false finds in each scene. We judge all of them with each rule.

(ftm-decide-rules)=
## Three rules

**ELI5: is this coin fake?** You can weigh it, and throw it out if it's under 7 grams, always. That's the **cut**. You can weigh 100 good coins and ask how rare your weight is among them. That's the **p-value**. Or you ask two questions: how well does the weight fit a good coin, and how well does it fit a fake one? You compare the answers. That's the **likelihood ratio**.

The first two need one story, "nothing is there". The third one needs two stories. You give up some freedom. And if both stories are right and fully known, down to the last number, there's a famous theorem: nothing does better. Ours aren't fully known, because we have to fit the amount of gas and the curve. So the theorem is a hope here, not a promise.

::::{figure}
:label: fig-ftm-decide-fixed

:::{anywidget} figures/decide.mjs
:css: figures/start.css

{
  "figure": "fixed",
  "alt": "The share of leaks and of false finds that pass. A misfit under 0.3 passes 39, 41 and 22 percent of the leaks and no false finds. A p-value of at most 5 percent passes 96, 93 and 93 percent of the leaks, and 60, 37 and 33 percent of the false finds"
}
:::

Two rules that don't know anything about our leaks.
::::

The cut at 0.3 throws out everything false, and most of what's true. The p-value from random places does the opposite. You saw in [18.4](#ftm-null) why it's too kind, and how to repair it: compare with places that the filter nearly chose. Then it passes 71, 80 and 56 % of the leaks and 7, 13 and 0 % of the false finds.

(ftm-decide-lr)=
## The likelihood ratio

Now the third one. We write down both stories for the logarithm of the ratio spectrum:

:::{important} Two stories

$$
\begin{aligned}
\text{ground:}\quad & \ln \mathbf{r} = \mathbf{V}\mathbf{c} + \boldsymbol{\varepsilon} \\
\text{gas:}\quad & \ln \mathbf{r} = \mathbf{V}\mathbf{c} + \ln \mathbf{t}(\Delta X) + \boldsymbol{\varepsilon}
\end{aligned}
$$ (ftm-decide-eq-stories)

Both have the same smooth curve $\mathbf{V}\mathbf{c}$ and the same errors $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, s^2\boldsymbol{\Sigma})$.
:::

Call the squared misfits $J_0$ for the ground and $J_1$ for the gas. Both are weighted with $\boldsymbol{\Sigma}^{-1}$, so channels that err together don't count twice. Dividing by $s^2$ puts them in units of the errors. Then the logarithm of the likelihood ratio, times two, is a difference:

$$
\Lambda = \frac{J_0 - J_1}{s^2}
$$ (ftm-decide-eq-lr)

plumax leaves the noise of this fit open ([issue #161](https://github.com/jejjohnson/plumax/issues/161)), so we have to learn $\boldsymbol{\Sigma}$. We have good material for it: the copies of 18.4, 100 for each candidate, all in places without gas. A covariance that judges a candidate never saw that candidate's own copies, except for its size $s$, which says how loud the ground is for an outline like this.

::::{figure}
:label: fig-ftm-decide-alike

:::{anywidget} figures/decide.mjs
:css: figures/start.css

{
  "figure": "alike",
  "alt": "How much the other channels err together with the one at 2,300 nm, after the smooth curve is out. In the city the neighbours have 0.24 and waves of plus and minus 0.2 follow. In the desert all others are close to zero"
}
:::

Move along the line to choose another channel.
::::

In the desert the channels are nearly independent once the curve is out: two of them have a correlation of about 0.07. In the city it's 0.16, in waves of plus and minus. So if the covariance helps, it should be in the city, and not by much.

(ftm-decide-race)=
## The race

To be fair, every score may choose its own cut so that the same share of false finds passes. Then we count leaks.

::::{figure}
:label: fig-ftm-decide-race

:::{anywidget} figures/decide.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "Leaks kept against false finds that pass. In the city at 10 percent the misfit ratio keeps 78 percent, the misfit D 77, the likelihood ratio 19 and the strongest pixel 10. In the desert the first three keep 72 to 75"
}
:::

The dashed line is at one false find in ten.
::::

In the desert it's a draw: 75, 74 and 72 %. But in the city the likelihood ratio keeps **19 %** of the leaks, and the simple misfit 77 %. In the fields it's 28 against 74. The best test in the book loses, and not by a little.

Is the theorem wrong? No. It says that the likelihood ratio is best for telling *story one* from *story two*. Our false finds are neither. Look at the one with the largest $\Lambda$ in the city, 295. A strong leak has 101. But even with the best amount of gas, its squared misfit is **47 times** what it should be, so it misses by about seven times the errors that we allowed. Methane doesn't explain it. It only explains it *a bit better than nothing*, and if you miss by that much, a bit is a lot.

So the fix is simple. Don't ask how much the gas improves the fit. Ask for the share:

$$
\text{ratio of misfits} = \frac{J_0}{J_1}
$$ (ftm-decide-eq-ratio)

For that false find it's 1.12. Gas explains a tenth. For strong leaks in the city the middle is 4.0. This score keeps 75, 78 and 81 % of the leaks. That's 1 to 7 points more than $D$. Don't read much into that, with 90 false finds to judge by. The two also differ in more than the covariance, since $D$ has a smooth curve of degree 7 and this one of degree 4. But it's no accident that they're close: $D$ is a ratio as well, left over divided by total.

### Who breaks it?

Few places, as it turns out. In the city seven false finds lie in one spot, about a kilometre across, and the four loudest are among them. In the fields it's column 116, the tired detector pixel of [18.1](#ftm-fools). If we leave these two places out, the likelihood ratio comes back from 19 to 57 % in the city, and from 28 to 48 % in the fields. $D$ has 71 % in both, and the ratio of misfits 83 and 81 %. So two odd places make half to three quarters of the loss. That's the weakness: a handful of strange spots is enough to move the cut for everybody, and every scene has some.

If you know F-tests, you've seen the ratio before. When you don't know how large the errors are, you divide.

(ftm-decide-move)=
## Can a cut travel?

You tune your cut in one place, and then a new scene comes in.

::::{figure}
:label: fig-ftm-decide-moved

:::{anywidget} figures/decide.mjs
:css: figures/start.css

{
  "figure": "moved",
  "alt": "A cut that lets 10 percent of the false finds of one scene pass, used in another scene. For the misfit D it's between 3 and 23 percent, for the ratio of misfits between 3 and 17, for the likelihood ratio between 0 and 40"
}
:::

The dashed line is the promise, 10 %.
::::

For one false find in ten, the cut on $D$ should be 0.63 in the desert, 0.57 in the city and 0.66 in the fields. All three are about twice EMIT's 0.3. If you borrow a cut, you get 3 to 23 % false finds where you ordered 10. With the ratio of misfits it's 3 to 17 %, and with the likelihood ratio 0 to 40 %.

That's what the null of [18.4](#ftm-null) is for: it makes a new cut in each scene, without anybody tuning. It isn't perfect either. It let 0 to 13 % pass where we ordered 5, and with 30 false finds one of them is 3 %.

(ftm-decide-choose)=
## So which one?

It depends on what happens after a yes.

| After a yes | You want | Use |
|---|---|---|
| an e-mail goes out on its own | as few false alarms as possible | $D$ under 0.3 |
| an analyst looks at it | not too many a day | the p-value from nearly chosen places |
| you add up a region | the right total, on average | no cut: give each candidate a weight |
| a second satellite looks again | not to miss a leak | a loose cut: $D$ under 0.7 kept 84 % of our leaks, and 22 % of the false finds |

Also think about how many candidates are gas at all. Say you have 100, and 10 of them are. With a rule that keeps 70 % of the leaks and passes 10 % of the false finds, you say yes to 7 leaks and 9 false finds. **More than half of your alarms are false, and the rule isn't bad.** If 50 of 100 are gas, it's 35 against 5. The same rule, in an oil field or over a city, means two different things.

(ftm-decide-code)=
## The code

⚒ plumax has no decision rule yet ([issue #158](https://github.com/jejjohnson/plumax/issues/158)), so here's all of it in NumPy. Some of the false finds in the block are eight times as loud as the noise we learned.

:::{dropdown} Subtract or divide?
```python
import numpy as np
from numpy.polynomial.legendre import legvander

rng = np.random.default_rng(0)
nm = np.linspace(2110, 2390, 57)
x = np.linspace(-1, 1, nm.size)
k = 0.018 * np.exp(-(((nm - 2330) / 45) ** 2)) * (1 + 0.6 * np.cos(2 * np.pi * nm / 23))
curve, grid = legvander(x, 4), np.linspace(0, 10, 201)            # 1,000 ppm m
near = np.exp(-np.abs(np.subtract.outer(nm, nm)) / 15)            # neighbours err together
errors = lambda n, size: size * rng.multivariate_normal(np.zeros(nm.size), near, n)


def fits(ln, inverse):
    """Squared misfits without gas and with the best amount of it, after the curve."""
    a = inverse @ curve
    w = inverse - a @ np.linalg.solve(curve.T @ a, a.T)
    left = ln[None] + grid[:, None] * k                           # ln t = - gas x k
    j = np.einsum("gb,bc,gc->g", left, w, left)
    return j[0], j.min()


copies = errors(400, 0.004)                                       # ln(ratio) without gas
inverse = np.linalg.inv(np.cov(copies.T))
leaks = errors(200, 0.004) - 0.5 * k                              # 500 ppm m
odd = errors(200, 0.004) * rng.choice([1, 8], (200, 1))           # a third kind of ground: loud
scores = {}
for words, ln in (("leak", leaks), ("false", odd)):
    j0, j1 = np.array([fits(one, inverse) for one in ln]).T
    scores[words] = dict(difference=j0 - j1, ratio=j0 / j1)
for name in ("difference", "ratio"):
    cut = np.quantile(scores["false"][name], 0.9)
    print(f"{name:10s} one false find in ten passes above {cut:6.2f}: "
          f"{100 * np.mean(scores['leak'][name] > cut):3.0f} % of the leaks are kept")
```
:::

(ftm-decide-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| ground or gas | a third thing: roofs, solar parks, a flare | a large $\Lambda$ with a terrible fit | divide, and look at $J_1$ alone |
| the errors are a bell curve | a few wild channels | everything is significant | wider tails, [13.6](#ftm-heavy-tails) |
| copies show the noise of the candidate | the candidate lies on other ground | wrong loudness | copies on the same kind of ground |
| false finds are labelled right | faint gas that nobody published | cuts that are too strict | look at the best "false" ones |
| one false find in ten is fine | 10,000 scenes a month | nobody reads your alarms | count alarms a day, and work back to the cut |

If you remember one thing: **the best test for two stories is helpless against a third.**

Next, in [18.10](#ftm-whole), we run everything on a whole scene and make a table.

(ftm-decide-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{r}$ | the ratio spectrum | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{V}\mathbf{c}$ | the smooth curve, degree 4 here | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{t}(\Delta X)$ | the share of light that the gas lets through | $(0, 1]^{D_b}$ | — |
| $\boldsymbol{\Sigma}$ | how channels err together | $\mathbb{S}_{++}^{D_b}$ | — |
| $s$ | how loud the ground is for this outline | $\mathbb{R}_{>0}$ | — |
| $J_0, J_1$ | squared misfit without and with gas | $\mathbb{R}_{>0}$ | — |
| $\Lambda$ | two times the logarithm of the likelihood ratio | $\mathbb{R}_{\ge 0}$ | — |
| $D$ | the misfit of the shape test | $\mathbb{R}_{\ge 0}$ | — |

:::

:::{dropdown} Words

- **Likelihood**: how probable the data are if a story is true.
- **The theorem**: the lemma of Neyman and Pearson. For two fully known stories, no test finds more with the same number of false alarms. We also had to fit the amount of gas and the curve, so even then it's only nearly true.
- **Loud**: ground whose ratio scatters a lot.
:::

The misfit and the line at 0.3 are from EMIT's vetting [@xiang2024; @ruzicka2026]. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them.
