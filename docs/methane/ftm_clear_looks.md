---
title: "26.2 · Clear looks, misses and false alarms"
subtitle: "Follow the methane · how often a site leaks"
short_title: "26.2 Clear looks and misses"
description: "A cloudy pass is not a look, a miss is not a zero, and a false alarm is not a leak. We correct the share of 26.1 for all three, with leaks of our own put into the pictures, and get from 69 % to 89 %, close to what people see by eye."
label: "ftm-clear-looks"
date: "2027-01-02"
keywords: ["methane", "persistency", "probability of detection", "false alarms", "clouds", "hidden state", "OverpassObservation", "Sentinel-2"]
---

+++ {"part": "abstract"}

In 26.1 a well leaked "69 % of the time", and we said that this is too low. Here we repair it. First we throw out the passes that weren't looks: on 15 of the 121 a cloud or dust hid the ground, and the label "cloudy" that comes with the picture is a poor guide to which ones. That leaves 84 plumes in 106 looks, 79 %. Then we put 2,000 leaks of our own into the pictures, in ten sizes, and count how many our detector misses. Then we count the plumes it sees where nothing leaks, 3.5 %. With a model of a hidden switch, on or off, all of this goes into one likelihood, and the answer is 89 %, with a range from 80 to 96 %. Our own eyes, on the same looks, say 89 to 95 %. We also show what this can't do: counts alone never tell a site that leaks rarely from one that is hard to see, and after 15 looks the corrected share is still very unsure.

+++

(ftm-clear-looks-problem)=
## The problem

In [26.1](#ftm-seen-k-of-n) we divided 84 plumes by 121 passes. Three things are wrong with this.

- **A pass isn't always a look.** With a cloud over the well you see nothing, leak or no leak. That pass should count neither in $k$ nor in $n$.
- **A miss isn't a zero.** Our detector doesn't see every leak. A small one on a noisy day looks like nothing.
- **A false alarm isn't a leak.** Sometimes the ground does something odd, and the detector calls it a plume.

The first two make the share too low, and the last one too high. Here they don't cancel.

### Running example: the same well, and somebody who knows better

It's the well in Algeria of [26.1](#ftm-seen-k-of-n), with its 121 passes from October 2019 to August 2020. It's a good place to learn, because people have looked at these pictures one by one. @varon2021 saw a plume on 101 passes, called 12 cloudy, and found nothing on 8. So they saw a plume on 93 % of the clear passes.

We looked too. ("We" is Claude, which wrote this page: one observer, no second opinion.) We mixed the 145 passes that we have from before, during and after the leak with 45 pictures of empty ground, shuffled them, and wrote down for each what we see, without knowing which was which: a plume, none, not sure, nothing to see, or a flame.

::::{figure}
:label: fig-ftm-clear-looks-looks

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Maps of 1.2 kilometres around the well on six passes. On 11 February 2020 a strong plume goes to the south-west. On 9 January the picture is full of noise. On 18 April, labelled 99 percent cloudy, the ground is clear and a faint plume is there"
}
:::

Orange means that the ratio of the two bands rose, as it does with gas. The well is in the circle. Try *9 Jan* and *18 Apr*, and read what the label says about the clouds.
::::

(ftm-clear-looks-idea)=
## The idea

**ELI5: was it the lorry?** Back to your neighbour who sings in the shower. You walked past 15 times and heard singing 3 times. But twice a lorry went by, so you couldn't have heard anything: those two walks don't count. And your neighbour often sings softly. You tried it out with your own radio, and you hear soft music only every second time. So 3 times heard is more like 6 times sung. And once it was the radio of somebody else.

Statisticians call this a *hidden state*. The well has a switch, on or off, that nobody shows us. Each look gives a hint. Ecologists count rare birds this way: a bird that you didn't hear may still be there.

:::{prf:algorithm} From looks to a share, corrected
:label: ftm-clear-looks-alg

**Input:** for each pass, what the detector reads at the site, and what it reads at many places where nothing leaks.

1. A pass is a *look* if the empty places read little. Throw out the others.
2. Put leaks of your own into the same pictures. Count how often each size is seen.
3. Count how often the detector calls a plume at the empty places.
4. Write down the chance of each look's result, once for "the switch is on" and once for "it's off".
5. Mix the two with the share $\pi_\text{on}$, multiply over all looks, and read off the share and its range.
:::

(ftm-clear-looks-parts)=
## Three corrections

(ftm-clear-looks-step-1)=
### Step 1: What is a look?

Each Sentinel-2 scene comes with a label, "36 % cloudy". It's tempting to throw out everything above some line. But the label is for a whole scene of 110 km, and our well is one dot in it.

So ask the ground itself. We run the detector at 180 places around the well where nothing leaks. On a good day a typical one of them reads 0.6 to 1.2 t/h, out of pure noise. On a day with clouds or dust it reads 3, or 12. That's our measure: if a typical empty place reads more than 1.6 t/h, the pass isn't a look.

::::{figure}
:label: fig-ftm-clear-looks-noise

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "What a typical empty place reads on each of 145 passes. Most lie between 0.5 and 1.5 tonnes per hour and are looks. A cloud of points above the line of 1.6 are not. Against the cloud label there is hardly any order"
}
:::

Press *by the cloud label*. If the label were a good guide, the blue dots would all be on the right.
::::

Of the 121 passes, 106 are looks. All 84 plumes are among them. So the share becomes 84 of 106, or 79 %.

And the label? While the well leaked, 4 passes that were labelled more than 50 % cloudy were fine at the well, one of them with "99 %". And 6 passes with less than 20 % weren't.

(ftm-clear-looks-step-2)=
### Step 2: How many leaks does a look miss?

You can't learn this from the well itself. If the detector sees nothing, was the well off, or did the detector miss it? That's the very question.

So we do what we did in [16.1](#ftm-implant): put in leaks of our own, and we know the answer. We make 48 torn plumes in a simulated wind, turn them in all directions, and dim the two bands by what the gas would take away. We do that in every picture, at empty places, in ten sizes from 0.5 to 30 t/h. Then the detector runs as always.

::::{figure}
:label: fig-ftm-clear-looks-misses

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "misses",
  "alt": "Share of planted leaks that are seen, against their size, for calm, middling and noisy looks and for passes that are no looks. Over all looks 5 percent of leaks of 0.5 tonnes per hour are seen, 41 percent at 2, 74 at 3 and 99 at 6"
}
:::

The same leak of 3 t/h is seen in 94 % of the calmest looks, and in 51 % of the noisiest.
::::

Two numbers describe all these curves. With $Q$ the leak and $\sigma$ what a typical empty place reads on that day, both in t/h:

:::{important} The chance to see a leak

$$
p_d(Q, \sigma) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 \ln (Q / \sigma))}}
$$ (ftm-clear-looks-eq-pod)
:::

with $\beta_0 = -4.6$ and $\beta_1 = 5.0$. It says: a leak is seen half of the time when it's 2.5 times as large as the noise. (The rates here are as if the wind blew with 3 m/s. We don't know the wind of each pass, and it cancels in all that follows.) [20.1 of the extremes series](https://jejjohnson.github.io/pyrox/xev-detection/) fits such a curve without any planted leaks, from pairs of looks.

(ftm-clear-looks-step-3)=
### Step 3: How many plumes are not there?

This is the easy one. We have 180 empty places and 125 looks (now with those before and after the leak). On 3.5 % of them the detector calls a plume.

::::{figure}
:label: fig-ftm-clear-looks-alarms

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "alarms",
  "alt": "180 places around the well, each with the number of looks on which the detector calls a plume. Most have 0 to 7 of 125. One place in the north-west has 57. If all places were alike hardly any would have more than 10"
}
:::

Press *counted*. If all places were alike, the purple bars would follow the blue ones.
::::

But look at the corner at the top left. One place, where nobody leaks, is called a plume on 57 of 125 looks. So "3.5 %" is a mean over places that aren't alike at all. Is our well such a place? The days before the leak can't tell us, since ten of those eleven looks *are* our ground without gas. And after the leak ended the detector called 5 of 8 looks a plume. On each of these five there was a flame at the well. If it had burned all along, our count would be worth little. So here the eyes have to help: of the 84 plumes, 81 are plumes by eye too, and the other three are "not sure". Keep the thought, though. [26.5](#ftm-fools-back) is about nothing else.

(ftm-clear-looks-together)=
## Put it together

(ftm-clear-looks-step-4)=
### Step 4: The formula for the back of an envelope

Call $\pi_\text{on}$ the share of the time that the well leaks, $p_d$ the chance to see it then, and $\alpha$ the chance of a false alarm on a look that sees no leak. We see the leak on a share $\pi_\text{on} \, p_d$ of the looks, and on all the others the ground may still fool us. So a look shows a plume with the chance

$$
\pi_\text{on} \, p_d + (1 - \pi_\text{on} \, p_d) \, \alpha
$$ (ftm-clear-looks-eq-mix)

Set this equal to what you count, $k / n$, and solve:

:::{important} The corrected share

$$
\hat{\pi}_\text{on} = \frac{k / n - \alpha}{p_d \, (1 - \alpha)}
$$ (ftm-clear-looks-eq-share)
:::

Check it with numbers. We count 0.792. False alarms are 0.035. And a leak like ours is seen in 0.90 of the looks. So $(0.792 - 0.035) / (0.90 \times 0.965) = 0.87$.

Where did the 0.90 come from? You need the *size* of the leak to know how often you'd miss it. That's what the next step gives.

(ftm-clear-looks-step-5)=
### Step 5: Let every look speak

A plume on a noisy day says less than one on a calm day. A reading of 8 t/h can't be a false alarm, one of 2 t/h can. The formula knows nothing of this. So write down the chance of what each look gave us, once with the switch on and once with it off:

| the look gives | if the well is on, with a leak $Q$ | if it's off |
|---|---|---|
| no pass, or no look | 1 | 1 |
| no plume | $(1 - \alpha) (1 - p_d(Q, \sigma))$ | $1 - \alpha$ |
| a plume that reads $\hat{Q}$ | $(1 - \alpha) \, p_d(Q, \sigma) \, f(\hat{Q} \mid Q) + \alpha \, g(\hat{Q})$ | $\alpha \, g(\hat{Q})$ |

Here $\hat{Q}$ is the reading after one correction: our planted leaks read 31 % too low, since the detector looks for a smooth plume and real ones are torn. $f$ says how far a reading is still off for a real leak, and $g$ what false alarms read. We have both from Steps 2 and 3. The first row is important: a cloudy pass has the chance 1 in both columns, so it says *nothing*. It's neither a yes nor a no.

This table is `OverpassObservation` in `plumax.population`. We don't know $Q$ of each day, so we let the leak have a spread of sizes, a log-normal law, and try every centre and width of it together with every share.

::::{figure}
:label: fig-ftm-clear-looks-steps

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "Six answers for the share of the time that the well leaks. Plumes over passes 69 percent, plumes over looks 79, the formula 87, the hidden state 89 with a range from 80 to 96, our eyes 89 to 95 and the published count 93"
}
:::

From the top: what you'd say without thinking, and then one correction after the other. Green is what people see.
::::

The answer is **89 %, from 80 to 96 %**. Our eyes say 89 to 95 % on the same looks (94 sure plumes and 7 where we weren't sure, of 106), and the published count is 93 %. The detector is much worse than an eye at seeing a plume. But once we know *how much* worse, we get nearly the same share.

(The range takes the curve, the false alarms and the scatter of the readings as known. They come from 2,000 leaks and 180 places, so that's fine here. It doesn't cover that real leaks may look different from ours.)

What if the false alarms were three times as common, 10 %? Then it's 87 %. It hardly matters here, because this well is almost always on. At a site that is mostly off, the false alarms decide everything.

(ftm-clear-looks-step-6)=
### Step 6: Does it get back what we put in?

One well is one case. So we make records where we know the share, with leaks, noise and misses like ours, 120 for each share, and let both methods guess.

::::{figure}
:label: fig-ftm-clear-looks-trial

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "trial",
  "alt": "The share that comes out against the share put in, for plumes over looks and for the hidden state, with 15 and with 106 looks. With 106 looks the hidden state is close to the diagonal for shares of 40 percent and more, and too high at 10 percent. Counting is too low for large shares"
}
:::

On the dashed line the answer would be right.
::::

With 106 looks the hidden state is right for shares of 40 % and up: put in 70 %, get 70 %, and the range holds the truth in 92 % of the records. The bare count says 62 %, and its range holds the truth in only 49 %. More looks make that *worse*, not better, since the range gets narrower around a wrong number.

But see what happens at 10 %. There the hidden state says 18 % with 106 looks, and 31 % with 15. Why? With so few plumes it can't exclude a site that leaks often, but mostly too little to be seen. That's not a bug. It's the truth about what we know, and it brings us to the limits.

Note what this test can't do. The records come from the same model that reads them. So it checks the arithmetic, and not if real leaks behave like the model.

(ftm-clear-looks-limits)=
## What no correction can do

(ftm-clear-looks-step-7)=
### Step 7: Rarely on, or hard to see?

Forget the sizes for a moment, and the planted leaks too. All you have is 84 of 106. Which pairs of "how often on" and "how often seen" fit?

::::{figure}
:label: fig-ftm-clear-looks-ridge

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "ridge",
  "alt": "A map of how well each pair of a share of time and a chance to see fits 84 plumes in 106 looks. The pairs that fit form a curved band, from always on and seen in 78 percent to on in 78 percent and always seen"
}
:::

Every point on the orange band gives the same count. The blue line is what our planted leaks say, and it's the only reason that we can choose.
::::

It's a ridge. Only the *product* of the two is known, as with leak and wind in [20.2](#ftm-rate-or-wind). A million looks wouldn't help. So when a report says "this site leaks 20 % of the time", ask how they know what they'd have missed.

(ftm-clear-looks-step-8)=
### Step 8: Fifteen looks, again

Say a site leaks 40 % of the time, and the satellite sees it half of the time when it does. You have 15 looks. You divide by $p_d$, and on average you're right. On average.

::::{figure}
:label: fig-ftm-clear-looks-fifteen

:::{anywidget} figures/clear_looks.mjs
:css: figures/start.css

{
  "figure": "fifteen",
  "alt": "The chance of each number of plumes in 15 looks for a site that is on 40 percent of the time and seen half of the time. The corrected share lies between 13 and 80 percent in nine cases out of ten, and 3.5 percent of such sites are never seen"
}
:::

Change the three sliders. What helps more, more looks or better ones?
::::

Nine answers in ten lie between 13 and 80 %. And 3.5 % of such sites are never seen at all, so they aren't even on your list. Dividing by $p_d$ takes away the bias, and it stretches the scatter by the same factor.

(ftm-clear-looks-code)=
## The code

`OverpassObservation` gives the table of Step 5 as log-chances, a row for each pass and a column for each state: off, and each leak size. The rest is a sum.

:::{dropdown} A hidden switch, with plumax
```python
import jax
import jax.numpy as jnp
import numpy as np
from plumax.population import LogLogisticPOD, OverpassObservation

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

# a made-up record: on 70 % of the time with about 4 t/h, on days that are more or less noisy
n, share, alpha = 106, 0.7, 0.035
noise = rng.uniform(0.6, 1.5, n)                                      # t/h
valid = rng.random(n) < 0.9                                           # the other passes are cloudy
on, leak = rng.random(n) < share, np.exp(rng.normal(np.log(4), 0.3, n))
seen = on & (rng.random(n) < 1 / (1 + np.exp(4.6 - 5.0 * np.log(leak / noise))))
false = ~seen & (rng.random(n) < alpha)
reading = np.where(seen, leak * np.exp(rng.normal(0, 0.28, n)), 2.5 * noise)

pod = LogLogisticPOD(beta_0=-4.6, beta_1=5.0)
look = OverpassObservation(
    pod=lambda rate, noise: pod(rate / noise),                        # the rate in units of the noise
    false_positive_rate=alpha,
    retrieval_log_sd=0.28,
    false_positive_rate_density=lambda q: jnp.exp(-0.5 * (jnp.log(q / 3) / 0.4) ** 2) / (q * 0.4 * 2.507),
)
levels = np.geomspace(0.5, 30, 40)                                    # t/h, the leaks that we allow
log_p = np.asarray(look.log_obs_probs(levels, valid, seen | false, reading, {"noise": noise}))

shares = np.linspace(0.005, 0.995, 199)
total = np.zeros(len(shares))
for middle in np.linspace(0, 3, 25):                                  # the spread of leak sizes is unknown too
    for width in np.linspace(0.1, 1.2, 12):
        w = np.exp(-0.5 * ((np.log(levels) - middle) / width) ** 2)
        p_on, p_off = np.exp(log_p[:, 1:]) @ (w / w.sum()), np.exp(log_p[:, 0])
        total += np.exp(np.log(shares[:, None] * p_on + (1 - shares[:, None]) * p_off).sum(1) + n)
low, middle, high = shares[np.searchsorted(total.cumsum() / total.sum(), [0.05, 0.5, 0.95])]
k = ((seen | false) & valid).sum()
print(f"counted: {k} of {valid.sum()} looks, {k / valid.sum():.0%}.  Corrected: {middle:.0%} ({low:.0%} to {high:.0%}).  On in truth: {on[valid].mean():.0%}")
```
:::

(ftm-clear-looks-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| clouds don't care about the leak | a flare is lit when it's cloudy, or the crew works in good weather | clear days are not like the others | say that the share is for clear days |
| our planted leaks look like real ones | the wind tears the plume more than ours | too few misses, so a share that is too low | compare the planted ones with the plumes that you see |
| every place is fooled equally often | a pond, a bright roof, a flare | one site with a plume that never ends | [26.5](#ftm-fools-back) |
| each look is a new throw of the switch | a leak lasts for weeks | ranges that are too narrow | let the switch remember: [20.4 of the extremes series](https://jejjohnson.github.io/pyrox/xev-panel-filter/) |
| one share for the whole time | the leak ends in the middle | a share that fits neither half | [20.3 there](https://jejjohnson.github.io/pyrox/xev-overpasses/) treats every day |

The third row isn't far-fetched. After the leak ended, from 11 to 21 August 2020, there were five more looks, and the detector called a plume on *all five*. By eye there is something at the well too, but it isn't shaped like a plume. @varon2021 report that a flare was lit there in that month.

If you remember one thing: **count looks and not pictures, and put in leaks of your own to find out how many a look can miss.**

Next, in [26.3](#ftm-share-to-rate): is a share of the time the same as a number of leaks?

(ftm-clear-looks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n$, $k$ | looks, and looks with a plume | scalar | – |
| $\pi_\text{on}$ | share of the time that the site leaks | scalar | – |
| $p_d$ | chance to see a leak when there is one | scalar | – |
| $\alpha$ | chance of a false alarm when there is none | scalar | – |
| $Q$, $\hat{Q}$ | the leak, and what the detector reads | $(n,)$ | t/h |
| $\sigma$ | what a typical empty place reads on that pass | $(n,)$ | t/h |
| $\beta_0, \beta_1$ | the two numbers of the curve of $p_d$ | scalar | – |
| $f$, $g$ | the law of a reading for a real leak, and for a false alarm | function | h/t |

:::

:::{dropdown} Words

- **Look**: a pass on which you could have seen a leak at the site.
- **Hidden state**: something that is there but isn't shown, here the switch, on or off.
- **Likelihood**: the chance of what you saw, as a function of what you don't know.
- **Ridge**: many pairs of answers that fit equally well.
:::

The code, the settings, our labels and the figures are in GeoBench, in [`reports/ftm-persistency/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-persistency). The passes contain modified Copernicus Sentinel data, 2019 to 2020.
