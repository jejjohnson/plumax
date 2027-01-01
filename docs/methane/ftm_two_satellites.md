---
title: "21.3 · Two satellites, one rate"
subtitle: "Follow the methane · how much?"
short_title: "21.3 Two satellites"
description: "Two satellites look at the same leak, and each is a little off in its own way. How to join them, what a shared leak teaches about their offsets, when a second look is worth it, and what to do with a cloud."
label: "ftm-two-satellites"
date: "2027-01-01"
keywords: ["methane", "data fusion", "satellite offset", "bias", "quality flags", "shared error"]
---

+++ {"part": "abstract"}

Two satellites see the same leak on the same morning. Surely two are better than one? They are, but less than you'd think. Each has an offset: everything it says is a bit too high, or a bit too low, and it doesn't tell you. With offsets of 10 % and a noise of 3 %, the usual average has a bar that should hold the truth 95 % of the time and holds it 43 %. Once you *admit* the offsets, the bar holds again. It's 3.5 times as long, though. And no number of pictures from the same two satellites makes it shorter than 7 %.

+++

(ftm-two-satellites-problem)=
## The problem

In this chapter we try to fit what was measured, and not what somebody made from it. [21.1](#ftm-one-fit) did that for one picture, and [21.2](#ftm-changing-leak) for a whole morning of pictures from one camera. Now there's a second camera.

If you've ever worked with sea level, you know how this goes. Two altimeters fly over the same sea, and their maps don't match: one of them sits a few centimetres higher. People fly the new one right behind the old one for months, just to measure that difference. Nobody averages two altimeters before that's done.

**What is a second satellite worth, if both are a little wrong and don't say so?**

### Running example: a compressor station

Our station leaks 1,500 kg/h, in a wind of 3 m/s. Satellite A is like Tanager-1: pixels of 39 m. Satellite B is like EMIT: pixels of 60 m, with about the noise that @jacob2022 give for it. Both pass on the same morning.

Everything here is simulated, the offsets too. We say that each satellite is off by about 10 %, as calibrations often are. That's a number that we chose, and the second figure lets you choose another.

(ftm-two-satellites-idea)=
## The idea

**ELI5: two kitchen scales.** You weigh a cake on two scales. One says 1,030 g and the other 1,210 g. Weigh it ten more times, and each scale repeats itself almost to the gram. That doesn't mean that either one is right. It only means that they're *sure*.

So there are two kinds of error. **Noise** is new each time, and it goes away when you average. An **offset** is the same each time, and it stays. $y_s$ is what satellite $s$ says, $q$ is the leak, $b_s$ is the offset, and $\varepsilon_s$ is the noise:

$$
y_s = H_s\, q + b_s + \varepsilon_s, \qquad b_s \sim \mathcal{N}(0, \sigma_b^2)
$$

$H_s$ is what satellite $s$ would see of a leak of 1 kg/h. And the second half is the whole trick: we don't know $b_s$, but we do know how large such offsets usually *are*.

:::{prf:algorithm} Join two satellites
:label: ftm-two-satellites-alg

**Input:** two rates or two pictures, their noise, and how large offsets usually are.

1. Write down what each satellite says, with an offset of its own ([Step 1](#ftm-two-satellites-step-1)).
2. Average with weights that know about the offsets ([Step 2](#ftm-two-satellites-step-2)).
3. Use leaks that both have seen to learn about the offsets ([Step 3](#ftm-two-satellites-step-3)).
4. Ask what the next picture is worth ([Step 4](#ftm-two-satellites-step-4)).
5. Throw out pixels that carry a flag ([Step 5](#ftm-two-satellites-step-5)).
:::

(ftm-two-satellites-average)=
## Average them

(ftm-two-satellites-step-1)=
### Step 1: Two that are sure, and apart

Here are thirty pairs of satellites. Each pair has offsets of its own, and each looks once at our leak. Blue is what A says, purple is what B says, and between them is the average with its 95 % bar. Green if the bar holds the true leak, orange if it doesn't.

::::{figure}
:label: fig-ftm-two-satellites-mornings

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "mornings",
  "alt": "Thirty pairs of satellites as rows, with the rate of satellite A, of satellite B and their average with a 95 percent bar. With only the noise in the bar, it holds the true leak for 13 pairs of 30; with the offsets in it, for 27"
}
:::

Tap a pair. Then press the second button and look at the bars.
::::

With only the noise in the bar, it holds the truth for 13 of 30 pairs. Look at the blue and purple marks: typically they're 10 % apart, while each claims 3 %. That's your warning. Two satellites that disagree by more than their noise can't both be right, and maybe neither is.

(ftm-two-satellites-step-2)=
### Step 2: Say that you don't know the offset

The fix takes one line. The error of each satellite is its noise *and* its offset. Here $y_s$ is already a rate, so $H_s$ is 1, and $\sigma_s$ and $\sigma_b$ are 3 % and 10 % of the leak:

$$
\hat{q} = \frac{\sum_s w_s\, y_s}{\sum_s w_s}, \qquad w_s = \frac{1}{\sigma_s^2 + \sigma_b^2}
$$

and the bar is $(\sum_s w_s)^{-1/2}$. Our two satellites have the same noise here, so the average itself doesn't move at all. Only the bar does: from 2.1 % to 7.4 %. Now it holds the truth in 95 % of the cases.

::::{figure}
:label: fig-ftm-two-satellites-promise

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "promise",
  "alt": "Two curves over the number of satellites: the error that the bar says, 2.1 percent for two satellites, and the real error, 7.4 percent. Sliders set the hidden offset and the noise"
}
:::

Move the sliders. What matters is the offset *over* the noise.
::::

Pull the offset to zero and the bars are right again. Now the uncomfortable part: make the noise *smaller*, and the bars hold the truth less often. A better camera with the same offset is only more sure of the wrong number.

(ftm-two-satellites-teach)=
## Learn about the offsets

(ftm-two-satellites-step-3)=
### Step 3: Leaks that both have seen

Can we measure the offsets? We have what the altimeter people have: both satellites looking at the same thing. Each shared leak gives one comparison. So let's write down all the shared leaks at once, with one unknown rate for each leak and one unknown offset for each satellite, and solve it.

::::{figure}
:label: fig-ftm-two-satellites-learned

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "learned",
  "alt": "After one shared leak the difference of the two offsets is known to 4.1 percent, after 20 to 0.9 percent. The mean of the two offsets stays at 7.1 percent however many leaks they share"
}
:::

Here we don't know the size of any of these leaks.
::::

The *difference* between the two gets sharp quickly: 4.1 % after one leak, 1.9 % after five, 0.9 % after twenty. But what both have in common doesn't move. It starts at 7.1 % and stays at 7.1 %. Of course it does: if both read 8 % too high, they agree perfectly.

So a second satellite tells you that *somebody* is off, and by how much they differ. To learn who, you need a leak whose size somebody knows. Teams do that with a truck of gas and a meter on the hose, and let the satellites guess. One such test is worth more than a hundred shared leaks.

(ftm-two-satellites-step-4)=
### Step 4: What is the next picture worth?

Say you can have more pictures. From whom?

::::{figure}
:label: fig-ftm-two-satellites-more

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "more",
  "alt": "The error of the mean over the number of pictures. One satellite again and again stays at 10 percent, two satellites in turn at 7 percent, and a new satellite for each picture goes on falling. A slider adds an error that all pictures share"
}
:::

The slider adds an error that *all* pictures share, like a wind from the same weather model.
::::

The same satellite ten times: 10 %. Two in turn: 7 %. Ten different ones: 3 %. So a new satellite helps, and the tenth picture of the old one hardly does.

Then move the slider. An error that everybody shares is a floor for everyone, no matter how many satellites you have. And there are plenty of those: the same wind for both, the same list of methane lines (that one comes back in [21.1](#ftm-one-fit-step-5)), or a leak that was off when both passed by.

There's one more error that pictures share, and it's the plume itself. Gas is torn, so one picture holds a bit too much or too little of it, as in [20.1](#ftm-fit-plume-step-4). If the next satellite passes a minute later, it sees nearly the *same* torn plume.

::::{figure}
:label: fig-ftm-two-satellites-wait

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "wait",
  "alt": "How much of the error of a torn plume the next picture repeats. After one minute 0.73 to 0.86, after about four minutes nothing. Two pictures four minutes apart are off by 6 to 11 percent together, one alone by 9 to 17"
}
:::

64 simulated worlds of eddies, seen every minute. The three curves differ in how much of the plume we use.
::::

A minute later, about three quarters or more of the error comes back. After four minutes it's gone, and then it even turns around for a while: a part with too much gas is followed by one with too little. So two satellites that fly in formation, a minute apart, see one plume and not two. Ten minutes apart they see two. That's in a wind of 3 m/s, in our simulated eddies; in a slower wind you'd have to wait longer.

(ftm-two-satellites-clouds)=
## Flags

(ftm-two-satellites-step-5)=
### Step 5: A cloud over the plume

Now the pictures themselves, because an offset isn't the only way to be wrong. A cloud covers B's plume from 400 to 1,400 m. Nothing of the gas comes through, so those pixels say "no gas here". Most satellites come with a **quality flag**: a mark on each pixel that says "don't trust me".

::::{figure}
:label: fig-ftm-two-satellites-cloud

:::{anywidget} figures/two_satellites.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "Satellite B's picture with a cloud over a part of the plume, and the leak for four ways to treat it. With all pixels B alone says 977 kilograms per hour, without the flagged ones 1,509. The truth is 1,500"
}
:::

Four ways to treat the same cloud. Then press the second button.
::::

If you use all pixels, B says 977 kg/h, and it's sure of it. If you leave out the flagged ones, it says 1,509. You lose 850 pixels and gain the truth. Trusting them a *little*, with ten times the variance, gives 1,431: better, but still pulled down. A cloud isn't noisy gas. It's *no* gas, and that's wrong in one direction.

The last row is the one to worry about. Flags are made by a program, and it misses some of the cloud. Here it misses a fifth, and B says 1,382.

With A beside it, all four ways land between 1,458 and 1,493. Is that the second satellite saving us? In a way. A has smaller pixels and less noise, so it has most of the say. But with the cloudy pixels in, the two say 1,458 ± 10, and that bar misses the truth. If the *better* camera has the cloud, B won't rescue you.

(ftm-two-satellites-code)=
## The code

`fuse_observations` in `plumax.coupled` does both at once: a rate, and an offset for each satellite. Here an offset is an amount of gas that a satellite adds to *every* pixel, so it also shows up beside the plume, and can be found.

:::{dropdown} Two pictures, two offsets and a cloud
```python
import jax
import jax.numpy as jnp
import plumax.coupled as cpl
from plumax.gauss_plume import ColumnPlume, ColumnPlumeSource, PlumeGeometry

jax.config.update("jax_enable_x64", True)
WIND, TRUE = 3.0, 1500 / 3600                    # m/s, kg/s
plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0)
shape = PlumeGeometry(location=jnp.zeros(2), direction=0.0, reference_width=60.0, width_exponent=0.9)
# this source counts in kg per metre of plume, that is the leak over the wind
source = ColumnPlumeSource(plume=plume, geometry=shape)


def satellite(name, size, noise, cloud=None):
    """A camera with its own pixels [m], its own noise [kg m-2], and a cloud between two distances [m]."""
    x, y = jnp.meshgrid(jnp.arange(-100, 3000, size), jnp.arange(-400, 401, size))
    flags = jnp.zeros(x.size, int)
    if cloud:
        flags = jnp.where((x.ravel() > cloud[0]) & (x.ravel() < cloud[1]), int(cpl.QualityFlag.CLOUD), 0)
    return cpl.Instrument(name, jnp.stack([x.ravel(), y.ravel()], -1), retrieval_variance=noise**2, flags=flags)


pair = [satellite("A", 39.2, 1.3e-4), satellite("B", 60.0, 3.1e-4, cloud=(400, 1400))]
forward = cpl.build_coupled_forward(source, pair)
keys = jax.random.split(jax.random.key(0), 2)
offset = {"A": 0.3e-4, "B": -0.2e-4}             # kg m-2 that each satellite adds everywhere
seen = []
for s, key, response in zip(pair, keys, forward.responses, strict=True):
    gas = TRUE / WIND * response.ravel()
    gas = jnp.where(s.flags > 0, 0.0, gas)       # nothing gets through the cloud
    seen.append(gas + offset[s.name] + s.retrieval_variance**0.5 * jax.random.normal(key, gas.shape))

ignore = cpl.QualityPolicy(policy=cpl.FlagPolicy.INFLATE, inflate_factor=1.0)    # a cloud counts like the rest
for words, policy in {"cloud ignored": ignore, "cloud dropped": cpl.QualityPolicy()}.items():
    for bias in (1e-9, 0.5e-4):                  # how large we believe the offsets are, kg m-2
        mean, covariance = cpl.default_prior(n_instruments=2, emission_prior_mean=0.1, emission_prior_std=0.2,
                                             bias_prior_std=bias)
        out = cpl.fuse_observations(forward, seen, prior_mean=mean, prior_covariance=covariance,
                                    quality=policy)
        kgh = WIND * 3600
        print(f"{words}, offsets {'looked for' if bias > 1e-6 else 'forgotten '}: "
              f"{out.emission_rate * kgh:5.0f} ± {out.emission_std * kgh:3.0f} kg/h")
print("offsets found, in 1e-4 kg m-2:", jnp.round(out.biases * 1e4, 2))
```
:::

With the cloud in and the offsets forgotten, you get 1,522 kg/h, and that looks great. But it's two mistakes that cancel: the cloud pulls down, and A's offset pushes up. Repair only one of them and you get 1,449 or 1,571. Repair both, and it's 1,500 ± 18. It finds the offsets too: 0.31 for A, where we put in 0.3, and −0.41 for B, where we put in −0.2. B has the noisier camera, so its offset is less sharp.

But look at what it *can't* find. If satellite A reads every gas 10 % too strong, there's nothing beside the plume that gives it away. That's the offset of the first four steps, and it has to go into the bar by hand: take the rates and use the weights of [Step 2](#ftm-two-satellites-step-2).

(ftm-two-satellites-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know how large offsets are | a new satellite | two rates much further apart than the bars | compare on shared leaks, and make $\sigma_b$ larger |
| each has an offset of its own | the same wind or line list for both | two that agree, and are both wrong | add the shared error at the end. It doesn't average out |
| both see the same leak | hours between the two | a difference that looks like an offset | [21.2](#ftm-changing-leak): let the leak change |
| the gas has changed in between | satellites a minute apart | bars that are too short | count them as one picture |
| flags catch all clouds | thin cloud, edges of clouds | a rate that's too low | drop the pixels around a flag as well |

If you remember one thing: **noise averages out, and offsets don't.** Two satellites that agree are worth a lot less than they look.

So far we've always had the slopes of our model, because JAX writes them for us. What if the model is somebody else's program, and it has none? That's [21.4](#ftm-no-slopes).

(ftm-two-satellites-words)=
## Words and symbols

:::{dropdown} Words

- **$q$**: the leak. **$\hat{q}$**: what we think it is.
- **$y_s$**: what satellite $s$ says.
- **$H_s$**: what satellite $s$ would see of a leak of 1 kg/h.
- **$b_s$, $\sigma_b$**: the offset of satellite $s$, and how large such offsets usually are.
- **$\varepsilon_s$, $\sigma_s$**: the noise, and how large it is. New each time.
- **Shared error**: one that all pictures have in common. It never averages out.
- **Quality flag**: a mark on a pixel that says "don't trust me".
- **Fusion**: one answer out of several instruments.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-one-model/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-one-model).
