---
title: "4.3 · Random puff paths"
subtitle: "Follow the methane · the gas in the wind"
short_title: "4.3 Random puff paths"
description: "When nobody measured the gusts, we can draw them at random. We take their strength and their memory from a mast, and they predict how far a plume swings. Then we ask who shares a gust, and how many pictures it takes to get the textbook plume."
label: "ftm-random-paths"
date: "2027-01-02"
keywords: ["methane", "Gaussian puff", "Ornstein-Uhlenbeck", "gusts", "Taylor 1921", "meandering", "snapshot", "ensemble mean"]
---

+++ {"part": "abstract"}

One picture of a plume isn't the plume of the textbook. To make pictures ourselves, we need puffs with random paths. We describe a gust by two numbers, its strength and its memory, and read both from the wind at a site in Colorado: a quarter of the wind, and 4.8 minutes. An old law by G. I. Taylor turns them into the swing of a plume. It says 212 m at 1 km. In 400 simulated pictures, which know nothing of that site, it's 215 m. From 2 km on the law goes too far. Then we ask who shares a gust: all puffs at the same moment, each puff for life, or each puff once at the start. In the simulation the first wins, if the fit may choose the gusts. On 545 real plumes what wins is a plain random walk, and they can't tell us who shares a gust. plumax's own setting moves the puffs by 2.7 m and is no use for pictures. And one picture is a poor guess of the mean: it's off by 1.4 times the plume's own size, and the mean of 16 pictures is still off by half.

+++

(ftm-random-paths-problem)=
## The problem

In [4.2](#ftm-film) we had a mast next to the pipe, and it told us how the wind had changed. Most leaks have no mast. You get an hourly wind from a weather model, and a picture. The gusts in between are lost.

You can't get them back. But you can say what gusts are *like*, and draw some. That's what you do in the ocean when you put drifters into a model that's too coarse for eddies: you give them random kicks that look like eddies.

With that we can answer the question of this page. **How different is one picture from the mean, and which random paths give pictures like the real ones?**

### Running example: a burst pipeline

The pipeline of [3.4](#ftm-wavy-axis) is back. It lets out 10,000 kg/h on a sunny day, and we have 400 pictures of it from a simulation with a field of eddies. That's our test. For real plumes we take the 545 over landfills that GHGSat's satellites have seen [@dogniaux2025].

(ftm-random-paths-idea)=
## The idea

**ELI5: ducks on a river.** You let a rubber duck go from a bridge, once a day. Each day it lands somewhere else, because the swirls are different. After a year you know where ducks end up: a smooth bell. But no single duck tells you that. Now let a hundred ducks go on one day, one after the other. They make a wavy line, because the ones next to each other ride the same swirl.

:::{prf:algorithm} A plume with random paths
:label: ftm-random-paths-alg

**Input:** the mean wind $U$, the strength of the gusts $\sigma_u$, and their memory $\tau$.

1. Draw a gust $u'(t)$ that forgets itself after a time $\tau$ ([Step 1](#ftm-random-paths-step-1)).
2. Let a puff go every few seconds, with the mean wind.
3. Push every puff in the air with the gust of the moment ([Step 3](#ftm-random-paths-step-3)).
4. Give the puffs the width of a *picture*, and add them up.
5. For the mean plume, do it again with other gusts, many times ([Step 5](#ftm-random-paths-step-5)).
:::

(ftm-random-paths-gust)=
## A gust has a memory

(ftm-random-paths-step-1)=
### Step 1: How strong, and how long?

If each second had its own random wind, a puff would hardly move: the kicks would cancel. And if a gust never ended, the puff would fly off in a straight line. Real gusts are in between. The simplest rule with a memory is the **Ornstein–Uhlenbeck process**:

$$
du' = -\frac{u'}{\tau}\,dt + \sigma_u \sqrt{\frac{2}{\tau}}\;dW
$$

The first part pulls the gust back to zero, in a time $\tau$. The second part kicks it. In statistics it's an AR(1) process, and it's also a Gaussian process with an exponential kernel. So two gusts that are a time $t$ apart are alike by $e^{-t/\tau}$.

To get $\sigma_u$ and $\tau$ we ask METEC, the test site in Colorado, where several sensors measure the wind. (The record is the middle value of them, minute by minute.) We take 1,364 hours with more than 1.5 m/s, and in each the wind across the hour's mean direction.

::::{figure}
:label: fig-ftm-random-paths-gust

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "gust",
  "alt": "How alike the wind across the mean is, some minutes later. It falls to 0.76 after one minute and 0.35 after five, and goes below zero after 15. The simple law with 4.8 minutes follows it for about ten minutes"
}
:::

The memory of gusts at METEC.
::::

- **Strength:** 25 % of the mean wind in the middle hour. In 8 of 10 hours it's between 11 and 51 %.
- **Memory:** 4.8 minutes. That's when $1/e$ is left.

The law fits for ten minutes. After that the real curve goes below zero, and it has to: we took out each hour's mean, so an hour that starts on the left must end on the right. That also makes both numbers too small. A gust that really lasts 7 minutes looks like 4.8 in an hour's record, and 11 % weaker than it is. And the record has one value a minute, so quick gusts aren't in it at all. We'll meet both gaps again.

One more thing to know if you've worked with drifters and moorings. These sensors stand still and see gusts go by. A puff travels with them, and for it a gust lasts longer. We use the number from the ground, since we have no other.

(ftm-random-paths-step-2)=
### Step 2: How far does a puff stray?

While a puff rides one gust, it strays in a straight line. Once it has met many gusts, it does a random walk. In 1921 G. I. Taylor wrote down the whole way from one to the other [@taylor1922]. With $L = U\tau$, the way that the wind goes in the memory of a gust, and with $i = \sigma_u / U$, the spread at distance $x$ is

$$
\text{sd}[y] = i \, L \, \Big[\, 2 \Big( \frac{x}{L} - 1 + e^{-x/L} \Big) \Big]^{1/2}
$$

Close to the leak it's $i\,x$, a straight line. Far away it grows with the root of $x$.

::::{figure}
:label: fig-ftm-random-paths-walks

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "walks",
  "alt": "The paths of twelve puffs over 4 kilometres, for gusts of 25 percent of the wind that last for 1,000 metres. They fan out smoothly. At 1 kilometre a puff is off the line by 214 metres, one standard deviation"
}
:::

Twelve puffs, each on another day. Make the gusts short, and the paths become jagged.
::::

If you've worked with drifters, this is the law for their spread around the mean current, first like $t$ and then like $t^{1/2}$.

Now the test. METEC gives $i = 0.25$ and, with the 3.5 m/s of the pipeline's gas, $L$ = 1,000 m. We don't fit anything. How far does the middle of the burst pipeline's plume swing in our 400 pictures?

::::{figure}
:label: fig-ftm-random-paths-stray

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "stray",
  "alt": "How far the middle of the plume swings against the distance. The simulation and the law lie on top of each other up to 1 kilometre, at 215 and 212 metres. At 4 kilometres the simulation has 412 and the law 605. plumax's own setting is a flat line near zero"
}
:::

The swing of the middle in 400 pictures, and what the wind at METEC says.
::::

| Swing of the middle | Simulated | METEC and Taylor | Same, corrected for the hour |
|---|---|---|---|
| at 500 m | 118 m | 112 m | 130 m |
| at 1 km | 215 m | 212 m | 249 m |
| at 2 km | 318 m | 370 m | 451 m |
| at 4 km | 412 m | 605 m | 770 m |

**Up to 1 km two numbers from a wind record come close.** Part of that is luck. The sensors stood in Colorado in spring, the eddies came from a computer, and the strength of the gusts differs by more than a factor of four between hours: for 8 of 10 hours the law gives something between 99 and 440 m. It's also mostly a test of the strength. At 1 km the plume is as long as one gust, and with gusts that never end the law would say 246 m. The last column repairs what the hour's mean took away, and there the match is a bit worse.

From 2 km on the law goes too far either way. Our guess: the law lets a gust push the plume for kilometres, and the simulated eddies have a largest size.

(ftm-random-paths-who)=
## Who shares a gust?

(ftm-random-paths-step-3)=
### Step 3: Three ways to give gusts to puffs

Taylor's law is about single puffs on different days. A picture shows many puffs on one day, and for them there's a choice to make:

- **All share it.** At each moment every puff in the air feels the same gust. That's what you get from one mast, as in [4.2](#ftm-film).
- **Each keeps its own.** A puff takes the gust that it left with and keeps it for life. It's the straight flight of a thrown ball.
- **Moved once, at the start.** Each puff gets one random push when it leaves, and none after that. That's what `OUTurbulence` in plumax does.

The third way has the right idea for the waves, since neighbours get similar pushes. But the swing is the same at 100 m and at 5 km, and plumax's own setting gives 2.7 m. For this plume you'd need 215 m, and then the plume already swings that much at the pipe.

::::{figure}
:label: fig-ftm-random-paths-share

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "Pictures of the burst pipeline from above, 5.7 kilometres long. In the world of eddies it is a torn, wavy ribbon. With a shared gust it is a smooth wavy band, and when each puff keeps its own gust it is broad and smeared. All three means are wide cones"
}
:::

One burst pipeline in three worlds, four pictures each, and the mean of 400.
::::

For the puffs we used METEC's gusts, and we borrowed the width of a puff from the simulated pictures. So the widths are only a test of whether the paths keep them:

| At 1 km | One picture | Swing | Mean |
|---|---|---|---|
| simulated eddies | 57 m | 215 m | 222 m |
| all share a gust | 61 m | 216 m | 225 m |
| each keeps its own | 169 m | 264 m | 313 m |

When each puff keeps its own gust, the puffs fan out like shot, and the ribbon is three times too wide. When all share it, a ribbon stays a ribbon.

(ftm-random-paths-step-4)=
### Step 4: Ask real plumes

Each of the three ways says how the middle of a plume should wave along $x$. So each is a prior on curves, as in [3.4](#ftm-wavy-axis-step-4), and we can ask which one makes real plumes least surprising. We learn strength and memory on one half of the landfills, and test on the other half, both ways round.

::::{figure}
:label: fig-ftm-random-paths-judged

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "judged",
  "alt": "How many nats a plume each kind of gust is behind the best one, on 545 real plumes. Moved once at the start 0.6, each keeps its own 5.2, all share it with the memory of METEC 5.4, all as at METEC 23, and a straight line 59"
}
:::

How far each way is behind "all share it, strength and memory learned", for real and simulated plumes. Less is better.
::::

"All share it" comes first, on the real plumes and on the simulated ones. But look at *what* the fit has learned before you cheer. On the real plumes its gusts are 2.2 times as strong as the wind, and they last for 10 m. That's no gust. It's a plain random walk, the same winner as in [3.4](#ftm-wavy-axis-step-5).

So we hold the memory fixed and let the fit learn only the strength:

| A shared gust that lasts for | Behind the best, nats a plume |
|---|---|
| 50 m | 0.3 |
| 100 m | 1.1 |
| 200 m | 2.4 |
| 400 m | 3.8 |
| 1,000 m, as at METEC | 5.4 |

With the memory of METEC, "all share it" does no better than "each keeps its own" (5.2), and worse than "moved once" (0.6). And even there the fit wants gusts 1.5 to 1.7 times as strong as the wind. **These real plumes want small, sharp wiggles. They can't tell us who shares a gust.** A wind record with one value a minute can't see wiggles that take seconds. And with nothing learned but the noise, METEC's gusts are 23 nats behind, though still 36 better than a straight line.

In the simulation "all share it" is well ahead, if the fit may choose the gusts. "Moved once" is 30 nats behind and "each keeps its own" 37. Hold the memory at METEC's, and it's still the best of the rest, 9 behind, but again with gusts twice as strong as the wind. Take the strength from METEC too, and it's 98 behind. Only the straight line is worse.

Why is the lead so much smaller on the real plumes? Length is a part of it: the middle one of them is 2.4 km long, and we see more than 5 km of the simulated ones. If we cut the simulated plumes at 2.4 km, "moved once" is still 13.5 nats behind, and at 1.2 km 6.7. So real plumes also differ in other ways. They come from many sites and many winds, and our fit gives them all one rule.

Even in the simulation the winner isn't quite right. It learns gusts that last for 80 m, and with them a plume should swing by 360 m at 1 km and by 741 at 4 km. The pictures have 215 and 412. It gets the wiggles right and pays for it with the swing. One gust with one memory can't do both.

**And "all" can't be the whole truth.** In the film of [4.2](#ftm-film-step-5) the gas 1 km away went at half the speed of the mast's wind. A gust has a size. Puffs close together share it, and puffs a kilometre apart don't. To get that you need a field of eddies, not one random number per moment, and that's [chapter 6](#ftm-ch6).

(ftm-random-paths-mean)=
## One picture and the mean

(ftm-random-paths-step-5)=
### Step 5: How many pictures make a plume?

Now we can answer the question from the start. We take a strip across the plume at 1 km, average some pictures, and compare with the true mean. We know that one only from 400 pictures, so we correct for it. "Off" means the whole difference in the strip over the whole of the mean, root mean square.

::::{figure}
:label: fig-ftm-random-paths-average

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "average",
  "alt": "How far the mean of some pictures is from the mean of 400, at 1 kilometre, as a share of the plume's own size. One picture is off by 142 percent, 4 by 97, 16 by 54, 64 by 26 and 128 by 20. Puffs that share a gust do a little better from 2 pictures on"
}
:::

The error of a mean of 1 to 128 pictures, in the middle case and in 8 of 10 tries.
::::

One picture is off by 142 % of the plume's own size. That's worse than saying "there's no plume", which is off by 100 %. It isn't a broken picture. It has the gas in one place, and the mean has it everywhere. With 16 pictures you're still off by half, and with 64 by a quarter.

These pictures are independent of each other. Real ones must be far enough apart for that. With gusts like these, Taylor's law with the corrected memory says how alike the swing at 1 km still is: 0.91 after two minutes, 0.63 after five, 0.31 after ten and 0.15 after a quarter of an hour. So two pictures a minute apart are nearly the same picture, and after about ten minutes you get a new one. An hour above one site gives you about a handful.

So what should you do with a single picture?

- **Don't fit the mean plume to it pixel by pixel.** The error isn't noise. It's the path.
- **Use what the path doesn't change.** The gas in the whole plume is the same wherever the ribbon swings, and so is the gas per metre, as long as the gusts push sideways. That's why the methods of [chapter 19](#ftm-ch19) add up first.
- **Or make the path a part of the fit,** with a prior like the ones here. See [20.1](#ftm-fit-plume).

(ftm-random-paths-step-6)=
### Step 6: What's still missing

Look again at the two kinds of pictures. The puffs make a band with even gas. The eddies, and the real plumes, have lumps. To put a number on it, we take the gas per metre along each plume between 200 m and 1.2 km, and ask by what factor it swings around a smooth line.

::::{figure}
:label: fig-ftm-random-paths-lumps

:::{anywidget} figures/random_paths.mjs
:css: figures/start.css

{
  "figure": "lumps",
  "alt": "By how much the gas per metre swings along a plume. Real plumes over landfills 29 percent in the middle case, simulated eddies 52, puffs with their own gusts 39, and puffs that share a gust 6"
}
:::

The swing of the gas per metre, in the middle plume and in 8 of 10 plumes.
::::

Real plumes swing by 29 % in the middle case, and by 12 to 63 % in 8 of 10. Puffs that share METEC's gusts swing by 6 %. They're too smooth, and we can say why. In [4.2](#ftm-film-step-3) the lumps came from $Q / u$: gas piles up when it leaves in a slow wind. A gust that lasts five minutes changes little over one kilometre, so it makes long swells and no lumps.

Our simulated eddies are lumpier than the real plumes. We thought of the pixels first: GHGSat's numbers come in steps of 50 m, and the simulation's pixels are 30 m. That isn't it. In steps of 60 m the eddies still swing by 51 %. And the noise and the outline of a real picture should add lumps, not take them away. So we don't know why.

**So a row of puffs with random paths gives you about the right swing up to 1 km, a ribbon that stays as narrow as you made it, and lumps that are too weak.** If you train a detector on such plumes, as in [chapter 16](#ftm-ch16), it will learn that plumes are smooth. Real ones aren't.

(ftm-random-paths-code)=
## The code

The gust, the two ways to hand it out, and Taylor's law, in NumPy. At the end we ask plumax's `OUTurbulence` how far it moves a puff. With 400 draws the swing at 1 km comes out as 207 m for 217 by the law. That's the luck of the draw.

:::{dropdown} Draw gusts, move puffs, and check Taylor's law
```python
import numpy as np
from plumax.gauss_puff import OUTurbulence

GUST, KEEPS = 0.25, 1000.0                     # share of the wind; m that a gust lasts
WIND, EVERY, COUNT = 3.5, 10.0, 400            # m/s; s between two puffs; pictures
rng = np.random.default_rng(1)
times = np.arange(0.0, 1500.0, EVERY)          # when each puff is let go, the oldest first
age = times[-1] + EVERY - times


def gusts():
    """Ornstein-Uhlenbeck by its exact step: one gust for every time, in COUNT worlds."""
    keep = np.exp(-EVERY * WIND / KEEPS)
    g = rng.normal(size=(COUNT, len(times)))
    for k in range(1, len(times)):
        g[:, k] = keep * g[:, k - 1] + np.sqrt(1 - keep**2) * g[:, k]
    return GUST * WIND * g


g = gusts()
beside = {
    "all share it": np.cumsum(g[:, ::-1], 1)[:, ::-1] * EVERY,  # every gust since it left
    "each keeps its own": g * age,                              # the gust that it left with
}
far = WIND * age
taylor = GUST * np.sqrt(2 * KEEPS**2 * (far / KEEPS - 1 + np.exp(-far / KEEPS)))
for x in (500, 1000, 2000):
    k = np.abs(far - x).argmin()
    swing = {name: round(float(y[:, k].std())) for name, y in beside.items()}
    print(f"{x} m: {swing}, Taylor's law {taylor[k]:.0f} m")

usual = OUTurbulence()                          # one push at the start, and none later
print("plumax's own setting:", round(usual.stationary_std, 1), "m at every distance")
wanted = OUTurbulence(sigma_fluctuations=215 / np.sqrt(286 / 2), correlation_time=286)
print("for 215 m at 1 km:", round(wanted.sigma_fluctuations, 1), "m/√s gives", round(wanted.stationary_std), "m")
```
:::

The setting of `OUTurbulence` is in m/√s, so it isn't the strength of a gust in m/s. Multiply it by the root of half the memory, and you have the push in metres. To use it in `simulate_puff`, hand it over as `turbulence=`, with a seed.

(ftm-random-paths-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one strength and one memory | slow turns and quick wiggles at once | paths that are too smooth or too straight | a sum of two gusts, or eddies |
| all puffs share a gust | plumes longer than an eddy, 1 to 2 km here | a swing that grows too far | a field of eddies, [chapter 6](#ftm-ch6) |
| gusts are the same at every height | tall plumes, clear nights | the top goes another way than the bottom | particles, [chapter 5](#ftm-ch5) |
| gusts are a fixed share of the wind | calm air | the mean wind is zero and the share is endless | a strength in m/s |
| the weather at METEC is the weather at the leak | another season, another place | a swing that's off by a factor of two | measure it there |

If you remember one thing: **a gust has a strength and a memory, and with these two you know how far a plume swings. But one picture is one draw. Never ask it to look like the mean.**

That's the end of the puffs. Next, we take the gas apart further, into particles that each have their own turbulence: [chapter 5](#ftm-ch5).

(ftm-random-paths-words)=
## Words and symbols

:::{dropdown} Words

- **$u'$**: a gust, the wind minus its mean, in m/s.
- **$\sigma_u$**: the strength of the gusts, one standard deviation, in m/s. Divided by the wind it's $i$, the intensity.
- **$\tau$**: the memory of a gust, in s.
- **$L$**: the way that the wind goes in the time $\tau$, in m.
- **$dW$**: random noise, a new kick in every moment.
- **Ornstein–Uhlenbeck process**: a random walk on a spring: kicks push it away, and it's pulled back.
- **Swing**: how far the middle of the plume is off the mean wind's line, one standard deviation over many pictures.
- **Nat**: a unit of surprise. A model that's 1 nat a plume better gives each new plume a 2.7 times higher chance.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-gaussian-puff/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-gaussian-puff). The wind in Colorado comes with the code [FastGaussianPuff](https://github.com/Hammerling-Research-Group/FastGaussianPuff) [@jia2025], under MIT. The plumes over landfills are from GHGSat, published by [Dogniaux and others](https://zenodo.org/records/16641834) under CC BY-NC-SA 4.0. We show numbers worked out from their pictures, and not the pictures.
