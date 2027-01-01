---
title: "16.4 · Matched filter or network? Score them fairly"
subtitle: "Follow the methane · find the gas"
short_title: "16.4 Filter or network?"
description: "A new detector always beats an old one in its own paper. Here both get the same scenes, the same leaks and the same number of false finds, the old one gets its best form, and the network is trained three times."
label: "ftm-fair"
date: "2027-01-01"
keywords: ["methane", "matched filter", "U-Net", "fair comparison", "false alarms", "paired test", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

We put the same leaks into a desert, a city and fields that no network has learned from, and allow every detector the same number of false finds. In the city, at ten false finds, the network finds half of the leaks of 190 kg/h, against 352 for the best simple detector and 581 for the filter. But without the two extra maps that it gets, most of that lead is gone. In the desert, the simple detector is just as good, 183 against 205. And at three false finds, these networks lose on all three grounds. So the answer depends on the ground, and on how many false finds you can live with.

+++

(ftm-fair-problem)=
## The problem

Papers on plume detectors often end with a table, and the new network wins it. Then you run it yourself and it doesn't. Nobody has to have lied. It's just very easy to give the new method a better chance than the old one.

Ocean modellers know this from the other side. A new forecast beats "persistence" easily, as long as persistence is yesterday's map at the wrong resolution.

**Should you use a network to find methane, or is a good filter enough?** We can only answer that if both play by the same rules.

### Running example: a desert, a city and fields

The three scenes of chapters 12 and 13: Syria, Buenos Aires and Flevoland. None of them was used for training.

(ftm-fair-idea)=
## The idea

**ELI5: the same exam.** You want to know who reads better, Ana or Ben. Ana gets a newspaper in good light and Ben gets a doctor's handwriting in the dark. Ana reads better! To find out something about Ana and Ben, and not about the light, give them the same page, the same lamp, and the same time.

:::{prf:algorithm} A fair comparison
:label: ftm-fair-alg

**Input:** detectors, and scenes that none of them has learned from.

1. Give every detector the same promise, so many false finds ([Step 1](#ftm-fair-step-1)).
2. Bring the strongest rival, not the weakest ([Step 2](#ftm-fair-step-2)).
3. Use the same leaks for all, and compare leak by leak ([Step 3](#ftm-fair-step-3)).
4. Sort the leaks: by size, by ground ([Step 4](#ftm-fair-step-4)).
5. Train again, and see if the winner still wins ([Step 5](#ftm-fair-step-5)).
:::

(ftm-fair-rules)=
## The same rules

(ftm-fair-step-1)=
### Step 1: One promise

A detector's score means nothing on its own. 2.6 noises, 50 % or a cosine of 0.4 can't be compared. What can be compared is what a detector does to the people who read its list. So every detector makes the same promise: **at most ten false finds in the clean ground of this scene.** Each gets the line that just keeps it.

This is one point of a curve. Somebody who sends a plane to each find wants three false ones. Somebody who checks them on a screen can live with thirty. So we ask for all three.

(ftm-fair-step-2)=
### Step 2: The strongest rival

Here are the four that play:

- **The filter** that chapter 13 starts from: on the logarithm of the light, with a zero for each detector column.
- **Heavy tails**, the strongest simple detector of [13.6](#ftm-heavy-tails): strange pixels count less. It has $\nu = 30$, which we chose in chapter 13 by looking at leaks in this same city. So it has a small advantage there.
- **Heavy tails, blurred**: the same map, smoothed over neighbours with a width of 0.7 pixels. This costs one line of code, and it's important. The network's trick is to look at neighbours. If blurring does the same job, you don't need a network.
- **The network** of [16.2](#ftm-unet): trained on deserts for the desert, on cities for the city, and on both for the fields.

::::{figure}
:label: fig-ftm-fair-race

:::{anywidget} figures/fair.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "The share of leaks that are found against their size, for four detectors. In the city at ten false finds the network's curve lies far to the left of the others and crosses one half at 190 kilograms an hour, heavy tails at 352 and the filter at 581. In the desert the four curves are close together"
}
:::

Pick a ground, then a promise. "Published shapes" means that the leaks have the shapes of the seven Syrian plumes from [16.1](#ftm-implant-step-4).
::::

In the **city**, at ten false finds, the network wins clearly. Of the leaks of 253 kg/h, it finds 64 %. Heavy tails find 23 %, the blurred map 25 %, and the filter 8 %. So it isn't just the smoothing: a blur of 0.7 pixels does nothing here.

In the **desert**, it doesn't win. Half are found at 205 kg/h with the network, 183 with heavy tails and 177 with the blurred map. On the **fields** it's 308, against 324 for the blurred map, and that's within the error.

With **published shapes** everybody needs larger leaks, as in 16.1. In the city the network has 353, and both simple ones 624. In the desert the three are level: 303, 295 for heavy tails and 277 for the blurred map. (The filter's 402 was 393 in [16.1](#ftm-implant-step-4), with the same shapes and eight times as many leaks.)

Would we have seen this with the neat plumes of chapter 13? Only partly. With smooth leaks in the city it's 256 against 292. So the lead is largest on plumes that don't look like a neat cone. But our network learned from ragged ones, so part of this may just be that it meets what it knows.

Here are the same numbers, sorted by promise:

::::{figure}
:label: fig-ftm-fair-promise

:::{anywidget} figures/fair.mjs
:css: figures/start.css

{
  "figure": "promise",
  "alt": "The leak found half of the time by three detectors at three, ten and thirty false finds, and at ten on the upside-down map. The network is behind heavy tails at three and ahead at thirty on all three grounds"
}
:::

The leak that each detector finds half of the time, for three, ten and thirty false finds.
::::

**At thirty** false finds the network is ahead everywhere: 150 against 256 in the city, 120 against 145 in the desert, 212 against 238 on the fields.

**At three** it's behind heavy tails everywhere: 1,090 against 426 in the city. Its surest mistakes are *very* sure. To keep only three, its line has to climb nearly above them, and then it throws away most real plumes too. In the desert these mistakes are the faint clouds that we met in [16.2](#ftm-unet-turned), and we think they're gas. In the city we don't know what they are. It isn't a law of nature, though: the network that learned from both kinds of ground gets 384 there.

The last three rows count false finds on the **upside-down** map. In the desert the network now wins, 106 against 134, because its clouds aren't held against it. In the city it's 186 against 240, but the two other trainings give 293 and 226, so call it even. On the fields it loses, 737 against 563. There the ground itself leans to one side: the network marks 25 things upside down and 6 as it is. We think it's the crops, which would have to look like the *opposite* of methane. The trick needs ground that's as often above zero as below, and these fields aren't.

(ftm-fair-step-3)=
### Step 3: Leak by leak

Two detectors can find the same *number* of leaks and not the same leaks. Since all of them saw the very same leaks in the very same places, we can look at each one:

::::{figure}
:label: fig-ftm-fair-who

:::{anywidget} figures/fair.mjs
:css: figures/start.css

{
  "figure": "who",
  "alt": "For each size of leak, the share that both detectors find, that only the network finds, that only heavy tails find, and that nobody finds. In the city there is a wide band of leaks that only the network finds, and almost none that only heavy tails find"
}
:::

The network against heavy tails, at ten false finds.
::::

We have 96 places and 11 sizes, so 1,056 tries. In the **city**, heavy tails find only 3 that the network misses. The other way round it's 170. If you redraw the 96 places, the ratio of the two half-found leaks stays between 0.51 and 0.59 in 8 of 10 draws.

In the **desert**, with 72 places, each finds some that the other misses: 34 for the network and 58 for heavy tails. There the ratio is between 1.0 and 1.2. You'd need more leaks to be sure that heavy tails are better, and you can be fairly sure that the network isn't.

This is what the same leaks are good for. With different leaks for each, luck with the places would blur both answers.

(ftm-fair-hard)=
## The hard cases

(ftm-fair-step-4)=
### Step 4: Sort by ground

::::{figure}
:label: fig-ftm-fair-under

:::{anywidget} figures/fair.mjs
:css: figures/start.css

{
  "figure": "under",
  "alt": "The leak found half of the time by heavy tails and by the network, for three thirds of the leaks. In the city both need larger leaks on strange ground, and the network needs smaller ones than heavy tails in each third"
}
:::

The leaks are sorted into three equal groups, by what was under them before we put them in.
::::

In the **city**, both do worse on the strangest third of the ground: 402 against 324 to 335 for heavy tails, and 253 against about 175 for the network. But the network is ahead on all three thirds, so it doesn't win by being good on easy ground only. Brightness matters less: dark ground is the hardest for both.

In the **desert** nothing stands out. On the **fields** each group has only 16 leaks, so the order there doesn't mean much. You can see that in the wide bars.

(ftm-fair-step-5)=
### Step 5: Train it again

A filter gives the same answer each time. A network starts from random weights and sees its tiles in a random order. So "the network" is really a whole family, and you've met one member. Here are three:

::::{figure}
:label: fig-ftm-fair-fooled

:::{anywidget} figures/fair.mjs
:css: figures/start.css

{
  "figure": "fooled",
  "alt": "The leak found half of the time at ten false finds, for three trainings of the network and for the blurred heavy tails. In the city the three trainings give 190, 211 and 220 kilograms an hour and the rival 376. In the desert they give 205, 200 and 207 and the rival 177. With the filter's map alone it is 325 and 186"
}
:::

The same code, the same data, three random starts. The last row is a network that sees only the filter's map.
::::

At ten false finds the three agree: 190, 211 and 220 in the city, and 205, 200 and 207 in the desert. So the results above aren't luck with the start. We showed the first training everywhere, which is the best of the three in the city.

At **three** false finds they don't: 1,090, 510 and 494 in the city, and 778, 551 and 302 in the desert. At three, the first one happens to be the worst. None of the six beats heavy tails there, with 426 and 188. But if we had trained once more and told you only about the best one, the network would look twice as good.

**What does it win with?** The last row sees only the filter's map, and no strangeness and no brightness. In the desert it's as good as the others, 186. In the city it needs 325, and heavy tails 352. So in the city, *shape alone* gives a small lead. The large one comes from looking at shape, strangeness and brightness together. Heavy tails also know how strange a pixel is, but only one pixel at a time. (We trained this one once.)

(ftm-fair-ways)=
## Five ways to fool yourself

| You do this | And this happens | We saw it here |
|---|---|---|
| compare at each one's own default line | the one that shouts more finds more | at 50 % the network finds leaks of 120 kg/h in the desert, the filter at 2.6 noises 231. But it also leaves 30 false finds, and the filter 11. At ten for both it's 205 |
| take a weak rival | the new one wins by a lot | against the filter the network cuts the leak to a third in the city, 581 to 190. Against heavy tails it's 352 to 190 |
| report one average over all leaks | large leaks hide the small ones | above 900 kg/h all four find nearly everything in the desert. All the difference is between 100 and 500 |
| train once | luck looks like skill | 1,090, 510 or 494 kg/h in the city at three false finds, from the same code |
| count pixels | one big plume outweighs fifty small ones | that's why we count leaks |

(ftm-fair-answer)=
## So, which one?

| You have | Use | Because |
|---|---|---|
| a desert, or any calm ground | heavy tails, maybe blurred | as good at ten false finds, needs no training, and you can explain every find |
| a city | a network trained on other cities | half the leak at ten false finds |
| few people to check, so three false finds | heavy tails | the network's surest mistakes are too sure |
| time to look at thirty | the network | it's ahead on all three grounds |
| no training ground like your scene | heavy tails, or a network trained on many grounds | a network from the wrong ground may lose its lead, and one from made-up noise loses everything, [16.3](#ftm-labels-step-1) |

And it isn't really "or". Our network reads the filter's map. Without a good filter there's nothing to read. **First a good map, then a network that looks at it.**

Others see a similar trade. STARCOP's network [@ruzicka2023], on real plumes from an airborne camera, raised false alarms in 42 % fewer of the empty tiles than the filter, and found slightly fewer of the weak plumes.

(ftm-fair-code)=
## The code

The block compares two detectors on a made-up map: each pixel on its own, and a blurred map. Each gets its own line, both get the same leaks.

:::{dropdown} A fair comparison, leak by leak
```python
import numpy as np
from scipy.ndimage import gaussian_filter, label

rng = np.random.default_rng(0)
R, C = 200, 300
ground = rng.standard_t(5, size=(R, C))                        # a clean map with heavy tails


def finds(m, line, touch=5):
    """Groups of at least `touch` touching pixels above the line, numbered."""
    names, _ = label(m > line)
    return np.isin(names, np.flatnonzero(np.bincount(names.ravel()) >= touch)[1:])


def fair_line(method, allowed):
    """The lowest line that leaves so many false finds in the clean ground."""
    m = method(ground)
    for z in np.linspace(m.max(), 0, 2000):
        if label(finds(m, z))[1] > allowed:
            return last
        last = z


y, x = np.arange(-6, 7)[:, None], np.arange(1, 31)
plume = np.exp(-0.5 * (y / (0.7 + 0.1 * x)) ** 2) / (0.7 + 0.1 * x)
places = [(rng.integers(0, R - 13), rng.integers(0, C - 30)) for _ in range(60)]
methods = {"pixel by pixel": lambda m: m, "blurred": lambda m: gaussian_filter(m, 1.0)}
size = [1, 1.3, 1.6, 2, 2.5, 3]
got = {}
for name, method in methods.items():
    line = fair_line(method, allowed=3)                        # each method gets its own line
    old, got[name] = finds(method(ground), line), np.zeros((60, len(size)), bool)
    for i, (r, c) in enumerate(places):                        # and the very same leaks
        for k, s in enumerate(size):
            m = ground.copy()
            m[r : r + 13, c : c + 30] += s * plume
            new = finds(method(m), line) & ~old
            got[name][i, k] = new[r : r + 13, c : c + 30].any()
    print(f"{name:15s} line {line:.2f}  found", "  ".join(f"{v:4.0%}" for v in got[name].mean(0)))
a, b = got.values()
print("only the blurred one:", (b & ~a).sum(0), " only the other:", (a & ~b).sum(0))
```
:::

(ftm-fair-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know which finds are false | real leaks that nobody published | the better detector is punished for finding them | the upside-down map, [16.2](#ftm-unet-turned) |
| the leaks look like real ones | always, a little | the network, which knows our plumes, looks too good | published shapes |
| one scene per kind of ground | always | a difference between scenes looks like one between detectors | more scenes |
| it's the shape that wins | the network also sees strangeness and brightness | without them, most of its lead in the city is gone | the network that sees one map only, [Step 5](#ftm-fair-step-5) |

If you remember one thing: **fix the false finds, bring the best rival, use the same leaks. Then the numbers mean something.**

That's the end of the chapter, and of the part on finding the gas. We have a map that says where the gas probably is. Drawing the plume, with an edge and a source, is the job of [chapter 17](#ftm-ch17).

(ftm-fair-words)=
## Words and symbols

:::{dropdown} Words

- **False find**: five touching pixels above the line in clean ground.
- **Half found**: the size of leak that a detector finds half of the time. Smaller is better.
- **Paired comparison**: both detectors see the same leaks in the same places, so luck with the places cancels.
- **$\nu$**: the degrees of freedom of the $t$ law in heavy tails.
- **kg/h**: the size of a leak, always in a wind of 3 m/s on this page.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-learned-detectors/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-learned-detectors). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their outlines are by Carbon Mapper and come with Planet's scenes.
