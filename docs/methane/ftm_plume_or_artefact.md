---
title: "34.2 · Real plume or artefact? The second model"
subtitle: "Follow the methane · the planet's plumes"
short_title: "34.2 Plume or artefact?"
description: "Bright rock, lakes and coastlines make shapes that look like methane plumes. The network that scans the world can't tell them apart. A second model can, since it looks at what lies under the gas. Its best clue: real gas doesn't spoil the fit of the light. Its worst trap: the map."
label: "ftm-plume-or-artefact"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "artefact", "random forest", "chi-square", "Shapley values", "spatial cross-validation"]
---

+++ {"part": "abstract"}

The network of 34.1 made 10,318 finds in a year of TROPOMI. Many are no plumes. A shape in the methane can also come from the ground below it, and the network sees only the methane. So we ask a second model, and we give it 25 clues about the wind, the ground, the haze and how well the retrieval fitted the light. We test it on 843 tiles that people have labelled. The first network tells a real plume from a false one in 67 % of all pairs, which isn't much better than a coin. The second model does it in 92 %, at places that it has never seen. One group of clues helps most: where the light fits badly under the gas, it's an artefact. We also show a trap. A model that knows nothing but latitude and longitude gets 93 % if you test it carelessly. After the second model, 4,811 finds are left. But on the ice of Greenland, where nobody has a leak, it still believes one false find in four.

+++

(ftm-plume-or-artefact-problem)=
## The problem

In [34.1](#ftm-scan-the-world) a network looked at 723,269 tiles of methane and made 10,318 finds. It learned from tiles with and without the shape of a plume. But a shape isn't a plume.

TROPOMI doesn't measure methane. It measures light, and a retrieval turns light into methane ([chapter 15](#ftm-ch15)). If something else changes the light and the retrieval doesn't know about it, the methane comes out wrong. Dark water beside bright sand, a salt pan, smoke: all of them can draw a shape that looks just like a plume.

**How do you tell a plume from a trick of the ground?**

### Running example: the world

People have sat down and labelled 843 tiles of 2020 by hand [@schuit2023]. An earlier network had picked most of them as plumes. 444 are real, 341 are artefacts, and in 58 there's nothing. Each tile is 32 by 32 pixels, about 200 km wide, and it comes with the fields that the retrieval used and made.

(ftm-plume-or-artefact-idea)=
## The idea

**ELI5: a face in the clouds.** You see a face in a cloud, and it's a good face. You can't tell from the face alone that it's not real. So you ask other questions. Is it where a head would be? Does it turn when the wind turns? A plume that is real has gas, and only gas. It starts somewhere, it goes with the wind, and it doesn't care whether the ground below is bright or dark. A false one follows the ground.

```
 real plume          artefact

 methane  ░▒▓▒░      methane  ░▒▓▒░
 ground   ─────      ground   ▁▂▇▂▁
 misfit   ─────      misfit   ▁▃▇▃▁

 nothing else        everything has
 has its shape       the same shape
```

If you have worked with altimeters, you know this well. A bump in sea level with a bump of the geoid right under it isn't an eddy.

:::{prf:algorithm} A second opinion
:label: ftm-plume-or-artefact-alg

**Input:** a find of the network, with all fields of the retrieval around it.

1. Find the patch: the pixels around the loudest spot that lie 1.5 spreads above the tile ([Step 1](#ftm-plume-or-artefact-step-1)).
2. Write down 25 clues: the patch, and how the methane goes along with the other fields.
3. Ask a random forest that has learned from labelled tiles ([Step 3](#ftm-plume-or-artefact-step-3)).
4. Test it only at places that it has never seen ([Step 4](#ftm-plume-or-artefact-step-4)).
5. For a find that matters, ask which clues decided ([Step 5](#ftm-plume-or-artefact-step-5)).
:::

(ftm-plume-or-artefact-clues)=
## Clues

(ftm-plume-or-artefact-step-1)=
### Step 1: Look under the gas

::::{figure}
:label: fig-ftm-plume-or-artefact-pair

:::{anywidget} figures/plume_or_artefact.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "Three finds that a second model calls plumes and that are on the published list, and three that it calls artefacts and that are not. For each, a map of the methane, of the misfit and of the brightness of the ground, with a box around the patch of the find. In the boxes of the plumes the misfit is pale or mixed. In the boxes of the artefacts it's higher than around them"
}
:::

Six clear cases of 2021: three that the second model calls plumes and people have published, and three that it calls artefacts and nobody has.
::::

Flip through them, and look into the box. Under the plumes, the misfit has its own pattern, and it doesn't care about the box. Under the artefacts, it's high just there. We picked the artefacts for a high misfit in the box, and most finds are not this clear.

What is the misfit? The retrieval bends its model of the air until the light it predicts looks like the light it saw. What remains is $\chi^2$, the sum of the squared differences, each over its noise. Real methane is in the model. So even a lot of it gives a good fit. A strange rock isn't in the model. The retrieval does what it can, with a bit of wrong methane, and the fit stays bad.

(ftm-plume-or-artefact-step-2)=
### Step 2: Turn that into numbers

For each of the other fields $f$ (misfit, brightness, air pressure, haze) we ask the same three things. Does it go along with the methane over the whole tile? Does it near the patch? And is it higher in the patch than around it? The first two are correlations,

$$
r_f = \frac{\sum_i (x_i - \bar x)(f_i - \bar f)}{\sqrt{\sum_i (x_i - \bar x)^2 \sum_i (f_i - \bar f)^2}}
$$

where $x_i$ is the methane in pixel $i$. The third is a step, divided by the spread of the field. None of these twelve has a unit, so a new version of the data is less likely to break them. Then there are 13 clues about the patch, its wind and the ground below: how loud, how large, how long, does it lie along the wind, is there a coast.

How good is one clue alone? We take a real plume and a false one and ask how often the clue puts them in the right order. A coin gets 50 %:

| Clue | Right order |
|---|---|
| step of the misfit | 85 % |
| misfit goes along, near the patch | 82 % |
| misfit goes along, whole tile | 78 % |
| height of the loudest spot | 66 % |
| wind is weak | 65 % |
| patch lies along the wind | 64 % |
| no coast, no lake | 37 % |

Look at the last line. We'd have thought that a coast is a sign of an artefact. Among these tiles it's the other way round. Our guess: an earlier step had already thrown out most of the coast, and many cities with landfills lie by the sea. **A clue that everybody believes in still has to be tested.**

(ftm-plume-or-artefact-model)=
## The second model

(ftm-plume-or-artefact-step-3)=
### Step 3: A forest of questions

With 843 tiles you don't train a large network. We take a **random forest**: 300 trees, each with yes-or-no questions such as "is the step of the misfit above 0.8?". Each tree sees other tiles and may pick from other clues, and the answer is the mean over the trees.

Its rivals are a weighted sum of all clues (logistic regression), forests with only some of the clues, the first network, and a forest that knows nothing but where the tile lies.

(ftm-plume-or-artefact-step-4)=
### Step 4: A test that can't be cheated

::::{figure}
:label: fig-ftm-plume-or-artefact-models

:::{anywidget} figures/plume_or_artefact.mjs
:css: figures/start.css

{
  "figure": "models",
  "alt": "The share of pairs of a real and a false plume that each model puts in the right order, at places it has never seen: the forest 92.3 percent, a weighted sum of the clues 88.4, the forest with only the misfit 83.6, without the misfit 88.7, with only the gas 74.2, with only latitude and longitude 87.9, and the first network 66.7. With tiles dealt at random the numbers are higher, and the forest that knows only the place has 92.7"
}
:::

How often a real plume gets the higher score. The second button shows the careless test.
::::

| | Places never seen | Tiles dealt at random |
|---|---|---|
| forest with all clues | 92 % | 94 % |
| weighted sum of all clues | 88 % | 90 % |
| forest, without the misfit | 89 % | 93 % |
| forest, only the misfit | 84 % | 85 % |
| forest, only the ground | 81 % | 88 % |
| forest, only the gas | 74 % | 83 % |
| forest, only latitude and longitude | 88 % | 93 % |
| the first network, as it is | 67 % | 67 % |

Three things to take away.

1. **The first network can't do it.** It has learned what a plume looks like, and these artefacts look like plumes. That's why they're in this set.
2. **The misfit is the best single group.** Alone it gets 84 %, and without it the forest loses most, from 92 to 89 %. But the ground alone gets 81 %, so the groups know much of the same. The authors of the data found the same clue on top of their list.
3. **The map is a trap.** A forest that knows only the place gets 93 % in the careless test. Artefacts bunch: the same salt pan fools the satellite each month. If tiles of one place are in the training set and in the test, the model only has to remember the place. So we deal whole squares of 10° and not single tiles.

Even then the place alone gets 88 %. Large regions are in part all plumes or all artefacts. Adding the place to our clues looks tempting: 95 % in the careless test. At new places it brings nothing, 92 % as before. A model with the map inside would also never believe the first plume in a country where there was none. We leave it out.

In numbers that you can use: if we accept 5 % of the false ones, we keep 61 % of the real ones at new places. If we accept 10 %, we keep 78 %.

And the chances that the forest states are honest, if a bit shy. Of the tiles to which it gave about 80 %, 86 % were real. Of those with about 17 %, it was 5 %.

(ftm-plume-or-artefact-step-5)=
### Step 5: Ask why

A company that gets a letter about its plume will ask how we know. "The forest said so" isn't an answer. So we split the chance into parts, one for each group of clues.

The idea is from game theory. Take the forest's answer for a usual tile, 53 %. Now swap in the clues of our tile, one group after the other, and watch the answer move. The step of a group hangs on which groups went before it. So we try all orders, and take the mean. These are **Shapley values** [@lundberg2017], and together they add up to exactly what the forest says:

$$
p(\text{tile}) = p_0 + \sum_g \phi_g
$$

::::{figure}
:label: fig-ftm-plume-or-artefact-reasons

:::{anywidget} figures/plume_or_artefact.mjs
:css: figures/start.css

{
  "figure": "reasons",
  "alt": "For each of the six finds, how many points each group of clues adds to the usual chance of 53 percent. For the three plumes the misfit adds 23 to 26 points and the ground 6 to 9. For the three artefacts the misfit takes away 21 to 39 points, and no other group more than 9"
}
:::

What moved the forest's answer, in points on the chance of a plume.
::::

For the plumes it's the clean misfit that speaks for them, with a bit of help from the ground. The artefacts fail on the misfit. That's no surprise, since we picked three whose misfit is high under the gas. Others fail for other reasons.

One warning. This tells you what the model looked at. It doesn't tell you what's true. If the model has learned nonsense, the reasons are nonsense as well, only nicely split.

(ftm-plume-or-artefact-year)=
## A year of finds

(ftm-plume-or-artefact-step-6)=
### Step 6: Clean up 2021

Now the forest reads the 10,318 finds of 2021. At a chance above 50 %, **4,811 pass**.

Is that right? We can hold it against the list that people made for the same year, 2,974 plumes, each looked at by an expert:

| | On the published list | Not on it |
|---|---|---|
| finds of the network | 1,810 | 8,508 |
| pass the second model | 89 % | 38 % |

So the forest keeps nine of ten that the experts believe in, and it drops most of the rest. The test helps us, though. The makers of the list had a second model as well, it learned from tiles like these, and it chose what the experts got to see. Among its surest finds, above 90 %, two of three are on the list. Below 30 %, one in fifty.

But 3,206 finds pass and aren't on the list. Are they false? For one part we know it. In [34.1](#ftm-scan-the-world) the network made 3,259 finds in a box around Greenland, which is nearly all ice, and nobody has a leak there. So each of them is false. The forest throws out 2,368, and **891 get through: 27 %**. At the same line, 13 % of the labelled artefacts got through at places that the forest had never seen. On ice it's worse, since none of the labelled tiles taught it ice. A place where you know the answer is the best test there is, and it costs nothing.

For the other 2,300 we don't know. The makers of the list had the same problem. Their two models left them with 4,869 scenes, nearly as many as ours. Then people looked at every one and kept 2,974. **A machine that scans the planet still needs an eye at the end.** What it does is to cut 723,269 tiles to 4,811.

And before the machine, a map helps: leave out snow and ice from the start.

(ftm-plume-or-artefact-code)=
## The code

The labelled tiles are open (90 MB). Two things are quick to check at home: the misfit clue, and the trap with the map.

:::{dropdown} The best clue and the worst trap
```python
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

file = Path("SVC_trainingdata.nc")  # 843 tiles that people labelled (Schuit et al., 2023)
if not file.exists():
    urllib.request.urlretrieve(f"https://zenodo.org/records/13903869/files/{file}?download=1", file)
with netCDF4.Dataset(file) as d:
    read = lambda k: np.ma.filled(d[k][:].astype(float), np.nan)
    gas, misfit, lat, lon = (read(k) for k in ("xch4", "chi2", "latitude", "longitude"))
    real = np.asarray(d["manual_label"][:]).astype(str) == "plume"


def alike(a, b):
    """The correlation of two pictures where both have a reading."""
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


clue = np.array([alike(a, b) for a, b in zip(gas, misfit)])
for name, k in {"real plumes": real, "the others": ~real}.items():
    print(f"{name}: gas and misfit go together with {np.median(clue[k]):+.2f}")
print(f"this clue alone: {roc_auc_score(real, -clue):.2f}")

# a trap: a model that only knows where a tile lies
place = np.stack([np.nanmean(lat, (1, 2)), np.nanmean(lon, (1, 2))], 1)
square = np.unique(np.floor(place / 10), axis=0, return_inverse=True)[1].ravel()
trees = RandomForestClassifier(300, min_samples_leaf=3, random_state=0)
for name, deal in {"at random": KFold(5, shuffle=True, random_state=0), "by squares of 10 degrees": GroupKFold(5)}.items():
    said = cross_val_predict(trees, place, real, groups=square, cv=deal, method="predict_proba")[:, 1]
    print(f"only the place, tiles dealt {name}: {roc_auc_score(real, said):.2f}")
```
:::

It says that gas and misfit go along with +0.04 in real plumes and with +0.44 in the others. And it shows the place at 0.92 if the tiles are dealt at random, and 0.88 by squares.

(ftm-plume-or-artefact-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the labelled tiles look like the world | ice, where there are no labels | 891 "plumes" on Greenland | leave ice out, or label it |
| real gas doesn't spoil the fit | huge plumes, smoke from the same fire | a real blowout that gets thrown out | look at the largest finds by eye |
| artefacts of 2020 are like those of 2021 | a new version of the retrieval | scores that drift | clues without units, and new labels |
| people label the truth | the experts are wrong as well | a model with their habits | a second satellite, [34.4](#ftm-tip-and-cue) |
| a find stands alone | the same spot fools you each month | twenty "plumes" at one salt pan | count per place, [26.5](#ftm-fools-back) |
| the clues come from one patch | two plumes that touch | a strange direction | split them first, [17.6](#ftm-touching) |

If you remember one thing: **don't ask only what the gas looks like. Ask what lies under it. And test a model only at places that it has never seen, or it will learn the map.**

Next, we go after the leaks that are too faint for any single day: [34.3](#ftm-stack-the-days).

(ftm-plume-or-artefact-words)=
## Words and symbols

:::{dropdown} Words

- **Artefact**: a shape in the methane that the ground, the haze or the camera has made, and no gas.
- **Misfit $\chi^2$**: how badly the retrieval explains the light of a pixel. About 1 for each channel is good.
- **Patch**: the pixels around the loudest spot of a tile that lie well above its middle.
- **$x_i$, $f_i$**: the methane and another field in pixel $i$. A bar is the mean over the pixels.
- **$r_f$**: how well field $f$ goes along with the methane, from −1 to 1.
- **Right order**: the share of all pairs of a real and a false plume in which the real one gets the higher score. Also called the area under the ROC curve, AUC.
- **Random forest**: many small trees of questions, each on a part of the data.
- **$p_0$**: the forest's answer for a usual tile.
- **$\phi_g$**: how much a group of clues moves the answer, its Shapley value.
- **Never seen**: no tile of the same square of 10° was used to train the model.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-plumes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-plumes). The labelled tiles and the list of plumes are open data of SRON (CC BY 4.0). It has modified Copernicus Sentinel-5P data of 2021.
