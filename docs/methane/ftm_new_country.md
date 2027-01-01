---
title: "22.7 · A new country: transfer, and an honest split by region"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.7 A new country"
description: "Our pad finder leaves home. In Argentina it does as well as at home, in Colorado it's lost, and in Algeria it marks houses. Could we have known? We compare a random split with an honest one by region, train on more countries, and then draw 28 pads in Siberia."
label: "ftm-new-country"
date: "2027-01-01"
keywords: ["methane", "transfer", "domain shift", "spatial cross-validation", "fine-tuning", "few labels", "well pad"]
---

+++ {"part": "abstract"}

The network of [22.4](#ftm-where) finds well pads in the desert where it grew up. We take it to eight other fields without changing anything. In Argentina it does as well as at home (average precision 77 %), in Colorado it drops to 27 %, in Algeria to 4 %. Could we have seen that coming? Not with the usual test. Shuffle the tiles and a small network is right in 76 % of them; hold out whole fields and it's 70 %, where always saying "no pad" gives 68 %. Then we look for help. Training on five fields in place of one didn't bring any. Drawing 28 pads in Siberia did: 53 %, where the networks from elsewhere got 20 to 45 %.

+++

(ftm-new-country-problem)=
## The problem

In [22.4](#ftm-where) we trained a network in one half of an oil field in New Mexico and tested it in the other half. It did well. We were careful: the test ground was 15 by 30 km that it had never seen.

But it was still the same desert, the same company's way of building a pad, the same morning, the same sun. Methane leaks in Algeria and Siberia too, and that's where nobody has a good list of pads. So that's where we'd need the network most. Does it work there?

And there's a second question behind it. Could we have known without going there? We had a score. What was it worth?

### Running example: nine fields on four continents

The network from the Delaware Basin goes to the eight other fields of [22.1](#ftm-from-above): four in the United States, and Argentina, Siberia, Iraq and Algeria. In each we judge it on the same strip of 10 by 20 km, against the open map.

(ftm-new-country-idea)=
## The idea

**ELI5: swimming pools abroad.** After ten pools you were very quick at spotting them from the aeroplane. Small, bright blue, behind a house. Now you fly to another country. There the pools are round, or covered, or painted green. Suddenly you miss most of them, and you shout "pool!" at a blue tarpaulin.

Did you learn what a pool is? Or did you learn what pools look like *at home*?

Anybody who has tuned an algorithm for chlorophyll in the open ocean and then sailed into a muddy river mouth knows the feeling.

Now the part about honest tests. Say your teacher quizzes you with photos from the same town that you practised on. You know that in this street every house has a pool. So you answer "pool" before you've even looked. Great marks, and you've learned the street, not the pool. The only fair quiz is in a town you've never seen.

:::{prf:algorithm} Test for a new place, and adapt to it
:label: ftm-new-country-alg

**Input:** a trained network, and pictures from several regions.

1. Hold out whole regions, not single tiles ([Step 1](#ftm-new-country-step-1)).
2. Take the network abroad and look at what it does ([Step 2](#ftm-new-country-step-2)).
3. See whether only the line is wrong, or the order too ([Step 3](#ftm-new-country-step-3)).
4. Learn from more regions ([Step 4](#ftm-new-country-step-4)).
5. Draw a few pads in the new place, and train a little more ([Step 5](#ftm-new-country-step-5)).
:::

(ftm-new-country-how)=
## An honest test

(ftm-new-country-step-1)=
### Step 1: Hold out whole regions

We take the simple question of [22.3](#ftm-tile): does this tile hold a pad, yes or no? We cut 5,400 tiles from the nine fields and train a small network on them. And we test it in two ways.

- **Split the tiles.** Shuffle all tiles and hold out a quarter. It's what most software does if you don't ask for anything else.
- **Split the fields.** Hold out all of Siberia, train on the other eight, test on Siberia. Then go round.

::::{figure}
:label: fig-ftm-new-country-split

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "Right answers to the question whether a tile holds a pad. Over nine fields: 76 percent when tested on random tiles, 70 percent when tested on a field that was held out, and 68 percent for always saying no"
}
:::

The grey bar is a rule that doesn't look at the picture at all.
::::

Over all fields it's 76 % on random tiles, and 70 % on a field it never saw. That doesn't sound dramatic. But look at the grey bar: somebody who always answers "no pad" gets 68 %. So the network beats the blind rule by 8 points in the first test, and by 2 in the second. **Three quarters of its skill was knowing the neighbourhood.**

Press Argentina: 89 % on random tiles, 72 % when it's held out, and always saying no gives 76 %. So there the network would be worse than not looking. The random split wouldn't have told us.

The same has been found on a much larger scale. A map of forest biomass in Central Africa explained more than half of the variation when its points were split at random, and nearly nothing when whole regions were held out [@ploton2020].

::::{important} An honest split

If you want to know how a model does in a **new region**, whole regions have to be held out:

$$
\text{regions}_{\text{train}} \cap \text{regions}_{\text{test}} = \varnothing
$$ (ftm-new-country-eq-split)

If you only want to fill gaps *between* your own points, a random split is fine. So ask first what you want to know.
::::

(ftm-new-country-abroad)=
## Abroad

(ftm-new-country-step-2)=
### Step 2: Take it there and look

Now the finder of [22.4](#ftm-where), with its boxes. We change nothing: same weights, same line on the score.

::::{figure}
:label: fig-ftm-new-country-abroad

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "abroad",
  "alt": "A piece of 1.2 km of each of nine oil fields, with the pads of the open map in blue and the finds of a network in orange"
}
:::

Press through the fields first with the upper network, then with the lower one.
::::

::::{figure}
:label: fig-ftm-new-country-transfer

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "transfer",
  "alt": "Average precision of three networks in nine fields. The one that learned in the Delaware Basin reaches 75 percent at home, 64 in Midland, 27 in Colorado, 23 in North Dakota, 31 in North Texas, 77 in Argentina, 38 in Siberia, 20 in Iraq and 4 in Algeria. Two that learned in five American fields reach 72 and 73 in Argentina, 20 and 29 in Siberia, 10 and 13 in Iraq, 4 and 6 in Algeria"
}
:::

Each small point is one training. A dash means that we didn't judge this network there, since it learned from that field.
::::

| | average precision, mean of three trainings |
|---|---|
| Argentina | 77 % |
| Delaware Basin (home) | 75 % |
| Midland Basin | 64 % |
| Siberia | 38 % |
| North Texas | 31 % |
| Colorado | 27 % |
| North Dakota | 23 % |
| Iraq | 20 % |
| Algeria | 4 % |

Notice Argentina. The test in Step 1 said that a network would fail there, and the finder does best there. They are two different networks with two different questions. So an honest split tells you roughly how much you lose on average, and not in which country.

**Distance isn't what counts.** In Argentina, more than 8,000 km away, the network does as well as at home. In Colorado, 900 km away, it's lost. The first is a dry plain with pale gravel pads. The second is farmland, where a pad lies between green circles and a farmyard can look just like it. So ask how *alike* two places are, not how near.

The same network, trained from another start, gets 25 % or 45 % in Siberia. At home the three are within 2 %. So at home you wouldn't even notice that they've learned different things.

(ftm-new-country-step-3)=
### Step 3: Is it the line, or the order?

Average precision only asks whether real pads get higher scores than other things. But in practice you also need a *line*, and we chose ours at home. Abroad all scores may be lower, or all higher.

::::{figure}
:label: fig-ftm-new-country-lines

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "lines",
  "alt": "F1 in nine fields with the line from home and with the line that is best there. In Iraq it rises from 0.20 to 0.35, in Algeria from 0.07 to 0.14, in Colorado from 0.33 to 0.37, and in Argentina and Midland it hardly changes"
}
:::

The green bar is cheating: to find the best line in the new place you need the answers there.
::::

In Iraq a better line nearly doubles F1, from 0.20 to 0.35. So the network is *shy* there: it gives real pads low scores. Shy we can repair, if somebody tells us the line. But 0.35 is still less than half of what we had at home. In Algeria even the best line gives 0.14. There the *order* is wrong, and no line will save it.

(ftm-new-country-better)=
## What helps

(ftm-new-country-step-4)=
### Step 4: Learn from more places

If it only knows one desert, show it others. We train again on five American fields: two deserts, prairie, wheat and green Texas. First with the same number of steps, so it sees each field only a fifth as often. Then twice as long.

The result is in the figure of Step 2, and it's not what we hoped for. **Five fields were no better than one.** Argentina gets 72 %, Siberia 20 %, Iraq 10 % and Algeria 4 %. Twice as many steps give 73, 29, 13 and 6 %. The network from a single desert had 77, 38, 20 and 4 %.

Don't make it a law. Each of these two is a single training, and we've just seen how much those can differ. And there's one suspect that we can name, though we haven't tested it: the labels. In [22.2](#ftm-open-maps) 13 % of the outlines in the Midland Basin were more than 25 m off, and more than half of those in North Dakota were last edited in 2012. So more places may also have meant worse teachers.

Anyway, "just add more data" wasn't a plan here.

(ftm-new-country-step-5)=
### Step 5: Draw a few pads there

Or you pay a small price: somebody draws the pads in a small piece of the new field. Then we go on training from the network that we have, for a few hundred steps, on this piece alone. This is called fine-tuning. We try it with 25 km² and with 100 km² at the western edge, and test further east as before.

::::{figure}
:label: fig-ftm-new-country-few

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "Average precision in Argentina and Siberia for five networks. In Siberia 38 percent from the Delaware Basin, 20 from five fields, 53 after 25 square kilometres of the new field, 57 after 100, and 40 from those 100 alone. In Argentina 77, 72, 74, 74 and 53 percent"
}
:::

The last bar is a network that starts from nothing and sees only the 100 km².
::::

In Siberia this works. We start at 20 %. After 25 km² with just **28 pads** it's 53 %, and after 100 km² with 76 pads 57 %. That's more than any network from elsewhere gave us. Drawing 28 pads takes five minutes.

In Argentina it does nothing: 72 %, 74 %, 74 %. The network could do it already.

And starting from nothing, with the same 100 km²? 40 % and 53 %. So starting from the American network helped. Perhaps it already knows edges and rectangles. But it also had twice as many steps in all, so we can't say how much is which. (All of these are single trainings, too.)

(ftm-new-country-map)=
### A word about the judge

In all of this the open map is the judge, and we know from [22.2](#ftm-open-maps) that it has holes. So we looked again, at the finds of the first network that count as wrong, up to 40 in each field:

| | looked at | a pad that the map lacks | part of a pad, or two at once | no pad | can't tell |
|---|---|---|---|---|---|
| Argentina | 31 | 19 | 6 | 2 | 4 |
| Siberia | 20 | 5 | 2 | 8 | 5 |
| Iraq | 26 | 25 | 1 | 0 | 0 |
| Algeria | 40 | 6 | 0 | 26 | 8 |

::::{figure}
:label: fig-ftm-new-country-looked

:::{anywidget} figures/new_country.mjs
:css: figures/start.css

{
  "figure": "looked",
  "alt": "Finds that are not on the open map, in Argentina, Siberia, Iraq and Algeria, with what we saw there"
}
:::

The first example of each kind in our list, 480 m wide. The buttons say how many there were.
::::

In Iraq what it shows us is nearly always a pad. The map calls half of its finds mistakes, and they're large sandy squares that nobody has drawn. But it shows us little: it finds only 15 % of the pads on the map. So part of the low score is the map's fault, and a larger part is the network's. In Algeria it's wrong indeed: it marks houses, building lots and whole blocks of a town. In Siberia it likes crossings of roads.

So the same low score can mean two things, a bad network or a bad map. Only looking tells them apart.

(ftm-new-country-code)=
## The code

You can see the trap without any satellite. Here are thirty made-up regions. Each has its own look (six numbers) and its own share of sites. A site itself changes the picture only a tiny bit. Then we ask a very simple learner: what are the 15 most similar tiles?

:::{dropdown} Thirty regions, split in two ways
```python
import numpy as np

rng = np.random.default_rng(0)
regions, each, looks = 30, 100, 6

share = rng.beta(1, 1, regions)                                     # each region has its own share of sites
middle = rng.normal(0, 1, (regions, looks))                         # and its own look
where = np.repeat(np.arange(regions), each)
site = rng.random(len(where)) < share[where]
tiles = middle[where] + 0.3 * rng.normal(size=(len(where), looks))
tiles[:, 0] += 0.3 * site                                           # all that a site really changes


def near(learn, test, k=15):
    """Say what most of the k most similar tiles are."""
    far = ((tiles[test][:, None] - tiles[learn][None]) ** 2).sum(-1)
    return site[learn][np.argpartition(far, k, axis=1)[:, :k]].mean(1) > 0.5


def right(fold):
    """Learn without a fold, test on it, and go round."""
    got = [near(fold != f, fold == f) == site[fold == f] for f in np.unique(fold)]
    return np.concatenate(got).mean()


print(f"random tiles:    {right(rng.permutation(len(where)) % 5):.0%}")
print(f"whole regions:   {right(where % 5):.0%}")
print(f"always the commoner answer: {max(site.mean(), 1 - site.mean()):.0%}")
```
:::

On random tiles the learner is right 80 % of the time. In a region it has never seen it's right 49 % of the time, and that's worse than always giving the commoner answer. It has learned which regions are full of sites, and not what a site looks like. And nothing in the 80 % would have told you.

(ftm-new-country-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a region is a region | two "regions" share a scene, or a border | the held-out score is still too good | keep a gap between them, and split by scene too |
| our nine fields are like the tenth | swamp, rice fields, sea | no score of yours tells you | say where you tested, and where you didn't |
| the map is a fair judge everywhere | nobody has mapped the place well | real finds count as errors | look at a sample, as in [22.4](#ftm-where-look) |
| one date is enough | snow, or the rainy season | the network fails at home too | train with several seasons |

If you remember one thing: **test the way you'll use it.** If you're going to a new country, hold out a country.

That's the end of this chapter. We know where things are, at least in places like those we learned from. In [chapter 24](#ftm-ch24) we take a plume, and ask which of these sites it came from.

(ftm-new-country-words)=
## Words and symbols

:::{dropdown} Words

- **Region**: a piece of the world with its own look. Here one oil field.
- **Transfer**: using a model in a place where it hasn't learned.
- **Leakage**: when the test knows something from the training that it wouldn't know in real life.
- **Cross-validation**: hold out one part, test on it, and go round until each part was held out once.
- **Fine-tuning**: training a finished network a little more on new examples.
- **Line**: the score above which a find counts.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The pictures contain modified Copernicus Sentinel data, 2026. The outlines are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0.
