---
title: "34.4 · Wide eyes call sharp eyes: tip and cue"
subtitle: "Follow the methane · the planet's plumes"
short_title: "34.4 Tip and cue"
description: "TROPOMI sees the whole Earth every day, but a leak is one grey pixel. Tanager-1 and EMIT see the valve, but only where somebody points them. We ask 49,000 real looks of the sharp satellites whether the wide one's hints help, and then replay a hunt with 200 looks: with the hints it finds 44 % of the methane, without them 5 %."
label: "ftm-tip-and-cue"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "Tanager-1", "EMIT", "tip and cue", "optimal allocation", "stratified sampling"]
---

+++ {"part": "abstract"}

A wide satellite sees every place each day, and no valves. A sharp one sees valves, and only a few places each day. So let the wide one choose where the sharp one looks: this is called tip and cue. We take the 2,974 plumes that TROPOMI saw in 2021, and nearly 49,000 clear looks that Tanager-1 and EMIT took between 2022 and 2026. Where TROPOMI saw nothing within 50 km, Tanager-1 found a plume in 11 % of its looks. Where it saw 15 or more, in 84 %. Then we replay a hunt with real looks. After 200 looks, a simple rule that goes down TROPOMI's list has found 44 % of all methane at 3,480 places, and looks anywhere have found 5 %. A cleverer rule isn't better. But if you want to know the total and not the giants, the same list fools you by a factor of eight. Then you must share out your looks in another way, and it takes you less than half of the looks.

+++

(ftm-tip-and-cue-problem)=
## The problem

In this chapter we watch the whole planet with TROPOMI. In [34.1](#ftm-scan-the-world) a network found its plumes, in [34.2](#ftm-plume-or-artefact) a second model threw out the false ones, and in [34.3](#ftm-stack-the-days) we brought out leaks that are too faint for one day. All of this happens in pixels of 5.5 by 7 km. In a pixel that large, you can't tell a landfill from the gas plant next door.

Sharp satellites can. Tanager-1 has pixels of 30 m, and EMIT on the space station has 60 m. But one picture of theirs is only about 20 km wide for Tanager-1, and 75 km for EMIT. They can't look everywhere.

**You have 200 looks with a sharp satellite. Where do you point it?**

### Running example: the world

We use two open lists. The first holds the 2,974 plumes that TROPOMI saw in 2021 [@schuit2023]. The second is the catalogue of Carbon Mapper [@carbonmapper2026]: every look of Tanager-1 since 2024 and of EMIT since 2022, with the plumes in it. Looks without a plume are in there too, and without them this page couldn't exist. We keep the looks with a clear sky, 24,484 of Tanager-1 and 24,515 of EMIT.

Note the years. The tip is one to five years older than the look. If it still helps, it's because leaks stay.

(ftm-tip-and-cue-idea)=
## The idea

**ELI5: you look for a bonfire in a dark country.** From a hill you see the whole country, and here and there a faint glow. You also have a friend with a bicycle, who can visit a few villages in a night. You could send your friend to villages picked from a hat. Or you could send them to where you saw the glow. The second is so much better that it seems silly to say. But now somebody asks you: "How many bonfires are there in the whole country?" If your friend only went to the glowing places, and found a fire at each, they will tell you that the whole country burns.

```
      TROPOMI: every place, each day
   ░░░░░▒▒░░░░░░░░░░░░█░░░░░░░░▒░░░
        │             │        │
        ▼             ▼        ▼
      ┌──┐          ┌──┐      ┌──┐
      │· │          │╱╱│      │  │
      └──┘          └──┘      └──┘
   Tanager-1, EMIT: a few small frames
```

In ocean work you do the same when an altimeter shows an eddy, and the ship goes there with its instruments.

:::{prf:algorithm} Point a sharp eye with a wide one
:label: ftm-tip-and-cue-alg

**Input:** plumes that the wide satellite saw, places that the sharp one can see, and a number of looks $B$.

1. Count the wide satellite's plumes within 50 km of each place ([Step 1](#ftm-tip-and-cue-step-1)).
2. Decide what you want: to find the most gas, or to know the total.
3. To find gas: start at the place with the highest count and go down the list. Come back to a place without a plume only when the list is through ([Step 3](#ftm-tip-and-cue-step-3)).
4. To know the total: sort the places into classes by their count, and share out the looks by the number of places in a class times the spread of their gas ([Step 4](#ftm-tip-and-cue-step-4)).
:::

(ftm-tip-and-cue-hint)=
## Is the hint any good?

(ftm-tip-and-cue-step-1)=
### Step 1: Count the plumes nearby

For each sharp look we count TROPOMI's plumes within 50 km of its middle. Then we ask in what share of the looks the sharp satellite found methane.

::::{figure}
:label: fig-ftm-tip-and-cue-odds

:::{anywidget} figures/tip_and_cue.mjs
:css: figures/start.css

{
  "figure": "odds",
  "alt": "The share of sharp looks with a plume of methane, by the number of TROPOMI's plumes of 2021 within 50 kilometres. For Tanager-1 it rises from 11 percent where there is none over 36, 43 and 69 percent to 84 percent where there are 15 and more. For EMIT it rises from 5 over 14, 26 and 40 to 66 percent. A second view shows the share against the distance to the nearest plume of TROPOMI: 77 percent within 5 kilometres and 9 percent beyond 200 for Tanager-1, 59 and 4 percent for EMIT"
}
:::

Looks with a plume, by what TROPOMI saw nearby. The second button shows how far the hint reaches.
::::

| TROPOMI's plumes within 50 km | Looks of Tanager-1 | with a plume | methane per look |
|---|---|---|---|
| none | 21,797 | 11 % | 0.22 t/h |
| 1 | 810 | 36 % | 1.3 t/h |
| 2 to 4 | 636 | 43 % | 1.7 t/h |
| 5 to 14 | 587 | 69 % | 4.2 t/h |
| 15 and more | 654 | 84 % | 9.0 t/h |

Even a single plume, years ago, triples the chance. And the more often TROPOMI saw something, the surer you can be. One look at a busy place brings 40 times as much methane as a look at a place without a hint.

(ftm-tip-and-cue-step-2)=
### Step 2: How far does a hint reach?

Press the second button. Within 10 km of a plume the chance for Tanager-1 is about 75 %. It falls with the distance, and at 100 to 200 km it's still 19 %, twice as much as further out. TROPOMI didn't see those leaks. Probably that's because gas fields and coal basins are large, and where there is one leak, there are others. It's also because people point Tanager-1 at them.

A look isn't a fair draw, though. People chose where Tanager-1 looks, and they have read the same papers as we have. EMIT was built to map dust in dry countries, so it's less guided by methane. Both tell the same story. That's reassuring, but it isn't proof.

(ftm-tip-and-cue-hunt)=
## Find the most methane

(ftm-tip-and-cue-step-3)=
### Step 3: A hunt with few looks

Now we play the game. There are 3,480 places with at least three clear looks of Tanager-1 or EMIT, squares of about 25 km. We know how each of these looks ended. A picture is wider than a square, so places next to each other can share a leak, and then it counts more than once. So this is a game with real looks, and not a map of the world's gas. A rule picks 50 places, we uncover one real look at each, then it picks the next 50, and so on. A place counts as found once a look there has shown a plume, and then we count its mean methane as found.

Four rules play:

- **Anywhere**: places from a hat.
- **Back to known plumes**: return to where a look has already found gas. This is what you do when you watch. Fill up with TROPOMI's list.
- **Down TROPOMI's list**: the place with the most plumes first. This is the simple rule.
- **The most methane expected**: a small model. It sorts places into the five classes of Step 1, and learns in the other half of the world how often a class has a plume and how large it is. After $n$ looks without a plume, a place in class $c$ still has the chance

$$
p_c(n) = \frac{a_c}{a_c + b_c + n}
$$

where $a_c$ and $b_c$ come from the looks in that class. You know this from the beta law: each empty look counts as one more failure. The rule goes where $p_c(n)$ times the typical plume is largest.

::::{figure}
:label: fig-ftm-tip-and-cue-hunt

:::{anywidget} figures/tip_and_cue.mjs
:css: figures/start.css

{
  "figure": "hunt",
  "alt": "The share of the methane at 3,480 places that has been found, against the number of looks. After 200 looks it is 44 percent down TROPOMI's list, 40 percent by the most methane expected, 23 percent back at known plumes and 5 percent anywhere. After 1,600 looks the first two are both at 72 percent and looks anywhere at 33"
}
:::

How much of the methane each rule has found. Bands hold 9 of 10 replays.
::::

| Looks | Anywhere | Back to known plumes | Most expected | Down the list |
|---|---|---|---|---|
| 200 | 5 % | 23 % | 40 % | 44 % |
| 400 | 9 % | 32 % | 52 % | 55 % |
| 800 | 17 % | 46 % | 63 % | 65 % |
| 1,600 | 33 % | 62 % | 72 % | 72 % |

Three things to take away.

1. **The hint does the work.** With 200 looks at 3,480 places you find 44 % of the gas. Places from a hat need more than 2,000 looks for that.
2. **The clever model doesn't beat the list.** Our guess: it takes all places in a class as alike, and the list knows that 50 is more than 15. Later both are alike. Try the simple list first.
3. **Don't fall in love with known plumes.** To go back is right if you want to watch a leak. For finding new ones, those looks are lost.

Why is it so easy to find so much? Because the gas is not spread evenly. The top 1 % of the places hold 32 % of it, and a wide satellite sees just those.

(ftm-tip-and-cue-total)=
## Know the total

(ftm-tip-and-cue-step-4)=
### Step 4: The same looks as a count

Now somebody wants another number: how much do all 3,480 places let go together? We may look once at 200 of them.

Take the 200 busiest places, and multiply their mean by 3,480. The answer is **8.1 times the truth**. That's your friend who says that the whole country burns. No survey of hotspots can be scaled up like this, and it happens more often than you'd think.

An honest way is to draw places from a hat. The answer is right on average, but with 200 looks it's typically off by 32 %, because it hangs on whether the hat gives you a giant.

Better: use the hint for the sorting, and the hat within each class. The total is then a sum over the classes. With $N_c$ places in class $c$, $n_c$ looks and $s_c$ the spread of the gas from look to look,

$$
\begin{aligned}
\widehat{T} &= \sum_c N_c\, \overline{Q}_c \\
\operatorname{var}(\widehat{T}) &= \sum_c \frac{N_c^2 s_c^2}{n_c}
\end{aligned}
$$

One more look in class $c$ lowers this variance by $N_c^2 s_c^2 / (n_c (n_c + 1))$. So always look where that is largest: **where a look is expected to change the total most**. If you follow this to the end, each class gets looks in proportion to $N_c s_c$. Jerzy Neyman found this in 1934 for surveys of people [@neyman1934].

::::{figure}
:label: fig-ftm-tip-and-cue-census

:::{anywidget} figures/tip_and_cue.mjs
:css: figures/start.css

{
  "figure": "census",
  "alt": "How far the estimated total is typically off, against the number of looks. With 200 looks it is 20 percent if more looks go where the gas varies most, 30 percent if each class gets its share and 32 percent if they go anywhere. A second view shows where the estimates land: near the true total for these three, and at 8.1 times the true total for the busiest places taken for the world"
}
:::

The error of the total for three honest rules. The second button adds the dishonest one.
::::

| TROPOMI's plumes nearby | Share of the places | Share of the looks |
|---|---|---|
| none | 82 % | 44 % |
| 1 | 6 % | 16 % |
| 2 to 4 | 5 % | 7 % |
| 5 to 14 | 4 % | 10 % |
| 15 and more | 4 % | 23 % |

With this rule, 200 looks are off by 20 %, and looks anywhere need about 500 for the same. Note that the quiet places still get almost half of the looks. They hold 30 % of the methane, and no list of hotspots will ever tell you.

If every class just gets its fair share of the looks, you gain next to nothing, 30 % in place of 32 %. It's the extra looks at the wild places that pay.

(ftm-tip-and-cue-step-5)=
### Step 5: Two questions, two answers

| | Find the giants | Know the total |
|---|---|---|
| Where to look | the top of the list | everywhere, more where it varies |
| Quiet places | none | 44 % of the looks |
| After 200 looks | 44 % of the gas found | total known to 20 % |
| With the other rule | 5 % if you look anywhere | 8 times too high from the top of the list |

So before you ask where to point the satellite, ask what the picture is for. An agency that wants to stop leaks and one that wants to check a pledge need different plans for the same satellite.

(ftm-tip-and-cue-code)=
## The code

Both lists are open, so you can do Step 1 yourself. We take the newest 4,000 looks of Tanager-1. The list grows each day, so your numbers will differ a bit.

:::{dropdown} Does the hint help? From two open lists
```python
import io, json, urllib.request
import numpy as np

zenodo = "https://zenodo.org/records/8087134/files/Schuit_etal2023_TROPOMI_all_plume_detections_2021.csv?download=1"
mapper = "https://api.carbonmapper.org/api/v1/catalog/"


def read(url):
    with urllib.request.urlopen(url, timeout=300) as page:
        return page.read().decode()


def globe(lat, lon):
    """Places as points in space, in km."""
    a, b = np.radians(lat), np.radians(lon)
    return 6371 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


# the wide eye: TROPOMI's plumes of 2021
wide = np.genfromtxt(io.StringIO(read(zenodo)), delimiter=",", names=True, dtype=None, encoding=None)
# the sharp eye: the newest 4,000 looks of Tanager-1, and the newest plumes of methane
looks = [
    s for k in range(0, 4000, 1000)
    for s in json.loads(read(f"{mapper}scenes/annotated?instruments=tan&limit=1000&offset={k}"))["items"]
    if s["not_cloudy"]
]
plumes = read(f"{mapper}plume-csv?limit=10000&plume_gas=CH4").splitlines()[1:]
found = {row.split(",")[0].rsplit("-", 1)[0] for row in plumes}

west, south, east, north = np.array([s["bounds"] for s in looks]).T
here = globe((south + north) / 2, (west + east) / 2)
far = np.linalg.norm(here[:, None] - globe(wide["lat"], wide["lon"])[None], axis=-1)
near = (far < 50).sum(1)
hit = np.array([s["name"] in found for s in looks])
for low, high in [(0, 0), (1, 1), (2, 4), (5, 14), (15, 999)]:
    k = (near >= low) & (near <= high)
    print(f"{low:3d} to {high:3d} plumes near: {k.sum():5d} looks, {hit[k].mean():4.0%} with a plume")
```
:::

On 2 January 2027 this said 8 % with a plume where TROPOMI saw nothing, then 39 %, 47 %, 78 % and 92 %. Some of Tanager-1's plumes are of CO₂, from power plants. The catalogue's own count per look holds both gases, so we match the plumes of methane by name.

(ftm-tip-and-cue-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| leaks stay for years | a blowout, a repaired valve | an old tip and an empty look | use tips of the last weeks, [26.1](#ftm-seen-k-of-n) |
| a leak that the wide eye misses is small | clouds, dark water, snow | a quiet spot that isn't | count the clear days first, [34.1](#ftm-scan-the-world) |
| places with three looks stand for all | people chose them for their gas | shares that are too high elsewhere | some looks from a hat, every month |
| a plume without a rate is a usual one | the wind was unknown | a total that's off by some per cent | rates with a range, [chapter 19](#ftm-ch19) |
| looks are free to choose | orbits, clouds, other customers | half of your list out of reach | plan by orbit, and keep the order |

If you remember one thing: **with few looks, a wide eye makes a sharp one many times better at finding gas: nine times with 200 looks, twice with 1,600. But what you find at the top of a list is not the world. To know the total, you must also look where you expect nothing.**

Next, we add it all up: [34.5](#ftm-global-statistics).

(ftm-tip-and-cue-words)=
## Words and symbols

:::{dropdown} Words

- **Tip and cue**: one sensor gives the hint (the tip), and another one is pointed there (the cue).
- **Look**: one clear picture of a sharp satellite.
- **Place**: a square of a quarter of a degree with at least three looks.
- **Class $c$**: places with a like number of TROPOMI's plumes within 50 km.
- **$p_c(n)$**: the chance that the next look at a place in class $c$ shows a plume, after $n$ looks without one.
- **$a_c$, $b_c$**: the two numbers of the beta law of a class: plumes and misses that we already count on.
- **$N_c$**, **$n_c$**: the number of places and of looks in a class.
- **$\overline{Q}_c$**, **$s_c$**: the mean and the spread of the methane in a look, in t/h.
- **$\widehat{T}$**: the estimate of the total, in t/h.
- **Typical error**: the root mean square of the error over 1,000 tries.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-plumes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-plumes). The plumes of 2021 are open data of SRON (CC BY 4.0). Plumes and looks of the sharp satellites: Carbon Mapper, data.carbonmapper.org.
