---
title: "33.6 · Wetlands: water, heat, and a season that peaks late"
subtitle: "Follow the methane · the whole globe"
short_title: "33.6 Wetlands and a late peak"
description: "Wetlands are the largest natural source of methane. We build their season from two maps, water and warmth, and find that how strongly warmth counts hardly moves the peak. Of our two knobs, only a soil that runs behind the air does. Then we ask the air of 2019: seen by TROPOMI and flasks, the northern wetlands are centred 25 days after mid-July, eleven days later than our map says."
label: "ftm-late-peak"
date: "2027-01-02"
keywords: ["methane", "wetlands", "seasonality", "Q10", "inundation", "WAD2M", "WetCHARTs", "atmospheric inversion", "hysteresis"]
---

+++ {"part": "abstract"}

A swamp needs two things to make methane: water, so that no oxygen gets into the mud, and warmth, so that the microbes work. We take a map of wet ground and the temperature of 2019, multiply them, and get a season that looks right. But it's centred one week after the middle of July, whatever we do with the warmth. Two models of wetlands say two weeks and four. Who's right? We ask the inversion of [33.1](#ftm-regions). For the wetlands of the north it says 25 days after mid-July, with a 90 % range of 18 to 32 days. That's what you'd get if the soil ran two to four weeks behind the air. In the tropics, which let out far more, our data can't tell the season at all, and we show how we know that.

+++

(ftm-late-peak-problem)=
## The problem

About a quarter of all methane in our maps comes from wetlands: 145 of 592 Tg. Nobody can turn them off. But they react to the weather, and so to a warmer climate. If you want to know how the planet will answer, you need a model of a swamp.

And models of swamps don't agree. For the boreal and arctic north, one family says 30 Tg a year and another 44. They don't agree on *when* either. That "when" is interesting, because it tells you what's going on in the mud. If gas follows the air temperature, the season peaks in July. If it follows something slow, it comes later.

You know slow things from the sea. The Sun is highest in June, and the water on the beach is warmest in August. Nobody is surprised, since water has a memory. So is mud more like the air, or more like the sea?

**When do wetlands breathe out, and what does the air say about it?**

### Running example: the wetlands of the north in 2019

We mostly look at three of our regions together: boreal America, Russia and Europe. We have a map of ground that's wet, month by month, without lakes, rivers and rice [@zhang2021wad2m]. We have the temperature of the model's lowest layer. We have two wetland models, WetCHARTs (that's the map our inversion starts from) and LPJ. And we have the satellite and the flasks of [33.1](#ftm-regions).

(ftm-late-peak-idea)=
## The idea

**ELI5: dough in a cold kitchen.** You turn on the oven at noon, and the kitchen gets warm right away. But the dough in its thick bowl stays cold for a while, and it rises late. When you turn off the oven in the evening, the dough goes on. If you only look at the thermometer on the wall, you'll say that the dough is late. It isn't. It's on time for its *own* temperature.

```text
  water f_wet      air T
      │              │ slow
      │              ▼
      │           soil T
      │              │ Q10
      └─────► × ◄────┘
              │
              ▼
     methane from the swamp
```

As a formula, for each box and month:

$$
e = e_0 \, f_\text{wet} \, Q_{10}^{\,(T_\text{soil} - T_0) / 10} .
$$

Here $f_\text{wet}$ is the wet share of the box. $Q_{10}$ says how many times more gas you get for ten degrees more. Nothing comes out of frozen ground. And $e_0$ is a scale that nobody knows, so we always fix it so that the year has the right sum. We only look at the shape.

:::{prf:algorithm} A season from below and from above
:label: ftm-late-peak-alg

**Input:** wet area, temperature, and an inversion with months.

1. From below: multiply water and warmth in each box, and add up the boxes ([Step 1](#ftm-late-peak-step-1)).
2. Turn the knobs and see which one moves the peak ([Step 2](#ftm-late-peak-step-2)).
3. From above: take the monthly answer for wetlands from the inversion, with its covariance ([Step 3](#ftm-late-peak-step-3)).
4. Draw thousands of seasons from that answer, and take the centre of each. That's the range of the "when".
5. Check with a made-up world whether the inversion can move a season at all ([Step 4](#ftm-late-peak-step-4)).
:::

By the centre of a season we don't mean the largest month. We fit one wave through the twelve months and take its crest. It uses all months, so one noisy month doesn't decide.

(ftm-late-peak-below)=
## From below

(ftm-late-peak-step-1)=
### Step 1: Water and warmth

::::{figure}
:label: fig-ftm-late-peak-season

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "The north by month: wet ground jumps from 0.4 to 1.6 million square kilometres in May and stays until October, warmth peaks in July, and WetCHARTs follows the warmth"
}
:::

Blue is water, orange is warmth. Compare the north with the rest.
::::

In the north the two behave very differently. The wet ground switches on. In April it's 0.4 million km², in May 1.6, when the snow melts and the ground thaws. Then it stays flat until October. It's a switch.

Warmth is a hill, with its top in July. So in summer the switch is on all the time, and the hill decides. That's why WetCHARTs, the grey line, looks like the orange one.

Press "the rest", which is mostly the tropics. There it's always warm, and the water decides. But it goes up in one place while it goes down in another, since the rains move with the Sun. Added up, there's hardly a season left.

(ftm-late-peak-step-2)=
### Step 2: What moves the peak?

::::{figure}
:label: fig-ftm-late-peak-recipe

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "recipe",
  "alt": "Water times warmth next to two wetland models for the north: with a factor of two for ten degrees and no delay the season is centred 7 days after mid-July, before WetCHARTs at 14 and LPJ at 28"
}
:::

Turn both knobs. The first makes the hill steeper. Only the second moves it.
::::

Start with the first knob, $Q_{10}$. Pull it from 1 to 5. The hill gets much steeper, and its top stays where it is: 7 days after mid-July, give or take a day. You'd think that a model with the wrong $Q_{10}$ gets the timing wrong. It doesn't, at least not for the north as a whole.

Now the second knob, the delay of the soil. With half a month, the centre moves to 21 days after mid-July. With a whole month, it's 5 days after mid-August. So if you see a late season, don't reach for the sensitivity. Look for something slow.

What could be slow? The soil itself. It takes weeks until the warmth gets down to where the microbes sit. Then there's food: plants grow in June and July, and what they drop and leak into the mud feeds the microbes later. Measurements on the ground say the same. At 42 freshwater wetlands the season of methane starts about a month after the soil begins to warm [@delwiche2021]. And at most sites the same temperature gives more gas in autumn than in spring [@chang2021].

(ftm-late-peak-above)=
## From above

(ftm-late-peak-step-3)=
### Step 3: Ask the air

In [33.1](#ftm-regions) each source had twelve months of its own. We told the inversion that errors of the wetland map last for about two months. So it may move a season if the data want that.

::::{figure}
:label: fig-ftm-late-peak-north

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "north",
  "alt": "The northern wetlands by month from the inversion: 7.1 Tg in August and 6.6 in July, where our map has 5.7 and 6.3, and less than the map in spring"
}
:::

Orange is the answer from satellite and flasks. Press "a known world" later, for Step 4.
::::

In the north the largest month is now August, with 7.1 Tg, where our map has July. There's less in May and June, and more in August and September. LPJ has a similar shape, but lets out twice as much over the year.

In winter the answer goes a bit below zero: −0.5 Tg a month, give or take one. A swamp doesn't breathe in methane in January. So something else is hiding there, maybe the mixing of our model in cold air, maybe another source that our map has too high. It's a good reminder to read the shape of a season, and not each month.

::::{figure}
:label: fig-ftm-late-peak-peaks

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "peaks",
  "alt": "The centre of the season in the north: our map 14 days after mid-July, the answer 25 days with a range of 18 to 32, LPJ 28"
}
:::

Grey is what we allowed before we saw any data.
::::

Now the "when". The season of the north is centred 25 days after mid-July (18 to 32). Our map had 14 days, and LPJ has 28. The inversion of CarbonTracker Europe, with flasks and towers and a different model, has its centre 7 days after mid-August. It counts the soils with the wetlands, and we took ours off.

Put that next to Step 2. Water times warmth is centred at 7 days if the soil follows the air, and at 21 days if it's half a month behind. So *if* it's the soil, it runs 0.4 to 0.9 months behind. It could also be the plants, which feed the microbes late in summer. In any case something slow is at work. **Mud is more like the sea.**

(ftm-late-peak-step-4)=
### Step 4: Can we even see that?

Eleven days don't sound like much. So let's check if the instruments could notice.

::::{figure}
:label: fig-ftm-late-peak-delay

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "delay",
  "alt": "What changes in the air if all northern wetlands run one month late: up to 11 ppb less in July over Canada and Siberia, and more in autumn"
}
:::

Press play. That's the whole signal we're living on.
::::

We take the map's season in the north and push it back by one month. That moves 6 Tg from early to late summer. In July some columns over the north then have 11 ppb less, which you can see well, and in autumn they have up to 5 ppb more. All readings together could notice it at nine sigma. So yes, there's a signal.

Then we give these readings to the inversion and see what comes back: 55 % of the shift. The rest stays with the map, because we told it to trust the map somewhat. So our eleven days could be too few.

And the made-up world from [33.1](#ftm-regions-step-4)? It has the wetlands of LPJ, so its north is centred 28 days after mid-July. We start from WetCHARTs at 14, and we find 29, so there nothing was lost. Two tests, two answers: we can't say on which side our eleven days are wrong. Press "a known world" in [the figure above](#fig-ftm-late-peak-north) to see it month by month.

But now press "the rest" there. In the made-up world the true season outside the north is centred in early July. We find one in November. That's wrong, and not by a little. Outside the north there's so little season in the sum that its centre means next to nothing. And where it rains, the satellite sees clouds instead of swamps ([32.5](#ftm-what-it-sees-step-3)).

So for 2019 we say nothing about the season of the tropics. All wetlands together are centred 11 days after mid-July (3 days before the middle of July to 26 days after), and August has the largest month in 59 % of all draws and July in 38 %.

A study with an ensemble filter and a finer model found the peak of the whole planet in September [@pendergrass2025], and put it down to the wetlands of the northern tropics, where the water of the rainy season stands until autumn. We can't confirm that, and we can't rule it out. Our own centre for all wetlands lies between our two models, and its range holds both. Only for the north do we see a season later than our map.

(ftm-late-peak-step-5)=
### Step 5: Region by region

::::{figure}
:label: fig-ftm-late-peak-parts

:::{anywidget} figures/late_peak.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "One region at a time: boreal America peaks in August at 3.3 Tg instead of July, and keeps more gas in September than WetCHARTs"
}
:::

Move the slider through the ten regions that have wetlands.
::::

Boreal America has the clearest delay: 3.3 Tg in August, where the map has 2.6, and 2.3 in September, where it has 1.7. Russia has less than the map from October to June, and a bit more from July to September. In Europe it's too little to say.

In tropical America most gas comes from January to May, when the Amazon and its side rivers are full. That's in our map and in the answer, and we can't claim more than that, for the reason in [Step 4](#ftm-late-peak-step-4). In tropical Africa the inversion takes much of the map's gas away. Remember from [33.1](#ftm-regions-step-6) that it can't separate those swamps from the cattle next to them.

(ftm-late-peak-trap)=
### One trap for late seasons

There's one more suspect, and you've met it. In the north the lid of the weather, the tropopause, goes up and down with the seasons. Above it there's less methane. If a model gets that wrong, the column has a false season of its own. And this false season lies just where the wetlands are. A study of satellite columns found that such an error can lead you quite astray about the wetlands of the far north [@saad2016].

We took the satellite's own guess for the top of the column, so the worst of it should be gone. The flasks sit at the ground and don't mind the lid, and they're in our answer, too. Still, if you ever read about a surprising season in the Arctic, ask about the lid first.

(ftm-late-peak-code)=
## The code

One bog, two knobs, and the slope of the peak with each.

:::{dropdown} Water times warmth, with a soil that runs behind
```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
month = jnp.arange(12.0)
# a bog in the north: warmest in mid-July, under water from May to October
warm = -3.0 + 17.0 * jnp.cos(2 * jnp.pi * (month - 6.0) / 12)               # deg C
water = jax.nn.sigmoid(3 * (month - 3.5)) * jax.nn.sigmoid(3 * (9.5 - month))


def late(x, months):
    """A season that runs `months` behind."""
    k = jnp.fft.rfftfreq(12, 1 / 12)
    return jnp.fft.irfft(jnp.fft.rfft(x) * jnp.exp(-2j * jnp.pi * k * months / 12), 12)


def bog(q10, behind):
    """Methane of each month, with a sum of one: water times warmth of the soil."""
    soil = late(warm, behind)
    gas = water * q10 ** ((soil - 10) / 10) * jax.nn.sigmoid(2 * soil)
    return gas / gas.sum()


def centre(gas):
    """The middle of the season, 0 for mid-January   [months]."""
    wave = (gas * jnp.exp(2j * jnp.pi * month / 12)).sum()
    return jnp.angle(wave) * 12 / (2 * jnp.pi) % 12


for q10, behind in ((1.5, 0.0), (3.0, 0.0), (3.0, 0.5), (3.0, 1.0)):
    gas = bog(q10, behind)
    # months after mid-July, and the share of the gas after August
    print(f"Q10 {q10}, soil +{behind}: {centre(gas) - 6:+.2f}, {gas[8:].sum():.0%}")
slope = jax.grad(lambda a: centre(bog(*a)))(jnp.array([3.0, 0.5]))
print("slopes of the centre", np.asarray(slope).round(2))
```
:::

It prints the delay of the soil in months, the centre of the season in months after mid-July, and the share of the gas that comes after August:

```text
Q10 1.5, soil +0.0: +0.07, 17%
Q10 3.0, soil +0.0: +0.04, 12%
Q10 3.0, soil +0.5: +0.50, 22%
Q10 3.0, soil +1.0: +0.96, 34%
slopes of the centre [-0.    0.98]
```

Going from $Q_{10}$ 1.5 to 3 moves the centre by three hundredths of a month, about a day. Half a month of delay moves it by half a month. The last line says the same with `jax.grad`: nothing for more sensitivity, and nearly one month for each month of delay. And look at the last column. With a soil that's a month behind, a third of the gas comes after August, and not an eighth. If you only fly your campaign in June and July, you'd miss it.

(ftm-late-peak-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| wet ground is wet ground | the water stands ten centimetres higher or lower | wrong strength, in dry and in flooded months | water depth from gravity or radar satellites |
| one delay for all | lakes, permafrost, thin moss | single sites that don't fit | a soil model with layers |
| the air tells wetlands from cows | both live in the same box | answers that trade with each other | the carbon in the gas, [31.3](#ftm-isotopes) |
| one year is the season | floods, droughts, El Niño | 2019 isn't 2020 | many years |
| frozen ground is silent | autumn, when the top freezes and the middle doesn't | gas in November that no map has | towers that run through winter |

If you remember one thing: **to change the height of a season turn the warmth, to change its date look for something slow, and before you believe either, check if your data can see that season at all.**

That's the end of chapter 33. You can turn the air of a whole planet into sources, for fourteen regions or for every box, with a matrix, with a model that runs backwards, or with a crowd. And you know three ways to be fooled: a fire that you took as known, a desert that looks like gas, and a pattern inside a region that you never questioned. [Chapter 34](#ftm-ch34) goes from the whole planet down to its single plumes.

(ftm-late-peak-words)=
## Words and symbols

:::{dropdown} Words

- **$f_\text{wet}$**: the share of a box that is wet ground with plants, without lakes, rivers and rice.
- **$Q_{10}$**: how many times more gas comes out if it's ten degrees warmer.
- **$e_0$, $T_0$**: a scale and a reference temperature. They set the amount, not the shape.
- **Centre of a season**: the crest of the one wave that fits the twelve months best.
- **Hysteresis**: the same temperature gives a different answer in spring than in autumn.
- **WetCHARTs, LPJ**: two families of wetland models. The first combines maps of water, carbon and warmth, the second grows its own plants.
- **WAD2M**: a monthly map of wet ground from microwave satellites and maps.
:::

Wet area is WAD2M 2.0 [@zhang2021wad2m], CC BY 4.0. The other inversion is CarbonTracker Europe-CH4 [@erkkila2023], CC BY-SA 4.0. The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks are from NOAA GML. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
