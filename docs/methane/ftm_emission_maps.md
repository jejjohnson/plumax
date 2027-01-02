---
title: "32.4 · Emission maps: farms, fossil, waste, wetlands, fire"
subtitle: "Follow the methane · the whole globe"
short_title: "32.4 Emission maps"
description: "Ten public maps of where methane comes from, and a second map for four of them. Oil and gas differ by 79 against 43 Tg a year, and for rice 39 percent of the gas would have to move to another place. One pixel in India holds 8 Tg of cattle methane. Far stations hardly notice another map of rice. Another map of wetlands moves them by 7 ppb, and the model is wrong by 10 anyway."
label: "ftm-emission-maps"
date: "2027-01-02"
keywords: ["methane", "emission inventory", "EDGAR", "WetCHARTs", "GFEI", "wetlands", "tagged tracers"]
---

+++ {"part": "abstract"}

Maps of methane sources look like satellite pictures, but they're counts: cows times a number, mines times a number. We lay ten of them on our globe, and where we can, a second map next to the first. For oil and gas one says 79 Tg a year and the other 43. For rice the totals agree, and still 39 % of the gas sits in other places. One map has 8 Tg of cattle in a single pixel. Then each source gets its own dye, and the model carries it for two years to fifty stations. Would they notice a wrong map? For rice, no. Oil and gas change the pattern between the stations by 4 ppb and wetlands by 7, while the model misses it by 10 even where its boxes are good enough.

+++

(ftm-emission-maps-problem)=
## The problem

Our model can now carry methane ([32.1](#ftm-globe)), lift it ([32.2](#ftm-up-and-over)) and burn it ([32.3](#ftm-burn)). We used all known sources for that, and we never looked at them. Time to do so.

Nobody has measured where the world's methane comes from. People have counted. They take the number of cows in a country, multiply by what a cow burps in a year, and spread the result over the pastures. They do the same for coal mines, landfills and rice fields. For wetlands they run a model of wet soil and microbes. The result is a map that looks as sharp as a satellite picture. And it's a guess.

It matters, because every inversion starts from such a map. It's the prior of chapter 33, and where the data are thin, the answer *is* the prior. In remote sensing terms it's the background state of a retrieval. You want to know how good it is before you trust what comes out.

**Where do the maps put the methane, how far are two maps of the same thing apart, and would the stations notice?**

### Running example: ten sources, and some rivals

Ten public maps for 2019, or for the nearest year there is, summed up on our boxes. For four of the sources we also have a second map, made by other people in another way. For the wetlands we have ten. And each source has its own dye in the model, so that we can say how much of the methane at a station came from cows.

(ftm-emission-maps-idea)=
## The idea

**ELI5: who spilled the paint?** Ten children paint in one room, each with one colour. In the evening the floor is brown everywhere. You can't say who spilled how much. But suppose you could do the day again, and give each child a colour that never mixes. Then you can look at any spot of the floor and read off ten numbers. In a model you can do exactly that.

```text
  map of cows ───► red dye   ─┐
  map of swamps ─► blue dye  ─┤ same wind,
  map of coal ───► black dye ─┤ same storms,
      ...                     │ same fire
                              ▼
        at each station: ten numbers
        their sum is what a flask reads
```

It works because everything that happens to methane here is in proportion to the methane. Twice the cows make twice the red dye, at every station and every day.

:::{prf:algorithm} From maps to stations
:label: ftm-emission-maps-alg

**Input:** a map a month for each source, and a second map where there is one.

1. Add up each map on the boxes of the model, so that no gram is lost ([Step 1](#ftm-emission-maps-step-1)).
2. Compare the totals of two maps. Then give them the same total, and see how much you'd still have to carry elsewhere ([Step 3](#ftm-emission-maps-step-3)).
3. Carry each source on its own, for two years.
4. Read each dye at the stations ([Step 4](#ftm-emission-maps-step-4)).
5. Swap one map for its rival, and compare the change with what the model gets wrong anyway ([Step 5](#ftm-emission-maps-step-5)).
:::

(ftm-emission-maps-maps)=
## The maps

(ftm-emission-maps-step-1)=
### Step 1: Ten maps

::::{figure}
:label: fig-ftm-emission-maps-sources

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "sources",
  "alt": "A map of the methane from wetlands: strongest in the Congo, the Amazon and Indonesia, with a weaker belt over Canada and Siberia"
}
:::

Pick a source, then point at a box.
::::

Altogether the maps let out 596 Tg in 2019. A quarter is wetlands, and a fifth is cattle. Then come waste, oil and gas, coal, rice, and the small ones. The soils take 34 Tg back in.

Look at how different the maps are in shape. Half of the coal comes from four boxes of 3,312, and we'll have to doubt one of them in a minute. Half of the wetlands needs 45, and the termites need 105. A satellite can find coal mines one by one. Nobody has ever seen a termite plume from space.

Now point at the south of India on the map of cattle. One box lets out 9.1 Tg a year, more than any other box of any source but one. What's there? We went back to the original file, before we summed it up, and there it's one pixel of 11 by 11 km:

| Strongest pixels for cattle (digestion only) | Tg a year |
|---|---|
| 11.25° N, 78.15° E, India | 8.2 |
| 19.75° S, 44.65° W, Brazil | 6.0 |
| 21.95° S, 50.75° W, Brazil | 3.8 |
| 40.55° N, 111.05° E, China | 1.9 |

A cow burps some 50 kg a year. So there'd have to be 160 million cows on those 120 km². The map for coal has such a pixel too, on Sumatra, with 5.8 Tg. My guess is that the count for a country had cows that it couldn't place, and that they all went to one spot. The total may still be right. But if we'd only looked at totals, we'd never have known. **Always look at the map itself, and at its largest pixels.** We leave them in, because that's the file people use, and we'll see in [32.5](#ftm-what-it-sees-step-3) what a satellite says about it.

(ftm-emission-maps-step-2)=
### Step 2: Who has a season?

::::{figure}
:label: fig-ftm-emission-maps-year

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "Wetlands, rice and fires by month. Wetlands go from 125 Tg a year in January to 176 in July, rice from 10 to 78 in August, and fires peak at 55 in September"
}
:::

Each month as a yearly rate.
::::

Three sources make nearly all the seasons. Wetlands go from 125 Tg a year in January to 176 in July, when the north has thawed. Rice goes from 10 to 78, with the flooded fields of Asia in August. Fires have their peak in September, with 55, mostly from peat in Indonesia in that dry year.

Cattle, waste and coal are flat lines. Nobody believes that manure lets out as much in January as in July. There's just no number for it in the file. So if a station says that something rises in summer, an inversion with this prior has only the wetlands, the rice and the fires to blame.

(ftm-emission-maps-step-3)=
### Step 3: Two maps of the same thing

::::{figure}
:label: fig-ftm-emission-maps-rivals

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "rivals",
  "alt": "The second map of coal minus the first. A box on Sumatra, South Africa and China lose the most"
}
:::

Orange: the second map has more.
::::

| Source | First map | Second map | Same total, still to be moved |
|---|---|---|---|
| Coal | 44 Tg | 31 Tg | 26 % |
| Oil and gas | 79 Tg | 43 Tg | 39 % |
| Rice | 36 Tg | 40 Tg | 39 % |
| Wetlands | 149 Tg | 194 Tg | 29 % |

For oil and gas, one map has nearly twice as much as the other. Some of that is honest: GFEI uses what countries report to the UN, and EDGAR its own rates. GFEI is for 2020, when less oil was pumped. And our EDGAR sum has refineries and other processing in it, 7 Tg. Then there's the place. Even if both agreed on the total, you'd have to carry 39 % of it to another box. And our boxes are 400 km wide. On finer boxes the share only goes up.

For coal, nearly half of the gap is that one pixel on Sumatra.

Rice is the opposite case. The totals are 10 % apart, and it looks as if everybody agreed. But 39 % of it sits somewhere else.

::::{figure}
:label: fig-ftm-emission-maps-swamps

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "swamps",
  "alt": "Ten models of the wetlands by month. The nine of WetCHARTs lie between about 100 and 235 Tg a year, and LPJ climbs from 137 in winter to 280 in summer"
}
:::

Nine models of one family, and one of another.
::::

Nobody counts swamps, so here we need models. The nine of WetCHARTs are the ones of a larger family that fit the data best. They go from 124 to 208 Tg a year. LPJ has 194, which fits in, but its summer is much stronger than that of any of the nine: 282 Tg in August, next to 129 to 234.

Be careful with such a fan of models. The nine share their maps of water and their recipe. If all of them miss a swamp, they agree, and it's still missing.

(ftm-emission-maps-stations)=
## The stations

(ftm-emission-maps-step-4)=
### Step 4: Ten dyes at a station

::::{figure}
:label: fig-ftm-emission-maps-adds

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "adds",
  "alt": "Bars for ten sources at a station in Alaska, next to grey bars for the South Pole. Each source adds more in Alaska, and the soils take more away"
}
:::

The second year of each source, after an empty start. The grey bars are the South Pole.
::::

In Alaska, wetlands add 94 ppb in the second year after an empty start. That sounds like a lot, until you look at the grey bar: 62 of them are at the South Pole, too. What came out a year or two ago is spread over the globe by now. Only the last months show where it came from. So from a flask in Alaska, 32 ppb are what the wetlands really say about the north.

Korea is another story. Waste adds 63 ppb more than at the South Pole there and coal 53, because China is right next door. That station sees what its neighbours do, and our box of 400 km can't get its wind from the sea right.

A small warning about the dyes. They should add up to the whole, and they nearly do. Our carrier has a brake against overshoots ([32.1](#ftm-globe-step-4)), and the brake doesn't treat a sum like its parts. After a month, three dyes and one for all three are 2 % apart.

(ftm-emission-maps-step-5)=
### Step 5: Would anyone notice?

Swap one map for its rival, let the model carry both from an empty start, and read all 50 stations in the second year. Two things change. All stations go up or down together, and the pattern between them changes.

| Swap, in the second year | All stations together | Pattern between stations |
|---|---|---|
| Coal: GFEI for EDGAR | −8 ppb | 3.0 ppb |
| Oil and gas: GFEI for EDGAR | −21 ppb | 4.5 ppb |
| Rice: GRPI for EDGAR | +1 ppb | 2.2 ppb |
| Wetlands: LPJ for WetCHARTs | +27 ppb | 6.9 ppb |

The first column looks like good news, and it would go on growing for ten years and more. Flasks are good to 1 or 2 ppb, so 21 should be easy to see. But the level also depends on the drain, and a drain that's 6 % stronger hides 35 Tg of oil and gas. We had that in [31.4](#ftm-leaks-or-oh). So only the pattern is left. There the model itself is off by 22 ppb. Most of that comes from four stations next to big sources, and over the other 46 it's 10. On those, another map of rice changes the pattern by 0.6 ppb, coal by 3.0, oil and gas by 4.4, and wetlands by 7.0. So the stations can't tell two maps of rice apart. For oil and gas it's hard. The wetlands come closest, with about three quarters of the model's own error.

The rice is the most telling. Its two maps disagree about the place of 39 % of the gas, and a typical station moves by less than 1 ppb against the others. For a station that's far away, the wind has done what it does to all maps.

Near a source it's different. In the north of Alaska, LPJ's wetlands add 30 ppb more against the other stations than those of WetCHARTs. That one would be hard to miss. And on Sumatra there's a station, Bukit Kototabang. With GFEI's coal, which doesn't have that pixel, it drops by 18 ppb against the others. But don't read a verdict into that. Against the others, the flasks there are already some 14 ppb above our model even with the pixel, so something else is missing around it.

::::{figure}
:label: fig-ftm-emission-maps-mixer

:::{anywidget} figures/emission_maps.mjs
:css: figures/start.css

{
  "figure": "mixer",
  "alt": "The mean of 2019 at each station against its latitude, by flasks and by the model, with sliders for six sources"
}
:::

Your turn: can you get the stations right? And then, can you do it in a second way?
::::

Halve the waste and leave everything else. The stations are then missed by 18.6 ppb instead of 22.3. Put it back and halve the coal: 18.9. So is it the waste or the coal? They have nearly the same effect, because most of both comes from the east of China as seen from these stations. And all that you've repaired are three stations right next to them, two in Korea and one near Taiwan, where our boxes are too coarse anyway. Leave those out, and the waste makes it worse and the coal hardly better (12.8 ppb become 13.3 and 12.2).

That's the whole trouble with a yearly mean from fifty places. You can turn six knobs, and many settings fit. What helps are more places, the seasons, the isotopes of [31.3](#ftm-isotopes), and a prior that says how far each knob may go. That's [chapter 33](#ftm-ch33).

(ftm-emission-maps-code)=
## The code

Two ways in which a map can be wrong, and what the wind leaves of each.

:::{dropdown} Wrong rates, or wrong places
```python
import jax
import jax.numpy as jnp
import numpy as np

rng = np.random.default_rng(3)


def smooth(x, times):
    """Spread a map a little, round the world from west to east."""
    for _ in range(times):
        x = (x + jnp.roll(x, 1, 0) + jnp.roll(x, -1, 0) + jnp.roll(x, 1, 1)
             + jnp.roll(x, -1, 1)) / 5
    return x


def move(a, b):
    """The share of a source that has to be carried elsewhere to turn one map into the
    other, once their totals are the same."""
    return jnp.abs(a / a.sum() - b / b.sum()).sum() / 2


truth = jnp.asarray(rng.gamma(0.05, 1.0, (46, 72)))       # a few strong boxes
truth = 100 * truth / truth.sum()                         # Tg a year
same_place = truth * jnp.exp(0.5 * jnp.asarray(rng.normal(size=truth.shape)))
next_door = smooth(truth, 2)

for name, rival in (("rates off by a factor of 1.6", same_place), ("places off by a box", next_door)):
    print(f"{name}: total {rival.sum():.0f} Tg, {move(truth, rival):.0%} to be moved, "
          f"{move(smooth(truth, 30), smooth(rival, 30)):.0%} once the wind has mixed it")
```
:::

Rates that are wrong by a factor of 1.6 in each box mean that 19 % of the gas sits in the wrong box. Once the wind has mixed it, 7 % is left of that. But if every source is in the box next door, 69 % would have to be moved, and after the mixing it's 1 %. So far from the sources, the stations can't tell two maps apart whose sources are a few hundred km from each other. For that you need to be close, which is what the first 28 chapters were about.

(ftm-emission-maps-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| cows, landfills and mines are the same all year | manure in summer, landfills under rain | a season that you'd blame on wetlands | maps with a season, or a season as an unknown |
| each source is counted once | wetlands and rice, or wetlands and reservoirs, share a pixel | a total that's too high | one map of water for all |
| maps of leaks that are always there | a few sites with huge, short leaks, [chapter 25](#ftm-ch25) | gas fields that look too small | add what satellites find |
| the spread of our maps is their error | they use the same cows and the same statistics | maps that agree and are all wrong | measured rates, [chapter 30](#ftm-ch30) |

If you remember one thing: **a sharp map isn't a measured one. Look at a second map, and remember that stations far away hear how much comes out, and hardly where.**

Next: we compared flasks with boxes as if they were the same thing. They aren't. [32.5](#ftm-what-it-sees) puts that right.

(ftm-emission-maps-words)=
## Words and symbols

:::{dropdown} Words

- **Inventory**: a map made by counting: things, times what each lets out.
- **Process model**: a map made by a model of nature, such as wet soil.
- **Tagged tracer**: a dye, a gas in the model that only one source lets out.
- **To be moved**: give both maps the same total. It's half of what's left when you add up all differences: the share you'd have to carry to other boxes to turn one into the other.
- **EDGAR, GFEI, GRPI**: inventories of all human sources, of fossil fuels, and of rice.
- **WetCHARTs, LPJ**: models of wetlands.
:::

The maps come from the open archive of the [GEOS-Chem project](https://geos-chem.org), which took each from its authors: EDGAR 8 of the European Commission's Joint Research Centre, GFEI 3 [@scarpelli2025], GRPI [@chen2025], WetCHARTs [@bloom2017], LPJ-EOSIM, GFED 4 [@vanderwerf2017], the termites of CAMS, Etiope's seeps and the reservoirs of ResME. Flasks are NOAA GML's. The model and the drawing code are in GeoBench, in [`reports/ftm-around-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-around-the-planet).
