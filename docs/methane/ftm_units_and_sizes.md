---
title: "1.2 · ppb, ppm·m, kg/m², kg/h: the units and the sizes"
subtitle: "Follow the methane · the whole chain"
short_title: "1.2 Units and sizes"
description: "One leak in every unit that people use for methane: what a nose, a beam, a pixel and an inventory call it, and how to walk from each to the next. Then how large leaks are, from a stove to a blowout, which of them a satellite could see at all, and the mix-ups that change a rate without anybody noticing."
label: "ftm-units-and-sizes"
date: "2027-01-02"
keywords: ["methane", "units", "ppb", "ppm m", "column", "kilograms per hour", "standard cubic feet", "detection limit", "global warming potential"]
---

+++ {"part": "abstract"}

A chemist says 15 ppm more than usual, a satellite 710 ppm·m, an engineer 52,000 cubic feet an hour, and an inventory 8,800 t a year. They all mean the same leak of 1,000 kg/h. This page puts the units side by side and shows the way from each to the next. The one that bites is ppm·m. It counts how much room the gas takes, not what it weighs, and in the Permian Basin 1,000 ppm·m weigh 12 % less than the handbook says in the middling hour of a year. Then come the sizes, from a stove that's off (58 mg/h) to the blowout of Aliso Canyon (60 t/h), nine powers of ten. Of our seven examples a sharp satellite sees the largest two in most looks, and the one that sees the whole planet every day only the largest. At the end we look at mix-ups between units. Each costs between 5 and 25 %, or a factor of almost three, and they multiply.

+++

(ftm-units-and-sizes-problem)=
## The problem

You read three reports about the same compressor station. The first one says that a person with an instrument read 15 ppm more than usual, 1 km downwind. The second has a satellite map with up to 710 ppm·m at the same distance. The third, from the company, has 52,000 standard cubic feet of methane an hour. Do they agree?

They do. But you can't see it, and that's the trouble. **How do you get from any of these numbers to any other? And which leaks are large enough to be seen at all?**

You know this from the sea. Salt is in g/kg, in practical units, or hidden in a conductivity. Transport is in sverdrups, or in tonnes a year. None of this is hard. But somebody gets it wrong every year, and the numbers look fine.

### Running example: the station of 1.1

The compressor station of [1.1](#ftm-one-pass) lets out 1,000 kg of methane an hour. The wind is steady at 3 m/s. For the weight of the air we don't make anything up: we take ERA5, a reconstruction of the real weather, at ten airports of the Permian Basin in Texas and New Mexico, for each hour of 2024.

::::{figure}
:label: fig-ftm-units-and-sizes-convert

:::{anywidget} figures/units_and_sizes.mjs
:css: figures/start.css

{
  "figure": "convert",
  "alt": "A slider for a leak, and below it the same leak in the words of seven people. At 1,000 kilograms an hour these are 17,000 grams a minute, 52,000 standard cubic feet an hour, 1,400 normal cubic metres an hour, 8,800 tonnes a year, 260,000 tonnes of CO2-equivalent a year, 0.0088 teragrams a year, and 64,000 cows"
}
:::

One leak, seven people. Move it, and see who starts to care.
::::

(ftm-units-and-sizes-idea)=
## The idea

**ELI5: sugar in tea.** How sweet is your tea? You can taste a sip: that's a *share*, so much sugar in so much tea. You can ask how much sugar you'd get if you looked straight down through the cup and scraped it all to the bottom: that's an amount *on each bit of the table*. You can ask how much sugar is in the whole cup. And if somebody keeps pouring sugar in, you can ask how many spoons *a minute*. Four good questions, four units. You can't say that one of them is larger than another.

For methane they are

| Question | Unit | Who uses it |
|---|---|---|
| which share of the air here is methane? | ppb, ppm | noses, towers, TROPOMI |
| how much gas is above this square metre? | ppm·m, kg/m² | cameras in planes and satellites |
| how much gas is in the picture? | kg | [chapter 19](#ftm-mask-cost) |
| how much comes out? | kg/h | companies, laws, inventories |

:::{prf:algorithm} From a share to a rate
:label: ftm-units-and-sizes-alg

**Input:** a share $\chi$ of the air that's methane, or a column in ppm·m; the pressure $p$ and the temperature $T$ of the air *where the plume is*; the wind $U$.

1. Share to kg in a cubic metre: times $p M / R T$ ([Step 1](#ftm-units-and-sizes-step-1)).
2. Add up along the way that the light goes: a column in kg/m² ([Step 2](#ftm-units-and-sizes-step-2)).
3. Add up over the pixels, times the area of one: the mass, in kg.
4. Times wind, over length: the rate ([1.1](#ftm-one-pass-step-6)).
:::

(ftm-units-and-sizes-walk)=
## From one unit to the next

(ftm-units-and-sizes-step-1)=
### Step 1: A share of the air

1 ppm means that one molecule in a million is methane. Clean air has about 1.9 ppm, or 1,900 ppb. This number has one great strength: it doesn't change when air gets warm, or rises up a mountain. You can't spoil it by moving it about, as long as no other air mixes in.

But it isn't an amount. To get kilograms, you need to know how much air there is, and that's the gas law:

$$
C = \frac{p\,M}{R\,T}\;\chi
$$

Here $C$ is the methane in a cubic metre in kg, $M$ = 0.01604 kg the weight of a mole, and $R$ the gas constant. At sea level and 15 °C a cubic metre of pure methane weighs 0.68 kg. So 1 ppm is 0.68 mg in each cubic metre.

(ftm-units-and-sizes-step-2)=
### Step 2: Look through it

Light goes through the whole plume and comes out a bit darker. It can't tell a thick layer of thin gas from a thin layer of thick gas. 1,000 ppm over 1 m, or 1 ppm over 1,000 m: it's the same number of molecules in the way. So you multiply the two and call it 1,000 ppm·m.

There's a nice way to picture it. Take all the extra methane above your square metre, push it down to the ground, and keep it pure. **1,000 ppm·m is a layer of pure methane, one millimetre thick.** In the middle of our plume, at 1 km, the film is 0.7 mm thick.

How much does that film weigh? It's the gas law again:

$$
\Delta X = \frac{p\,M}{R\,T}\;\times 10^{-6} \times (\text{ppm m})
$$

At sea level and 15 °C, 1 ppm·m is 0.678 mg/m². You find this number in many papers and programs, and it's what plumax takes if you don't say otherwise. But a layer of gas gets thicker when it's warm and when there's less weight on it, without any new gas in it. So let's see how well the number does where the leaks are.

::::{figure}
:label: fig-ftm-units-and-sizes-weigh

:::{anywidget} figures/units_and_sizes.mjs
:css: figures/start.css

{
  "figure": "weigh",
  "alt": "Sliders for temperature and pressure, and two bars: 0.678 milligrams per square metre in the handbook, and the weight here. In the middling hour of the Permian Basin, at 20 degrees and 906 hectopascal, it is 0.596, and a leak would come out 14 percent too high"
}
:::

The weight of 1 ppm·m. Go to the Permian Basin, then up to La Paz.
::::

In the Permian Basin, in the middling hour of 2024, 1 ppm·m weighs 0.88 times the handbook's number. In 9 of 10 hours it lies between 0.83 and 0.94. So with the handbook's number your leak is 14 % too high, hour after hour, and no amount of pictures averages that away. It's simply the height: the ground there is at nearly 1,000 m, and the air is thinner. The seasons and the time of day add about ±5 % to that.

The cure is one line: give the function the pressure and the temperature of your scene. But first find out which air the ppm·m of your map are for. Most are for the air of the scene. If somebody has already turned them into ppm·m of standard air, the handbook's number is the right one, and our cure would make the leak 12 % too low.

One warning. There's gas in the plume, and gas in all the air above. For a plume, take the air *near the ground*, since that's where the gas is.

(ftm-units-and-sizes-step-3)=
### Step 3: Spread it over all the air

TROPOMI doesn't report ppm·m. It gives ppb again, but of something else: of *all* the air from the ground to space. Above each square metre at sea level there are 356,700 mol of air. If you stir our film of methane into that, little is left:

$$
1{,}000\ \text{ppm m} \;\approx\; 119\ \text{ppb of all the air}
$$

So there are two kinds of ppb, and they sound the same. At 1 km downwind of our leak, a nose in the middle of the plume reads 15 ppm more than usual. That's 15,000 ppb. At the same spot, the whole air above has 85 ppb more. Both are right.

::::{figure}
:label: fig-ftm-units-and-sizes-sights

:::{anywidget} figures/units_and_sizes.mjs
:css: figures/start.css

{
  "figure": "sights",
  "alt": "Extra methane over what is in the air anyway, against the distance, on axes in powers of ten. At 50 metres a nose has over 500 times as much, and at 5 kilometres 0.7 times. The whole air above it goes from 0.85 times down to 1 percent. A pixel of 25 metres has 34 percent near the leak, and from 500 metres on the same as the whole air. A pixel of 6.2 kilometres goes from 0.07 percent, when half of it lies upwind of the leak, to 0.14 percent at 3 kilometres"
}
:::

The same plume for a nose, for a beam straight up, and for pixels of two sizes with their middle at that distance.
::::

The dashed lines are pixels. If a pixel is wider than the plume, its number is a mean over plume and clean air. When all the gas blows through it, it holds $q / (U\,W)$ on average, with $W$ the side of the pixel ([10.3](#ftm-who-sees-what-step-1)). That's the most that a pixel can get. At 1 km our plume is much wider than 25 m, and GHGSat's pixel has 84 ppb in place of 647. For 1,000 kg/h at 3 m/s, if all the gas goes through:

| Pixel | Column, g/m² | ppm·m | ppb of all the air |
|---|--:|--:|--:|
| GHGSat, 25 m | 3.70 | 5,460 | 647 |
| Tanager-1, 30 m | 3.09 | 4,550 | 539 |
| EMIT, 60 m | 1.54 | 2,270 | 270 |
| TROPOMI, 6.2 km | 0.015 | 22 | 2.6 |

[^col]: In [10.3](#ftm-who-sees-what) you find 675 ppb for GHGSat in place of 647. There we took the air above a typical place, which is a bit higher than the sea. With less air to stir it in, the same gas makes more ppb. This is the trap of Step 2 once more.

Always say which ppb you mean.[^col] The literature writes XCH₄ for the one of the whole air.

(ftm-units-and-sizes-sizes)=
## How large is a leak?

(ftm-units-and-sizes-step-4)=
### Step 4: From a stove to a blowout

Now the numbers need a feeling. Here are seven things that let out methane. Most of these numbers are means over many that somebody measured. The fifth is a limit in a law, and the sixth is ours.

::::{figure}
:label: fig-ftm-units-and-sizes-ladder

:::{anywidget} figures/units_and_sizes.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "Seven leaks on an axis in powers of ten. A gas stove that is off 58 milligrams an hour, a dairy cow 16 grams, a valve controller 160 grams, a mean compressor station 76 kilograms, a super-emitter by law 100, our station 1,000, and the Aliso Canyon blowout 60 tonnes an hour. A bar shows where a satellite sees half of the leaks"
}
:::

Pick a satellite. What's to the right of the grey bar has a good chance to be seen.
::::

| What | In the source | kg/h | Cows |
|---|---|--:|--:|
| a gas stove that's off [@lebel2022] | 57.9 mg/h | 0.000058 | 0.004 |
| a dairy cow in North America [@ipcc2019livestock] | 138 kg a year | 0.016 | 1 |
| a controller that opens a valve with gas pressure, mean [@epa2024pneumatics] | 8.8 scf/h of gas | 0.16 | 10 |
| a compressor station, mean [@zimmerle2015] | 670 t a year | 76 | 4,900 |
| a "super-emitter" in the rules of the US [@epa2024super] | 100 kg/h | 100 | 6,400 |
| our station | 1,000 kg/h | 1,000 | 64,000 |
| the blowout of Aliso Canyon, at its worst [@conley2016] | 60 t/h | 60,000 | 3.8 million |

Two of these rows needed a second number. The controller's 8.8 scf are *gas*, not methane. We took 94 % methane, as in the pipe of the test below. At a well it can be a good deal less. And a mean of 670 t a year hides a lot: the same study finds that one station in 25 is a super-emitter at any one time, and that those few let out 23 % of the gas.

(ftm-units-and-sizes-step-5)=
### Step 5: Could it show up at all?

A leak has to stand out from the noise in a pixel. In [10.3](#ftm-who-sees-what-step-2) we found a rule that's right within a factor of about 1.6 for eight satellites. Half of the leaks of this size are seen:

$$
q_{50} = 2.89\;\sigma\,U\,W
$$

with $\sigma$ the noise of one pixel in kg/m². In a wind of 3 m/s:

| | Half of them are seen at | In cows |
|---|--:|--:|
| GHGSat | 88 to 124 kg/h | 6,600 |
| Tanager-1 | 92 to 182 kg/h | 8,200 |
| EMIT | 390 to 1,170 kg/h | 43,000 |
| MethaneSAT | 720 to 1,090 kg/h | 56,000 |
| TROPOMI | 16,000 kg/h | 1,000,000 |

(MethaneSAT has been silent since June 2025.) So that's the answer to our question. No satellite of today sees a stove, or a cow. A mean compressor station is just below what the sharpest ones see. Our station is well above. And TROPOMI, which sees the whole planet every day, needs something like Aliso Canyon.

That doesn't mean that small leaks don't count. 3.8 million cows let out as much as Aliso Canyon at its worst, and the world has many times more cows than that. What you can see and what matters are two questions. [Chapter 30](#ftm-ch30) takes up the second one.

(ftm-units-and-sizes-traps)=
## Testing: the mix-ups

Does anybody really get this wrong? Let's check a real table. In the metered test that we saw in [1.1](#ftm-one-pass-teams), the meter counted standard cubic feet of gas, and the table also has kg/h of methane. Divide one by the other for the 32 leaks, and you get 0.0180 kg for each cubic foot. Pure methane has 0.0192. The ratio is 0.94, for every single leak to within 1 %: the gas in that pipe was 94 % methane, and Stanford's group took care of it. If you had taken the meter's feet and the number for pure methane, all your "true" leaks would be 6 % too high.

Here are the mix-ups that we'd look for first.

::::{figure}
:label: fig-ftm-units-and-sizes-traps

:::{anywidget} figures/units_and_sizes.mjs
:css: figures/start.css

{
  "figure": "traps",
  "alt": "Six mix-ups with their factors: normal cubic metres taken as standard ones 0.95, the gas taken as pure methane 1.06, a handbook's ppm metre in the Permian 1.14, kilograms of carbon taken as methane 0.75, short tons taken as tonnes 1.10, and 100 years of warming taken as 20, 0.36. With the first three on, the report is 1.15 times the truth"
}
:::

Switch them on and off. Which pairs hide each other?
::::

| Mix-up | The report is off by | How it happens |
|---|--:|---|
| normal m³ (0 °C) taken as standard m³ (15 °C) | × 0.95 | "Nm³" and "Sm³" look alike, and some countries use yet another temperature |
| gas taken as methane | × 1.06, more at a well | meters count gas: 94 % methane in the pipe of the test, and less where it comes out of the ground |
| handbook's ppm·m, far above the sea | × 1.14 in the Permian | the conversion has a pressure in it, and nobody asks for yours |
| kg of carbon taken as kg of methane | × 0.75 | carbon budgets count C, not CH₄ |
| short tons taken as tonnes | × 1.10 | the US ton has 907 kg |
| 100 years of warming taken as 20 | × 0.36 | "CO₂-equivalent" without the years |

About the last one: a kg of fossil methane warms like 29.8 kg of CO₂ if you look at the next 100 years, and like 82.5 kg over the next 20 [@forster2021]. Older reports have 25. Both new numbers are right, for different questions. But "260,000 t of CO₂-equivalent" without the years can mean three different leaks.

And one that no table can hold: **a rate is not a year.** 1,000 kg/h are 8,800 t a year only if the valve stays open all year. A satellite saw it for a second. [Chapter 26](#ftm-clear-looks) is about what you may say then.

Some of these push up and some down, so a wrong number can look right, as in [1.1](#ftm-one-pass-teams). The way out is dull, and it works: carry the unit in the name of the variable, and convert in one place, with one function.

(ftm-units-and-sizes-code)=
## The code

:::{dropdown} One leak in every unit
```python
import numpy as np
from plumax.obs import ppm_m_to_column_mass

HOUR, COW = 3600.0, 138 / (365.25 * 24)          # s, kg/h of a dairy cow
AIR = 356_700                                    # mol in all the air above 1 m2 at sea level
METHANE = 0.0160425                              # kg/mol

# what one ppm m weighs, mg/m2
for place, hpa, celsius in [("sea level", 1013, 15), ("Permian, usual", 906, 20), ("Permian, hot", 906, 35)]:
    w = ppm_m_to_column_mass(1.0, pressure_pa=100 * hpa, temperature_k=celsius + 273.15)
    print(f"{place:15s} {1e6 * float(w):.3f} mg/m2 in a ppm m")

# one leak in every unit
leak, wind, pixel = 1000.0, 3.0, 30.0            # kg/h, m/s, m
column = leak / HOUR / (wind * pixel)            # kg/m2: all of the gas crosses one pixel
scf = float(ppm_m_to_column_mass(1e6, pressure_pa=101_325, temperature_k=288.706)) * 0.3048**3
print(f"{leak:.0f} kg/h = {leak / scf:,.0f} scf/h = {leak * 24 * 365.25 / 1000:,.0f} t a year = {leak / COW:,.0f} cows")
print(f"in a pixel of {pixel:.0f} m: {1000 * column:.2f} g/m2")
print(f"                  = {column / (ppm_m_to_column_mass(1.0, pressure_pa=101_325, temperature_k=288.15)):,.0f} ppm m")
print(f"                  = {1e9 * column / METHANE / AIR:,.0f} ppb of the whole air")
```
:::

(ftm-units-and-sizes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the gas is in air like that near the ground | the plume is hot, or rises over a mountain | columns that are too heavy | the pressure and temperature at the plume's height |
| dry air | very humid days: water vapour takes up to 4 % of the room | shares that differ by as much between a "dry" and a "wet" instrument | ask for dry air, as most networks give it |
| all of the gas crosses one pixel | the plume is wider than the pixel, far downwind | less in each pixel than $q/(U W)$ | add up across the plume, [19.3](#ftm-flux-lines) |
| a wind of 3 m/s | it's windier | the smallest leak that's seen grows with the wind | [25.2](#ftm-conditions) |
| the rule of 10.3 | bright or dark ground, a low Sun | fewer finds than planned | [chapter 25](#ftm-detection-curve) |

If you remember one thing: **ppb is a share, ppm·m is a thickness, kg/m² is a weight, kg/h is a flow. To get from a thickness to a weight you need the pressure and the temperature, and if you don't give them, somebody else's are used.**

Next: the wind. So far it was 3 m/s, because we said so. [Chapter 2](#ftm-wind-profile) measures it.

(ftm-units-and-sizes-words)=
## Words and symbols

:::{dropdown} Words

- **ppm, ppb**: parts in a million, in a billion, of the molecules of the air. Also mixing ratio, $\chi$.
- **XCH₄**: the methane in the whole air above a place, as a share of it, in ppb.
- **ppm·m**: a share times a length. 1,000 ppm·m is a layer of pure methane 1 mm thick.
- **Column, $\Delta X$**: the extra gas above one square metre, in kg/m².
- **$p$, $T$**: pressure in Pa and temperature in K of the air where the gas is.
- **$M$, $R$**: the mass of a mole of methane, 0.01604 kg, and the gas constant, 8.314 J/(mol K). (In 1.1, $M$ is the mass in the picture.)
- **$q$, $U$, $W$**: the leak rate, the wind, and the side of a pixel.
- **scf**: standard cubic foot, 28.3 litres of gas at 15.6 °C and one atmosphere.
- **Tg**: a million tonnes. Also megatonne, Mt.
- **GWP**: global warming potential, how many kg of CO₂ warm like one kg of a gas, over some years.
:::

The numbers and the drawing code are in GeoBench, in [`reports/ftm-once-through/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-once-through). The weather is ERA5, from the Copernicus Climate Change Service, by way of NCAR's open copy.
