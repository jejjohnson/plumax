---
title: "22.6 · Beyond colour: radar, heat and night lights"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.6 Radar, heat, lights"
description: "Three ways to see an oil field without its colours. Radar hears metal: a pad with tanks is louder than one without in 78 % of pairs. A flare shows at night in the infrared, even in pixels 375 m wide. And the lights of the field at night show where the work is. Then we ask what each one is good for."
label: "ftm-beyond-colour"
date: "2027-01-01"
keywords: ["methane", "Sentinel-1", "radar", "VIIRS", "gas flare", "night lights", "Planck", "corner reflector"]
abbreviations:
  VIIRS: Visible Infrared Imaging Radiometer Suite, a camera on NOAA's weather satellites
  VV: sent upright and heard upright
  VH: sent upright and heard lying
---

+++ {"part": "abstract"}

Colour tells us what a surface is painted like. We look at the same oil field in three other ways. *Radar* sends its own pulse and listens: smooth ground stays silent, and steel with corners shouts. Above the ground around, the loudest pixel of a pad with tanks is 14 dB, and of a pad without 6 dB. *Heat at night* finds flares: where a pixel is 5 K too warm in the mid-infrared in two of five nights, there was a flame nearby in all eight cases, which is a small number. And it finds only 14 of 53 flames. *Light at night* shows the whole working field at once, and no single well. Radar helps to count tanks. But our pad finder doesn't get better when we hand it the radar on top of the colours.

+++

(ftm-beyond-colour-problem)=
## The problem

In [22.5](#ftm-count-tanks) we tried to count tanks from a dark smudge. It wasn't a great success: at 10 m, in these six bands, a tank hardly leaves a trace.

But a tank is a large steel drum. Steel does a lot of things that paint doesn't. And some sites hardly show by day but can't hide at night: a flare is a flame of a few metres that burns in the dark desert.

So let's ask other instruments. All of their pictures are free, like those of Sentinel-2.

| | what it measures | pixel | when |
|---|---|---|---|
| Sentinel-2 | sunlight that comes back, 0.5 to 2.2 µm | 10 m | morning, no clouds |
| Sentinel-1 | echo of its own radar pulse, 5.5 cm | 10 m (sees about 20 m) | day or night, through clouds |
| VIIRS, heat | what warm things send out, 3.7 and 11.5 µm | 375 m | we take it at night |
| VIIRS, light | faint visible light, 0.7 µm | 750 m | at night, best without a moon |

### Running example: flares and tanks in the Delaware Basin

The 40 km of [22.1](#ftm-from-above) once more. For radar we average five passes of September 2026. For heat and light we take five nights around the new moon of 11 September.

(ftm-beyond-colour-idea)=
## The idea

**ELI5: find the metal drum in a dark yard.** You stand at the fence of a yard at night and want to know what's in there. You could *shout*: a wall of steel answers, a lawn doesn't. You could hold out your *hands*: if something burns, your cheek feels it from far away. And you could wait for somebody to switch the *light* on.

Shouting is radar. Feeling is the thermal infrared. And the light is the light.

You may know all three from the sea. A radar altimeter shouts at the water and listens. An infrared radiometer feels the temperature of the surface. And the same night camera that we use here also sees fishing boats, since squid boats carry very strong lamps.

:::{prf:algorithm} Ask another instrument
:label: ftm-beyond-colour-alg

**Input:** pictures of the same ground from radar, and from VIIRS at night.

1. Put them on the same grid, and look ([Step 1](#ftm-beyond-colour-step-1)).
2. Measure how loud each site is against empty ground ([Step 2](#ftm-beyond-colour-step-2)).
3. Ask whether that helps the finder ([Step 3](#ftm-beyond-colour-step-3)).
4. At night, look for cells that are too warm at 3.7 µm ([Step 4](#ftm-beyond-colour-step-4)).
5. Hold them against flames that we can see by day ([Step 5](#ftm-beyond-colour-step-5)).
:::

(ftm-beyond-colour-radar)=
## Radar: who answers?

(ftm-beyond-colour-step-1)=
### Step 1: Look at it

::::{figure}
:label: fig-ftm-beyond-colour-ground

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "ground",
  "alt": "Three pieces of the Delaware Basin, 1.2 km wide, in colour, in radar and with the open map. In radar the pads are dark and smooth, and the tanks on them are bright points"
}
:::

Start with radar, guess where the tanks are, and then press *colour and map*.
::::

Why does it look like this? The pulse comes in from the side, at an angle of 30 to 45 degrees.

- **Flat gravel** acts like a mirror. The pulse bounces off and away, and little comes back: dark.
- **Bushes and rough soil** scatter it in all directions. Some comes back: grey.
- **A tank on a flat pad** makes a corner. The pulse hits the ground, then the wall, and goes straight back where it came from: very bright.

It's the trick of the reflector on a bicycle, and of the metal corners that sailors hang in the mast. So a small thing with a corner can be louder than a large field without.

How loud? Echoes cover such a wide range that we write them in decibels: $10 \log_{10}$ of the ratio. 10 dB more is ten times the power, and 20 dB a hundred times.

(ftm-beyond-colour-step-2)=
### Step 2: How loud are the tanks?

For each pad we take its loudest pixel and compare it with the ground of the field. We do the same for pieces of empty ground of the same shapes. That's only fair: among many pixels the loudest one is always a bit loud.

::::{figure}
:label: fig-ftm-beyond-colour-echo

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "echo",
  "alt": "The loudest pixel, in decibels above the ground, for 1,081 pads with tanks, 1,888 pads without, and 2,569 pieces of empty ground. The middle values are 14, 6 and 2 decibels"
}
:::

Move to 10 dB and read off who is still there.
::::

The middle values are 14, 6 and 2 dB. So the loudest pixel of a pad with tanks sends back 25 times as much as the ground. Take one pad with tanks and one without: the one with tanks is louder in 78 % of all pairs.

It isn't 100 %, and that's no surprise. Pump jacks, trucks and pipes are steel too. Some tanks aren't on the map. And some pads with tanks stay quiet.

That's why radar was the best help for counting tanks in [22.5](#ftm-count-tanks).

(ftm-beyond-colour-step-3)=
### Step 3: Does it help to find pads?

Then it should help the finder of [22.4](#ftm-where) too, shouldn't it? We train it again with eight bands instead of six: the colours and both radar channels. Everything else stays the same.

::::{figure}
:label: fig-ftm-beyond-colour-finder

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "finder",
  "alt": "In each of five groups of size, the network with colour and radar finds about as many pads as the one with colour alone"
}
:::

Each point is one training. Compare the two bars of a group with the distance between their points.
::::

**No, it doesn't.** With colour alone the average precision was 74 to 76 % in three trainings. With radar it's 73 %, twice. So if anything it's a little worse.

That's less strange than it sounds. Radar says "steel", and most pads here have no tanks on the map. What makes a pad a *pad* is a pale rectangle, and colour already has that. Radar knows something else, and something else only helps if you ask for it. For tanks we asked, and it did.

(ftm-beyond-colour-heat)=
## Heat: who burns?

(ftm-beyond-colour-step-4)=
### Step 4: A flame in a pixel of 375 m

A flare's flame is a few metres wide, and the pixel is 375 m. So the flame fills about one part in ten thousand. Who could see that?

It depends on the wavelength. Everything warm sends out light, and Planck's law says how much:

:::{important} What a warm thing sends out

$$
B(\lambda, T) = \frac{2 h c^2}{\lambda^5} \, \frac{1}{e^{\,h c / (\lambda k_B T)} - 1}
$$ (ftm-beyond-colour-eq-planck)

$\lambda$ is the wavelength, $T$ the temperature, $h$ Planck's constant, $c$ the speed of light, $k_B$ Boltzmann's constant.
:::

Put in numbers, for ground of 295 K and a flame of 1,800 K:

| | 3.7 µm | 11.5 µm |
|---|---|---|
| a square metre of flame against one of ground | 69,000 times as much | 68 times as much |
| so a flame on 1/10,000 of the pixel adds | 690 % | 0.7 % |
| and the pixel looks warmer by | 55 K | 0.5 K |

So the flame jumps out at 3.7 µm, and is invisible at 11.5 µm. That gives a simple test. Take the difference of the two temperatures. Most ground looks about the same in both bands. A cell that's warmer at 3.7 µm than the cells around it has something small and very hot in it.

We do it at night, because by day the sun also shines at 3.7 µm.

(ftm-beyond-colour-step-5)=
### Step 5: Hold it against flames by day

To check, we need flames that we know of. Sentinel-2 sees some by day: a flame sends more light at 2.2 µm than at 1.6 µm, and sunlit ground nearly never does.

::::{figure}
:label: fig-ftm-beyond-colour-flame

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "flame",
  "alt": "A piece of 640 metres with two pads. In visible colours nothing is unusual. In the shortwave infrared two flames glow red and yellow"
}
:::

The same ground in two ways. In the first one you wouldn't stop.
::::

On that one morning there were 53 such spots in the field, and 79 % of them lie within 150 m of the middle of a pad. Now the nights:

::::{figure}
:label: fig-ftm-beyond-colour-hot

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "hot",
  "alt": "The Delaware Basin with cells that were warmer at night than their surroundings, and the 53 flames that Sentinel-2 saw by day. Above 5 kelvin in at least 2 of 5 nights, 8 of 8 hot cells have a flame within 600 metres, and 14 of 53 flames have a hot cell"
}
:::

Lower the line to 3 K, then to 1.5 K. You gain flames, and you gain squares without one.
::::

At 5 K, in at least two nights of five, we get 8 cells, and all 8 have a flame within 600 m. By chance that would be 3 %. But only 14 of the 53 flames have such a cell. At 3 K it's 12 cells of 24, and 17 flames.

(We picked 5 K after seeing all of these numbers, and eight cells are few. So don't read it as "always right".)

What's with the other flames? They may be too small for a pixel of 375 m, or they burn only now and then. We haven't tested which. And what's with the 12 cells without a flame? They may be flares that were out in the morning when Sentinel-2 came by. We can't tell here, since we have one morning only.

So heat at night is a good witness with poor eyes: when it's strong and comes back a second night, believe it. It's used worldwide to add up how much gas is burned. To find all flares of a field it's not enough.

(ftm-beyond-colour-light)=
## Light: who's awake?

::::{figure}
:label: fig-ftm-beyond-colour-night

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "night",
  "alt": "Light at night over 240 by 200 km of Texas and New Mexico, the middle of five nights. Carlsbad, Hobbs and Pecos are bright spots, and between them the oil field glows in hundreds of points"
}
:::

Three towns are marked. Everything else that glows out there is mostly the oil and gas industry.
::::

This is desert. Hardly anybody lives between these towns, and it's still full of light: flares, drilling rigs, lamps at plants.

Does light lead us to pads? Only roughly. Cells with no pad within 600 m have a middle brightness of 0.95 nW/cm²/sr. With one or two it's 1.3, with three to five it's 2.0, with six to nine 3.0. With ten and more it falls again to 2.1. So light says "here's an industry", and not "here's a well". With pixels of 750 m we shouldn't expect more.

::::{figure}
:label: fig-ftm-beyond-colour-glow

:::{anywidget} figures/beyond_colour.mjs
:css: figures/start.css

{
  "figure": "glow",
  "alt": "Light at night against the number of pads near the cell. The middle brightness climbs from 0.95 with no pad to 3.0 with six to nine, and falls to 2.1 with ten or more. In every group the cells spread over a factor of three to more than twenty"
}
:::

The bars hold eight in ten cells. They overlap nearly everywhere, and that's why one cell tells you little.
::::

(ftm-beyond-colour-code)=
## The code

The table of Step 4, and how small a flame can be before it's lost.

:::{dropdown} A small flame in a large pixel
```python
import numpy as np

H, C, K = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def planck(wave, kelvin):
    """What a surface sends out at a wavelength (m), in W/m2/sr/m."""
    return 2 * H * C**2 / wave**5 / np.expm1(H * C / (wave * K * kelvin))


def looks_like(wave, light):
    """The temperature (K) that a black surface with this light would have."""
    return H * C / (wave * K) / np.log1p(2 * H * C**2 / wave**5 / light)


ground, flame = 295.0, 1800.0
for name, wave in [("3.7 um", 3.7e-6), ("11.5 um", 11.5e-6)]:
    a, b = planck(wave, ground), planck(wave, flame)
    mixed = a + (b - a) * 1e-4
    print(f"{name}: flame / ground {b / a:7.0f}, adds {(mixed - a) / a:6.1%}, looks {looks_like(wave, mixed) - ground:5.2f} K warmer")

print("width of the flame, and how much warmer a pixel of 375 m looks at 3.7 um and at 11.5 um:")
for wide in (0.5, 1, 2, 4, 8):
    share = wide**2 / 375**2
    warm = [looks_like(w, planck(w, ground) * (1 - share) + planck(w, flame) * share) - ground for w in (3.7e-6, 11.5e-6)]
    print(f"{wide:4.1f} m   {warm[0]:6.1f} K   {warm[1]:6.2f} K")
```
:::

A flame of one square metre already makes the pixel look 9 K warmer at 3.7 µm. At 11.5 µm you need one 8 m wide to get 2 K.

That's the best case. We let the flame send out as much as a black surface does, but a real flame is partly transparent, and sends less. So real flares look weaker than in this table.

(ftm-beyond-colour-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| gravel is smooth for radar | mountains, or a city | everything shouts | compare each place with itself over time |
| metal is a site | pylons, trains, car parks | loud points without a pad | ask for radar *and* colour |
| a hot cell is a flare | wildfires, steel works, volcanoes | heat that isn't on any pad | several nights, and the open map |
| the flare burns when we look | it's lit now and then | flames by day that are missing at night | more nights |
| no clouds at night | winter, or the tropics | empty nights | use more nights, and only the clear ones |

One more thing, and it's important for methane. A flare that *burns* shows up here. A flare that has gone out sends its gas up unburnt, and it's dark and cold. So the worst flare is the one that this page can't see. Remember that when you ask whose gas it is, in [chapter 24](#ftm-ch24).

If you remember one thing: **ask what each instrument is good at.** Radar hears steel and corners. Heat feels large flames. Neither can tell you that there's nothing.

Next, in [22.7](#ftm-new-country), the last tutorial of the chapter, we take all we've learned to another country. It won't go well.

(ftm-beyond-colour-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $B$ | light that a warm surface sends out | scalar | W/m²/sr/m |
| $\lambda$ | wavelength | scalar | m |
| $T$ | temperature | scalar | K |
| $h$, $c$, $k_B$ | constants of Planck, of light, of Boltzmann | scalars | J s, m/s, J/K |

:::

:::{dropdown} Words

- **Radar**: an instrument that sends a pulse and measures the echo.
- **Decibel (dB)**: ten times the logarithm of a ratio. 10 dB is ten times as much.
- **VV, VH**: the pulse is sent upright. VV is the part of the echo that's still upright, VH the part that came back lying.
- **Corner reflector**: two or three walls at right angles, which send a pulse back where it came from.
- **Brightness temperature**: the temperature that a black surface would have if it sent out the same light.
- **Flare**: a pipe where gas that nobody wants is burned.
:::

The numbers and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The pictures contain modified Copernicus Sentinel data, 2026 (Sentinel-1 and Sentinel-2). The night pictures are from VIIRS on NOAA-20, by NOAA. Pads and tanks are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0.
