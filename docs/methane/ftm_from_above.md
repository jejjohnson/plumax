---
title: "22.1 · Wells, tanks, flares, mines, landfills, farms from above"
subtitle: "Follow the methane · find the infrastructure"
short_title: "22.1 Sites from above"
description: "A field guide to the places that leak methane, as a satellite sees them. What does each look like, how wide is it in pixels, what colour is it, and where does its gas get out? A well pad is eight pixels of Sentinel-2. A tank is a sixth of one."
label: "ftm-from-above"
date: "2027-01-01"
keywords: ["methane", "infrastructure", "Sentinel-2", "well pad", "flare", "landfill", "feedlot", "mixed pixel"]
---

+++ {"part": "abstract"}

Chapters 7 to 21 looked at the gas. Now we look at the ground: who could have leaked it? This page is a field guide. We show nine kinds of sites in real Sentinel-2 pictures, and say what to look for and where the gas gets out. Then we measure. On the open map of nine oil fields the middle well pad is 77 m wide, or eight pixels of 10 m. The middle storage tank is 4.6 m wide and fills a sixth of one pixel. In eight of the nine fields pads are paler than their ground in every band. In Algeria they're *darker* in the infrared. Keep Algeria in mind: it comes back in the last tutorial of the chapter.

+++

(ftm-from-above-problem)=
## The problem

You've found a plume, say with the matched filter of [12.2](#ftm-matched-filter), and you've turned it into a rate in chapters 19 to 21: 800 kg/h. Somebody has to drive there and close a valve. But which valve, and whose?

The gas can't tell you. Near its source the plume covers a few pixels, and in those pixels there may be a well, three tanks, a compressor and a farm. So you need a second map, of *things*. This chapter makes it.

And before we teach a computer to find these things, we should be able to find them ourselves. So let's practise.

### Running example: a gas field

Most of this chapter plays in the Delaware Basin, which Texas and New Mexico share. It's the western half of the Permian, the largest oil field of the United States. Our piece is 40 by 40 km, in New Mexico just north of the border. The picture is from Sentinel-2, on 11 September 2026.

We also took eight smaller pieces, 20 by 20 km each: the Midland Basin next door, Colorado, North Dakota, North Texas, Argentina, Siberia, Iraq and Algeria.

(ftm-from-above-idea)=
## The idea

**ELI5: spot the swimming pool.** You look down from an aeroplane. Somebody asks: who can find a swimming pool? The first one takes you a minute. After ten you see them everywhere, since you know what to look for: small, bright blue, behind a house.

That's three clues, and they're the three of this page:

- **Shape and size.** How many pixels is it?
- **Colour.** Does it look different from the ground around it, and in which band?
- **Company.** A pool has a house. A tank has a pad, and a pad has a road.

If you've ever looked for an eddy in an ocean colour picture, you did the same. One green pixel says nothing. A green ring of 100 km, with a cold middle, says a lot.

:::{prf:algorithm} Ask a picture three questions
:label: ftm-from-above-alg

**Input:** a satellite picture, and something you want to find in it.

1. Know what it looks like ([Step 1](#ftm-from-above-step-1)).
2. Work out how many pixels it has ([Step 2](#ftm-from-above-step-2)).
3. If that's less than one, work out what's left of it ([Step 3](#ftm-from-above-step-3)).
4. Compare its colour with the ground around it ([Step 4](#ftm-from-above-step-4)).
:::

(ftm-from-above-guide)=
## The field guide

(ftm-from-above-step-1)=
### Step 1: Know what it looks like

::::{figure}
:label: fig-ftm-from-above-guide

:::{anywidget} figures/from_above.mjs
:css: figures/start.css

{
  "figure": "guide",
  "alt": "Sentinel-2 pictures of nine sites that can leak methane, chosen with buttons: a well pad, tanks, a flare, a gas plant, a refinery, a coal mine, a landfill, a feedlot and sewage works"
}
:::

Go through them once, and then again without reading. Watch the scale bar: the first three pictures are 640 m wide, and the others 3.2 km.
::::

Did you notice the flare? In the colours that you can see there's nothing. A flame is small and the sun is bright. But at 2.2 µm a hot flame outshines the sunlit ground, and the picture shows that band as red.

Where does the gas get out?

| Site | It leaks from | How much do we know? |
|---|---|---|
| well pad, tanks | hatches and valves on tanks, seals, pumps driven by gas | many small leaks, a few huge ones that come and go [@cusworth2026] |
| flare | flames that don't burn everything, and flames that are out | 91 % of the methane burns, not the 98 % that had been assumed [@plant2022] |
| gas plant, compressors | seals of compressors, valves, vents | few places, large leaks |
| coal mine | the fans of its shafts, and the open pit | the gas must go out, since it could explode |
| landfill | the cover, often where waste is being dumped | 52 % of some 200 American landfills had a plume that a plane could see, and 60 % of those leaked for months or years [@cusworth2024] |
| feedlot, dairy | cattle, and ponds of manure | in California 26 % of the methane from strong sources came from manure, as much as from oil and gas, and 41 % from landfills [@duren2019] |
| sewage works | tanks where the sludge digests | we have no number here |

So the kind of site matters. A pad that leaks today may be tight next week. A landfill may leak for years.

(ftm-from-above-size)=
## How many pixels is it?

(ftm-from-above-step-2)=
### Step 2: Count pixels

If a thing is $L$ wide and a pixel is $\Delta x$ wide, then it's $L / \Delta x$ pixels across. That's all there is to it, and yet it decides what the next six tutorials can do.

::::{figure}
:label: fig-ftm-from-above-sizes

:::{anywidget} figures/from_above.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "How wide sites are, on an axis in powers of ten, against the pixels of six instruments. Storage tanks are 3.5 to 5.3 metres wide, well pads 48 to 163, and quarries 96 to 478"
}
:::

Slide the pixel. Tanks, pads and quarries are measured on the open map of the nine fields. The last row is what we read off the pictures above, so it's rough.
::::

The middle pad is 77 m wide, which is almost 8 pixels of Sentinel-2. That's enough to see a rectangle. In Landsat's pixels of 30 m it's two or three, and you'd see a pale blob.

A tank is 4.6 m wide. Hmm. There's no tank in a 10 m picture, only pixels that are a little darker because there's a tank in them.

::::{figure}
:label: fig-ftm-from-above-coarse

:::{anywidget} figures/from_above.mjs
:css: figures/start.css

{
  "figure": "coarse",
  "alt": "The pictures of the field guide, averaged into pixels of 10, 20, 30, 60 or 100 metres. The tanks are gone at 30 metres, the feedlot is still easy to see at 100"
}
:::

Make the pixels larger until you lose the thing. For the tanks that's soon. For the feedlot it never happens here.
::::

(ftm-from-above-step-3)=
### Step 3: Less than a pixel

What does a pixel do with something smaller than itself? It takes the average:

:::{important} A mixed pixel

$$
\begin{aligned}
\rho &= f\, \rho_{\mathrm{tank}} + (1 - f)\, \rho_{\mathrm{pad}} \\
f &= \frac{\pi d^2 / 4}{\Delta x^2}
\end{aligned}
$$ (ftm-from-above-eq-mixed)

$\rho$ is the share of the light that is sent back, $d$ the width of the tank, and $f$ the share of the pixel that it fills.
:::

With $d = 4.5$ m and $\Delta x = 10$ m, $f = 15.9 / 100 = 0.16$. So if the pad sends back 34 % of the light and the tank 10 %, the pixel sends back $0.16 \times 10 + 0.84 \times 34 = 30$ %. It's only a bit darker. The light goes with the *area*, so half the width leaves a quarter of the signal.

::::{figure}
:label: fig-ftm-from-above-mixed

:::{anywidget} figures/from_above.mjs
:css: figures/start.css

{
  "figure": "mixed",
  "alt": "A round dark tank on a pale pad, and the pixels that a camera makes of it. A tank of 4.5 metres fills 15 percent of a pixel of 10 metres, whose light falls from 34 to 30 percent"
}
:::

Make the pixel smaller, and the tank appears. At 1 m you could count them. The brightnesses are made up, but near those of the Delaware Basin. (On the grid of this figure $f$ comes out at 0.15.)
::::

You know this from the gas too. In [11.1](#ftm-two-bands) a plume thinner than a pixel was diluted in the same way. And an altimeter's footprint does it to the sea surface.

Real tanks stand in rows of five to ten, and a row is much easier to see than one. That's the dark stripe in the field guide.

(ftm-from-above-colour)=
## What colour is it?

(ftm-from-above-step-4)=
### Step 4: Compare with the ground

A pad is scraped bare and covered with crushed rock. So it should be paler than the plants around it. Is that so everywhere? We took the middle pixel of all pads in each field, and that of the empty ground.

::::{figure}
:label: fig-ftm-from-above-light

:::{anywidget} figures/from_above.mjs
:css: figures/start.css

{
  "figure": "light",
  "alt": "The light that pads, pixels with a tank and empty ground send back, in six bands from 0.49 to 2.19 micrometres, for nine fields. In the Delaware Basin a pad sends back 46 percent of the red light and the ground 21. In Siberia it is 21 against 3. In Algeria the ground is brighter than the pads in the shortwave infrared"
}
:::

Start with the Permian, then look at Siberia and Algeria. We show pixels with a tank only where the open map has enough of them.
::::

Three things to see here:

- **In the Permian a pad stands out in every band.** At 0.665 µm it sends back 46 % of the light, and the ground 21 %. A pixel with a tank is in between, at 26 %: almost as dark as the ground.
- **In Siberia it's easier still.** The ground is forest and bog, and sends back 3 % of the red light. Sand that somebody dumped there can't hide.
- **In Algeria it's turned around.** The Sahara at Hassi Messaoud is as pale as a pad. At 1.6 µm the ground sends back 69 % and the pads 65 %.

A computer that learns in New Mexico that "pads are pale" may have a hard time in Algeria. Keep that in mind for [22.7](#ftm-new-country).

(ftm-from-above-code)=
## The code

How wide must a tank be for you to see it? That depends on the noise, and here the noise isn't the camera's. It's the pad, which isn't equally pale everywhere. The block puts one tank into pads of uneven rock and asks how often its pixel is the darkest.

:::{dropdown} How large must a dark spot be?
```python
import numpy as np

rng = np.random.default_rng(0)
PAD, TANK, UNEVEN = 0.34, 0.10, 0.02                            # light sent back; the scatter between pixels


def seen(tank, pixel, tries=4000):
    """How often the pixel with the tank in its middle is the darkest of a pad 80 m wide."""
    share = min(np.pi * tank**2 / 4 / pixel**2, 1)              # of the pixel that the tank fills
    many = max(int(80 / pixel) ** 2, 2)
    light = PAD + UNEVEN * rng.normal(size=(tries, many))       # (try, pixel)
    light[:, 0] = share * TANK + (1 - share) * light[:, 0]
    return (light.argmin(1) == 0).mean()


for pixel in (3, 10, 30):
    row = [f"{width} m: {seen(width, pixel):4.0%}" for width in (2, 4.5, 9, 15)]
    print(f"pixels of {pixel:2d} m |", "   ".join(row))
```
:::

At 3 m a tank of 4.5 m is always found. At 10 m it's found in one of three pads, and if it were 9 m wide, always. Beware of the last row. At 30 m a pad has only four pixels, so blind guessing is right in 25 % of the cases, and for small tanks the camera does no better than that.

This is a fair warning for [22.5](#ftm-count-tanks), where we'll try to count tanks at 10 m all the same.

(ftm-from-above-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pad is paler than its ground | deserts, snow, fresh concrete near it | pads that vanish in every band | radar and heat, [22.6](#ftm-beyond-colour) |
| one picture is enough | clouds, a pad that was built last week | nothing, or an old pad | take several dates |
| the open map knows the sizes | small things that nobody draws | sizes that are too large | the sharper pictures of a plane or a commercial satellite |
| what looks like a pad is one | helicopter pads, building sites, parking lots | pale rectangles without a well | company: is there a road, are there tanks? |
| the site above the ground is the source | pipelines, old wells | a plume, and nothing below it | lists of wells and pipes, [chapter 24](#ftm-ch24) |

If you remember one thing: **before you train anything, divide the size of what you want by the size of your pixel.** With 8 pixels you can find it and draw it. With 1 you can perhaps say that it's there. With a sixth of one you need many of them, or another instrument.

Next, in [22.2](#ftm-open-maps), we look for somebody who has already drawn the pads for us.

(ftm-from-above-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $L$, $d$ | width of a site, of a tank | scalar | m |
| $\Delta x$ | width of a pixel | scalar | m |
| $f$ | share of the pixel that the tank fills | $[0, 1]$ | — |
| $\rho$ | light sent back, over light that came | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Well pad**: a flat piece of bare ground with one or more wells on it.
- **Flare**: a pipe that burns gas that nobody wants to sell.
- **Feedlot**: pens where many cattle are fed before they're slaughtered.
- **Mixed pixel**: one that holds more than one kind of thing.
- **Shortwave infrared**: light from about 1 to 2.5 µm. It's sunlight that the ground sends back, and your eyes can't see it.
:::

The numbers and the drawing code are in GeoBench, in [`reports/ftm-infrastructure/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-infrastructure). The pictures contain modified Copernicus Sentinel data, 2026. The outlines are © OpenStreetMap contributors and come from the Overture Maps Foundation, release 2026-12-16.0.
