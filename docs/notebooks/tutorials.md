---
title: Follow the methane
subtitle: "From one leaking valve to the whole planet with plumax, radtrax and their neighbours: 176 notebooks in thirteen parts"
short_title: Contents of the series
description: "The contents of the methane tutorials: 176 notebooks in 35 chapters and thirteen parts, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A valve is open somewhere, and nobody knows. The gas drifts away in the wind, it dims a few colours of the sunlight that passes through it, and a satellite writes down a slightly darker pixel. This series follows the gas from the valve to that pixel, and then goes all the way back: from the pixel to the plume, from the plume to the kilograms, and from the kilograms to the site that should be fixed. Then it asks the harder questions: how often it leaks, what we never saw, how much a whole basin gives off, and why methane keeps rising on the whole planet. It uses [plumax](https://jejjohnson.github.io/plumax/) for the gas, [radtrax](https://jejjohnson.github.io/radtrax/) for the light, and the rest of the stack for everything that has to be learned or inferred. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 91 notebooks with a ★ are the core path, which goes from one valve to the whole planet and can be read alone and in order. Six of them need code that we don't have yet, and they are marked. If you only want the satellite side, read [Part I](#ftm-part-1) and then start at [Part III](#ftm-part-3). If you already have emission rates and want to know what they add up to, start at [Part IX](#ftm-part-9).

**Who does what.** plumax moves the gas, turns pictures of it into emission rates, and counts events. radtrax turns gas into light and light back into gas. [radiomax](https://jejjohnson.github.io/radiomax/) holds the angles and the light path, and [tracerax](https://jejjohnson.github.io/tracerax/) moves the particles. Each chapter has an *Under the hood* paragraph that says who does what in that chapter.

**What the letters mean.** [One table](#ftm-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Where the proofs are.** The notebooks use an equation, show it working and then break it. The derivations are in the theory and design pages of this site and in the docs of radtrax, and every chapter links its pages.

**Status.** *Written* means that you can read it today, and the word is the link. *New* means the notebook has not been written. *Rework* means that a notebook in one of our docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#ftm-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small made-up version of the problem it names. The chapters on light use a synthetic methane spectrum, so their numbers show the size of an effect and are not properties of a real instrument. Chapters 1 to 27 and 31 to 34 are written. The numbers of chapters 7 to 21 and 24 come from the lines of methane in HITRAN, those of 22 and 23 from real pictures of oil fields, and those of 25 from real releases with a meter on them. Those of chapters 12 to 21 also come from real scenes that Tanager-1 saw: deserts, cities and farmland. Chapter 24 has made-up leaks at real sites. Chapter 1 puts a leak into one of those deserts, and has the answers of five teams whose leaks went through a meter. Chapter 2 has a year of measured weather from Oklahoma, Texas and New Mexico, and chapter 3 has 68 gas releases over a field in Nebraska and satellite pictures of landfills. Chapter 27 has a gas site that sensors watched every minute for 71 days, and satellite looks at landfills. Chapter 31 has the yearly records of the whole planet, and chapter 32 a year of real winds, public maps of the sources, and flasks, planes and a satellite to check them. Chapter 33 turns the same model round and asks that year's satellite and flasks for the sources.

(ftm-levels-roles)=
## Levels and roles

The whole series is one sentence: **find the gas in a picture, test that it is real, turn it into a rate with the wind, blame a site, and add up the leaks you saw and the ones you missed.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what chapter 1 and the capstones of chapter 35 do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#ftm-ch2) to [10](#ftm-ch10), [14](#ftm-ch14), [22](#ftm-ch22), [23](#ftm-ch23), [25](#ftm-ch25), [26](#ftm-ch26), [31](#ftm-ch31), [32](#ftm-ch32) | a plume, a spectrum, an instrument, a chance of detection |
| adjective | what is it like, and what does that allow? | [13](#ftm-ch13), [27](#ftm-ch27) | heavy-tailed, seasonal, clustered |
| verb | what is done? | [11](#ftm-ch11), [12](#ftm-ch12), [15](#ftm-ch15), [17](#ftm-ch17) to [20](#ftm-ch20), [24](#ftm-ch24), [29](#ftm-ch29), [30](#ftm-ch30), [33](#ftm-ch33), [34](#ftm-ch34) | find, draw, doubt, attribute, add up |
| adverb | how, and what could you swap? | [16](#ftm-ch16), [21](#ftm-ch21) | with a network, in one model |
| noun phrase | what holds the answer? | [28](#ftm-ch28) | a population of leaks |
| sentence | what does the whole thing do? | [1](#ftm-ch1), [35](#ftm-ch35) | one scene, from photons to kilograms an hour |

The first half of the series is nouns and the second is mostly verbs. The four transport models of chapters [3](#ftm-ch3) to [6](#ftm-ch6) are four nouns for the same job, so [6.4](#ftm-ch6) can send one leak through all of them. In the same way, band ratios ([11](#ftm-ch11)), the matched filter ([12](#ftm-ch12)) and a retrieval ([15](#ftm-ch15)) are three answers to one verb, find the gas.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [19.2](#ftm-ch19) is an adverb (from the mass in the whole mask), and so is what you call, `IMEEstimate`, whereas [24.7](#ftm-ch24) is an adverb (with a fast copy) but what you call is `FootprintEmulator`, a model. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a wind field or an instrument's response | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒), or that it is not decided yet which object it calls, as in most of the chapters on infrastructure and on the globe. Where a notebook uses several objects, the column gives the one that carries its idea.

(ftm-contents)=
## Contents

The name in brackets is the [system](#ftm-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Follow the methane (176)   ★ core path (91)   ⚒ needs new code (32)

                              I · The whole chain (2)
L1    sentence                └── 1 One leak, once through
L2  ✓ sentence     primitive      ├── ★ 1.1 From a valve to kilograms an hour, in one pass  [compressor station]
L2  ✓ noun         primitive      └── ★ 1.2 ppb, ppm·m, kg/m², kg/h: the units and the sizes  [compressor station]

                              II · The gas in the wind (19)
L2    noun                    ├── 2 The weather near the ground
L3  ✓ noun         structure  │   ├── ★ 2.1 Wind profile, friction velocity, heat: Monin–Obukhov  [open plain]
L3  ✓ noun         primitive  │   ├──   2.2 Stability classes and the mixing height  [open plain]
L3  ✓ noun         structure  │   └── ★ 2.3 Which wind? ERA5, WRF, and how wrong they are  [compressor station]
L2    noun                    ├── 3 The Gaussian plume
L3  ✓ noun         primitive  │   ├── ★ 3.1 From advection–diffusion to the plume formula  [compressor station]
L3  ✓ noun         primitive  │   ├── ★ 3.2 Ground, lid and dispersion curves  [compressor station]
L3  ✓ adjective    structure  │   ├──   3.3 Plume rise: hot gas, stacks and effective height  [flare]
L3  ✓ adjective    model      │   ├──   3.4 A meandering centreline  [pipeline blowout]
L3  ✓ noun                    │   └──   3.5 Several sources, lines and areas  ⚒  [landfill]
L2    noun                    ├── 4 The Gaussian puff
L3  ✓ noun         primitive  │   ├── ★ 4.1 One puff, then many: when puffs become a plume  [compressor station]
L3  ✓ adjective    structure  │   ├── ★ 4.2 Wind and leak that change with time  [gas well]
L3  ✓ adjective    structure  │   └──   4.3 Random puff paths: why one image isn't the mean  [pipeline blowout]
L2    noun                    ├── 5 Turbulence and particles
L3  ✓ noun         primitive  │   ├── ★ 5.1 Random walk or Langevin: the memory of an eddy  [compressor station]
L3  ✓ adjective    structure  │   ├──   5.2 Turbulence that changes with height (Hanna)  [open plain]
L3  ✓ adverb       primitive  │   └──   5.3 How many particles? Noise, kernels and cost  [compressor station]
L2    noun                    └── 6 Finite volumes and large eddies
L3  ✓ noun         primitive      ├── ★ 6.1 The plume on a grid: advection, diffusion, walls  [compressor station]
L3  ✓ noun         primitive      ├──   6.2 Closures: K-theory, Monin–Obukhov, Smagorinsky  [open plain]
L3  ✓ noun                        ├── ★ 6.3 Large-eddy simulation: what it resolves  ⚒  [pipeline blowout]
L3  ✓ verb                        ├──   6.4 One leak through all five transport models  ⚒  [compressor station]
L3  ✓ adverb                      └──   6.5 Learn the transport: an emulator and its adjoint  ⚒  [compressor station]

                              III · The light through the gas (14)
L2    noun                    ├── 7 Spectroscopy
L3  ✓ noun                    │   ├── ★ 7.1 Lines from HITRAN: strength, width, pressure  [column of air]
L3  ✓ noun         structure  │   ├── ★ 7.2 Voigt profiles and cross-section tables  [column of air]
L3  ✓ adverb                  │   └──   7.3 Line by line and the continuum, differentiable  [column of air]
L2    noun                    ├── 8 Beer–Lambert
L3  ✓ noun         primitive  │   ├── ★ 8.1 One slab of gas: transmittance and optical depth  [column of air]
L3  ✓ adverb       setup      │   ├── ★ 8.2 Linear, Taylor or exact: where the line bends  [compressor station]
L3  ✓ noun         structure  │   └── ★ 8.3 The light path: Sun, ground, sensor, air mass  [desert scene]
L2    noun                    ├── 9 The full radiative-transfer model
L3  ✓ noun         setup      │   ├── ★ 9.1 An atmosphere in layers: pressure, heat, opacity  [column of air]
L3  ✓ noun         model      │   ├── ★ 9.2 Sun, surface, layers, sensor: radiance end to end  [desert scene]
L3  ✓ adjective    model      │   ├──   9.3 Layers against the slab: the error you accept  [desert scene]
L3  ✓ noun                    │   ├──   9.4 Scattering: Rayleigh, aerosol, two-stream  ⚒  [city scene]
L3  ✓ verb                    │   └──   9.5 Jacobians, and an emulator of the whole model  ⚒  [desert scene]
L2    noun                    └── 10 The instrument
L3  ✓ noun         structure      ├── ★ 10.1 Spectral response: from a spectrum to bands  [desert scene]
L3  ✓ noun         structure      ├──   10.2 Blur, pixels and noise  [desert scene]
L3  ✓ adjective                   └── ★ 10.3 Who sees what: point, area and global mappers  [world]

                              IV · Find the gas (27)
L2    verb                    ├── 11 Band ratios
L3  ✓ verb         primitive  │   ├── ★ 11.1 One pass, two bands: MBSP, SBMP and MBMP  [desert scene]
L3  ✓ noun         primitive  │   └──   11.2 Reference day, scale factor, and what fools them  [farmland scene]
L2    verb                    ├── 12 The matched filter
L3  ✓ verb         primitive  │   ├── ★ 12.1 Derive it: whitening, target, best linear score  [desert scene]
L3  ✓ noun         primitive  │   ├── ★ 12.2 The target: unit absorption, linear or finite plume  [desert scene]
L3  ✓ noun         setup      │   ├── ★ 12.3 The covariance: shrinkage and low rank  [desert scene]
L3  ✓ noun         primitive  │   └── ★ 12.4 Noise, threshold, and the smallest plume you can see  [desert scene]
L2    adjective               ├── 13 Advanced matched filters
L3  ✓ adjective    setup      │   ├── ★ 13.1 Clusters: a Gaussian mixture of backgrounds  [city scene]
L3  ✓ noun         primitive  │   ├── ★ 13.2 How many clusters? Size, shrinkage, soft or hard  [city scene]
L3  ✓ adjective    setup      │   ├──   13.3 Local windows, and one filter per detector column  ⚒  [farmland scene]
L3  ✓ adverb                  │   ├──   13.4 The plume in its own background: two passes  ⚒  [compressor station]
L3  ✓ adjective               │   ├──   13.5 Sparse, positive and albedo-corrected  ⚒  [desert scene]
L3  ✓ adjective               │   ├──   13.6 Heavy tails: log-normal, Student-t, ACE  ⚒  [city scene]
L3  ✓ noun                    │   ├──   13.7 Several gases at once  ⚒  [flare]
L3  ✓ adverb       setup      │   └──   13.8 One background from many scenes, streamed  [desert scene]
L2    noun                    ├── 14 The background
L3  ✓ noun                    │   ├── ★ 14.1 What would we see without the plume? Four answers  [farmland scene]
L3  ✓ adverb                  │   ├── ★ 14.2 Predict it from the other bands: PCA, kernels, GP  ⚒  [farmland scene]
L3  ✓ adverb       model      │   ├── ★ 14.3 Simulate it: surfaces through the full light model  [city scene]
L3  ✓ adverb                  │   ├── ★ 14.4 Learn it: an autoencoder and a flow  [farmland scene]
L3  ✓ adverb                  │   ├──   14.5 Simulate, then learn: pretrain and fine-tune  [city scene]
L3  ✓ adjective               │   └──   14.6 Carry the background's error into the gas  [farmland scene]
L2    verb                    ├── 15 The full retrieval
L3  ✓ verb         algorithm  │   ├── ★ 15.1 Optimal estimation: prior, Jacobian, posterior  [column of air]
L3  ✓ adjective    primitive  │   ├──   15.2 The matched filter as its flat-prior limit  [desert scene]
L3  ✓ noun                    │   └──   15.3 Methane, water and surface, fitted together  ⚒  [farmland scene]
L2    adverb                  └── 16 Learned detectors
L3  ✓ verb         primitive      ├── ★ 16.1 Implant a plume, and see if you find it  [desert scene]
L3  ✓ verb         model          ├── ★ 16.2 Train a U-Net on simulated plumes in real scenes  [desert scene]
L3  ✓ noun                        ├──   16.3 Simulated or real labels: mixing and domain shift  [city scene]
L3  ✓ verb                        └──   16.4 Matched filter or network? Score them fairly  [city scene]

                              V · Draw the plume, then doubt it (24)
L2    verb                    ├── 17 Plume segmentation
L3  ✓ verb                    │   ├── ★ 17.1 Smooth first: Gaussian, median and total variation  [desert scene]
L3  ✓ adverb       strategy   │   ├── ★ 17.2 One threshold: fixed, percentile, Otsu  [desert scene]
L3  ✓ adverb                  │   ├──   17.3 Two thresholds: hysteresis and growing regions  [compressor station]
L3  ✓ verb         strategy   │   ├── ★ 17.4 Connected components: area, merging and suppression  [compressor station]
L3  ✓ verb                    │   ├──   17.5 Morphology: open, close, fill holes, skeleton  [pipeline blowout]
L3  ✓ adverb       strategy   │   ├──   17.6 Watershed: plumes that touch  [gas field]
L3  ✓ adverb       strategy   │   ├──   17.7 Level sets and active contours  [compressor station]
L3  ✓ noun         structure  │   ├──   17.8 A wind cone and a source as priors  [compressor station]
L3  ✓ adverb                  │   ├── ★ 17.9 From a U-Net's probabilities to masks  [desert scene]
L3  ✓ noun                    │   ├──   17.10 One mask for each plume: instance segmentation  ⚒  [gas field]
L3  ✓ verb                    │   ├──   17.11 Score masks: overlap, matching and size  [city scene]
L3  ✓ adverb                  │   ├──   17.12 Markov random fields: graph cut and Gibbs sampling  ⚒  [compressor station]
L3  ✓ noun phrase             │   ├── ★ 17.13 Ensembles: a probability for each pixel  [desert scene]
L3  ✓ noun phrase             │   └──   17.14 A latent Gaussian field and its excursion set  ⚒  [compressor station]
L2    verb                    └── 18 Plume vetting
L3  ✓ noun                        ├── ★ 18.1 What fools a filter: carbonates, roofs, water, shadows, flares  [city scene]
L3  ✓ noun         primitive      ├── ★ 18.2 From a candidate to seeds and a background pool  [coal-mine vent]
L3  ✓ verb         algorithm      ├── ★ 18.3 The absorption-shape test: pairs, a ratio and its misfit  [coal-mine vent]
L3  ✓ verb         primitive      ├── ★ 18.4 The scene null: copies of the shape, and an honest p-value  [coal-mine vent]
L3  ✓ adjective    strategy       ├──   18.5 Is it shaped like a plume? Length, width and skeleton  [gas field]
L3  ✓ adjective    structure      ├──   18.6 Does it follow the wind? A cone and an origin  [compressor station]
L3  ✓ noun                        ├──   18.7 The connected-area score  ⚒  [desert scene]
L3  ✓ adverb       structure      ├──   18.8 A false-plume classifier: features and a random forest  [city scene]
L3  ✓ verb                        ├──   18.9 The decision: a cut, a p-value or a likelihood ratio  ⚒  [coal-mine vent]
L3  ✓ verb         strategy       └── ★ 18.10 Vet a whole scene with one operator  [desert scene]

                              VI · How much? (14)
L2    verb                    ├── 19 Mass balance
L3  ✓ noun         strategy   │   ├── ★ 19.1 What the mask costs: thresholds and lost mass  [compressor station]
L3  ✓ adverb       strategy   │   ├── ★ 19.2 Integrated mass enhancement (IME)  [compressor station]
L3  ✓ adverb       strategy   │   ├── ★ 19.3 Cross-sectional flux  [compressor station]
L3  ✓ noun         strategy   │   ├── ★ 19.4 Effective wind, and the full error budget  [compressor station]
L3  ✓ adjective               │   └──   19.5 Plumes cut by the image, in pieces, overlapping  ⚒  [pipeline blowout]
L2    verb                    ├── 20 Fit the image
L3  ✓ verb         algorithm  │   ├── ★ 20.1 A plume or puff that predicts the picture  [compressor station]
L3  ✓ adjective    primitive  │   ├── ★ 20.2 Rate and wind trade off: what can't be told apart  [compressor station]
L3  ✓ adverb       algorithm  │   ├──   20.3 Sample it: rate, source, wind and error model  [pipeline blowout]
L3  ✓ noun         algorithm  │   ├──   20.4 Two leaks in one plume  [gas field]
L3  ✓ adverb                  │   └──   20.5 Amortised: a posterior in milliseconds  ⚒  [compressor station]
L2    adverb                  └── 21 From radiance to rate, in one model
L3  ✓ adverb       algorithm      ├── ★ 21.1 The plume inside the light model  [desert scene]
L3  ✓ noun         algorithm      ├──   21.2 A leak that changes: 4D-Var on the grid model  [gas well]
L3  ✓ noun         primitive      ├──   21.3 Two satellites, one rate  [compressor station]
L3  ✓ adverb                      └──   21.4 No gradient? Ensemble inversion  ⚒  [compressor station]

                              VII · What is on the ground? (10)
L2    noun                    ├── 22 Find the infrastructure
L3  ✓ noun                    │   ├── ★ 22.1 Wells, tanks, flares, mines, landfills, farms from above  [gas field]
L3  ✓ noun                    │   ├── ★ 22.2 Labels from open maps: shifted, missing, out of date  [gas field]
L3  ✓ verb                    │   ├── ★ 22.3 What is in this tile? A classifier  [gas field]
L3  ✓ verb                    │   ├── ★ 22.4 Where exactly? Centres and boxes  ⚒  [gas field]
L3  ✓ verb         model      │   ├──   22.5 Outlines: segment the pad, count the tanks  [gas field]
L3  ✓ noun                    │   ├──   22.6 Beyond colour: radar, heat and night lights  [flare]
L3  ✓ adjective               │   └──   22.7 A new country: transfer, and an honest split by region  [gas field]
L2    noun                    └── 23 From detections to a map
L3  ✓ verb                        ├── ★ 23.1 One site seen many times: merge, match, deduplicate  [gas field]
L3  ✓ adjective                   ├── ★ 23.2 How complete is it? Missed sites, calibrated scores  [gas field]
L3  ✓ noun                        └──   23.3 New since last year: changes on the ground  [gas field]

                              VIII · Who did it? (7)
L2    verb                    └── 24 Attribution
L3  ✓ verb         primitive      ├── ★ 24.1 Run the air backwards: footprints  [gas field]
L3  ✓ verb         primitive      ├── ★ 24.2 Which site? Linear inversion, or none of them  [gas field]
L3  ✓ noun         algorithm      ├── ★ 24.3 The site map as a prior: footprint × infrastructure  [gas field]
L3  ✓ verb                        ├──   24.4 A plume with no site: send the detector back  [gas field]
L3  ✓ adjective    primitive      ├──   24.5 Rates can't be negative: log-normal inversion  [gas field]
L3  ✓ adjective    primitive      ├──   24.6 The wrong wind: an ensemble of footprints  [gas field]
L3  ✓ adverb       model          └──   24.7 A footprint emulator  [gas field]

                              IX · What can we see? (4)
L2    noun                    └── 25 Probability of detection
L3  ✓ noun         model          ├── ★ 25.1 Detection curves: logistic, log-logistic, probit  [controlled release]
L3  ✓ noun         model          ├── ★ 25.2 Wind, surface, Sun and clouds as covariates  [controlled release]
L3  ✓ verb                        ├──   25.3 Fit it from releases and implanted plumes  [controlled release]
L3  ✓ noun         primitive      └──   25.4 Several satellites: seen by at least one  [compressor station]

                              X · How often? (18)
L2    noun                    ├── 26 Persistency
L3  ✓ noun                    │   ├── ★ 26.1 Seen k times out of n: the detection fraction  [gas well]
L3  ✓ noun         structure  │   ├── ★ 26.2 Clear looks, misses and false alarms  [gas well]
L3  ✓ noun         primitive  │   ├── ★ 26.3 From a fraction to a rate: binomial to Poisson  [gas well]
L3  ✓ noun         primitive  │   ├── ★ 26.4 Wait time, occurrence, survival and hazard  [gas well]
L3  ✓ noun                    │   └──   26.5 False alarms that come back: a rate for each site  ⚒  [gas field]
L2    adjective               ├── 27 Advanced persistency
L3  ✓ adjective    model      │   ├── ★ 27.1 Day and season: satellites that pass at one hour  [gas site]
L3  ✓ adjective    model      │   ├── ★ 27.2 Leaks with memory: Weibull renewal  [gas site]
L3  ✓ adjective    algorithm  │   ├──   27.3 On and off: episodes that last hours to days  [gas site]
L3  ✓ adjective    model      │   ├──   27.4 Leaks that trigger leaks: Hawkes  [gas site]
L3  ✓ adjective               │   ├──   27.5 A rate that drifts: log-Gaussian Cox  ⚒  [gas site]
L3  ✓ adjective               │   ├──   27.6 The emission between overpasses: an OU process  ⚒  [landfill]
L3  ✓ adjective    primitive  │   ├── ★ 27.7 Found because it leaked: discovery bias  [gas field]
L3  ✓ adverb                  │   └──   27.8 Many sites: share what you know, keep them apart  [gas field]
L2    noun phrase             └── 28 Populations
L3  ◐ noun phrase  model          ├── ★ 28.1 When, how big, seen or not: the thinned process  [gas field]
L3  ◐ adjective    algorithm      ├── ★ 28.2 Heavy tails: a few leaks make most of the gas  [gas field]
L3  ◐ noun         primitive      ├── ★ 28.3 The missing-mass paradox  [gas field]
L3  ○ noun                        ├──   28.4 The next blowout: extremes  [gas field]
L3  ○ verb                        └──   28.5 Can you trust it? Simulation-based calibration  [gas field]

                              XI · From one leak to a basin (11)
L2    verb                    ├── 29 The total
L3  ○ verb         primitive  │   ├── ★ 29.1 Seen, missed and diffuse: one account  [Permian basin]
L3  ○ noun                    │   ├── ★ 29.2 Annual totals from snapshots  [Permian basin]
L3  ○ noun         setup      │   ├──   29.3 Wide pixels: a basin from TROPOMI  [Permian basin]
L3  ○ verb                    │   └──   29.4 Bottom-up and top-down don't agree  [Permian basin]
L2    verb                    └── 30 Across the scales
L3  ○ noun                        ├── ★ 30.1 One emission field, three kinds of satellite  [Permian basin]
L3  ○ verb                        ├── ★ 30.2 Going up: add leaks into wide pixels, lose no mass  [Permian basin]
L3  ○ verb                        ├── ★ 30.3 Going down: share a wide pixel among its sites  [Permian basin]
L3  ○ adverb                      ├── ★ 30.4 All at once: one joint estimate, no double counting  [Permian basin]
L3  ○ noun                        ├──   30.5 A plume inside a grid cell: nested transport  ⚒  [Permian basin]
L3  ○ noun                        ├──   30.6 A snapshot, a day, a year: the same link in time  [gas well]
L3  ○ verb                        └── ★ 30.7 From surveyed basins to the world, site by site  [world]

                              XII · The whole globe (21)
L2    noun                    ├── 31 The planet as a few boxes
L3  ✓ noun                    │   ├── ★ 31.1 One box: sources, sinks and a nine-year lifetime  [world]
L3  ✓ noun                    │   ├── ★ 31.2 Two boxes: north, south, and the OH between them  [world]
L3  ✓ noun                    │   ├── ★ 31.3 Isotopes: microbes, fossil gas or fire?  [world]
L3  ✓ adjective               │   ├── ★ 31.4 More leaks or less OH? Why the growth is ambiguous  [world]
L3  ✓ verb                    │   └──   31.5 What a cut buys: forcing, GWP and the delay  [world]
L2    noun                    ├── 32 Methane around the planet
L3  ✓ verb                    │   ├── ★ 32.1 Carry a gas on a sphere: poles, mass, real winds  ⚒  [world]
L3  ✓ noun                    │   ├──   32.2 Up and over: mixing, convection, stratosphere  ⚒  [world]
L3  ✓ noun                    │   ├── ★ 32.3 Burn it: OH, soils and the seasons  ⚒  [world]
L3  ✓ noun                    │   ├──   32.4 Emission maps: farms, fossil, waste, wetlands, fire  [world]
L3  ✓ noun                    │   └──   32.5 What the model should see: stations, satellite columns  [world]
L2    verb                    ├── 33 Invert the planet
L3  ✓ adverb                  │   ├── ★ 33.1 Regions and responses: the analytical inversion  [world]
L3  ✓ adverb                  │   ├── ★ 33.2 Global 4D-Var: a flux for every cell  ⚒  [world]
L3  ✓ adverb       strategy   │   ├── ★ 33.3 The ensemble way: a localised filter (LETKF)  [world]
L3  ✓ noun                    │   ├──   33.4 Sources and OH together: what data can't separate  [world]
L3  ✓ adjective               │   ├──   33.5 Bright deserts, stripes: bias that looks like gas  [world]
L3  ✓ noun                    │   └──   33.6 Wetlands: water, heat, and a season that peaks late  [wetland]
L2    verb                    └── 34 The planet's plumes
L3  ✓ verb         setup          ├── ★ 34.1 Scan the world: find every plume in TROPOMI  [world]
L3  ✓ verb                        ├── ★ 34.2 Real plume or artefact? The second model  [world]
L3  ✓ adverb                      ├──   34.3 Faint but steady: stack the days, turn with the wind  [world]
L3  ✓ verb                        ├──   34.4 Wide eyes call sharp eyes: tip and cue  [world]
L3  ✓ noun                        └── ★ 34.5 Global statistics: giants, small leaks, diffuse gas  [world]

                              XIII · Put it to work (5)
L1    sentence                └── 35 Capstones
L1  ○ sentence     algorithm      ├──   35.1 One scene, from photons to kilograms an hour  [compressor station]
L1  ○ sentence                    ├──   35.2 One facility, one year, four satellites  [gas well]
L1  ○ sentence                    ├──   35.3 One basin, 40 km wide, with its total  [Permian basin]
L1  ○ sentence                    ├──   35.4 One planet, one year, and its budget by region  ⚒  [world]
L1  ○ sentence                    └──   35.5 Leaks with a meter on them: blind test  ⚒  [controlled release]
```

(ftm-systems)=
## The systems

Every example is something you could go and look at. Each one is small enough to run in a notebook, on made-up or subsampled data.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Compressor station | one steady leak of about 1,000 kg/h on flat ground | the simplest case, used to follow the whole chain |
| Gas well | a leak that switches on and off | everything about time |
| Flare | a flame that should burn the gas and sometimes doesn't | hot gas that rises, and a bright spot that fools a detector |
| Pipeline blowout | a huge plume for a few hours, longer than the picture | strong absorption, gusts, and plumes cut by the image |
| Coal-mine vent | a shaft that breathes mine air all day | faint gas over a dark, spotted surface |
| Landfill | a hill that leaks everywhere a little | a source with an area, and a daily and yearly cycle |
| Gas field | dozens of pads in a ten-kilometre square | who did it, and what is on the ground |
| Open plain | grass, wind, Sun and night | the weather near the ground |
| Column of air | one pillar of atmosphere from the ground to space | the light, with nothing else in the way |
| Desert scene | bright, even ground seen by a satellite | the easy background |
| Farmland scene | fields of different crops, wet and dry | a background that changes from pixel to pixel |
| City scene | roofs, roads and water | a background that looks like gas |
| Controlled release | a valve with a meter on it | the only place where the true rate is known |
| Permian basin | 40 by 40 km with a few big leaks and a diffuse field | adding it all up |
| Wetland | warm water, plants and microbes | the largest natural source |
| World | the whole atmosphere on a coarse grid | where the gas ends up |

(ftm-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, a bold capital is a matrix, and $D$ counts entries: $D_b$ is the number of spectral bands and $D_q$ the number of sources. A picture is an array of shape $(N_y, N_x)$. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $x$, $y$, $z$ | numbers | a place: downwind, across the wind and up, in m |
| $t$ | a number | time, in s, hours or days as the chapter says |
| $Q$ | a number | the emission rate: how much gas leaves the source, in kg/s in every equation and quoted in kg/h, with 1 kg/s = 3,600 kg/h |
| $\mathbf{q}$ | $(D_q,)$ | the rates of several sources, one entry per source or per patch of ground |
| $\mathbf{u} = (u, v, w)$, $U$ | $(3,)$, a number | the wind, and its speed, in m s⁻¹ |
| $C(x, y, z)$ | a number at each place | extra methane in the air, in kg m⁻³ |
| $\Delta X(x, y)$ | a number per pixel | extra methane above one patch of ground, from the ground to space, in kg m⁻² |
| $\sigma_y(x)$, $\sigma_z(x)$ | numbers | how wide and how tall the plume is at a distance $x$, in m |
| $K$ | a number at each place | how fast turbulence mixes the gas, in m² s⁻¹ |
| $\nu$ | a number | the colour of the light, as a wavenumber, in cm⁻¹ |
| $k(\nu)$ | a number per colour | how strongly a kilogram of methane absorbs that colour, in m² kg⁻¹ |
| $\tau(\nu)$ | a number per colour | the optical depth: how much absorber the light meets on its way |
| $A$ | a number | the air-mass factor: how much longer the light path is than straight up |
| $\mathbf{y}$ | $(D_y,)$ | what was measured: the $D_b$ bands of one pixel, a picture, or a record of visits |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | $(D_b,)$, $(D_b, D_b)$ | the mean and covariance of the background: the scene without gas |
| $\mathbf{t}$ | $(D_b,)$ | the target: how the spectrum changes for one unit of extra gas |
| $\mathbf{H}$ | $(D_y, D_q)$ | the footprint: how much each source adds to each measurement, per unit rate |
| $\boldsymbol{\varepsilon}$, $\mathbf{R}$ | $(D_y,)$, $(D_y, D_y)$ | the error of a measurement, and its covariance |
| $p_d(Q)$ | a number in $[0, 1]$ | the probability that a leak of size $Q$ is detected |
| $\lambda(t)$ | a number | how often something happens, in events per day |
| $f(Q)$ | a number per size | how leak sizes are spread |
| $\boldsymbol{\theta}$ | $(D_\theta,)$ | the parameters of a model |
| $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | | a Gaussian with that mean and covariance |

A bold $\mathbf{y}$ is a measurement and a plain $y$ is a place, and a hat, as in $\hat{Q}$, marks an estimate. $\nabla = (\partial_x, \partial_y, \partial_z)$ is the gradient. Two units come back all the time. A satellite product often gives the extra gas in ppm·m, and near the ground 1 ppm·m is $6.8 \times 10^{-7}$ kg m⁻². One extra ppb through the whole atmosphere is $5.7 \times 10^{-6}$ kg m⁻².

(ftm-course)=
## The series

**What it is.** Part I runs the whole chain once, quickly, so that every later part has a place. Parts II and III go forwards: the gas in the wind, and the light through the gas. Parts IV to VIII go backwards for one scene: find the gas, draw the plume and doubt it, measure it, look at what stands on the ground, and say who did it. Parts IX and X are about time and about everything that was missed. Parts XI and XII add it all up, from a basin to the planet, and part XIII puts the pieces to work.

**The essence.** Everything we know about a leak came through the wind, the light and a picture, and each of them took something away.

**Objectives.** By the end of the series you can:

- simulate a plume, the light that crosses it and the picture that a satellite takes;
- find gas in a picture, and say how often you would be fooled;
- turn a picture into an emission rate with an honest error bar;
- find the equipment on the ground, and say which piece is leaking;
- say how often a site leaks from a handful of looks;
- add up a basin and a planet without counting anything twice.

(ftm-part-1)=
## Part I · The whole chain

*What happens before anyone knows?*

**What it is.** There are four links between a valve and a number: the wind carries the gas, the gas dims the light, the satellite takes a picture, and somebody turns the picture back into kilograms. This part goes through all four in one sitting, with the simplest version of each.

**The essence.** See the whole road once before you study the stones.

**Objectives.** By the end of the part you can:

- name the four links and say what each one throws away;
- move between the units that different people use for the same gas.

(ftm-ch1)=
### 1 · One leak, once through

**Level 1 · sentence.** One leak, from the valve to kilograms an hour.

**ELI5.** Somebody left a tap running in a big garden, and you only have one photo, taken from an aeroplane. You can see a wet stripe in the grass. If you know how wet the grass is, how long the stripe is and how fast the water was running, you can work out how far the tap was open. That is the whole job, with gas in place of water and the wind in place of the slope.

**What it is.** The first notebook opens a valve at 1,000 kg/h, makes a plume, makes the light, makes a picture with noise in it, and then works backwards to a rate. Every step uses the simplest tool there is, and each of them comes back later with a chapter of its own. The second is about sizes. Meteorologists count molecules, chemists count parts per billion, satellites count ppm·m and companies count kilograms an hour, and you have to be able to walk between them.

**The essence.** An emission rate is mass divided by the time the wind needs to carry it away.

**Objectives.** By the end of the chapter you can:

- go from a rate to a picture and back;
- turn ppb, ppm·m, kg m⁻² and kg/h into each other;
- say whether a leak of a given size could show up at all.

**Symbols.** $M$ is the mass of gas in the picture, in kg, $a$ is the area of one pixel, in m², and $\ell$ is the length of the plume, in m.

**Key equations**

- Mass in the picture: $M = a \sum_i \Delta X_i$, with the sum over the pixels of the plume
- Time to leave the picture: $\ell / U$
- The rate: $Q = M U / \ell$
- From parts per million to mass: $C = \frac{p M_\text{gas}}{R T} \chi$, with the mixing ratio $\chi$, the pressure $p$, the temperature $T$, the molar mass $M_\text{gas}$ and the gas constant $R$

**Under the hood.** `plumax.gauss_plume` makes the plume, `radtrax.slab` makes the light, and `plumax.geo` measures the picture. `ppm_m_to_column_mass` and `ppb_to_column_mass` in `plumax.obs` do the units.

**Derivations.** plumax: [the core equations](../theory/equations.md) and [the notation](../theory/notation.md).

**Where it breaks.** The errors multiply. Let each of four steps, the gas, the mask, the length and the wind, push the rate up by 20%, and it comes out 2.1 times the true one, although no single step looks bad. And errors can hide each other: five teams got the middle of their rates about right over a metered leak, with winds that were 24% too low.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | From a valve to kilograms an hour, in one pass | sentence | `simulate_plume` (primitive) | compressor station | source, wind, light, picture, rate; what each step throws away | [written](#ftm-one-pass) |
| 1.2 ★ | ppb, ppm·m, kg/m², kg/h: the units and the sizes | noun | `ppm_m_to_column_mass` (primitive) | compressor station | mixing ratio, column, mass, rate; the size of a leak in every unit | [written](#ftm-units-and-sizes) |

(ftm-part-2)=
## Part II · The gas in the wind

*Where does it go?*

**What it is.** The wind near the ground is never smooth, so a plume is never a neat cone. This part starts with the weather and then builds five models of the same plume, each one more honest and more expensive than the last: a formula, a row of puffs, a cloud of particles, a grid of boxes, and the eddies themselves.

| Model | What it follows | What it can't do |
| --- | --- | --- |
| Gaussian plume | a steady average | anything that changes |
| Gaussian puff | many small clouds | eddies larger than a cloud |
| Particles | single parcels of air | cheap gradients |
| Finite volumes | the gas in every box | details smaller than a box |
| Large eddies | the big swirls themselves | run quickly |

**The essence.** The picture shows one afternoon, and the simple models show the average of a hundred.

**Objectives.** By the end of the part you can:

- read the weather near the ground and say how fast a plume will spread;
- simulate one leak in five ways and say which one a question needs;
- tell a property of the leak from an accident of the wind.

(ftm-ch2)=
### 2 · The weather near the ground

**Level 2 · noun.** The wind and the heat near the ground.

**ELI5.** On a sunny afternoon the ground is hot, and the air above it bubbles like soup. Smoke from a chimney is thrown about and mixed in no time. On a clear night the ground is cold, the air lies still in layers, and the same smoke stays in a thin ribbon that travels for miles. It is the same chimney and the same wind, but a different soup.

**What it is.** The first notebook builds the wind profile: slow at the grass, faster above, and bent by heat from below. The second boils the same information down to six letters, A to F, which older models use, and to the height at which mixing stops. The third is about the number that ruins most estimates. A weather model gives the wind on boxes of tens of kilometres and at 10 m above the ground, and your plume is at another height, at another minute and in one valley.

**The essence.** Wind says where the gas goes, and heat says how fast it spreads.

**Objectives.** By the end of the chapter you can:

- turn a wind at 10 m into a wind at the height of the plume;
- say from the Sun and the wind which kind of mixing to expect;
- put an error bar on a wind that nobody measured.

**Symbols.** $u_*$ is the friction velocity, which measures how hard the wind rubs the ground, in m s⁻¹. $z_0$ is the roughness of the ground, in m, and $\kappa = 0.4$ is a constant. $L$ is the Obukhov length, in m: negative when the ground is warm, positive when it is cold. $\psi$ is the correction for heat, $h$ is the height of the mixed layer, in m, $\theta_v$ is the virtual potential temperature, in K, and $Ri$ is the bulk Richardson number.

**Key equations**

- Wind with height: $U(z) = \frac{u_*}{\kappa} \left( \ln \frac{z}{z_0} - \psi \left( \frac{z}{L} \right) \right)$
- Heat against wind: $L = - \frac{u_*^3 \theta_v}{\kappa g \overline{w' \theta_v'}}$, where $\overline{w' \theta_v'}$ is the heat that rises from the ground
- Where mixing stops: the lowest $z$ where $Ri(z) = \frac{g z (\theta_v(z) - \theta_v(0))}{\theta_v(0) U(z)^2}$ passes about 0.25
- The error that matters: $\frac{\delta Q}{Q} \approx \frac{\delta U}{U}$

**Under the hood.** `plumax.met` reads ERA5 and WRF files into one `MetField`, works out the `SurfaceLayer` with `MoninObukhov`, and finds the mixing height with `pbl_height_bulk_richardson`. `golder_stability_class` turns the Obukhov length into a letter.

**Derivations.** plumax: [the shared weather fields](../design/00_prerequisites.md).

**Where it breaks.** Take one leak of 1,000 kg/h in a wind of 3 m s⁻¹, and stand 1 km downwind at head height. In the sunniest class the extra methane is 1 ppm, and in the stillest night class it is 90 ppm. The wind is the same in both, so a wrong letter is worth more than a wrong rate. The wind has its own trap: over rough ground 3 m s⁻¹ at 10 m is 4.6 m s⁻¹ at 50 m, and using the lower one makes the leak 35% too small.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Wind profile, friction velocity, heat: Monin–Obukhov | noun | `SurfaceLayer` (structure) | open plain | log wind, friction velocity, Obukhov length, day against night | [written](#ftm-wind-profile) |
| 2.2 | Stability classes and the mixing height | noun | `golder_stability_class` (primitive) | open plain | classes A to F, Golder's curves, bulk Richardson number | [written](#ftm-six-letters) |
| 2.3 ★ | Which wind? ERA5, WRF, and how wrong they are | noun | `MetField` (structure) | compressor station | wind at 10 m and at the plume, time gaps, an error bar for the wind | [written](#ftm-which-wind) |

(ftm-ch3)=
### 3 · The Gaussian plume

**Level 2 · noun.** The transport model: a steady plume.

**ELI5.** Walk with a leaking bag of flour on a windy day, and take the average of a thousand photos of the flour behind you. The average is a smooth cone, thickest in the middle and thinner at the sides. There is a formula for that cone, and it has been used for almost every chimney in the world. No single photo looks like it.

**What it is.** The first notebook starts from carrying and mixing and arrives at the formula, so that you know what was assumed on the way. The second adds the ground, which the gas bounces off, the lid above it, and the curves that say how fast the cone opens. Then come three things that real sources do. Hot gas rises before it bends over, the axis of the plume waves like a flag, and a landfill is not a point.

**The essence.** The wind thins the gas, and turbulence spreads what is left.

**Objectives.** By the end of the chapter you can:

- derive the plume and say which assumption fails when;
- add a ground, a lid, a hot start and a wavy axis;
- check any plume model by the flux through a wall across the wind.

**Symbols.** $H$ is the height of the source after the gas has finished rising, in m. $\eta(x)$ is how far the axis has wandered sideways, in m, and $g_{\sigma}$ is a bell curve of width $\sigma$, in m⁻¹. $\rho_s(x, y)$ says how a source is spread over the ground, and adds up to one.

**Key equations**

- Where it comes from: $U \partial_x C = K_y \partial_y^2 C + K_z \partial_z^2 C$, with the flux $Q$ coming in at $x = 0$
- The plume: $C = \frac{Q}{U} g_{\sigma_y}(y) \left( g_{\sigma_z}(z - H) + g_{\sigma_z}(z + H) \right)$, where the second bell is the bounce off the ground
- What a satellite sees: $\Delta X = \frac{Q}{U} g_{\sigma_y}(y - \eta(x))$, in which the height has disappeared
- The check: $\int \int U C \mathrm{d}y \mathrm{d}z = Q$ at every distance
- A source with a shape: $\Delta X = \int \rho_s(x', y') \Delta X_\text{point}(x - x', y - y') \mathrm{d}x' \mathrm{d}y'$

**Under the hood.** `simulate_plume` and `plume_concentration` in `plumax.gauss_plume` hold the formula, with Briggs' and Golder's widths. `BriggsPlumeRise` lifts hot gas, `ColumnPlume` gives the picture from above, and `CentrelinePrior` bends the axis.

**Derivations.** plumax: [the Gaussian plume](../theory/gauss_plume/00_gaussian_plume_derivation.md), [the plume tier](../design/01_tier1_gaussian.md) and [source shapes](../design/source_geometry.md).

**Where it breaks.** The formula doesn't know that mixing stops somewhere. On an ordinary afternoon (letter C) with the lid at 500 m, it has put 28% of the gas above the lid by the time the plume is 10 km away. The real gas is still below, so the ground sees more than the formula says.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | From advection–diffusion to the plume formula | noun | `plume_concentration` (primitive) | compressor station | carrying against mixing, the steady plume, conserved flux | [written](#ftm-plume-formula) |
| 3.2 ★ | Ground, lid and dispersion curves | noun | `simulate_plume` (primitive) | compressor station | mirror sources, widths that grow, the mixing height | [written](#ftm-ground-and-lid) |
| 3.3 | Plume rise: hot gas, stacks and effective height | adjective | `BriggsPlumeRise` (structure) | flare | momentum, buoyancy, final rise | [written](#ftm-hot-gas) |
| 3.4 | A meandering centreline | adjective | `CentrelinePrior` (model) | pipeline blowout | a wavy axis, a prior on curves, widths on a snapshot | [written](#ftm-wavy-axis) |
| 3.5 | Several sources, lines and areas | noun | — | landfill | sums of plumes, lines, areas, moving sources | [written](#ftm-many-sources) |

(ftm-ch4)=
### 4 · The Gaussian puff

**Level 2 · noun.** The transport model: a row of puffs.

**ELI5.** A steam train doesn't make one long cloud. It makes puffs, one after the other, and each one drifts off and grows. If the wind turns, the old puffs keep going their own way and the line bends. If you want to know what the train did ten minutes ago, look at the puffs that are far away.

**What it is.** The first notebook releases puffs and shows when a row of them becomes the plume of the last chapter. The second lets the wind turn and the leak change. A picture then holds a little history, because distance from the source is time in the past. The third pushes the puffs about with random gusts, and shows that one snapshot can look nothing like the average of many.

**The essence.** A plume is a row of puffs, and a picture of it is a short film played sideways.

**Objectives.** By the end of the chapter you can:

- choose how often to release a puff;
- simulate a leak that changes in a wind that turns;
- read the recent past of a leak from one picture, and say how far back it goes.

**Symbols.** $m_k$ is the mass of puff $k$, in kg, released at time $t_k$, and $\Delta t$ is the time between puffs. $\mathbf{c}_k(t)$ is the centre of the puff, $(3,)$, in m, and $s_k$ is how far it has travelled, in m. $\mathbf{u}'$ is a gust, $\sigma_u$ is its size, in m s⁻¹, $\tau_u$ is how long it lasts, in s, and $W$ is random noise.

**Key equations**

- One puff: $m_k = Q(t_k) \Delta t$ and $\mathbf{c}_k(t) = \mathbf{c}_0 + \int_{t_k}^{t} \mathbf{u}(s) \mathrm{d}s$
- All of them: $C(\mathbf{x}, t) = \sum_k m_k g_{\sigma(s_k)}(\mathbf{x} - \mathbf{c}_k(t))$
- When a row is a plume: $U \Delta t \lesssim 2 \sigma_x$, so that neighbours overlap
- Gusts with a memory: $\mathrm{d}\mathbf{u}' = - \frac{\mathbf{u}'}{\tau_u} \mathrm{d}t + \sigma_u \sqrt{\frac{2}{\tau_u}} \mathrm{d}W$
- How far back a picture sees: $\ell / U$

**Under the hood.** `simulate_puff` and `evolve_puffs` in `plumax.gauss_puff` take a `WindSchedule`, `OUTurbulence` gives the gusts, and `infer_emission_timeseries` follows a rate that wanders.

**Derivations.** plumax: [the Gaussian puff](../theory/gauss_puff/00_gaussian_puff_derivation.md).

**Where it breaks.** Release one puff a minute in a wind of 3 m s⁻¹, so that the puffs start 180 m apart. At 300 m from the source the gas swings between 5% and 180% of the steady plume, because the puffs haven't met yet. By 1 km the difference is under 3%, and at 2 km it is gone.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | One puff, then many: when puffs become a plume | noun | `simulate_puff` (primitive) | compressor station | release interval, overlap, the plume as a limit | [written](#ftm-one-puff) |
| 4.2 ★ | Wind and leak that change with time | adjective | `WindSchedule` (structure) | gas well | wind schedules, history in a picture, a random walk on the rate | [written](#ftm-film) |
| 4.3 | Random puff paths: why one image isn't the mean | adjective | `OUTurbulence` (structure) | pipeline blowout | correlated gusts, one snapshot, the average of many | [written](#ftm-random-paths) |

(ftm-ch5)=
### 5 · Turbulence and particles

**Level 2 · noun.** The transport model: particles in turbulence.

**ELI5.** Let go of a thousand tiny balloons and watch them. For the first few seconds each one keeps going the way it started, because the gust that holds it is still blowing. After many gusts they have all forgotten where they were heading, and they spread like a crowd with nowhere to go. Follow enough balloons and you know where the gas is.

**What it is.** The first notebook compares two ways to move a particle. In one, every step is a fresh coin toss. In the other the gust has a memory, which is closer to real air and matters most near the source. The second lets the gusts change with height, and runs the test that every such model has to pass: gas that is evenly mixed has to stay evenly mixed. The third asks how many particles are enough, and how to turn a cloud of points into a concentration.

**The essence.** Near the source a particle remembers, and far away it has forgotten.

**Objectives.** By the end of the chapter you can:

- choose between a random walk and a Langevin model;
- catch a particle model that piles gas up where the air is calm;
- pick a number of particles for the error you can accept.

**Symbols.** $\mathbf{x}_p(t)$ and $\mathbf{v}_p(t)$ are the place and the gust of particle $p$, $(3,)$ each. $\sigma_v$ is the size of a gust, in m s⁻¹, $\tau_v$ is how long it lasts, in s, and $N_p$ is the number of particles. $V$ is the volume of a counting box, in m³, and $N_V$ is how many particles are in it.

**Key equations**

- A random walk: $\mathrm{d}\mathbf{x}_p = \mathbf{u} \mathrm{d}t + \sqrt{2 K} \mathrm{d}W$
- With a memory: $\mathrm{d}\mathbf{v}_p = - \frac{\mathbf{v}_p}{\tau_v} \mathrm{d}t + \sigma_v \sqrt{\frac{2}{\tau_v}} \mathrm{d}W$ and $\mathrm{d}\mathbf{x}_p = (\mathbf{u} + \mathbf{v}_p) \mathrm{d}t$
- Early and late: the width is $\sigma_v t$ for $t \ll \tau_v$, and $\sqrt{2 \sigma_v^2 \tau_v t}$ for $t \gg \tau_v$
- The price of counting: the error of a box falls like $1 / \sqrt{N_V}$

**Under the hood.** `simulate_lagrangian` in `plumax.lagrangian` follows the particles with `HomogeneousTurbulence` or `HannaTurbulence`. tracerax takes the Langevin steps and bounces particles off the ground.

**Derivations.** plumax: [the particle tier](../design/02_tier2_lagrangian.md).

**Where it breaks.** Take gusts of 0.5 m s⁻¹ that last 100 s. Ten seconds after the release the real cloud is 5 m wide, and the random walk has made it 22 m, 4.5 times too wide. After 50 minutes the two agree to 2%, which is why the mistake is easy to miss.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Random walk or Langevin: the memory of an eddy | noun | `simulate_lagrangian` (primitive) | compressor station | eddy memory, early and late spreading | [written](#ftm-eddy-memory) |
| 5.2 | Turbulence that changes with height (Hanna) | adjective | `HannaTurbulence` (structure) | open plain | profiles of gusts, the well-mixed test, reflection | [written](#ftm-gusts-by-height) |
| 5.3 | How many particles? Noise, kernels and cost | adverb | `simulate_lagrangian` (primitive) | compressor station | counting noise, boxes against kernels, time spent in a box | [written](#ftm-how-many-particles) |

(ftm-ch6)=
### 6 · Finite volumes and large eddies

**Level 2 · noun.** The transport model: a grid of boxes.

**ELI5.** Cut the sky into boxes and count the gas in each one. Every second, some gas walks from each box to its neighbours, and you only have to write down how much crossed each wall. But a leak is as small as your hand and a box is as big as a football field. So the gas starts its life spread over the whole field, long before the wind has done it.

**What it is.** The first notebook puts the plume on a grid, with a wind that can change in space and time. The second is about the swirls that are smaller than a box. They still mix the gas, so their effect has to be written as a formula, and there are three usual ones. The third goes one step further and resolves the large swirls themselves. That is a large-eddy simulation, and it is the only model here that makes plumes that look like the pictures. The fourth runs one leak through all five models, and the last one trains a network to copy the grid model, with a check that its gradients are right too.

**The essence.** A grid model knows everything, except what is smaller than a box.

**Objectives.** By the end of the chapter you can:

- run a plume on a grid and close its mass budget;
- choose a closure and say what it stands for;
- say what a large-eddy run has that the other models don't;
- pick the cheapest model that answers the question.

**Symbols.** $\mathbf{K}$ holds the mixing in each direction, $(3, 3)$, and is diagonal. $S$ is the source, in kg m⁻³ s⁻¹, and $\Delta$ is the size of a box, in m. $c_s$ is the Smagorinsky number, about 0.2, and $\vert \bar{\mathbf{S}} \vert$ is how strongly the resolved wind is sheared, in s⁻¹. A bar means an average over a box, and a prime is what the average misses.

**Key equations**

- The budget of a box: $\partial_t C + \nabla \cdot (\mathbf{u} C) = \nabla \cdot (\mathbf{K} \nabla C) + S$
- What the box misses: $\overline{\mathbf{u}' C'} \approx - \mathbf{K} \nabla \bar{C}$
- Mixing from the ground up: $K_z = \frac{\kappa u_* z}{\phi(z / L)}$, where $\phi$ is the correction for heat
- Mixing from shear: $K = (c_s \Delta)^2 \vert \bar{\mathbf{S}} \vert$
- The longest step: $\Delta t \lesssim \Delta / U$

**Under the hood.** `simulate_eulerian_dispersion` in `plumax.les_fvm` runs on gridax's boxes, with `pg_eddy_diffusivity`, `mo_eddy_diffusivity` or `smagorinsky_k_h`. The name of that module promises more than it holds: it carries gas in a wind that you give it, and it doesn't simulate eddies. Notebook 6.3 brings a small flow model that does.

**Derivations.** plumax: [dispersion on a grid](../theory/les_fvm/00_eulerian_dispersion_derivation.md) and [the grid tier](../design/03_tier3_eulerian.md).

**Where it breaks.** With boxes 100 m wide and plumax's own choice for the source, the plume is already 200 m wide when it is 500 m from the leak, and the formula says 54 m. That's mostly the ball in which the source starts, which reaches two boxes to each side, and not the boxes themselves. Put the leak into one box and the width is 57 m. The gas at the ground 200 m away is still at 64% of what it should be, and with the ball it was at 2%. So use the grid far away, and something finer near the source.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | The plume on a grid: advection, diffusion, walls | noun | `simulate_eulerian_dispersion` (primitive) | compressor station | boxes, fluxes, a source smaller than a box, step size | [written](#ftm-boxes) |
| 6.2 | Closures: K-theory, Monin–Obukhov, Smagorinsky | noun | `smagorinsky_k_h` (primitive) | open plain | eddy diffusivity from stability, height or shear | [written](#ftm-closures) |
| 6.3 ★ | Large-eddy simulation: what it resolves | noun | — | pipeline blowout | resolved and unresolved eddies, snapshots, averages | [written](#ftm-large-eddies) ⚒ |
| 6.4 | One leak through all five transport models | verb | — | compressor station | plume, puff, particles, grid, large eddies, side by side | [written](#ftm-five-models) ⚒ |
| 6.5 | Learn the transport: an emulator and its adjoint | adverb | — | compressor station | training on runs, gradients that must match too | [written](#ftm-learned-transport) ⚒ |

(ftm-part-3)=
## Part III · The light through the gas

*How does gas cast a shadow?*

**What it is.** Methane is invisible to us and dark in a few infrared colours. This part follows sunlight down through the air, off the ground and up to the sensor. It starts from single absorption lines, puts them into one slab of gas, and then builds the whole atmosphere in layers.

**The essence.** Gas is measured by the light that doesn't arrive.

**Objectives.** By the end of the part you can:

- say why methane absorbs where it does, and how pressure and heat change it;
- compute the light that reaches a satellite from any atmosphere;
- say when the simple formula is good enough.

(ftm-ch7)=
### 7 · Spectroscopy

**Level 2 · noun.** The gas, as lines in a spectrum.

**ELI5.** A wine glass rings at one note, and if you sing that note it shakes. A methane molecule is a tiny glass with thousands of notes, and light at one of them disappears into it. High up, where the air is thin, each note is very sharp. Near the ground the molecules keep bumping into each other and the notes are smeared: each one is weaker in its middle and reaches further to the sides.

**What it is.** The first notebook reads the list of methane's notes, which people have measured for decades, and shows what heat and pressure do to them. The second gives every note its shape, adds thousands of them up, and stores the sum in a table, because nobody wants to do that twice. The third writes the same sum in JAX, so that a gradient can go all the way back to the list, and adds the weak absorption of water vapour between the lines.

**The essence.** Pressure makes a line lower and wider, and leaves its area alone.

**Objectives.** By the end of the chapter you can:

- build a cross-section from a line list;
- say which half of the line shape comes from speed and which from collisions;
- choose a spectral grid that doesn't miss the lines.

**Symbols.** $S_l(T)$ is the strength of line $l$, and $\nu_l$ is where it sits, in cm⁻¹. $\gamma$ is the width from collisions and $\sigma_D$ the width from motion, both in cm⁻¹. $V$ is the Voigt shape, which has area one. $p$ is the pressure, in atm, $T$ is the temperature, in K, and $n$ is a measured exponent.

**Key equations**

- A sum of lines: $k(\nu; T, p) \propto \sum_l S_l(T) V(\nu - \nu_l; \sigma_D, \gamma)$
- Collisions: $\gamma = \gamma_0 p \left( \frac{296}{T} \right)^{n}$, with the measured width $\gamma_0$ at 1 atm
- Motion: $\sigma_D = \frac{\nu_l}{c} \sqrt{\frac{k_B T}{m}}$, with the speed of light $c$, Boltzmann's constant $k_B$ and the mass $m$ of a molecule
- What pressure can't change: $\int V \mathrm{d}\nu = 1$

**Under the hood.** `radtrax.spectroscopy` fetches HITRAN's lines, builds the tables, and reads them back with `load_table` and `TableOpacity`.

**Derivations.** radtrax: [the cross-section tables](https://jejjohnson.github.io/radtrax/hitran-tables/).

**Where it breaks.** The strongest line near 2317 nm is 19 times taller at 30 km than near the ground. Such sharp lines are easy to miss. Sample the spectrum once every 0.2 cm⁻¹, finer than TROPOMI can see, and the light that is lost comes out anywhere between 21.7% and 25.8%, depending on where the grid starts. The answer is 23.9%. The list has errors too: within HITRAN's own error bars it moves the methane by 2.7%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Lines from HITRAN: strength, width, pressure | noun | — | column of air | line lists, intensity, broadening, temperature | [written](#ftm-lines) |
| 7.2 ★ | Voigt profiles and cross-section tables | noun | `radtrax.spectroscopy.TableOpacity` (structure) | column of air | Doppler and pressure widths, spectral sampling, tables in pressure and temperature | [written](#ftm-voigt-tables) |
| 7.3 | Line by line and the continuum, differentiable | adverb | — | column of air | gradients in line parameters, water vapour between the lines | [written](#ftm-line-by-line) |

(ftm-ch8)=
### 8 · Beer–Lambert

**Level 2 · noun.** The light through one slab of gas.

**ELI5.** Put one sheet of tinted glass in front of a lamp and half of the light is gone. Put a second one behind it and you lose half of what was left, not everything. Gas does the same: the first kilogram takes the most, and every kilogram after that finds less light to take. So twice the darkness is more than twice the gas.

**What it is.** The first notebook has one slab of gas, one ray and one law, and it carries the rest of the part. The second bends the law straight. Most fast methods pretend that darkness is proportional to gas, which is fine for a faint plume and wrong for a blowout, and this notebook finds the place where it stops being fine. The third is about the path. The Sun is low, the satellite looks from the side, and the light has already crossed all the methane that was there before anything leaked.

**The essence.** Each kilogram of gas takes a share of the light that is left.

**Objectives.** By the end of the chapter you can:

- turn a column of gas into a loss of light, and back;
- say for which plumes a straight line will do;
- put the angles and the background gas in the right place.

**Symbols.** $I_0$ and $I$ are the light before and after the gas, and $\mathcal{T} = I / I_0$ is the transmittance. $X_0$ is the methane that is there already, in kg m⁻². $\theta_s$ and $\theta_v$ are the angles of the Sun and of the satellite from straight up. $\langle \cdot \rangle$ is an average over the colours of one band.

**Key equations**

- The law: $\mathcal{T}(\nu) = e^{-\tau(\nu)}$ with $\tau(\nu) = A k(\nu) \Delta X$
- The path: $A = \frac{1}{\cos \theta_s} + \frac{1}{\cos \theta_v}$
- With the gas that was there: $\frac{I}{I_0} = \frac{\langle e^{- A k (X_0 + \Delta X)} \rangle}{\langle e^{- A k X_0} \rangle}$
- The straight line: $\frac{I}{I_0} \approx 1 - A \bar{k} \Delta X$, where $\bar{k}$ is the average of $k$ weighted by the light that is left

**Under the hood.** `radtrax.slab` has the three versions, `forward_nonlinear`, `forward_taylor` and `forward_maclaurin`, and `build_nb_lut` stores the exact one in a table. `ViewingGeometry` holds the angles.

**Derivations.** GeoStack: [Beer–Lambert](https://jejjohnson.github.io/geostack/beer-lambert/) and [the column retrieval](https://jejjohnson.github.io/geostack/column-retrieval/). plumax: [the radiative-transfer stack](../design/04_rtm_stack.md).

**Where it breaks.** In a band 8.5 nm wide the straight line reads a plume of 10,000 ppm·m 16% too low, and one of 30,000 ppm·m 35% too low. Forget the 1.9 ppm of methane that was in the air all along and you get the opposite error. The strongest lines are already dark, so the model without them predicts a signal 1.5 to 2 times too large.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | One slab of gas: transmittance and optical depth | noun | `radtrax.slab.forward_nonlinear` (primitive) | column of air | optical depth, transmittance, absorption that saturates | [written](#ftm-one-slab) |
| 8.2 ★ | Linear, Taylor or exact: where the line bends | adverb | `radtrax.slab.build_nb_lut` (setup) | compressor station | three forward models, strong plumes, a look-up table | [written](#ftm-where-it-bends) |
| 8.3 ★ | The light path: Sun, ground, sensor, air mass | noun | `radtrax.atmosphere.ViewingGeometry` (structure) | desert scene | two-way path, air-mass factor, the gas already there | [written](#ftm-light-path) |

(ftm-ch9)=
### 9 · The full radiative-transfer model

**Level 2 · noun.** The light through an atmosphere in layers.

**ELI5.** The sky is a pile of blankets. The ones at the bottom are thick and warm, and the ones at the top are thin and cold. Light has to come down through all of them, bounce on the floor and go up through all of them again, and each blanket takes something different. If you pretend it is one thick blanket you are nearly right, and nearly is sometimes not enough.

**What it is.** The first notebook stacks the layers and adds up what each of them absorbs. The second closes the loop: a solar spectrum at the top, a surface at the bottom, and a satellite that looks at the result. This is the model that every later chapter calls when it needs the truth. The third measures what the single slab got wrong, band by band. The fourth lets light leave the straight path, off air and off dust, and then a haze can hide gas or imitate it. The last asks for slopes: how much each band moves when one layer gets a little more methane, and whether a small network can give the same answer a thousand times faster.

**The essence.** The gas is the same everywhere, but every layer gives it a different voice.

**Objectives.** By the end of the chapter you can:

- build an atmosphere and compute the light that leaves it;
- say which layer a band is sensitive to;
- decide when one slab is enough and when haze matters.

**Symbols.** Layer $l$ has pressure $p_l$, temperature $T_l$ and gas $X_l$, and there are $N_L$ of them. $E(\nu)$ is the sunlight at the top, $\rho(\nu)$ is how much the ground reflects, and $B_b(\nu)$ is how band $b$ responds. $\mathbf{F}$ is the whole model, from the state of the atmosphere to the $D_b$ bands, and $\mathbf{J}$ is its slope, $(D_b, N_L)$.

**Key equations**

- Adding layers: $\tau(\nu) = \sum_l k(\nu; T_l, p_l) X_l$
- The light at the top: $I(\nu) = \frac{\cos \theta_s}{\pi} E(\nu) \rho(\nu) e^{- A \tau(\nu)}$, without scattering
- What the sensor reports: $y_b = \frac{\int B_b(\nu) I(\nu) \mathrm{d}\nu}{\int B_b(\nu) \mathrm{d}\nu}$
- The slope: $J_{b l} = \frac{\partial y_b}{\partial X_l}$, from one pass of JAX

**Under the hood.** `radtrax.ForwardModel` is three parts in a row: `TableOpacity` gives the optical depths, `BeerLambert` carries the light, and an instrument turns it into bands. `afgl_us_standard` gives the layers, and `Lambertian` or `RossLi` the ground.

**Derivations.** plumax: [the radiative-transfer stack](../design/04_rtm_stack.md). radtrax: [layers against one slab](https://jejjohnson.github.io/radtrax/v0-layers-vs-slab/).

**Where it breaks.** Squeeze all the methane of the atmosphere into one slab at the pressure of the ground. In a band near 2.3 µm it takes 12.5% of the light, and the same gas in its layers takes 12.0%. In band 12 of Sentinel-2 the slab throws 13% too much shadow, before any plume has been added.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | An atmosphere in layers: pressure, heat, opacity | noun | `radtrax.atmosphere.afgl_us_standard` (setup) | column of air | standard atmosphere, layers, optical depth level by level | [written](#ftm-layers) |
| 9.2 ★ | Sun, surface, layers, sensor: radiance end to end | noun | `radtrax.ForwardModel` (model) | desert scene | solar spectrum, reflectance, solver, instrument | [written](#ftm-sun-to-sensor) |
| 9.3 | Layers against the slab: the error you accept | adjective | `radtrax.ForwardModel` (model) | desert scene | surface-only pressure, error by band | [written](#ftm-slab-or-layers) |
| 9.4 | Scattering: Rayleigh, aerosol, two-stream | noun | — | city scene | light that takes another path, haze that hides or fakes gas | [written](#ftm-haze) ⚒ |
| 9.5 | Jacobians, and an emulator of the whole model | verb | — | desert scene | sensitivities by layer, a fast copy, checks on its slopes | [written](#ftm-slopes) ⚒ |

(ftm-ch10)=
### 10 · The instrument

**Level 2 · noun.** The instrument that turns light into a picture.

**ELI5.** Your eye has three kinds of cells for colour, and a satellite may have thirteen or three hundred. Each one opens a window on the rainbow and reports a single number: how bright it was in there. A wide window lets in plenty of light, and the thin dark lines drown in it. A narrow window sees the lines, but it needs longer to see anything at all.

**What it is.** The first notebook takes the fine spectrum to the bands of a sensor, and shows that the order of two averages matters. The second adds what a camera does: blur, square pixels, and noise. The third puts the satellites next to each other in three families, and the rest of the series uses them. Point imagers see single plumes, area mappers see a whole basin with its large leaks, and global mappers see everything every day in pixels of several kilometres.

**The essence.** A sensor trades colours, sharpness, width and time, and no satellite has all four.

**Objectives.** By the end of the chapter you can:

- turn a spectrum into what a given satellite would report;
- simulate a picture with the right blur and noise;
- say which satellite could see a leak of a given size.

**Symbols.** $B_b(\nu)$ is the response of band $b$. $P$ is the blur, an array that adds up to one, and $*$ slides it over the picture. $s$ is the signal and $n$ is the noise, so that $s / n$ is the signal-to-noise ratio.

**Key equations**

- The right order: $y_b = \langle e^{- A k X} \rangle_b$, with the average taken after the light has crossed the gas
- The wrong order: $e^{- A \langle k \rangle_b X}$, which is always darker
- Blur, then pixels, then noise: $\mathbf{Y} = \text{pixels}(P * \mathbf{I}) + \boldsymbol{\varepsilon}$
- What a pixel can hide: a plume narrower than a pixel is thinned by the width of the plume over the width of the pixel

**Under the hood.** `BandInstrument`, `GaussianInstrument` and `SpectralResponseFunction` in radtrax do the bands, `PointSpreadFunction` and `GroundSamplingDistance` the picture, and `SNRNoise` the noise.

**Derivations.** plumax: [the satellites](../theory/satellites.md). radtrax: [band integrals](https://jejjohnson.github.io/radtrax/band-integral-bq-pilot/).

**Where it breaks.** Average the absorption over the band first, and send the light through afterwards. It saves time and it looks harmless. For a plume of 1,000 ppm·m it makes the signal 1.5 times too strong, because the darkest lines get to count as if they still had light to lose.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | Spectral response: from a spectrum to bands | noun | `radtrax.instrument.SpectralResponseFunction` (structure) | desert scene | band integrals, order of averaging, response curves | [written](#ftm-spectral-response) |
| 10.2 | Blur, pixels and noise | noun | `radtrax.instrument.PointSpreadFunction` (structure) | desert scene | point spread, pixel size, signal to noise | [written](#ftm-blur-pixels-noise) |
| 10.3 ★ | Who sees what: point, area and global mappers | adjective | — | world | pixel, swath, revisit, detection limit | [written](#ftm-who-sees-what) |

(ftm-part-4)=
## Part IV · Find the gas

*Is there a plume in this picture?*

**What it is.** A strong plume changes the brightness of a pixel by a percent or so, and the ground changes it by fifty. Finding gas is therefore mostly about knowing the ground. This part starts with satellites that have two useful bands, goes on to the matched filter for those that have hundreds, and then spends three chapters on the hard parts: better filters, better backgrounds and detectors that learn.

**The essence.** To see what the gas took, you have to know what was there before.

**Objectives.** By the end of the part you can:

- make an enhancement map from any satellite in this series;
- choose a background for the scene you have;
- say how many false alarms your map will raise;
- train a detector and compare it fairly with the classical methods.

(ftm-ch11)=
### 11 · Band ratios

**Level 2 · verb.** Find the gas by dividing two bands.

**ELI5.** You have two coloured glasses. Through the red one the gas is dark, and through the blue one you can't see it. So look at the garden through both and compare. Where red is darker than blue says it should be, there may be gas. And if you have a photo of the same garden from last week, compare with that one too.

**What it is.** Sentinel-2 and Landsat were built to look at land, but two of their infrared bands react differently to methane. The first notebook compares the two bands on one day, one band on two days, and both bands on both days. The second is about the choices that decide the result: which day to compare with, how to make two bands equally bright, and what a ploughed field does to all of it.

**The essence.** Divide by something that has the ground in it but not the gas.

**Objectives.** By the end of the chapter you can:

- make all three signals and say what each one cancels;
- pick a reference day;
- recognise the surfaces that imitate a plume.

**Symbols.** $R_{11}$ and $R_{12}$ are the brightness of a pixel in Sentinel-2's bands 11 and 12, and a prime marks the reference day. $c$ is the number that makes the two bands equally bright on average, and $k_{11}$ and $k_{12}$ are the absorptions of methane in them, in m² kg⁻¹.

**Key equations**

- Two bands, one day: $s = - \ln \frac{c R_{12}}{R_{11}}$
- One band, two days: $s = - \ln \frac{c R_{12}}{R_{12}'}$
- Both: $s = - \ln \frac{c R_{12} / R_{11}}{c' R_{12}' / R_{11}'}$
- From signal to gas, for a faint plume: $\Delta X \approx \frac{s}{A (k_{12} - k_{11})}$

**Under the hood.** `mbsp_signal`, `sbmp_signal` and `mbmp_signal` in radtrax, with `scale_factor` for $c$ and `background_mask` to keep the plume out of it.

**Derivations.** plumax: [the radiative-transfer stack](../design/04_rtm_stack.md).

**Where it breaks.** Let a field be 1% darker in band 12 than the method expects. Under a high Sun that reads as about 4,000 ppm·m of methane. A real leak of 1,000 kg/h in a wind of 3 m s⁻¹, spread over 100 m, has about 1,400.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | One pass, two bands: MBSP, SBMP and MBMP | verb | `radtrax.retrieval.mbmp.mbmp_signal` (primitive) | desert scene | two bands, two days, both at once | [written](#ftm-two-bands) |
| 11.2 | Reference day, scale factor, and what fools them | noun | `radtrax.retrieval.mbmp.scale_factor` (primitive) | farmland scene | choice of reference, calibration, surfaces that change | [written](#ftm-reference-day) |

(ftm-ch12)=
### 12 · The matched filter

**Level 2 · verb.** Find the gas with the best linear score.

**ELI5.** You are listening for one song in a noisy café. You know the song, and you have sat in the café long enough to know its noise: the coffee machine always hums, and the door always squeaks. So you stop listening to the hum and the squeak, and you listen hard where the song is loud and the café is quiet.

**What it is.** A spectrometer gives hundreds of bands, and the shape of methane's shadow in them is known. The first notebook derives the best straight-line score for that shape against a background with a mean and a covariance. The second makes the shape itself, with the light model of chapter 9, and asks what to do when the plume is so strong that the shape changes. The third estimates the covariance, which has tens of thousands of numbers in it, from a scene that doesn't always have enough pixels. The last turns a score into a decision, and says how small a plume can be before it disappears in the noise.

**The essence.** Look where methane speaks and the ground is silent.

**Objectives.** By the end of the chapter you can:

- derive the filter and compute its noise;
- make a target spectrum for any scene;
- repair a covariance that has too few pixels;
- choose a threshold from a rate of false alarms.

**Symbols.** $\mathbf{w}$ is the filter, $(D_b,)$, and $\hat{\alpha}$ is the score of one pixel, in the units of $\Delta X$. $\sigma_\alpha$ is the noise of the score, $N$ is the number of pixels behind $\boldsymbol{\Sigma}$, and $\gamma$ is how far it is pulled towards a simple shape. $z_\text{fa}$ is how many noise widths the threshold sits above zero.

**Key equations**

- The picture of a pixel: $\mathbf{y} = \boldsymbol{\mu} + \alpha \mathbf{t} + \boldsymbol{\varepsilon}$ with $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$
- The score: $\hat{\alpha} = \frac{(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}}{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}}$
- Its noise: $\sigma_\alpha = (\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t})^{-1/2}$
- The target: $\mathbf{t} = \boldsymbol{\mu} \odot \frac{\partial \ln \mathbf{y}}{\partial \Delta X}$ for faint gas, or $\frac{\partial \ln \mathbf{y}}{\partial \Delta X}$ alone with the filter run on $\ln \mathbf{y}$, and a finite step of the light model for strong gas
- Shrinkage: $\boldsymbol{\Sigma}_\gamma = (1 - \gamma) \hat{\boldsymbol{\Sigma}} + \gamma \frac{\text{tr} \hat{\boldsymbol{\Sigma}}}{D_b} \mathbf{I}$
- The threshold: $\hat{\alpha} > z_\text{fa} \sigma_\alpha$

**Under the hood.** `unit_absorption_target` makes $\mathbf{t}$ from the forward model. `estimate_cov_shrunk` and `estimate_cov_lowrank` give the covariance as an operator that gaussx can solve with, `apply_image` runs the filter, and `detection_threshold` and `score_std` judge it.

**Derivations.** radtrax: [the matched filter](https://jejjohnson.github.io/radtrax/matched-filter/) and [detecting an absorber](https://jejjohnson.github.io/radtrax/absorptive-detection/).

**Where it breaks.** Take 56 channels over a real desert and estimate the covariance from 80 pixels. The scores come out 1.8 times noisier than the best filter could make them, and the filter believes they are twice as good. Shrinkage with the textbook formula makes that 2.3. Ten patterns and a floor bring it down to 1.12, and with 1,000 pixels the plain estimate is within 3% of the best.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Derive it: whitening, target, best linear score | verb | `radtrax.retrieval.matched_filter.apply_image` (primitive) | desert scene | unmixing the background, unit response, signal to noise | [written](#ftm-matched-filter) |
| 12.2 ★ | The target: unit absorption, linear or finite plume | noun | `radtrax.retrieval.matched_filter.unit_absorption_target` (primitive) | desert scene | a fingerprint from the light model, strong plumes | [written](#ftm-target) |
| 12.3 ★ | The covariance: shrinkage and low rank | noun | `radtrax.retrieval.matched_filter.estimate_cov_lowrank` (setup) | desert scene | too few pixels, shrinkage, low-rank plus noise | [written](#ftm-covariance) |
| 12.4 ★ | Noise, threshold, and the smallest plume you can see | noun | `radtrax.retrieval.matched_filter.detection_threshold` (primitive) | desert scene | score noise, sensitivity, false alarms against misses | [written](#ftm-smallest-plume) |

(ftm-ch13)=
### 13 · Advanced matched filters

**Level 2 · adjective.** Mixed, local or heavy-tailed: a background that isn't one Gaussian.

**ELI5.** The café has a kitchen, a terrace and a hall, and each of them is noisy in its own way. If you learn one noise for the whole place, you learn a noise that exists nowhere. So you learn three, and in every room you listen with the right one. But a room has to be big enough. If the song is playing in half of a tiny room, you will think that the song is the noise.

**What it is.** Every notebook here breaks one assumption of the last chapter and repairs it. The first two split the scene into clusters of similar ground and give each its own background, and then ask how many clusters there should be, how small one may become, and whether a pixel may belong to two. The third does the same by place, with a window that moves or with one background for each column of the detector. The fourth cleans the plume out of its own background with a second pass. The fifth says that few pixels hold gas and that gas can't be negative. The sixth gives up the bell curve, because real scenes have long tails. The seventh fits several gases together, since a flare sends up more than methane, and the last learns a background from an archive that doesn't fit in memory.

**The essence.** Split the scene until each piece is simple, and stop before the pieces are smaller than the plume.

**Objectives.** By the end of the chapter you can:

- cluster a scene and choose the number of clusters;
- say how much of a plume a small cluster will swallow;
- pick a repair for stripes, for strong plumes and for long tails;
- keep one gas from being mistaken for another.

**Symbols.** $c(i)$ is the cluster of pixel $i$, $\pi_c$ is the share of the scene in cluster $c$, and $\boldsymbol{\mu}_c$ and $\boldsymbol{\Sigma}_c$ are its background. $N_c$ is the number of its pixels. $r_{i c}$ is the chance that pixel $i$ belongs to it, and $r_i$ with a single index is the brightness of pixel $i$ compared with the scene. $\beta$ is the price of a pixel that holds gas. $\mathbf{M}$ holds the targets of $D_g$ gases, $(D_b, D_g)$.

**Key equations**

- Many backgrounds: $p(\mathbf{y}) = \sum_c \pi_c \mathcal{N}(\mathbf{y}; \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)$
- One filter per cluster: $\hat{\alpha}_i$ as in chapter 12, with $\boldsymbol{\mu}_{c(i)}$ and $\boldsymbol{\Sigma}_{c(i)}$, or averaged with the weights $r_{i c}$
- Two passes: estimate $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$ again from $\mathbf{y}_i - \hat{\alpha}_i \mathbf{t}$, or without the pixels above the threshold
- Few pixels, bright and dark: $\min_{\alpha_i \ge 0} \sum_i \Vert \mathbf{y}_i - \boldsymbol{\mu} - r_i \alpha_i \mathbf{t} \Vert^2_{\boldsymbol{\Sigma}^{-1}} + \beta \sum_i \alpha_i$
- The angle in place of the size (ACE): $\frac{((\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} \mathbf{t})^2}{(\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}) ((\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu}))}$
- Several gases: $\hat{\boldsymbol{\alpha}} = (\mathbf{M}^\top \boldsymbol{\Sigma}^{-1} \mathbf{M})^{-1} \mathbf{M}^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})$

**Under the hood.** `gmm_cluster_background` and `apply_cluster_mf` do the clusters, `adaptive_window_background` the moving window, and `streaming_background` the archive. The grouped, two-pass and sparse filters are open issues in radtrax, and the filters for long tails and for several gases have their theory written and no code yet.

**Derivations.** radtrax: [clutter beyond the Gaussian](https://jejjohnson.github.io/radtrax/clutter-models/), [the matched filter](https://jejjohnson.github.io/radtrax/matched-filter/) and [four covariances side by side](https://jejjohnson.github.io/radtrax/mf-covariance-flavours/).

**Where it breaks.** Put a plume of 45 pixels into a cluster of a real city, with 57 channels. In a cluster of 10,000 pixels all of the gas comes back. In a cluster of 300 you get 69% of it, and in a cluster of 150 only 43%. The filter has learned that this kind of ground simply looks like methane.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Clusters: a Gaussian mixture of backgrounds | adjective | `radtrax.retrieval.matched_filter.gmm_cluster_background` (setup) | city scene | one background per surface, mixtures | [written](#ftm-clusters) |
| 13.2 ★ | How many clusters? Size, shrinkage, soft or hard | noun | `radtrax.retrieval.matched_filter.apply_cluster_mf` (primitive) | city scene | small clusters, choosing the number, shared strength | [written](#ftm-how-many-clusters) |
| 13.3 | Local windows, and one filter per detector column | adjective | `radtrax.retrieval.matched_filter.adaptive_window_background` (setup) | farmland scene | moving statistics, stripes, grouping by any map | [written](#ftm-local-windows) ⚒ |
| 13.4 | The plume in its own background: two passes | adverb | — | compressor station | contamination, masking, estimating again | [written](#ftm-two-passes) ⚒ |
| 13.5 | Sparse, positive and albedo-corrected | adjective | — | desert scene | few pixels hold gas, bright and dark ground | [written](#ftm-sparse) ⚒ |
| 13.6 | Heavy tails: log-normal, Student-t, ACE | adjective | — | city scene | outliers, log scale, angle in place of size | [written](#ftm-heavy-tails) ⚒ |
| 13.7 | Several gases at once | noun | — | flare | CO₂, water vapour and methane fitted together | [written](#ftm-several-gases) ⚒ |
| 13.8 | One background from many scenes, streamed | adverb | `radtrax.retrieval.matched_filter.streaming_background` (setup) | desert scene | running mean and covariance, archives that don't fit in memory | [written](#ftm-many-scenes) |

(ftm-ch14)=
### 14 · The background

**Level 2 · noun.** The scene as it would be without the plume.

**ELI5.** Somebody stands in front of a painting, and you want to know what is behind them. You could guess from the rest of the wall. You could look at the edges of the painting and carry the lines on. You could paint it again from what you know about the painter. Or you could study a thousand paintings until you can fill in any hole. Each way gives you a picture of something that you never saw.

**What it is.** Every detection is a comparison with a scene that doesn't exist: the same ground, on the same day, without the gas. The first notebook puts four ways of making that scene next to each other on one plume. The second predicts the bands where methane absorbs from the bands where it doesn't, with a few patterns, with kernels, or with a Gaussian process that also says how sure it is. The third simulates: surface spectra go through the full light model of chapter 9, with the real angles and the real water vapour. The fourth learns, with a network that squeezes scenes through a narrow door and with a flow that gives every pixel a likelihood. The fifth joins the last two, training on simulations first and on real scenes after. The last one takes the error of the background all the way to the kilograms.

**The essence.** The gas is the difference between a picture you have and one you must invent.

**Objectives.** By the end of the chapter you can:

- build a background in four ways and say when each one fails;
- keep the plume out of what the model learns;
- make a synthetic scene that a detector can't tell from a real one, and test whether it can;
- carry the error of the background into the error of the gas.

**Symbols.** $\mathbf{y}_\text{in}$ and $\mathbf{y}_\text{out}$ are the bands where methane absorbs and those where it doesn't. $g$ is the model that predicts one from the other, and $\mathbf{V}$ is the error of that prediction. $\mathbf{P}$ holds $D_k$ patterns, $(D_b, D_k)$. $\boldsymbol{\rho}$ is a surface spectrum, $\mathbf{F}$ is the light model, and $\mathbf{z}$ is the short code of a scene, $(D_z,)$. $\mathbf{T}$ is the map of a flow.

**Key equations**

- From the other bands: $\hat{\mathbf{y}}_\text{in} = g(\mathbf{y}_\text{out})$ with $\text{cov}(\mathbf{y}_\text{in} - \hat{\mathbf{y}}_\text{in}) = \mathbf{V}$
- A few patterns: $\hat{\mathbf{y}} = \boldsymbol{\mu} + \mathbf{P} \mathbf{P}^\top (\mathbf{y} - \boldsymbol{\mu})$, learned without the pixels that hold gas
- By simulation: $\hat{\mathbf{y}} = \mathbf{F}(\boldsymbol{\rho}, \text{angles}, \text{water}, X_0)$
- By learning: $\hat{\mathbf{y}} = \text{decode}(\text{encode}(\mathbf{y}))$, or a density $\ln p(\mathbf{y}) = \ln \mathcal{N}(\mathbf{T}(\mathbf{y}); \mathbf{0}, \mathbf{I}) + \ln \vert \det \nabla \mathbf{T}(\mathbf{y}) \vert$
- Into the gas: $\sigma_\alpha^2 = (\mathbf{t}^\top (\mathbf{R} + \mathbf{V})^{-1} \mathbf{t})^{-1}$

**Under the hood.** radtrax's `ForwardModel` simulates, kernellib and pyrox regress, geonnax has the networks, and pipekit-train fits them. The flow and the simulated background of one image also have [a capstone of their own](https://jejjohnson.github.io/gauss_flows/maps-tutorials/) in the series on maps. `per_tile_background` in plumax is the simplest of all: the median of the neighbourhood.

**Derivations.** plumax: [vetting](../theory/plume_vetting.md), for pairs of pixels. radtrax: [clutter models](https://jejjohnson.github.io/radtrax/clutter-models/).

**Where it breaks.** Learn a few patterns from all bands of real fields, methane's bands too. There's no gas in them, and still six patterns leave only 48% of a plume's shadow, and fourteen leave 14%: some of the ground looks a bit like methane. An autoencoder with eight numbers does the same, and finds 39% of a leak. Learn the patterns from the bands that methane leaves alone, guess the others from those, and 99% of the leak comes back.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | What would we see without the plume? Four answers | noun | — | farmland scene | scene statistics, other bands, simulation, learning | [written](#ftm-four-backgrounds) |
| 14.2 ★ | Predict it from the other bands: PCA, kernels, GP | adverb | — | farmland scene | regression, masked pixels, an error bar | [written](#ftm-other-bands) ⚒ |
| 14.3 ★ | Simulate it: surfaces through the full light model | adverb | `radtrax.ForwardModel` (model) | city scene | surface spectra, geometry, water vapour, synthetic scenes | [written](#ftm-simulated-ground) |
| 14.4 ★ | Learn it: an autoencoder and a flow | adverb | — | farmland scene | a low-dimensional scene, likelihood, anomaly | [written](#ftm-learned-ground) |
| 14.5 | Simulate, then learn: pretrain and fine-tune | adverb | — | city scene | synthetic first, real second, what carries over | [written](#ftm-pretrain) |
| 14.6 | Carry the background's error into the gas | adjective | — | farmland scene | predictive variance, correlated errors, honest pixels | [written](#ftm-error-into-gas) |

(ftm-ch15)=
### 15 · The full retrieval

**Level 2 · verb.** Retrieve the gas, with a prior and an error bar.

**ELI5.** A doctor doesn't look at one number. They have an idea of what a healthy person is like, they take measurements, and they look for the story that explains all of them best. If the measurements are poor they stay close to their first idea. And a good doctor tells you which part of the answer came from the tests and which part from that idea.

**What it is.** The first notebook turns the light model around. It starts from a guess about the atmosphere, compares the light it predicts with the light that arrived, and walks to the best explanation, with an error bar. The second shows that the matched filter is the same calculation with one gas, one step and no guess. The third fits methane, water vapour and the colour of the ground together, because each can cover for the other two.

**The essence.** A retrieval is a compromise between what you saw and what you expected, and it can tell you the exchange rate.

**Objectives.** By the end of the chapter you can:

- retrieve a column with a posterior;
- read an averaging kernel and say how much of the answer is data;
- say when the fast filter is good enough.

**Symbols.** $\mathbf{x}$ is the state, $(D_x,)$: gas in each layer and the coefficients of the ground. $\mathbf{x}_a$ and $\mathbf{S}_a$ are the guess and its covariance, and $\hat{\mathbf{S}}$ is the covariance of the answer. $\mathbf{F}$ is the light model and $\mathbf{J}$ its slope, $(D_b, D_x)$. $\mathbf{A}_k$ is the averaging kernel, $(D_x, D_x)$.

**Key equations**

- The cost: $\mathcal{J}(\mathbf{x}) = \frac{1}{2} \Vert \mathbf{y} - \mathbf{F}(\mathbf{x}) \Vert^2_{\mathbf{R}^{-1}} + \frac{1}{2} \Vert \mathbf{x} - \mathbf{x}_a \Vert^2_{\mathbf{S}_a^{-1}}$
- The error bar: $\hat{\mathbf{S}} = (\mathbf{J}^\top \mathbf{R}^{-1} \mathbf{J} + \mathbf{S}_a^{-1})^{-1}$
- The exchange rate: $\mathbf{A}_k = \hat{\mathbf{S}} \mathbf{J}^\top \mathbf{R}^{-1} \mathbf{J}$, and $\hat{\mathbf{x}} \approx \mathbf{x}_a + \mathbf{A}_k (\mathbf{x} - \mathbf{x}_a)$
- The limit: $\mathbf{S}_a^{-1} \to \mathbf{0}$ with one gas gives the matched filter

**Under the hood.** `radtrax.retrieval.var3d` builds the cost, `run_gauss_newton` and `run_dual_psas` solve it, and `averaging_kernel` and `degrees_of_freedom_for_signal` read the answer. The solvers are taught in [the optimisation series](https://jejjohnson.github.io/argminax/tutorials/).

**Derivations.** radtrax: [the variational retrieval](https://jejjohnson.github.io/radtrax/var3d/).

**Where it breaks.** Give the retrieval a guess that is too sure of itself. With a prior only 1.5 times as wide as the noise, it reports 70% of the plume and a tidy error bar. The other 30% is the guess, and nothing in the map says so unless you plot the averaging kernel.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 ★ | Optimal estimation: prior, Jacobian, posterior | verb | `radtrax.retrieval.var3d.run_gauss_newton` (algorithm) | column of air | prior, forward model, averaging kernel, degrees of freedom | [written](#ftm-optimal-estimation) |
| 15.2 | The matched filter as its flat-prior limit | adjective | `radtrax.retrieval.matched_filter.apply_image` (primitive) | desert scene | one gas, one pass, no prior | [written](#ftm-flat-prior) |
| 15.3 | Methane, water and surface, fitted together | noun | — | farmland scene | a joint state, trade-offs between causes | [written](#ftm-together) ⚒ |

(ftm-ch16)=
### 16 · Learned detectors

**Level 2 · adverb.** With a network that has seen many plumes.

**ELI5.** You can tell somebody what a cat is, or you can show them a thousand cats. Showing works well, as long as the cats in the book look like the cats in the street. If every cat in the book sits on a white floor, the first striped carpet will be a cat.

**What it is.** A plume has a shape that a filter working pixel by pixel can't use: it starts at a point, it widens, and it follows the wind. The first notebook puts plumes of a known size into real pictures and counts how many come back. It is the cheapest honest test of any detector, later chapters use it again, and the networks of this chapter train on the same pictures, so that the true mask is known exactly. The second trains a U-Net on them and stops at a probability for each pixel, which chapter 17 turns into plumes. The third asks how far simulated training carries, how to mix in real labels, and what to do when two people draw different masks. The fourth compares the network with the matched filter at the same number of false alarms, and by size of the plume, because an average hides everything.

**The essence.** A network learns the plumes you show it, and the ground you show them on.

**Objectives.** By the end of the chapter you can:

- measure what a detector finds and misses, with plumes you put there;
- train a plume detector from simulated gas and real ground;
- measure the gap between the training world and the real one;
- compare two detectors without fooling yourself.

**Symbols.** $\mathbf{y}'$ is the spectrum of a pixel after gas was put into it, $(D_b,)$. $\mathbf{X}$ is an image tile, $(N_y, N_x, D_b)$, $\mathbf{m}$ is its true mask, $(N_y, N_x)$, with zeros and ones, and $f_{\boldsymbol{\theta}}$ is the network. $\hat{\mathbf{m}} = f_{\boldsymbol{\theta}}(\mathbf{X})$ is its probability for each pixel, $(N_y, N_x)$. $p_\text{sim}$ and $p_\text{real}$ are the simulated and the real tiles, and $w$ is the share of simulated ones.

**Key equations**

- Putting a plume in: $\mathbf{y}' = \mathbf{y} \odot \frac{\langle e^{- A k (X_0 + \Delta X)} \rangle}{\langle e^{- A k X_0} \rangle}$, band by band
- What is learned: $\min_{\boldsymbol{\theta}} w \mathbb{E}_{p_\text{sim}} [\mathcal{L}(f_{\boldsymbol{\theta}}(\mathbf{X}), \mathbf{m})] + (1 - w) \mathbb{E}_{p_\text{real}} [\mathcal{L}(f_{\boldsymbol{\theta}}(\mathbf{X}), \mathbf{m})]$
- A loss for rare pixels: $\mathcal{L} = 1 - \frac{2 \sum \hat{\mathbf{m}} \mathbf{m}}{\sum \hat{\mathbf{m}} + \sum \mathbf{m}}$ plus a cross-entropy
- A fair comparison: the share of plumes found as a function of $Q$, at one fixed number of false alarms per 1,000 km²

**Under the hood.** `inject_plume` in `radtrax.slab` puts gas into any scene. geonnax has the `UNet`. The notebooks write the training loop and the tiles out themselves; pipekit-train and geotoolz-patcher have both for larger jobs.

**Derivations.** The worked plan for such a detector is in [the methane campaign](https://jejjohnson.github.io/geoknowledge/campaign-methane-training/) on geoknowledge.

**Where it breaks.** Train a small network on plumes over plain noise. On new tiles of the same kind it raises false alarms in 5% of the empty ones. Give it tiles with soft patches and an occasional road, and it raises them in 64%. It never learned what a road is, because nobody showed it one without gas.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | Implant a plume, and see if you find it | verb | `radtrax.slab.inject_plume` (primitive) | desert scene | injection, recovery curves, real backgrounds | [written](#ftm-implant) |
| 16.2 ★ | Train a U-Net on simulated plumes in real scenes | verb | `geonnax.UNet` (model) | desert scene | simulated gas, real ground, a probability for each pixel | [written](#ftm-unet) |
| 16.3 | Simulated or real labels: mixing and domain shift | noun | — | city scene | domain gap, label noise, mixtures | [written](#ftm-labels) |
| 16.4 | Matched filter or network? Score them fairly | verb | — | city scene | same false alarms, hard cases, plumes by size | [written](#ftm-fair) |

(ftm-part-5)=
## Part V · Draw the plume, then doubt it

*Which pixels are the plume, and is it really gas?*

**What it is.** A detector gives a map of scores, and everything after this part needs objects: a plume with an edge, a source and a mass. Drawing those objects is a subject of its own, from one threshold to a posterior over masks. Every object you draw is also a claim, and most claims on a matched-filter map are wrong. So the second chapter of this part tests each claim with its spectrum, its shape and the wind, before anybody acts on it.

**The essence.** A map is not a plume until you draw it, and a plume is not gas until you test it.

**Objectives.** By the end of the part you can:

- turn any score map into plumes, with classical, learned or Bayesian methods;
- say how sure you are of each pixel of a mask;
- test a candidate against its own scene and give it a p-value;
- choose a decision rule and say how many real plumes it throws away.

(ftm-ch17)=
### 17 · Plume segmentation

**Level 2 · verb.** Draw the plume.

**ELI5.** You spill coffee on a tablecloth that already has a pattern, and you want to cut out exactly the stain. Squint first, so that the pattern blurs. Then choose how dark is dark enough, and keep the pieces that are big enough to be a stain. A cleverer helper has seen a thousand stained tablecloths, and a careful one tells you, for every thread, how sure they are that it is stained.

**What it is.** The first five notebooks are the classical toolbox, and most published plume masks still come out of it. They smooth the map, cut it at one threshold or at two, join the pixels that touch into pieces, and clean the pieces with morphology. The next three bring in more of what we know about plumes. Watershed splits plumes that touch, level sets grow an edge that stays smooth, and a cone drawn downwind of a known source tells the mask where to look. The next three are learned. They turn a U-Net's probabilities into masks, train a network that gives one mask for each plume, and score masks against the truth by overlap and by size. The last three are Bayesian, and give a mask with an error bar. A Markov random field says that neighbours tend to agree: its graph cut gives the best mask, and its samples give many. An ensemble of networks gives a probability for each pixel, and a latent Gaussian field gives the chance that a whole region lies above a level. Chapter 19 carries the spread of these masks into the mass.

**The essence.** A mask is a decision about every pixel, and the decision should know how sure it is.

**Objectives.** By the end of the chapter you can:

- smooth, threshold and clean a score map, and say what each step does to a weak plume;
- separate plumes that touch, and use the wind and the source as a prior;
- turn a network's probabilities into plumes and score them against the truth;
- give each pixel a probability of being plume, and pass it on to the mass.

**Symbols.** $\mathbf{s}$ is the score map, $(N_y, N_x)$, with one value $s_i$ for each pixel $i$, and $G_\sigma$ is a Gaussian blur of width $\sigma$. $\mathbf{m}$ is the true mask and $\hat{\mathbf{m}}$ a drawn one, with $m_i \in \{0, 1\}$. $\tau$ is a threshold and $\tau_\text{lo} < \tau_\text{hi}$ are the two of hysteresis. $\omega_0$ and $\omega_1$ are the shares of pixels below and above $\tau$, and $\mu_0$ and $\mu_1$ their mean scores. $i \sim j$ says that pixels $i$ and $j$ are neighbours, and $\beta$ is the reward when neighbours agree. $\hat{\mathbf{m}}^{(k)}$ is the mask of the $k$-th of $K$ networks. $\mathbf{z}$ is a latent field on the pixels, $u$ a level, and $\mathcal{R}$ a region.

**Key equations**

- Smooth, then cut: $\hat{m}_i = \mathbf{1}[(G_\sigma * \mathbf{s})_i > \tau]$
- Otsu's threshold: $\tau^\star = \arg\max_\tau \omega_0(\tau) \omega_1(\tau) (\mu_1(\tau) - \mu_0(\tau))^2$
- Hysteresis: keep the pixels above $\tau_\text{lo}$ that are connected to a pixel above $\tau_\text{hi}$
- Overlap with the truth: $\text{IoU} = \frac{|\mathbf{m} \cap \hat{\mathbf{m}}|}{|\mathbf{m} \cup \hat{\mathbf{m}}|}$
- A Markov random field: $p(\hat{\mathbf{m}} \mid \mathbf{s}) \propto \prod_i p(s_i \mid \hat{m}_i) \exp(\beta \sum_{i \sim j} \mathbf{1}[\hat{m}_i = \hat{m}_j])$
- An ensemble: $P(m_i = 1 \mid \mathbf{s}) \approx \frac{1}{K} \sum_{k=1}^{K} \hat{m}^{(k)}_i$
- An excursion set: $P(z_i > u \text{ for every } i \in \mathcal{R} \mid \mathbf{s})$

**Under the hood.** `PlumeMask` in `plumax.geo` cuts a map at a fixed, percentile or Otsu threshold and keeps the connected pieces above an area. `PlumeContours` and `PlumeFootprint` draw their outlines, and `WindAdvectionCone` makes the cone. In geotoolz, `geoops.segment` has `threshold_mask`, `otsu_threshold`, `merge_nearby_instances` and `mask_nms`, and wraps `Watershed`, `ChanVese` level sets, `RandomWalker` and three kinds of superpixels as operators. `geoops.mask` has `DilateMask`, `ErodeMask`, `remove_small_objects` and `remove_small_holes`, `geoops.restore` has `GaussianDenoise`, `MedianDenoise` and `BilateralDenoise`, and `geoops.measure` has `label_components` and `skeleton_length`. xrops has `gaussian_smooth` and, in `xrops.metrics`, `mask_iou_matrix` and `match_instances`. Hysteresis and total variation come from scikit-image. geonnax has the `UNet` and BatchEnsemble layers, and pyrox fits ensembles. A network with one mask per plume, Markov random fields on masks and excursion sets aren't in the libraries yet. Their notebooks bring their own code, and they're in [the list at the end](#ftm-build-list).

**Derivations.** No page of this site derives them yet. `PlumeMask` follows the conventions of Frankenberg et al. (2016) and Varon et al. (2018), as its docstring says, and Otsu's threshold is from Otsu (1979).

**Where it breaks.** Put a plume into noise of width one on a map of 200 by 200 pixels, so that the plume covers 0.6% of it. Otsu puts the threshold at 0.01 noise widths, the middle of the noise, and marks half of the background as plume, in 256 pieces. Make the plume cover 13% of the map and the threshold climbs to 0.88 noise widths. Otsu looks for two groups of pixels of similar weight, and a plume is almost never one of them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 ★ | Smooth first: Gaussian, median and total variation | verb | — | desert scene | noise, edges kept or lost, how much to blur | [written](#ftm-smooth) |
| 17.2 ★ | One threshold: fixed, percentile, Otsu | adverb | `PlumeMask` (strategy) | desert scene | histograms, false alarms, small plumes | [written](#ftm-one-threshold) |
| 17.3 | Two thresholds: hysteresis and growing regions | adverb | — | compressor station | seeds, faint tails, regions that leak | [written](#ftm-two-thresholds) |
| 17.4 ★ | Connected components: area, merging and suppression | verb | `PlumeMask` (strategy) | compressor station | 4 or 8 neighbours, a smallest area, overlapping pieces | [written](#ftm-pieces) |
| 17.5 | Morphology: open, close, fill holes, skeleton | verb | — | pipeline blowout | structuring elements, gaps, the centreline | [written](#ftm-morphology) |
| 17.6 | Watershed: plumes that touch | adverb | `geoops.segment.Watershed` (strategy) | gas field | markers, basins, two plumes in one mask | [written](#ftm-touching) |
| 17.7 | Level sets and active contours | adverb | `geoops.segment.ChanVese` (strategy) | compressor station | a smooth edge, Chan–Vese, a moving front | [written](#ftm-level-sets) |
| 17.8 | A wind cone and a source as priors | noun | `WindAdvectionCone` (structure) | compressor station | a downwind sector, the origin, masks that start at a source | [written](#ftm-wind-cone) |
| 17.9 ★ | From a U-Net's probabilities to masks | adverb | — | desert scene | calibration, a threshold from false alarms, pieces | [written](#ftm-network-masks) |
| 17.10 | One mask for each plume: instance segmentation | noun | — | gas field | boxes and masks, plumes that overlap, shape gates | [written](#ftm-one-each) |
| 17.11 | Score masks: overlap, matching and size | verb | — | city scene | IoU, matched plumes, scores by size of plume | [written](#ftm-score-masks) |
| 17.12 | Markov random fields: graph cut and Gibbs sampling | adverb | — | compressor station | neighbours that agree, the best mask, samples of masks | [written](#ftm-neighbours) |
| 17.13 ★ | Ensembles: a probability for each pixel | noun phrase | — | desert scene | members, their spread, a calibrated probability | [written](#ftm-ensemble) |
| 17.14 | A latent Gaussian field and its excursion set | noun phrase | — | compressor station | a field under the map, a level, a region above it | [written](#ftm-excursion) |

(ftm-ch18)=
### 18 · Plume vetting

**Level 2 · verb.** Doubt the plume, and test it.

**ELI5.** A cloud that looks like a rabbit is not a rabbit. If you look at enough clouds you will find a rabbit every day. So before you shout, ask three questions: does it also hop, does it run the way rabbits run, and how many rabbits do you see on days when there are none?

**What it is.** The first notebook is a gallery of what fools a matched filter: carbonate and clay soils, roofs, dark water, shadows and flares. The next three are the spectral test. They choose seeds inside the candidate and a pool of similar ground outside it, and divide one by the other into a ratio spectrum. Then they ask whether that ratio has methane's shape, and not only its size. To learn how often nothing looks like something, they draw copies of the candidate's shape across the same scene, away from every candidate, and score them the same way. The next three test the shape and the place: is it long and thin like a plume, does it start at a point and lie along the wind, and does a connected piece of it survive a high threshold. The eighth learns from such features at once, with a classifier trained on labelled candidates. The ninth asks how to decide, with a fixed cut, a p-value or a likelihood ratio, and what the noise of the fit does to each. The last vets every candidate of a scene in one operator, and returns a table of scores.

**The essence.** A score says how large it is, and only the empty scenes say how rare it is.

**Objectives.** By the end of the chapter you can:

- name the surfaces that fool a matched filter, and say why;
- test a candidate by the shape of its absorption, and give it a p-value from its own scene;
- test the shape of a candidate and its place in the wind;
- choose a decision rule and say how many real plumes it throws away.

**Symbols.** $\mathcal{I}$ are the seeds of a candidate and $\mathcal{O}$ its background pool, two sets of pixels paired one to one. $\mathbf{r}$ is their ratio spectrum, $(D_b,)$, $\mathbf{p}$ is a smooth curve that absorbs what the ground does, and $D_\text{norm}$ is the misfit of the shape test, 0 for a perfect fit and about 1 for none. $s$ is the score of the candidate, and $s_1, \dots, s_{N_0}$ are the scores of $N_0$ copies of its shape where there is no gas. $\ell_\text{skel}$ is the length of a mask's skeleton, $\ell_\text{maj}$ its major axis, and $|\hat{\mathbf{m}}| / \ell_\text{skel}$ its width.

**Key equations**

- The ratio: $\mathbf{r} = \langle \mathbf{y}_i \rangle_{i \in \mathcal{I}} \oslash \langle \mathbf{y}_j \rangle_{j \in \mathcal{O}}$, over pairs matched on the bands that methane leaves alone
- The shape test: $\mathbf{r} \approx \mathbf{p} \odot e^{- A \mathbf{k} \Delta X}$, with the $\Delta X$ that fits best
- A p-value from the scene: $\hat{p} = \frac{1}{N_0} \#\{ s_j \le s \}$, where a lower $D_\text{norm}$ is better
- A plume's shape: keep a candidate when $\ell_\text{skel} / \ell_\text{maj}$ and $|\hat{\mathbf{m}}| / \ell_\text{skel}$ lie between two bounds
- The decision: $D_\text{norm} < 0.3$, or $\hat{p}$ below a level, or a likelihood ratio between the fits with and without the gas

**Under the hood.** `select_seeds`, `background_pool`, `vet_candidate`, `null_masks` and `null_pvalue` in `plumax.vetting` do the spectral test with radtrax's `pair_pixels`, `ratio_spectrum` and `fit_transmittance`, and `PlumeVetting` in `plumax.geo` runs it over a scene. `PlumeShapeFilter` is the shape gate and `WindAdvectionCone` the wind, and `PlumeColumnStats` and `PlumeQNDFeatures` make the classifier's features. The connected-area score ([plumax#496](https://github.com/jejjohnson/plumax/issues/496)), the decision rule ([plumax#158](https://github.com/jejjohnson/plumax/issues/158)) and a noise model for the fit ([plumax#161](https://github.com/jejjohnson/plumax/issues/161)) are open.

**Derivations.** plumax: [vetting](../theory/plume_vetting.md). radtrax: [the absorption test](https://jejjohnson.github.io/radtrax/absorption-test/).

**Where it breaks.** Take the scene of the vetting notebook and its plume, and make the gas weaker while the candidate keeps its pixels. At 1,035 ppm·m on average $D_\text{norm}$ is 0.14, and at 518 ppm·m it is 0.17. At 259 ppm·m it is 0.37, so EMIT's fixed cut of 0.3 throws the plume away, while none of 60 copies of its shape on the same scene scores as well. At 124 ppm·m both tests lose it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 ★ | What fools a filter: carbonates, roofs, water, shadows, flares | noun | — | city scene | surfaces that look like methane, heat, dark pixels | [written](#ftm-fools) |
| 18.2 ★ | From a candidate to seeds and a background pool | noun | `select_seeds` (primitive) | coal-mine vent | the top pixels, growth, similar ground outside | [written](#ftm-seeds) |
| 18.3 ★ | The absorption-shape test: pairs, a ratio and its misfit | verb | `vet_candidate` (algorithm) | coal-mine vent | pixel pairs, a ratio spectrum, shape against size | [written](#ftm-ratio) |
| 18.4 ★ | The scene null: copies of the shape, and an honest p-value | verb | `null_pvalue` (primitive) | coal-mine vent | copies turned and moved, scores where there is no gas | [written](#ftm-null) |
| 18.5 | Is it shaped like a plume? Length, width and skeleton | adjective | `PlumeShapeFilter` (strategy) | gas field | fibre length, major axis, compact impostors | [written](#ftm-shape) |
| 18.6 | Does it follow the wind? A cone and an origin | adjective | `WindAdvectionCone` (structure) | compressor station | a downwind sector, the source at the tip, the direction | [written](#ftm-wind) |
| 18.7 | The connected-area score | noun | — | desert scene | the highest threshold that keeps an area, scenes ranked by extent | [written](#ftm-area) |
| 18.8 | A false-plume classifier: features and a random forest | adverb | `PlumeQNDFeatures` (structure) | city scene | contrast, z-score, quantile features, labels | [written](#ftm-forest) |
| 18.9 | The decision: a cut, a p-value or a likelihood ratio | verb | — | coal-mine vent | thresholds that depend on the sensor, the fit's noise | [written](#ftm-decide) |
| 18.10 ★ | Vet a whole scene with one operator | verb | `PlumeVetting` (strategy) | desert scene | every candidate, its null, a table of scores | [written](#ftm-whole) |

(ftm-part-6)=
## Part VI · How much?

*How many kilograms an hour?*

**What it is.** A map of gas is a mass, and what people want to know is a rate. The wind turns one into the other. This part has three ways to do it: add up the mass, fit a plume to the picture, or skip the map and go from light to rate in one step.

**The essence.** The picture gives the mass, the wind gives the clock, and the clock is the weak part.

**Objectives.** By the end of the part you can:

- estimate a rate from one picture in several ways, and say why they differ;
- give it an error bar that includes the wind;
- use two satellites without trusting them twice.

(ftm-ch19)=
### 19 · Mass balance

**Level 2 · verb.** Turn the mass in the picture into a rate.

**ELI5.** You want to know how many people an hour enter a long corridor, and you have one photo of it. Count the people in the photo, and divide by the time it takes to walk through. Or draw a line on the floor, and count how many cross it. Both work, as long as you know how fast people walk, and where the corridor ends.

**What it is.** The first notebook takes the masks of chapter 17 and shows how the threshold decides the mass. The second adds up the mass and divides by a time. The third puts lines across the plume and works out the flux through each. The fourth is about the wind that belongs in both formulas, which is neither the wind at 10 m nor the wind at the plume, and it puts every error into one budget. The last one is for plumes that run out of the picture, fall to pieces or cross each other.

**The essence.** Length and wind come as a pair, and you can't change one of them alone.

**Objectives.** By the end of the chapter you can:

- mask a plume and say how much gas the mask lost;
- compute a rate from mass and from flux;
- calibrate an effective wind on simulated plumes;
- write an error budget and say which term leads.

**Symbols.** $\mathcal{M}$ is the mask, a set of pixels, and $a$ is the area of a pixel, in m². $M$ is the integrated mass enhancement (IME), in kg, and $\ell$ is the length that goes with it, in m. $U_\text{eff}$ is the effective wind, in m s⁻¹, and $U_{10}$ is the wind at 10 m.

**Key equations**

- Mass: $M = a \sum_{i \in \mathcal{M}} \Delta X_i$
- Rate from mass: $Q = \frac{U_\text{eff} M}{\ell}$, with one definition of $\ell$, often $\sqrt{a \vert \mathcal{M} \vert}$
- Rate from a line: $Q = U \int \Delta X(x, y) \mathrm{d}y$, averaged over many distances $x$
- The wind that fits: $U_\text{eff} = \alpha_1 U_{10} + \alpha_0$, or a logarithm, fitted to simulated plumes
- The budget, for independent errors: $\left( \frac{\sigma_Q}{Q} \right)^2 \approx \left( \frac{\sigma_U}{U} \right)^2 + \left( \frac{\sigma_M}{M} \right)^2 + \left( \frac{\sigma_\ell}{\ell} \right)^2$

**Under the hood.** `PlumeMask`, `IMEEstimate`, `CrossSectionalFlux`, `TransectProfiles` and `EffectiveWindSpeed` in `plumax.geo`.

**Derivations.** plumax: [the core equations](../theory/equations.md).

**Where it breaks.** Simulate a plume of 1,000 kg/h, 6 km long, in a wind of 3 m s⁻¹. The mask holds 98% of the gas. Use the length of the plume along the wind, and the rate comes out at 990 kg/h. Use the square root of its area, which is the usual choice, with the same wind, and it comes out at 2,300. That length is fine too, but only with the wind that was calibrated for it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 ★ | What the mask costs: thresholds and lost mass | noun | `PlumeMask` (strategy) | compressor station | threshold, connected pixels, what the mask leaves out | [written](#ftm-mask-cost) |
| 19.2 ★ | Integrated mass enhancement (IME) | adverb | `IMEEstimate` (strategy) | compressor station | mass, length, residence time | [written](#ftm-mass-enhancement) |
| 19.3 ★ | Cross-sectional flux | adverb | `CrossSectionalFlux` (strategy) | compressor station | mass through a line, many lines, scatter | [written](#ftm-flux-lines) |
| 19.4 ★ | Effective wind, and the full error budget | noun | `EffectiveWindSpeed` (strategy) | compressor station | wind and length that belong together, calibration, sources of error | [written](#ftm-effective-wind) |
| 19.5 | Plumes cut by the image, in pieces, overlapping | adjective | — | pipeline blowout | fetch, fragments, two plumes in one mask | [written](#ftm-broken-plumes) |

(ftm-ch20)=
### 20 · Fit the image

**Level 2 · verb.** Fit a plume model to the picture.

**ELI5.** You find footprints on a beach. You could measure them one by one. Or you could imagine a person with a certain height and weight, draw the footprints they would leave, and change the person until your drawing matches the beach. The second way uses everything, even the places with no footprints. But a heavy child and a light adult can leave the same marks.

**What it is.** The first notebook takes the plume or the puffs of part II and moves their parameters until the picture fits. The second shows the great weakness of every picture: a strong leak in a strong wind looks like a weak leak in a weak one. The third samples all the answers that fit, with noise that has long tails, so that one odd pixel can't pull the result. The fourth lets the number of sources be unknown. The last trains a network that gives the same posterior in one pass, and checks that it isn't more confident than the sampler.

**The essence.** A picture fixes the ratio of the rate to the wind, and nothing in it fixes the rate.

**Objectives.** By the end of the chapter you can:

- fit a plume to a picture and start it from a sensible place;
- say which parameters the picture can separate;
- sample a posterior and test it;
- find out whether there are one or two leaks.

**Symbols.** $\mathbf{y}$ is the picture as one long vector, $(D_y,)$, with one entry per pixel. $\mathbf{h}(\boldsymbol{\theta})$ is the picture that the plume model predicts, $(D_y,)$, and $\boldsymbol{\theta}$ holds the rate, the wind, the direction, the place and the width. $z_j$ is a switch, 0 or 1, that says whether source $j$ exists. $q_{\boldsymbol{\phi}}$ is the network that gives the posterior, with weights $\boldsymbol{\phi}$.

**Key equations**

- The fit: $\mathbf{y} \sim \mathcal{N}(\mathbf{h}(\boldsymbol{\theta}), \mathbf{R})$, or a Student-t in its place
- What can't be told apart: $\mathbf{h}(c Q, c U) = \mathbf{h}(Q, U)$ for any $c$, as long as the width doesn't depend on the wind
- All the answers: $p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$
- An unknown number of leaks: $\mathbf{h} = \sum_j z_j Q_j \mathbf{h}_j$
- Answers in one pass: $\max_{\boldsymbol{\phi}} \mathbb{E} [\ln q_{\boldsymbol{\phi}}(\boldsymbol{\theta} \mid \mathbf{y})]$ over simulated pairs

**Under the hood.** `infer_emission_rate` and `infer_multi_source` in `plumax.gauss_plume` run NUTS, with `GaussianNoise`, `HeteroscedasticNoise` or `StudentTNoise`. `solve_coupled_multistart` in `plumax.coupled` finds the best fit from many starts, and `fit_diagnostics` says what the data decided.

**Derivations.** plumax: [the image fit](../design/01_tier1_image_fit.md).

**Where it breaks.** Give the fit a perfect picture with no noise at all, and a wind that is known to 30%. For a leak of 1,000 kg/h, nine answers in ten lie between 610 and 1,640. More pixels won't help, and neither will a better camera.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 ★ | A plume or puff that predicts the picture | verb | `infer_emission_rate` (algorithm) | compressor station | image as data, likelihood, start points | [written](#ftm-fit-plume) |
| 20.2 ★ | Rate and wind trade off: what can't be told apart | adjective | `fit_diagnostics` (primitive) | compressor station | ratio of rate to wind, priors that decide | [written](#ftm-rate-or-wind) |
| 20.3 | Sample it: rate, source, wind and error model | adverb | `infer_emission_rate` (algorithm) | pipeline blowout | NUTS, heavy-tailed noise, posterior checks | [written](#ftm-posterior) |
| 20.4 | Two leaks in one plume | noun | `infer_multi_source` (algorithm) | gas field | how many sources, switches, shared wind | [written](#ftm-two-leaks) |
| 20.5 | Amortised: a posterior in milliseconds | adverb | — | compressor station | train once, many images, checks on calibration | [written](#ftm-amortised) |

(ftm-ch21)=
### 21 · From radiance to rate, in one model

**Level 2 · adverb.** In one model, straight from the radiance.

**ELI5.** In the game of whispers, each child passes the message on, and each one changes it a little. In the end you can't tell who made the mistake. It is better to ask the last child and the first child at the same time.

**What it is.** Until now the light gave a map, and the map gave a rate. The first notebook ties the two ends together: a plume goes into the light model, and the rate is changed until the light fits. The map in the middle is no longer needed, and neither are its errors. The second lets the leak change with time and runs the grid model of chapter 6 backwards. The third uses two satellites that look at the same leak and that are both a little wrong. The last does all of this without a gradient, for models that don't have one.

**The essence.** Fit what was measured, not what somebody made from it.

**Objectives.** By the end of the chapter you can:

- go from radiance to a rate in one inference;
- recover a leak that changes in time;
- join two satellites and admit that each of them has an offset.

**Symbols.** $\mathbf{F}$ is the light model and $\mathbf{h}$ the plume model, so that $\mathbf{F}(\mathbf{h}(\boldsymbol{\theta}))$ is the predicted light, $(D_y,)$. $\mathbf{q}$ holds the rate in every hour, $(D_q,)$, with a prior mean $\mathbf{q}_a$ and covariance $\mathbf{B}$. $b_s$ is the offset of satellite $s$ and $\sigma_b$ is how large such offsets usually are.

**Key equations**

- One model: $\mathbf{y} = \mathbf{F}(\mathbf{h}(\boldsymbol{\theta})) + \boldsymbol{\varepsilon}$
- A window of time: $\mathcal{J}(\mathbf{q}) = \frac{1}{2} \sum_k \Vert \mathbf{y}_k - \mathbf{H}_k \mathbf{q} \Vert^2_{\mathbf{R}^{-1}} + \frac{1}{2} \Vert \mathbf{q} - \mathbf{q}_a \Vert^2_{\mathbf{B}^{-1}}$
- Two satellites: $\mathbf{y}_s = \mathbf{H}_s \mathbf{q} + b_s + \boldsymbol{\varepsilon}_s$ with $b_s \sim \mathcal{N}(0, \sigma_b^2)$

**Under the hood.** `plumax.coupled` joins a `PlumeSource` to a `LayeredRadianceOperator`, and `solve_coupled` fits them. `solve_4dvar` in `plumax.les_fvm` does the window, and `fuse_observations` the satellites. The methods for a window and for ensembles are taught in [the data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/).

**Derivations.** plumax: [the coupled tier](../design/05_tier4_coupled.md) and [the grid tier](../design/03_tier3_eulerian.md).

**Where it breaks.** Two satellites agree, so the error bar should be small. Give each of them a hidden offset of 10%, as calibrations often have, and a noise of 3%. Average them as if only the noise were there, and the 95% interval holds the truth 43% of the time.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 ★ | The plume inside the light model | adverb | `solve_coupled` (algorithm) | desert scene | no separate retrieval, radiance residuals | [written](#ftm-one-fit) |
| 21.2 | A leak that changes: 4D-Var on the grid model | noun | `solve_4dvar` (algorithm) | gas well | adjoint, window, background gas | [written](#ftm-changing-leak) |
| 21.3 | Two satellites, one rate | noun | `fuse_observations` (primitive) | compressor station | offsets, quality flags, shared error | [written](#ftm-two-satellites) |
| 21.4 | No gradient? Ensemble inversion | adverb | — | compressor station | ensembles in place of slopes, spread | [written](#ftm-no-slopes) |

(ftm-part-7)=
## Part VII · What is on the ground?

*What could be leaking here?*

**What it is.** A plume in an empty field is a riddle, and a plume next to a compressor is a phone call. To go from one to the other you need a map of the equipment: wells, tanks, flares, mine shafts, landfills and barns. Public maps have many of them, and miss many more. This part trains a model that finds them in ordinary satellite images, and turns its answers into a map that the next parts can lean on. It is also the most fun you can have with a detector, because you can check its work by looking.

**The essence.** The gas says that something leaks, and the ground says what it could be.

**Objectives.** By the end of the part you can:

- train a model that finds oil, gas, waste and farm sites from above;
- say how well it works in a country it has never seen;
- turn thousands of detections into one clean map with known gaps.

(ftm-ch22)=
### 22 · Find the infrastructure

**Level 2 · noun.** The infrastructure on the ground.

**ELI5.** Look down from an aeroplane and play a game: who can spot a swimming pool? After ten pools you are very quick. Now fly to another country, where the pools are round or covered or painted green. You are suddenly not so quick any more. A computer plays the same game with oil tanks, and has the same problem.

**What it is.** The first notebook is a field guide: what each kind of site looks like from above, how large it is in pixels, and how it usually leaks. The second gets labels from public maps, where points are shifted by fifty metres, sites have closed, and many are simply not there. The third asks the easy question, what is in this tile, and the fourth the harder one, where exactly. The fifth draws outlines, so that tanks can be counted. The sixth goes beyond colour: metal shines in radar, flares glow at night, and compressors are warm. The last one moves to a new region and shows why tiles next to each other must never be split between training and testing.

**The essence.** The model is as good as its labels, and its score is as honest as its split.

**Objectives.** By the end of the chapter you can:

- build a training set from an imperfect map;
- train a classifier, a locator and a segmenter for small objects;
- add radar, heat and night lights to the colours;
- report a score that holds in a new region.

**Symbols.** $\mathbf{X}$ is an image tile, $(N_y, N_x, D_b)$, and $\ell_i \in \{0, \dots, D_c\}$ is the kind of site in tile $i$, with 0 for none of the $D_c$ kinds. $\mathbf{M}$ is a heatmap of centres, $(N_y, N_x, D_c)$, and $\mathbf{p}_j$ is the place of site $j$, $(2,)$. $w_c$ is the weight of a kind, and $\pi$ is the share of sites that the public map has.

**Key equations**

- What is here: $p(\ell = c \mid \mathbf{X}) = \text{softmax}(f_{\boldsymbol{\theta}}(\mathbf{X}))_c$
- Rare kinds count more: $\mathcal{L} = - \sum_i w_{\ell_i} \ln p(\ell_i \mid \mathbf{X}_i)$, with $w_c$ larger for the rare ones
- Where it is: $M_c(\mathbf{x}) = \max_j e^{- \Vert \mathbf{x} - \mathbf{p}_j \Vert^2 / (2 s^2)}$, a small hill of width $s$ on every site
- Holes in the map: an empty tile holds a missing site with a chance of about $\frac{(1 - \pi) p(\ell > 0)}{1 - \pi p(\ell > 0)}$
- An honest split: whole regions go to training or to testing, never single tiles

**Under the hood.** geotoolz finds, reads and cuts the images, geonnax has the `UNet`, and pipekit-train fits it. The heatmap can be written with those three today. Boxes need a detection head that geonnax doesn't have yet.

**Derivations.** Two good places to start are [METER-ML](https://arxiv.org/abs/2207.11166), a labelled set of images of methane sources, and [a study of well pads and tanks](https://www.nature.com/articles/s41467-024-50334-9) in two American basins.

**Where it breaks.** Make thirty regions, each with its own look and its own share of sites, and train on them. Split the tiles at random and the model is right 81% of the time. Hold out whole regions and it drops to 62%, when always guessing the commoner answer gives 60%. It had learned the regions, not the sites.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 22.1 ★ | Wells, tanks, flares, mines, landfills, farms from above | noun | — | gas field | what each one looks like, and how it leaks | [written](#ftm-from-above) |
| 22.2 ★ | Labels from open maps: shifted, missing, out of date | noun | — | gas field | registers, offsets, absent labels | [written](#ftm-open-maps) |
| 22.3 ★ | What is in this tile? A classifier | verb | — | gas field | image tiles, rare classes, bands beyond colour | [written](#ftm-tile) |
| 22.4 ★ | Where exactly? Centres and boxes | verb | — | gas field | heatmaps, boxes, small objects | [written](#ftm-where) |
| 22.5 | Outlines: segment the pad, count the tanks | verb | `geonnax.UNet` (model) | gas field | masks, shapes, counts | [written](#ftm-count-tanks) |
| 22.6 | Beyond colour: radar, heat and night lights | noun | — | flare | metal in radar, hot spots, lights in the desert | [written](#ftm-beyond-colour) |
| 22.7 | A new country: transfer, and an honest split by region | adjective | — | gas field | leakage between tiles, new regions, few labels | [written](#ftm-new-country) |

(ftm-ch23)=
### 23 · From detections to a map

**Level 2 · noun.** The map of sites, and what it is missing.

**ELI5.** Five friends count the trees in a park, each on their own. Some trees are counted five times, some never, and one friend counted a lamp post. To get one good list you have to decide when two sightings are the same tree, cross out the lamp post, and guess how many trees nobody saw.

**What it is.** A detector gives thousands of scored boxes, and what the next part needs is a list of places. The first notebook merges what belongs together, across dates, satellites and public maps, and gives every site one row and one name. The second asks how complete the list is, which can be worked out by comparing two lists that were made separately. The third compares two years and finds new pads and cleared ones.

**The essence.** A map is useful when it also says what it might be missing.

**Objectives.** By the end of the chapter you can:

- merge detections and public records into one list;
- calibrate a score, so that 0.8 means eight in ten;
- estimate how many sites nobody has found;
- keep the map up to date.

**Symbols.** $n_1$ and $n_2$ are the lengths of two lists made separately, $n_{12}$ is the number of sites on both, and $N_s$ is the true number of sites. $\pi_0$ is the share of tiles that hold a site. $d_0$ is the distance below which two detections are the same site, in m.

**Key equations**

- Same site: $\Vert \mathbf{p}_i - \mathbf{p}_j \Vert < d_0$ and the same kind
- How many are real: $\text{precision} = \frac{\pi_0 \text{TPR}}{\pi_0 \text{TPR} + (1 - \pi_0) \text{FPR}}$, with the share of sites found (TPR) and the share of empty tiles that raise an alarm (FPR)
- How many are missing: $\hat{N}_s = \frac{n_1 n_2}{n_{12}}$, if the two lists miss sites independently

**Under the hood.** geotoolz-catalog joins the lists in space and time, and pipekit-evaluate scores and calibrates them.

**Derivations.** The idea of two lists is old: it is how people count fish in a lake, and it is known as the Lincoln–Petersen estimate.

**Where it breaks.** Take a detector that finds 95% of the sites and is wrong on only 2% of the empty tiles. Run it over a million tiles, of which one in a thousand holds a site. It returns 21,000 detections, and 950 of them are real.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 23.1 ★ | One site seen many times: merge, match, deduplicate | verb | — | gas field | radius, names, one row per site | [written](#ftm-one-site) |
| 23.2 ★ | How complete is it? Missed sites, calibrated scores | adjective | — | gas field | base rates, precision, recall, capture twice | [written](#ftm-how-complete) |
| 23.3 | New since last year: changes on the ground | noun | — | gas field | change between dates, new pads, abandoned ones | [written](#ftm-since-last-year) |

(ftm-part-8)=
## Part VIII · Who did it?

*Where did it come from?*

**What it is.** Now there is a plume, a wind and a map of the equipment. This part puts the three together. It is one chapter, because it is one idea: run the air backwards and see which sites it passed.

**The essence.** The nearest site is a guess, and the upwind site is evidence.

**Objectives.** By the end of the part you can:

- compute where a measurement could have come from;
- give every site a probability, and one to nobody;
- estimate rates for many sites at once.

(ftm-ch24)=
### 24 · Attribution

**Level 2 · verb.** Attribute the gas to a site.

**ELI5.** You smell toast in a house with ten kitchens. The nearest kitchen is the first one you think of. But if you feel where the draught comes from, you can follow it back and knock on the right door. And if there is no kitchen in that direction, maybe your plan of the house is wrong.

**What it is.** The first notebook releases particles at the satellite's pixel and runs time backwards, which gives a footprint: a map of how much each patch of ground counts. The second turns footprints into an inversion that gives a rate for every site, and adds one more candidate called nobody. The third multiplies the footprint with the map of part VI, and the fourth uses the failures: a plume with no site upwind is the best hint that the map has a hole, so the detector is sent back to look there. The fifth keeps rates positive, the sixth repeats everything with many possible winds, and the last one trains a network to give the footprint at once.

**The essence.** Blame is a product: how well the wind points at a site, times how likely something leaks there.

**Objectives.** By the end of the chapter you can:

- compute and read a footprint;
- rank the sites behind a plume, with an honest chance that it is none of them;
- invert for many rates at once and keep them positive;
- include the error of the wind.

**Symbols.** $\mathbf{H}$ is the footprint, $(D_y, D_q)$, and $\mathbf{q}$ holds the rates, $(D_q,)$, with the prior $\mathbf{q}_a$ and covariance $\mathbf{B}$. $j = 0$ stands for nobody on the map, $\pi_j$ is how likely site $j$ was to leak before we looked, and $\mathbf{H}_j$ is its column of $\mathbf{H}$. $m$ counts $N_e$ winds.

**Key equations**

- A measurement and the ground: $\mathbf{y} = \mathbf{H} \mathbf{q} + \boldsymbol{\varepsilon}$, where entry $(i, j)$ of $\mathbf{H}$ grows with the time that particles from $i$ spent near the ground at $j$
- The rates: $\hat{\mathbf{q}} = \mathbf{q}_a + \mathbf{B} \mathbf{H}^\top (\mathbf{H} \mathbf{B} \mathbf{H}^\top + \mathbf{R})^{-1} (\mathbf{y} - \mathbf{H} \mathbf{q}_a)$
- Who it was: $P(j \mid \mathbf{y}) \propto \pi_j p(\mathbf{y} \mid j)$ for $j = 0, 1, \dots, D_q$
- Positive rates: $\ln \mathbf{q} \sim \mathcal{N}(\ln \mathbf{q}_a, \mathbf{B}_\text{log})$
- The error of the wind: $\mathbf{R}_\text{wind} = \text{cov}_m(\mathbf{H}^{(m)} \mathbf{q}_a)$

**Under the hood.** `compute_footprint` in `plumax.lagrangian` runs the particles backwards, `linear_gaussian_inversion` and `lognormal_inversion` solve for the rates, `ensemble_footprints` and `transport_covariance` handle the wind, and `FootprintEmulator` is the fast copy. `infer_masked_k_sources` in `plumax.coupled` switches sites on and off.

**Derivations.** plumax: [the particle tier](../design/02_tier2_lagrangian.md) and [source shapes](../design/source_geometry.md).

**Where it breaks.** Scatter 60 sites over ten by ten kilometres, and let the wind be wrong by 20 degrees. Blaming the nearest site is right 39% of the time, and following the wind 69%. Now leave the guilty site off the map, as happens for one site in five. In a quarter of those cases the method is more than 90% sure of somebody innocent.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 24.1 ★ | Run the air backwards: footprints | verb | `compute_footprint` (primitive) | gas field | backward particles, sensitivity to the ground | [written](#ftm-footprint) |
| 24.2 ★ | Which site? Linear inversion, or none of them | verb | `linear_gaussian_inversion` (primitive) | gas field | rates per site, an extra class for nobody | [written](#ftm-which) |
| 24.3 ★ | The site map as a prior: footprint × infrastructure | noun | `infer_masked_k_sources` (algorithm) | gas field | wind evidence times what is there | [written](#ftm-prior) |
| 24.4 | A plume with no site: send the detector back | verb | — | gas field | surprise as a signal, looking again | [written](#ftm-nobody) |
| 24.5 | Rates can't be negative: log-normal inversion | adjective | `lognormal_inversion` (primitive) | gas field | positive rates, skewed errors | [written](#ftm-positive) |
| 24.6 | The wrong wind: an ensemble of footprints | adjective | `ensemble_footprints` (primitive) | gas field | many winds, transport error as covariance | [written](#ftm-winds) |
| 24.7 | A footprint emulator | adverb | `FootprintEmulator` (model) | gas field | a network for the footprint, calibration | [written](#ftm-emulator) |

(ftm-part-9)=
## Part IX · What can we see?

*How likely were we to catch it?*

**What it is.** From here on the series is about numbers of leaks, and a count is worthless until you know what it could have missed. This short part is about one curve: the chance of seeing a leak, against its size. Everything in parts IX to XI divides by it.

**The essence.** Not seeing a leak is also a measurement.

**Objectives.** By the end of the part you can:

- fit a detection curve and say where it is uncertain;
- make it depend on the wind, the ground and the Sun;
- combine several satellites.

(ftm-ch25)=
### 25 · Probability of detection

**Level 2 · noun.** The chance that a satellite sees a leak.

**ELI5.** You are fishing with a net. Whales never get through and tiny fish always do, and for the ones in between it depends on the day. If you count your catch and say "there are only big fish in this sea", you have measured your net.

**What it is.** The first notebook draws the curve in its usual shapes and shows that they agree in the middle and differ in the tails, where it matters. The second lets the curve move: wind thins a plume, dark water hides it, and a low Sun lengthens the light path. The third fits the curve, from real releases with a meter and from implanted plumes, and the misses carry as much information as the hits. The fourth asks for the chance that at least one of several satellites saw it.

**The essence.** A satellite doesn't have a detection limit, it has a slope.

**Objectives.** By the end of the chapter you can:

- fit a detection curve with its misses;
- say how it changes with the wind and the surface;
- carry the uncertainty of the curve into everything after it;
- combine instruments without assuming that they fail together or alone.

**Symbols.** $Q_{50}$ is the size that is seen half of the time, in kg/h, and $\beta_1$ is the steepness of the curve. $\mathbf{c}$ holds $D_c$ conditions, such as the wind and the brightness of the ground, $(D_c,)$. $d_i$ is 1 if release $i$ was seen and 0 if not.

**Key equations**

- A curve in the logarithm of the size: $p_d(Q) = \frac{1}{1 + (Q / Q_{50})^{-\beta_1}}$
- What the plume shows is a ratio: $p_d(Q, U) = p_d(Q / U)$ to first order
- With conditions: $\text{logit} p_d = \beta_0 + \beta_1 \ln Q + \boldsymbol{\beta}^\top \mathbf{c}$
- Hits and misses: $\ln p(\mathbf{d}) = \sum_i \left( d_i \ln p_d(Q_i) + (1 - d_i) \ln (1 - p_d(Q_i)) \right)$
- At least one of several: $p_d = 1 - \prod_s (1 - p_{d, s})$, if they miss independently

**Under the hood.** `plumax.population.pod` has ten curves, from `LogisticPOD` to `FullVaryingCoefficientPOD`, and `pod_union` joins instruments that each have an `InstrumentPOD`.

**Derivations.** plumax: [the overpass records](../theory/population/04_overpass_records.md) and [the point-process tier](../design/06_tier5b_point_process.md).

**Where it breaks.** Fit a curve on releases made in calm weather, between 1 and 3 m s⁻¹. It says that 500 kg/h is seen 92% of the time, and it fits those releases well. In a wind of 8 m s⁻¹ the same leak is seen 21% of the time.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 25.1 ★ | Detection curves: logistic, log-logistic, probit | noun | `LogisticPOD` (model) | controlled release | half-point, slope, choice of link | [written](#ftm-detection-curve) |
| 25.2 ★ | Wind, surface, Sun and clouds as covariates | noun | `FullVaryingCoefficientPOD` (model) | controlled release | rate over wind, brightness, angle | [written](#ftm-conditions) |
| 25.3 | Fit it from releases and implanted plumes | verb | — | controlled release | misses are data, simulated against metered | [written](#ftm-metered) |
| 25.4 | Several satellites: seen by at least one | noun | `pod_union` (primitive) | compressor station | union, coverage, uncertain curves | [written](#ftm-at-least-one) |

(ftm-part-10)=
## Part X · How often?

*What did we not see?*

**What it is.** A satellite passes for a second, once every few days, and most leaks switch on and off. This part turns a handful of yes and no answers into a statement about a site, and then into a statement about many sites. The first chapter has the basic version, which is enough for most reports. The second takes away its assumptions one by one. The third moves from one site to a population.

**The essence.** A site that was seen twice in ten looks is not a site that leaks a fifth of the time.

**Objectives.** By the end of the part you can:

- report how persistent a leak is, with an error bar;
- handle day and night, memory, episodes, clusters and slow drift;
- correct for the fact that you only follow the sites you found;
- describe a whole population, including the part nobody saw.

(ftm-ch26)=
### 26 · Persistency

**Level 2 · noun.** How often a site leaks.

**ELI5.** Your neighbour sings in the shower. You walk past the house fifteen times and you hear singing three times. Does the neighbour sing a fifth of the time? Only if you would always have heard it, and sometimes a lorry went by. And three times out of fifteen is also what you might get from somebody who sings twice as often.

**What it is.** The first notebook has $k$ detections in $n$ looks and the simplest estimate there is, with the error bar that people leave out. The second asks what a look is. A cloudy scene is not a look, a miss is not a zero, and a false alarm is not a leak. The third moves from a share of looks to events per day, which is what you want when looks are not evenly spaced, and shows that the two descriptions meet when looks are many. The fourth turns the rate into answers that somebody in a truck can use: how long until the next one, what is the chance during my shift, how long has it been quiet. The last gives the false alarm of the second a home. A bright roof fires on every pass, so its false alarms belong to the site, and a model that has no place for them calls the roof a leak that never stops.

**The essence.** Count looks, not pictures, and say how many leaks a look can miss.

**Objectives.** By the end of the chapter you can:

- estimate the share of time that a site leaks, corrected for misses;
- say how uncertain it is after fifteen looks;
- turn a rate into a waiting time and a chance per shift;
- tell a site that leaks often from one that fools the detector often.

**Symbols.** $n$ is the number of clear looks and $k$ the number of detections. $\pi_\text{on}$ is the share of time that the site leaks. $p_d$ is the chance to see it when it does, and $\alpha$ the chance of a false alarm when it doesn't. $N(t_1, t_2)$ is the number of events between two times, and $S(t \mid t_0)$ is the chance that nothing has happened by $t$ since $t_0$.

**Key equations**

- The naive share: $\hat{\pi} = k / n$
- What you really count: $k \sim \text{Binomial}(n, \pi_\text{on} p_d + (1 - \pi_\text{on}) \alpha)$
- Corrected: $\hat{\pi}_\text{on} = \frac{k / n - \alpha}{p_d - \alpha}$
- False alarms that come back: $\alpha \to \alpha_s$, a rate of false alarms for each site $s$
- From looks to a rate: $\text{Binomial}(n, \lambda \Delta t) \to \text{Poisson}(\lambda n \Delta t)$ when the looks are short and many
- Nothing yet: $S(t \mid t_0) = e^{- \int_{t_0}^{t} \lambda(s) \mathrm{d}s}$
- The wait: $\mathbb{E}[\Delta t \mid t_0] = \int_{t_0}^{\infty} S(t \mid t_0) \mathrm{d}t$, and the chance in a shift: $P(N(t_1, t_2) \ge 1) = 1 - S(t_2 \mid t_1)$

**Under the hood.** `OverpassObservation` in `plumax.population` holds the misses and the false alarms, `fit_poisson_rate` gives the rate, and `expected_wait_time`, `occurrence_probability` and `expected_count` the answers. A rate of false alarms for each site is open ([plumax#497](https://github.com/jejjohnson/plumax/issues/497)).

**Derivations.** plumax: [persistency](../theory/population/03_persistency.md) and [the persistency tier](../design/06_tier5c_persistency.md).

**Where it breaks.** A site leaks 40% of the time, and the satellite sees it half of the time when it does. The plain share says 20%. Correct it for the misses and the average is right, but after 15 looks nine answers in ten lie between 13% and 80%. And 3.5% of such sites were never seen at all.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 26.1 ★ | Seen k times out of n: the detection fraction | noun | — | gas well | looks, detections, small numbers | [written](#ftm-seen-k-of-n) |
| 26.2 ★ | Clear looks, misses and false alarms | noun | `OverpassObservation` (structure) | gas well | cloud, valid looks, hidden on and off | [written](#ftm-clear-looks) |
| 26.3 ★ | From a fraction to a rate: binomial to Poisson | noun | `fit_poisson_rate` (primitive) | gas well | events per day, looks per day, the limit | [written](#ftm-share-to-rate) |
| 26.4 ★ | Wait time, occurrence, survival and hazard | noun | `expected_wait_time` (primitive) | gas well | next event, chance in a shift, quiet spells | [written](#ftm-next-leak) |
| 26.5 | False alarms that come back: a rate for each site | noun | — | gas field | impostors that stay, false alarms by site, a channel for them | [written](#ftm-fools-back) ⚒ |

(ftm-ch27)=
### 27 · Advanced persistency

**Level 2 · adjective.** Seasonal, ageing, clustered: a rate that depends on the past.

**ELI5.** A geyser isn't a dripping tap. After it has blown it needs time to fill up again, so just after an eruption you are safe. A baby is different again: one cry is often followed by three more. And a bakery smells of bread only in the morning, so if you always walk past at seven you will think that it smells all day.

**What it is.** The basic chapter assumed that every hour is like every other hour. The first notebook lets the rate follow the day and the season, and meets satellites that always pass at the same local time. The second gives a leak a memory, so that it needs to recharge or so that it wears out. The third has a hidden switch: the site is on for hours or days, and two looks during one episode are not two pieces of evidence. The fourth is for leaks that set off other leaks, and the fifth for a rate that drifts for reasons nobody knows. The sixth follows the emission itself between two passes. The seventh corrects for how the site got onto your list, and the last one lets many poorly seen sites help each other without making them all alike.

**The essence.** Each model here is one answer to the question: what does the past say about the next hour?

**Objectives.** By the end of the chapter you can:

- choose a model for the time of a leak from what is known about the machine;
- fit it to overpasses, with clouds, misses and false alarms;
- remove the bias of having found the site in the first place;
- forecast, with an error bar, a site that you saw three times.

**Symbols.** $\lambda(t)$ is the rate of events, and $\lambda(t \mid \mathcal{H}_t)$ the rate given the past $\mathcal{H}_t$. $a$ is the time since the last event, and $s$ and $c$ are the scale and the shape of the waiting time. $Z(t)$ is 1 when the site is on and 0 when it is off; it switches on at rate $\alpha_\text{on}$ and off at rate $\alpha_\text{off}$. $\mu$ is a background rate, and $\kappa$ and $\beta$ are the strength and the decay of an after-effect. $G(t)$ is a Gaussian process, and $\tau_Q$ is how long the emission remembers.

**Key equations**

- Day and season: $\lambda(t) = \lambda_0 \left( 1 + a_1 \cos \frac{2 \pi (t - t_1)}{24 \text{ h}} \right) \left( 1 + a_2 \cos \frac{2 \pi (t - t_2)}{365 \text{ d}} \right)$
- Memory: the hazard $h(a) = \frac{c}{s} \left( \frac{a}{s} \right)^{c - 1}$, which grows with age for $c > 1$ and falls for $c < 1$
- On and off: $\pi_\text{on} = \frac{\alpha_\text{on}}{\alpha_\text{on} + \alpha_\text{off}}$, and what one look says about the next fades like $e^{- (\alpha_\text{on} + \alpha_\text{off}) \Delta t}$
- Leaks that trigger leaks: $\lambda(t \mid \mathcal{H}_t) = \mu + \sum_{t_i < t} \kappa \beta e^{- \beta (t - t_i)}$
- A rate that drifts: $\lambda(t) = e^{G(t)}$
- Between two passes: $\mathrm{d} \ln Q = - \frac{\ln Q - \ln \bar{Q}}{\tau_Q} \mathrm{d}t + \sigma \mathrm{d}W$
- Found because it leaked: $p(\text{record} \mid \text{found at look } d)$ in place of $p(\text{record})$

**Under the hood.** `plumax.population` has the rates (`DiurnalSeasonalIntensity`, `WeibullRenewalIntensity`, `LandfillIntensity` and more), `fit_persistence` for the hidden switch, and `log_prob_given_discovery` for the bias. The processes themselves, with `ExponentialHawkes` and `OnOffRateSource`, live in pyrox-xtreme.

**Derivations.** plumax: [the intensity zoo](../theory/population/02_intensity_zoo.md) and [the overpass records](../theory/population/04_overpass_records.md).

**Where it breaks.** Take 200,000 sites that leak 10% of the time, and look at each of them ten times with a perfect camera. Follow only those that were seen at least once, as everybody does, and they seem to leak 15% of the time. Leave out the look that found them, and count only what came after. Then it is 10% again.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 27.1 ★ | Day and season: satellites that pass at one hour | adjective | `DiurnalSeasonalIntensity` (model) | gas site | daily and yearly cycles, aliasing | [written](#ftm-same-hour) |
| 27.2 ★ | Leaks with memory: Weibull renewal | adjective | `WeibullRenewalIntensity` (model) | gas site | age since the last event, recharge, wear | [written](#ftm-recharge) |
| 27.3 | On and off: episodes that last hours to days | adjective | `fit_persistence` (algorithm) | gas site | hidden two-state source, duty cycle, shared episodes | [written](#ftm-on-and-off) |
| 27.4 | Leaks that trigger leaks: Hawkes | adjective | `pyrox_xtreme.point_processes.operators.ExponentialHawkes` (model) | gas site | clusters, branching ratio, background rate | [written](#ftm-one-sets-off) |
| 27.5 | A rate that drifts: log-Gaussian Cox | adjective | — | gas site | random intensity, smoothness, overdispersion | [written](#ftm-drifting-rate) ⚒ |
| 27.6 | The emission between overpasses: an OU process | adjective | — | landfill | mean reversion, smoothing, gaps | [written](#ftm-between-passes) ⚒ |
| 27.7 ★ | Found because it leaked: discovery bias | adjective | `log_prob_given_discovery` (primitive) | gas field | conditioning on the first sighting | [written](#ftm-found-leaking) |
| 27.8 | Many sites: share what you know, keep them apart | adverb | — | gas field | partial pooling, shrinkage, sites seen once | [written](#ftm-many-sites) |

(ftm-ch28)=
### 28 · Populations

**Level 2 · noun phrase.** A population of leaks: when, how big, and seen or not.

**ELI5.** Ask people in the street how big their family was when they were children, and work out the average. Your answer will be too high. Big families send more children into the street, so you meet them more often. Satellites meet big leaks more often in the same way.

**What it is.** One site has a history, and a thousand sites have a distribution. The first notebook writes down the whole story in one model: leaks happen, each one has a size, and each one is seen or not. The second is about the sizes. They spread over five powers of ten, and a handful of leaks carry most of the gas. The third is the paradox at the heart of the subject: the worse your satellite, the bigger the average plume it reports. The fourth looks past the largest leak in the data, and the last one tests whether the whole machine gives error bars that are right.

**The essence.** The leaks you saw are a sample chosen by your satellite.

**Objectives.** By the end of the chapter you can:

- write one likelihood for when, how big and whether seen;
- fit a heavy tail and say what the data can't tell you about it;
- recover the true average from the seen one;
- test a fitted model on data that it made itself.

**Symbols.** $f(Q)$ is the spread of all leak sizes, and $f_d(Q)$ that of the leaks that were seen. $\bar{p}_d$ is the share of all leaks that are seen, $T_w$ is the length of the time window, in days, and $N_d$ is the number of detections. $\mu_Q$ and $\sigma_Q$ belong to a log-normal, and $\alpha$ is the slope of a power law.

**Key equations**

- What was seen: $f_d(Q) = \frac{p_d(Q) f(Q)}{\bar{p}_d}$ with $\bar{p}_d = \int p_d(Q) f(Q) \mathrm{d}Q$
- One likelihood: $\ln p = \sum_{i = 1}^{N_d} \ln \left( \lambda(t_i) f(Q_i) p_d(Q_i) \right) - \bar{p}_d \int_0^{T_w} \lambda(t) \mathrm{d}t$
- Heavy tails: $Q \sim \text{LogNormal}(\mu_Q, \sigma_Q^2)$, or $f(Q) \propto Q^{- \alpha}$ above some size
- The paradox: $\mathbb{E}[Q \mid \text{seen}] \ge \mathbb{E}[Q]$ whenever $p_d$ grows with $Q$
- The test: draw $\boldsymbol{\theta}$ from the prior, simulate, fit, and the rank of $\boldsymbol{\theta}$ among the posterior draws must be flat

**Under the hood.** `fit_size_distribution_iw` and `tmtpp_iw_model` in `plumax.population` fit a catalogue whose rates are themselves uncertain, and `simulate_paradox` shows the paradox. The tails beyond the data come from pyrox-xtreme.

**Derivations.** plumax: [the thinned process](../theory/population/01_mttpp_theory.md).

**Where it breaks.** Simulate a population of large sources with a satellite that sees half of the leaks at 300 kg/h. It catches 29% of the leaks and 52% of the gas. The average plume it reports is 350 kg/h, and the true average is 200.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 28.1 ★ | When, how big, seen or not: the thinned process | noun phrase | `tmtpp_iw_model` (model) | gas field | events, marks, thinning, one likelihood | rework, [thinned process](population/04_stationary_numpyro_mcmc.ipynb) |
| 28.2 ★ | Heavy tails: a few leaks make most of the gas | adjective | `fit_size_distribution_iw` (algorithm) | gas field | log-normal, power law, mixtures | rework, [thinned process](population/04_stationary_numpyro_mcmc.ipynb) |
| 28.3 ★ | The missing-mass paradox | noun | `simulate_paradox` (primitive) | gas field | selection, seen average, missing mass | rework, [missing mass](population/01_missing_mass_paradox.ipynb) |
| 28.4 | The next blowout: extremes | noun | — | gas field | tails beyond the data, return levels | new |
| 28.5 | Can you trust it? Simulation-based calibration | verb | — | gas field | rank tests, prior swaps, coverage | new |

(ftm-part-11)=
## Part XI · From one leak to a basin

*How much in total?*

**What it is.** A country doesn't report plumes, it reports tonnes a year. This part adds up. The first chapter does it for one basin and makes sure that nothing is left out. The second joins satellites that see single leaks with satellites that see whole regions, which is the step that makes a number for the whole world possible.

**The essence.** The total is what you saw, plus what you missed, plus what never made a plume.

**Objectives.** By the end of the part you can:

- give a basin a total and an error bar;
- move between single leaks and wide pixels in both directions;
- use all the satellites at once without counting any gas twice.

(ftm-ch29)=
### 29 · The total

**Level 2 · verb.** Add up a basin.

**ELI5.** You want to know how much water a town wastes. You can see some broken pipes, you know that you missed others, and every tap in town drips a little. Add up all three. If you leave out the drips, or count a broken pipe also as a drip, the number is wrong, and it looks fine.

**What it is.** The first notebook writes the account with its three lines and shows where each of them comes from in this series. The second turns single looks into a year, which is mostly a question of how many looks there were. The third goes the other way around: it takes a satellite with wide pixels, removes the background, and gets a total for the basin without seeing a single leak. The fourth puts that total next to an inventory, the list of machines times what each one is supposed to leak. The two rarely agree, and this notebook finds out which error bars would have to be wrong.

**The essence.** A few leaks decide the total, and you probably haven't met them.

**Objectives.** By the end of the chapter you can:

- write a budget with three lines and no overlap;
- turn snapshots into tonnes a year;
- get a regional flux from wide pixels;
- compare two totals by their error bars.

**Symbols.** $E$ is the total for a region, in kg/h, and $D$ is its diffuse part. $N_s$ is the number of sites, and $n_s$ is how many were surveyed. $T_y$ is the length of a year, in h. $\Delta \bar{X}$ is the average extra column over the region, in kg m⁻², and $\ell_r$ is the size of the region, in m.

**Key equations**

- Three lines: $E = \sum_{\text{seen}} Q_i + \sum_{\text{missed}} Q_i + D$
- The missed ones, on average: $\mathbb{E} \left[ \sum_{\text{missed}} Q_i \right] = N \int (1 - p_d(Q)) Q f(Q) \mathrm{d}Q$, for $N$ leaks in all
- From a survey: $\hat{E} = \frac{N_s}{n_s} \sum_{i \le n_s} Q_i$
- A year: $M_y = T_y \pi_\text{on} \mathbb{E}[Q \mid \text{on}]$ for each site
- From wide pixels, roughly: $E \approx \Delta \bar{X} U \ell_r$

**Under the hood.** `total_emission` in `plumax.population` adds the seen and the missed mass with one set of error bars. `load_tropomi_l2` in `plumax.obs` reads the wide pixels, and `plumax.priors.inventory` the inventory.

**Derivations.** plumax: [the inventory problem](../theory/inventory/01_inventory_problem.md), [its objects](../theory/inventory/02_inventory_objects.md) and [the total](../design/06_tier5d_total_emission.md).

**Where it breaks.** Visit 200 of 20,000 sites, chosen at random, measure each perfectly, and scale up. Two surveys out of three come out too low, with a typical answer 13% under the truth. Nothing is wrong with the method on average. The top 5% of the sites hold 65% of the gas, and most surveys don't meet enough of them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 29.1 ★ | Seen, missed and diffuse: one account | verb | `total_emission` (primitive) | Permian basin | three terms, no overlap, shared error | new |
| 29.2 ★ | Annual totals from snapshots | noun | — | Permian basin | means under heavy tails, sampling error, time | new |
| 29.3 | Wide pixels: a basin from TROPOMI | noun | `load_tropomi_l2` (setup) | Permian basin | background, transport, a flux for an area | new |
| 29.4 | Bottom-up and top-down don't agree | verb | — | Permian basin | inventories, reconciling two error bars | new |

(ftm-ch30)=
### 30 · Across the scales

**Level 2 · verb.** Go up and down between a leak, a pixel and a basin.

**ELI5.** One friend has a magnifying glass, one has glasses, and one looks from a mountain. The first sees every ant but only on one leaf. The last sees the whole forest and no ants at all. They are looking at the same forest, so their stories must fit together. If the magnifying glass teaches you how many ants live on a leaf, and the mountain tells you how many leaves there are, you can count all the ants.

**What it is.** There is one field of emissions, and each kind of satellite sees another side of it. Point imagers see the big leaks one by one, area mappers see large leaks together with the diffuse gas between them, and global mappers see only totals, but everywhere and every day. The first notebook writes all three as maps from the same field. The second goes up, adding leaks into wide pixels without losing a kilogram. The third goes down, sharing what a wide pixel saw among the sites inside it. The fourth does both at once, with one answer that every satellite has to agree with. The fifth puts a plume model inside a box of a global model, and the sixth makes the same step in time, from a second to a year. The last one leaves the basin: it learns how each kind of site leaks where the surveys were good, and carries that to places that have only been seen from the mountain.

**The essence.** Single leaks give the shape of the statistics, wide pixels give the total, and the map of sites carries both to where nobody has looked.

| Satellite | What it gives | What it can't see |
| --- | --- | --- |
| Point imager | each large leak, with its site | small leaks and diffuse gas |
| Area mapper | large leaks and the diffuse field between them | the smallest leaks, one by one |
| Global mapper | totals, everywhere, every day | who is leaking |

**Objectives.** By the end of the chapter you can:

- write one emission field and the view of each satellite;
- move mass up and down the scales and have it add up;
- join all satellites in one estimate, offsets included;
- extrapolate from surveyed basins and say how far you trust it.

**Symbols.** $e(\mathbf{x}, t)$ is the emission field, in kg m⁻² s⁻¹, and $d(\mathbf{x})$ is its diffuse part. $\delta$ puts a leak at one point, and $\mathcal{O}_s$ is the view of satellite $s$, which gives $\mathbf{y}_s$. $E_c$ is the total of cell $c$, $\mathcal{C}_c$ is the ground it covers, and $n_{c k}$ is the number of sites of kind $k$ in it. $m_k$ is the gas that a site of kind $k$ leaks unseen, on average, in kg/h.

**Key equations**

- One field: $e(\mathbf{x}, t) = \sum_j Q_j(t) \delta(\mathbf{x} - \mathbf{x}_j) + d(\mathbf{x})$
- Many views: $\mathbf{y}_s = \mathcal{O}_s(e) + b_s + \boldsymbol{\varepsilon}_s$, with the offset $b_s$ of chapter 21
- Going up: $E_c = \int_{\mathcal{C}_c} e \mathrm{d}\mathbf{x}$, so that $\sum_c E_c$ is the same on every grid
- Going down: $E_c - \sum_{j \in c, \text{seen}} Q_j \approx \sum_k n_{c k} m_k + D_c$
- All at once: $p(e \mid \mathbf{y}_1, \mathbf{y}_2, \mathbf{y}_3) \propto p(e) \prod_s p(\mathbf{y}_s \mid e)$
- To the world: $E = \sum_c \left( \sum_k n_{c k} \mathbb{E}[Q \mid k] + D_c \right)$

**Under the hood.** functax moves fields between grids and keeps the mass, `fuse_observations` and `total_emission` in plumax hold the pieces, and gaussx solves the joint estimate. The plume inside a box needs a global model to live in, which is [on the list](#ftm-build-list).

**Derivations.** plumax: [the three phases of an inventory](../theory/inventory/03_inventory_phases.md) and [the coupled tier](../design/05_tier4_coupled.md).

**Where it breaks.** Make 400 cells of 1,840 kg/h each, on average, and borrow the statistics of leaks from the wrong basin.

| The estimate of a cell | Typical error, in kg/h | Error of the total |
| --- | --- | --- |
| only the leaks that were seen | 1,071 | −52% |
| seen leaks and the borrowed statistics | 488 | −21% |
| wide pixels alone | 580 | −0.2% |
| all of them, with the statistics corrected by the wide pixels | 262 | −0.2% |

Together they are better than any of them alone, and they still have a blind spot. Take the 400 kg/h of diffuse gas out of a cell and put 28 leaks in its place, each too small to be seen. The total stays the same, and it varies by about 110 kg/h from cell to cell, under a pixel noise of 600. Only a better detection limit or the map of sites can tell the two apart.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 30.1 ★ | One emission field, three kinds of satellite | noun | — | Permian basin | the same field, three observation maps | new |
| 30.2 ★ | Going up: add leaks into wide pixels, lose no mass | verb | — | Permian basin | conservative coarsening, correction for misses | new |
| 30.3 ★ | Going down: share a wide pixel among its sites | verb | — | Permian basin | subtract, then share by the site map | new |
| 30.4 ★ | All at once: one joint estimate, no double counting | adverb | — | Permian basin | joint likelihood, offsets, shared pixels | new |
| 30.5 | A plume inside a grid cell: nested transport | noun | — | Permian basin | near field and far field, handing over the gas | new ⚒ |
| 30.6 | A snapshot, a day, a year: the same link in time | noun | — | gas well | episodes, overpasses, annual mass | new |
| 30.7 ★ | From surveyed basins to the world, site by site | verb | — | world | leaks per site type, counts, extrapolation | new |

(ftm-part-12)=
## Part XII · The whole globe

*Why does methane keep rising?*

**What it is.** All the leaks of the world end up in one atmosphere, and it has been measured for forty years. This part starts with the planet as a single box, then gives it winds, and then asks the largest inverse problem in the series: which emissions explain what the stations and the satellites saw? It ends where the series began, with single plumes, but now with all of them. The stages are the same as before: a forward model, an inversion and its limits. Only the clock is different, because a tonne that leaks today is still two thirds there in four years.

**The essence.** The planet has one bathtub, many taps and a drain that nobody can see.

**Objectives.** By the end of the part you can:

- explain the growth of methane with a budget of three numbers;
- carry a gas around the planet without making or losing any;
- invert for emissions by region, and say what the data can't decide;
- connect single plumes to the global total.

(ftm-ch31)=
### 31 · The planet as a few boxes

**Level 2 · noun.** The planet, as one box or two.

**ELI5.** Fill a bathtub with the plug half out. The water rises until as much runs out as comes in, and then it stays there. Open the tap a little more and it rises again, slowly, to a new level. But if you only see the water rise, you can't tell whether somebody opened the tap or pushed the plug in.

**What it is.** The first notebook has one number for the whole atmosphere, and it already explains the size of methane's rise and how long a change takes. The second cuts the planet in two, because most of the gas comes from the north and needs about a year to cross the equator. The third adds a second kind of methane. Carbon comes in a light and a heavy version, and microbes, gas fields and fires mix them differently. The fourth is the honest one: two very different stories fit the same curve. The fifth asks what a cut would buy, in warming and in years.

**The essence.** The level shows the tap minus the drain, and never either of them.

**Objectives.** By the end of the chapter you can:

- predict the level and the delay from emissions and a lifetime;
- read a difference between the hemispheres;
- use isotopes to tell kinds of sources apart;
- show that one curve has two explanations.

**Symbols.** $B$ is the mass of methane in the atmosphere, in Tg, and $E$ is the total emission, in Tg per year; one ppb is about 2.75 Tg. $\tau$ is the lifetime, about nine years, mostly set by the radical OH. $\tau_x$ is the time to mix across the equator, about one year, and $N$ and $S$ mark the hemispheres. $\delta$ is the share of heavy carbon compared with a standard, in ‰, and $\varepsilon_s$ is how much the drain prefers light carbon.

**Key equations**

- One box: $\frac{\mathrm{d}B}{\mathrm{d}t} = E - \frac{B}{\tau}$, so it settles at $B = E \tau$ and gets there like $1 - e^{-t / \tau}$
- Two boxes: $\frac{\mathrm{d}B_N}{\mathrm{d}t} = E_N - \frac{B_N}{\tau} - \frac{B_N - B_S}{\tau_x}$, and the same for $S$
- Two kinds of carbon: $\delta_\text{air} \approx \frac{\sum_k E_k \delta_k}{\sum_k E_k} + \varepsilon_s$ once everything has settled
- Two stories: near a steady state, $\frac{\delta E}{E}$ and $\frac{\delta \tau}{\tau}$ move $B$ in the same way

**Under the hood.** These are three-line models for diffrax, and gradients through them fit the taps and the drain to a record.

**Derivations.** The numbers to aim for are in [the Global Methane Budget](https://essd.copernicus.org/articles/17/1873/2025/), which puts the emissions of 2010 to 2019 at 575 Tg a year when they are inferred from the atmosphere, and at 669 Tg when they are counted from below.

**Where it breaks.** Start the box at 1,820 ppb. In one world the sources grow by 4%, and in the other the drain slows by 4%. After twenty years the first has risen by 64.7 ppb and the second by 64.0, and at no time are they more than about 1 ppb apart. Add an isotope and the question changes: 22 Tg a year from gas fields and 22 Tg from microbes raise the level equally and push $\delta$ in opposite directions.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 31.1 ★ | One box: sources, sinks and a nine-year lifetime | noun | — | world | budget, lifetime, steady state | [written](#ftm-one-box) |
| 31.2 ★ | Two boxes: north, south, and the OH between them | noun | — | world | mixing across the equator, gradient | [written](#ftm-two-boxes) |
| 31.3 ★ | Isotopes: microbes, fossil gas or fire? | noun | — | world | isotope ratio, signatures, fractionation | [written](#ftm-isotopes) |
| 31.4 ★ | More leaks or less OH? Why the growth is ambiguous | adjective | — | world | two causes, one curve, extra tracers | [written](#ftm-leaks-or-oh) |
| 31.5 | What a cut buys: forcing, GWP and the delay | verb | — | world | warming per tonne, time horizons, response | [written](#ftm-what-a-cut-buys) |

(ftm-ch32)=
### 32 · Methane around the planet

**Level 2 · noun.** The gas, carried around a globe.

**ELI5.** Peel an orange and try to lay the skin flat on a table. It tears, or it wrinkles. A map of the world has the same problem: near the poles the boxes become as thin as a needle. And the wind that you were given is a list of numbers on a map, not real air. If you are careless, your gas appears out of nowhere just because the numbers don't add up.

**What it is.** The first notebook carries a gas around a globe with winds from a reanalysis, and spends most of its time on two things: the thin boxes at the poles, and making sure that evenly mixed gas stays evenly mixed. The second goes up, where storms lift the gas in an hour and the stratosphere returns it years later. The third lets it burn. OH is made by sunlight, so methane disappears fastest in the tropics and in summer. The fourth lays the emission maps on the ground, one kind of source at a time. The last one turns the model into what is measured: a station at one point, and a satellite column that doesn't weigh every height the same.

**The essence.** Moving the gas is easy, and not making any on the way is the hard part.

**Objectives.** By the end of the chapter you can:

- carry a gas on a sphere and close its mass;
- prepare winds so that air is conserved too;
- add a loss that follows the Sun;
- compare a model with stations and satellites on equal terms.

**Symbols.** $\rho$ is the density of the air and $\chi$ the mixing ratio of methane. $\mathbf{u}$ is the wind, $R_e$ is the radius of the Earth, in m, and $\varphi$ is the latitude. $[\text{OH}]$ is the amount of OH and $k_\text{OH}(T)$ the speed of the reaction. $\mathbf{a}$ is the averaging kernel of the satellite and $\mathbf{h}$ the weight of each layer, $(N_L,)$ each, and $\boldsymbol{\chi}_a$ is the profile it assumed.

**Key equations**

- Gas: $\partial_t (\rho \chi) + \nabla \cdot (\rho \mathbf{u} \chi) = e - k_\text{OH}(T) [\text{OH}] \rho \chi$, with mixing added
- Air: $\partial_t \rho + \nabla \cdot (\rho \mathbf{u}) = 0$, and the two must be solved with the same winds
- The test: if $\chi$ is the same everywhere and nothing leaks, it stays the same everywhere
- A thin box: its width is $R_e \cos \varphi \Delta \lambda$, and the longest step shrinks with it
- What the satellite reports: $y = \sum_l h_l \left( \chi_{a, l} + a_l (\chi_l - \chi_{a, l}) \right)$

**Under the hood.** gridax has the boxes on a sphere, `SphericalCGrid2D` and `SphericalCGrid3D`, and `advect` for the fluxes between them. What is missing is the model around them: winds read from a file, a column, and a loss. We plan it for sesmax, on a coarse grid, so that it runs on a laptop.

**Derivations.** gridax: [advection](https://jejjohnson.github.io/gridax/advection/). plumax: [the averaging kernel](../design/00_prerequisites.md).

**Where it breaks.** Take a wind that neither gathers nor spreads air, write it down at the centres of boxes of 4 by 5 degrees, and average it to the walls. The numbers look the same, and they no longer add up. Methane that was 1,900 ppb everywhere changes by 2.1% a day, which is 41 ppb. All the leaks of the world add about 200 ppb in a year. Take the flux through each wall from the streamfunction, and the change is zero to rounding.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 32.1 ★ | Carry a gas on a sphere: poles, mass, real winds | verb | — | world | fluxes on a globe, consistent winds, small boxes | [written](#ftm-globe) ⚒ |
| 32.2 | Up and over: mixing, convection, stratosphere | noun | — | world | columns, storms, exchange above | [written](#ftm-up-and-over) ⚒ |
| 32.3 ★ | Burn it: OH, soils and the seasons | noun | — | world | loss rates, reaction speed, seasons | [written](#ftm-burn) ⚒ |
| 32.4 | Emission maps: farms, fossil, waste, wetlands, fire | noun | — | world | inventories, seasons, error by sector | [written](#ftm-emission-maps) |
| 32.5 | What the model should see: stations, satellite columns | noun | — | world | averaging kernels, stations, sampling | [written](#ftm-what-it-sees) |

(ftm-ch33)=
### 33 · Invert the planet

**Level 2 · verb.** Invert the planet for its fluxes.

**ELI5.** A hundred people are baking in a big house, and you stand in the hall with your eyes closed. You can smell that there is more cinnamon today. Which kitchen was it? If you know how the air moves through the house and roughly who likes cinnamon, you can make a good guess. But if your nose is a little off on the left side, you will blame the kitchens on the left.

**What it is.** The first notebook cuts the world into regions, gives each one a unit of methane, and follows it, so that the inversion is a small linear problem with a closed answer. The second has a flux for every cell and every month, which is far too many for that, so it runs the model backwards. The third uses an ensemble, which needs no backward model and gets its error bars on the way. Then come the three things that go wrong. Emissions and OH cover for each other, small biases over bright deserts turn into false sources, and wetlands, the largest natural source, peak later in the year than most models of them say.

**The essence.** The atmosphere mixes the evidence, and the inversion can only return what was not mixed away.

**Objectives.** By the end of the chapter you can:

- invert for regional emissions in closed form;
- run the same inversion with an adjoint and with an ensemble;
- find the directions that the data can't see;
- test an inversion for bias before believing it.

**Symbols.** $\mathbf{q}$ holds the emissions by region and month, $(D_q,)$, in Tg per year, with the prior $\mathbf{q}_a$ and covariance $\mathbf{B}$. $\mathbf{H}$ holds the response of every observation to every region, $(D_y, D_q)$. $\mathbf{b}$ is a bias in the data, $(D_y,)$, and $\mathbf{G}$ is the gain, $(D_q, D_y)$. $\mathbf{X}'$ holds the departures of $N_e$ ensemble members from their mean, $(D_q, N_e)$.

**Key equations**

- Closed form: $\hat{\mathbf{q}} = \mathbf{q}_a + \mathbf{G} (\mathbf{y} - \mathbf{H} \mathbf{q}_a)$ with $\mathbf{G} = (\mathbf{H}^\top \mathbf{R}^{-1} \mathbf{H} + \mathbf{B}^{-1})^{-1} \mathbf{H}^\top \mathbf{R}^{-1}$
- The same, for a flux in every cell: $\nabla \mathcal{J} = \mathbf{B}^{-1} (\mathbf{q} - \mathbf{q}_a) - \mathbf{H}^\top \mathbf{R}^{-1} (\mathbf{y} - \mathbf{H} \mathbf{q})$, with $\mathbf{H}^\top$ from one backward run
- With an ensemble: $\mathbf{B} \approx \frac{1}{N_e - 1} \mathbf{X}' \mathbf{X}'^\top$, cut off with distance
- What a bias does: $\delta \hat{\mathbf{q}} = \mathbf{G} \mathbf{b}$
- Wetlands, roughly: $e = e_0 f_\text{wet} Q_{10}^{(T - T_0) / 10}$, with the flooded share $f_\text{wet}$ and a factor $Q_{10}$ for every ten degrees

**Under the hood.** gaussx solves the closed form, vardax runs the window with the adjoint from JAX, and `LETKF` in filterax runs the ensemble. All three need the transport of chapter 32, and the first can start with a model of latitude bands.

**Derivations.** Two studies to read beside the notebooks are [a 4D-Var inversion of TROPOMI data](https://acp.copernicus.org/articles/23/3325/2023/), which finds that methane data alone don't separate the sources from OH, and [an ensemble inversion of 2019 to 2023](https://acp.copernicus.org/articles/25/14353/2025/), which finds the global peak in September.

**Where it breaks.** Cut the world into 18 bands of latitude. Nothing leaks anywhere, and the satellite reads 10 ppb too high over the bands with the great northern deserts. The inversion answers with 37 Tg a year of new sources there, with an error bar of 12, and with almost the same amount of sinks next door. The global total stays right, and so nobody notices.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 33.1 ★ | Regions and responses: the analytical inversion | adverb | — | world | response functions, closed form, aggregation | [written](#ftm-regions) |
| 33.2 ★ | Global 4D-Var: a flux for every cell | adverb | — | world | adjoint, window, long memory | [written](#ftm-backwards) ⚒ |
| 33.3 ★ | The ensemble way: a localised filter (LETKF) | adverb | `filterax.LETKF` (strategy) | world | local analysis, lag, inflation | [written](#ftm-local-filter) |
| 33.4 | Sources and OH together: what data can't separate | noun | — | world | null directions, extra species | [written](#ftm-sources-and-oh) |
| 33.5 | Bright deserts, stripes: bias that looks like gas | adjective | — | world | bias in the data, bias in the flux | [written](#ftm-bright-deserts) |
| 33.6 | Wetlands: water, heat, and a season that peaks late | noun | — | wetland | temperature, flooding, seasonality | [written](#ftm-late-peak) |

(ftm-ch34)=
### 34 · The planet's plumes

**Level 2 · verb.** Find the planet's plumes, and count them.

**ELI5.** From very high up you can watch the whole country at once, but a bonfire is only a single grey dot. If a dot looks strange you call a friend who lives there and ask them to go and look. And if there is a dot that you are not sure about, you look at the same place every day. A real bonfire comes back, and a speck on your glasses moves with you.

**What it is.** The same satellite that serves the global inversion also sees the largest plumes, every day and everywhere. The first notebook runs a network over every tile of the global map. The second decides which of its finds are real, because coastlines, lakes and bright rock make convincing plumes. The third is for sources too faint for any single day: turn every day so that the wind blows the same way, and average. The fourth lets the wide satellite choose where the sharp one looks next. The last one puts everything together and answers the question of the part: how much of the world's methane comes from a few giants, how much from a million small leaks, and how much from no leak at all?

**The essence.** Wide eyes find the place, sharp eyes find the valve, and statistics find the rest.

**Objectives.** By the end of the chapter you can:

- search a global data set for plumes and clean the result;
- bring out a steady source below the detection limit;
- plan where a sharp satellite should look;
- split a global total by the size of the leaks.

**Symbols.** $\Delta X_d$ is the picture of day $d$, $\mathbf{R}_d$ is the rotation that turns its wind to the east, $(2, 2)$, and $N_\text{day}$ is the number of days. $Q_\text{min}$ and $Q_\text{max}$ are the smallest and the largest leak, and $Q_c$ is the size that a satellite can see, all in kg/h.

**Key equations**

- Turn, then average: $\overline{\Delta X}(\mathbf{x}) = \frac{1}{N_\text{day}} \sum_d \Delta X_d(\mathbf{x}_0 + \mathbf{R}_d^\top \mathbf{x})$ around the site $\mathbf{x}_0$
- What averaging buys: random noise falls like $1 / \sqrt{N_\text{day}}$, and a fixed pattern doesn't fall at all
- The share of the giants: $\frac{\int_{Q_c}^{Q_\text{max}} Q f(Q) \mathrm{d}Q}{\int_{Q_\text{min}}^{Q_\text{max}} Q f(Q) \mathrm{d}Q}$
- Where to look next: the place where a look is expected to change the total most

**Under the hood.** `load_tropomi_l2` in plumax and the TROPOMI opener in geotoolz-products read the data, geonnax and pipekit-train do the two models, and the statistics are those of chapters 28 and 30.

**Derivations.** [A recent study](https://amt.copernicus.org/articles/19/5659/2026/) does the first notebook for a whole year, with a network trained on simulated plumes.

**Where it breaks.** Average 200 days over a steady source without turning them first. The wind blew from everywhere, so the plume becomes a faint round smudge. Its peak 30 to 60 km away is 14% of what it is when every day is turned with its wind.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 34.1 ★ | Scan the world: find every plume in TROPOMI | verb | `load_tropomi_l2` (setup) | world | tiles of a global map, a plume classifier | [written](#ftm-scan-the-world) |
| 34.2 ★ | Real plume or artefact? The second model | verb | — | world | coastlines, albedo, features that explain | [written](#ftm-plume-or-artefact) |
| 34.3 | Faint but steady: stack the days, turn with the wind | adverb | — | world | averaging, rotation, sources below the limit | [written](#ftm-stack-the-days) |
| 34.4 | Wide eyes call sharp eyes: tip and cue | verb | — | world | hotspots, tasking, what to look at next | [written](#ftm-tip-and-cue) |
| 34.5 ★ | Global statistics: giants, small leaks, diffuse gas | noun | — | world | size distribution, shares, limits of each satellite | [written](#ftm-global-statistics) |

(ftm-part-13)=
## Part XIII · Put it to work

*Would you defend it?*

**What it is.** Five problems that need everything: one scene, one facility, one basin, one planet, and one valve with a meter on it. Each of them ends in one number with one error bar, and in a paragraph that you could read aloud to the people who own the valve.

**The essence.** A number that you can't defend is a rumour.

**Objectives.** By the end of the part you can:

- carry one error bar from photons to tonnes;
- say which link in the chain deserves the next euro;
- lose a blind test and learn from it.

(ftm-ch35)=
### 35 · Capstones

**Level 1 · sentence.** One scene, one facility, one basin, one planet, and a blind test.

**ELI5.** You have learned to mix paint, to hold a brush and to draw a face. Now somebody sits down in front of you, and you have to paint them.

**What it is.** The first capstone is the notebook that opened the series, done properly. The second follows one facility for a year with four satellites, and asks for a mass with an error bar. The third is the basin: a few large leaks, many small ones, a diffuse field, and two kinds of satellites that have to agree. The fourth is the planet for a year, with a few stations kept out of the inversion to judge it. The last one has a meter. Somebody opened a valve and wrote the rate in an envelope, and the whole chain has to commit before the envelope is opened.

**The essence.** The weakest link sets the error bar, and it is rarely the one you were polishing.

**Objectives.** By the end of the chapter you can:

- run the chain from end to end and say what it costs;
- find the link that dominates the error;
- score a method against a truth that it has never seen.

**Symbols.** $M_y$ is the mass for a year, in t, and $n$ is the number of clear looks. $\sigma_r$ is the relative error of a single rate, and $s_Q$ is how much the true rate varies from one episode to the next, relative to its mean.

**Key equations**

- The year, for one site: $\hat{M}_y = \frac{T_y}{n} \sum_{i = 1}^{n} \frac{Q_i}{p_d(Q_i)}$, with zero for a clear look that saw nothing
- Where its error comes from, with a perfect detector: $\left( \frac{\sigma_{M_y}}{M_y} \right)^2 \approx \frac{1}{n} \left( \frac{(1 + s_Q^2)(1 + \sigma_r^2)}{\pi_\text{on}} - 1 \right)$
- The blind test: count how often the 90% interval holds the metered rate, and ask for nine in ten

**Under the hood.** All of the above. `EmitPlumes` in `plumax.pipelines` already runs the first half of the first capstone on a real scene.

**Derivations.** [MethaneBench](https://jejjohnson.github.io/geoknowledge/methanebench/) on geoknowledge has the plan for scoring the whole chain.

**Where it breaks.** Follow one site for a year with 15 clear looks and a rate that is good to 30%. The mass for the year lies between 0.3 and 2.0 times the truth, nine times in ten. Now make every single rate perfect, and the range is still 0.3 to 1.9. Take 60 looks with the poor rate, and it is 0.6 to 1.5. Look more often before you look more sharply.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 35.1 | One scene, from photons to kilograms an hour | sentence | `EmitPlumes` (algorithm) | compressor station | the whole chain, with one error bar | new |
| 35.2 | One facility, one year, four satellites | sentence | — | gas well | looks, misses, on and off, an annual mass | new |
| 35.3 | One basin, 40 km wide, with its total | sentence | — | Permian basin | points, wide pixels, sites, diffuse gas | new |
| 35.4 | One planet, one year, and its budget by region | sentence | — | world | transport, inversion, regions, stations held out | new ⚒ |
| 35.5 | Leaks with a meter on them: blind test | sentence | — | controlled release | metered truth, coverage, what the chain gets wrong | new ⚒ |

(ftm-left-out)=
## What this page leaves out

These subjects touch methane and are taught elsewhere, on purpose.

- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** how windows, ensembles and reduced spaces work inside, and how to score them.
- **Taught in the [optimisation series](https://jejjohnson.github.io/argminax/tutorials/):** the solvers behind every fit, and what a curvature says about an error bar.
- **Taught in the [simulation series](https://jejjohnson.github.io/sesmax/tutorials/):** grids, schemes and closures for the air itself.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** priors on fields and on time series.
- **Taught in the [integration series](https://jejjohnson.github.io/integrix/tutorials/):** how to average a spectrum, and how to step a model through time.
- **Not planned:** lasers on satellites, instruments on the ground and on cars, the thermal infrared, and the chemistry of OH itself.

(ftm-build-list)=
## What has to be built first

32 notebooks carry a ⚒, and six of them are on the core path: 6.3, 14.2, 22.4, 32.1, 32.3 and 33.2.

| For | What is missing | Issue |
| --- | --- | --- |
| 3.5 | sources that are lines, areas or on the move; the notebook brings its own | [design page](../design/source_geometry.md) |
| 6.3, 6.4 | a small model that resolves the large eddies; the notebook brings its own | none yet |
| 6.5 | an emulator of the grid model, with a check on its slopes; the notebook brings its own | [plumax#95](https://github.com/jejjohnson/plumax/issues/95) |
| 9.4 | scattering by air and by dust in `radtrax`; the notebook brings its own | [radtrax#187](https://github.com/jejjohnson/radtrax/issues/187), [radtrax#197](https://github.com/jejjohnson/radtrax/issues/197) |
| 9.5 | an emulator of the light model in `radtrax`; the notebook brings its own | [radtrax#259](https://github.com/jejjohnson/radtrax/issues/259) |
| 13.3, 13.4, 13.5 | grouped, two-pass and sparse filters | [radtrax#351](https://github.com/jejjohnson/radtrax/issues/351), [radtrax#352](https://github.com/jejjohnson/radtrax/issues/352), [radtrax#354](https://github.com/jejjohnson/radtrax/issues/354) |
| 13.6, 13.7 | filters for long tails and for several gases | none yet |
| 14.2 | a background predicted from the other bands; the notebook brings its own | [plumax#162](https://github.com/jejjohnson/plumax/issues/162) |
| 15.3 | the ground and water vapour in the retrieval of `radtrax`; the notebook brings its own | [radtrax#110](https://github.com/jejjohnson/radtrax/issues/110), [radtrax#243](https://github.com/jejjohnson/radtrax/issues/243), [radtrax#244](https://github.com/jejjohnson/radtrax/issues/244) |
| 17.10 | a network that gives one mask for each plume; the notebook brings its own | none yet |
| 17.12 | Markov random fields on masks, with their best mask and their samples; the notebook brings its own | none yet |
| 17.14 | the excursion sets of a latent Gaussian field; the notebook brings its own | none yet |
| 18.7 | the connected-area score; the notebook brings its own | [plumax#496](https://github.com/jejjohnson/plumax/issues/496) |
| 18.9 | a decision rule, and a noise model for the vetting fit; the notebook brings its own | [plumax#158](https://github.com/jejjohnson/plumax/issues/158), [plumax#161](https://github.com/jejjohnson/plumax/issues/161) |
| 19.5 | short, broken and overlapping plumes; the notebook brings its own | [plumax#495](https://github.com/jejjohnson/plumax/issues/495), [plumax#499](https://github.com/jejjohnson/plumax/issues/499) |
| 20.5 | a posterior in one pass; the notebook brings its own | [plumax#87](https://github.com/jejjohnson/plumax/issues/87) |
| 21.4 | ensemble inversions of a source; the notebook brings its own | [plumax#164](https://github.com/jejjohnson/plumax/issues/164) |
| 22.4 | a head that finds boxes; the notebook brings its own | none yet |
| 26.5 | a rate of false alarms for each site; the notebook brings its own | [plumax#497](https://github.com/jejjohnson/plumax/issues/497) |
| 27.5 | a rate that drifts at random; the notebook brings its own | [plumax#115](https://github.com/jejjohnson/plumax/issues/115) |
| 27.6 | an emission that is followed between passes; the notebook brings its own | [plumax#103](https://github.com/jejjohnson/plumax/issues/103) |
| 30.5, 32.1, 32.2, 32.3, 33.2, 35.4 | a gas carried around a globe by real winds, with a loss; the notebooks of chapters 32 and 33 bring their own | none yet |
| 35.5 | metered releases as a test | [plumax#273](https://github.com/jejjohnson/plumax/issues/273) |

The closed-form and the ensemble inversion, 33.1 and 33.3, can start on a model of latitude bands and move to the globe later.

(ftm-written)=
## Where the written pages go

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here. A notebook that covers several rows is in the sidebar once.

The theory and design pages stay where they are, because they hold the derivations. The series takes over the notebooks below.

| Written page | Goes into |
| --- | --- |
| [The Gaussian plume forwards](gauss_plume/01_gaussian_plume_forward.ipynb) | 3.1, 3.2 |
| [Its rate](gauss_plume/02_plume_emission_rate_estimation.ipynb) | 20.1, 20.3 |
| [A rate that changes, with plumes](gauss_plume/03_plume_state_estimation.ipynb) | 4.2 |
| [The Gaussian puff forwards](gauss_puff/01_gaussian_puff_forward.ipynb) | 4.1 |
| [Its rate](gauss_puff/02_puff_emission_rate_estimation.ipynb) | 4.2, 20.1 |
| [A rate that changes, with puffs](gauss_puff/03_puff_state_estimation.ipynb) | 4.2 |
| [The plume on a grid](les_fvm/01_eulerian_dispersion_l2.ipynb), [puffs against the grid](les_fvm/03_puff_vs_eulerian.ipynb) | 6.1 |
| [The missing mass](population/01_missing_mass_paradox.ipynb) | 28.3 |
| [Intensities](population/02_intensity_gallery.ipynb) | 27.1, 27.2 |
| [Detection curves](population/03_pod_gallery.ipynb) | 25.1, 25.2 |
| [The thinned process, fitted](population/04_stationary_numpyro_mcmc.ipynb) | 28.1, 28.2 |
| [Vetting one scene](vetting/01_vetting_one_scene.ipynb) | 18.3, 18.4 |
| radtrax: [methane's cross-section](https://jejjohnson.github.io/radtrax/hitran-ch4-table/), [several gases](https://jejjohnson.github.io/radtrax/hitran-multigas-tables/) | 7.1, 7.2 |
| radtrax: [layers against one slab](https://jejjohnson.github.io/radtrax/v0-layers-vs-slab/) | 9.1, 9.3 |
| radtrax: [band integrals](https://jejjohnson.github.io/radtrax/band-integral-bq-pilot/) | 10.1 |
| radtrax: [four covariances](https://jejjohnson.github.io/radtrax/mf-covariance-flavours/) | 12.1, 12.3, 13.1, 13.3 |
