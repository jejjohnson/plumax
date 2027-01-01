---
title: "MARS Satellite Constellation: Technical Characteristics"
short_title: Satellite catalog
subject: "plumax: observation side"
authors:
  - name: J. Emmanuel Johnson
    affiliations: [UNEP, IMEO, MARS]
    orcid: 0000-0002-6739-0053
    email: jemanjohnson34@gmail.com
license: CC-BY-4.0
keywords: [methane, satellite, MARS, TROPOMI, GHGSat, EMIT, Carbon Mapper, MethaneSAT, point-source imager, area-flux mapper, XCH4, SWIR]
numbering:
  enumerator: "S%s"
---

# MARS Satellite Constellation: Technical Characteristics

The Methane Alert and Response System (MARS) combines data from over 35 satellites, which fall into two functional categories.

:::{note} Detection categories

- **Point Source Imagers (PSI):** high spatial resolution (20-60 m), tasked or systematic imaging, sensitivity to individual facility plumes (detection floor from ~100 kg/h for GHGSat and Tanager-1 to several t/h for Sentinel-2).
- **Area Flux Mappers (AFM):** wide-swath column retrievals of XCH₄ (in ppb), which allow regional and national budget attribution.
:::

The full 27-row catalog is loaded from a sibling file ([`satellites_table.html`](satellites_table.html)) per the mystmd guide on [including tables from file](https://mystmd.org/guide/tables#include-tables-from-file).

:::{caution} Static-only rendering under mystmd `{include}`
mystmd's HTML sanitization strips `<script>` tags from included content, so the filter buttons (Past / Present / Future, PSI / AFM) and the search input render as inert controls, so all 27 rows are always visible. The legacy notebook cell rendered the same HTML inside a sandboxed iframe where the JS *did* run. Restoring that interactive view would need either embedding via `srcdoc=` or keeping a one-cell `.ipynb` companion, so for now we treat this as a static catalog.
:::

*MARS satellite constellation: past, present, and future missions tasked for methane retrieval, with spatial / spectral / SNR characteristics and per-row references into `references.bib`.*

:::{include} satellites_table.html
:::

## Notes

:::{important} Detection philosophy
The two categories reflect different retrieval strategies.

- PSI instruments use high spatial resolution to spatially resolve individual facility plumes, with SNR and spectral resolution tuned to the 1.65 µm SWIR absorption feature.
- AFM instruments retrieve column-averaged dry-air mole fractions (XCH₄ in ppb) across wide swaths, enabling regional budget inversion.
:::

:::{note} Spectral windows
Nearly all instruments use either the 1.60-1.68 µm window (lower absorption depth, cleaner for point-source retrieval) or the 2.3 µm band (deeper absorption, preferred for regional XCH₄ columns, used by TROPOMI/Sentinel-5; see {cite:p}`s5p_tropomi`). MERLIN ({cite:p}`merlin`) is the only one that uses an IPDA lidar with matched on/off wavelengths at 1645 nm instead of passive solar backscatter.
:::

:::{caution} Caveats
- SNR figures are scene- and band-dependent; many instruments publish full spectrally-resolved SNR curves.
- Revisit times for tasked instruments (GHGSat {cite:p}`ghgsat`, PRISMA {cite:p}`prisma`, Carbon Mapper {cite:p}`carbon_mapper`) depend on operator scheduling.
- Future-mission specs (SBG {cite:p}`sbg`, CHIME {cite:p}`chime`, CO2M {cite:p}`co2m`, MERLIN {cite:p}`merlin`, TANGO {cite:p}`tango`) are from pre-launch design documents and subject to revision.
- GOSAT-GW ({cite:p}`gosat_gw`) launched in June 2025; its precision is a pre-launch figure.
- EMIT ({cite:p}`emit`) revisit is irregular because of ISS precession drift, and coverage varies from 1-4 passes/month depending on latitude.
:::

## Sources of the detection limits

The satellites of [10.3 Who sees what](#ftm-who-sees-what) have the same numbers here as there. A limit depends on the wind, the ground, and on whether someone knows where to look, so each one is a range.

| Satellite | Numbers | Source |
|---|---|---|
| Sentinel-2 | plumes above 1 to 25 t/h | {cite:p}`sherwin2024,jacob2022` |
| GHGSat | half seen at 99 kg/h (targeted) and 460 kg/h (survey) | {cite:p}`ramier2026` |
| GHGSat | spectral resolution | {cite:p}`jacob2022` |
| Carbon Mapper (Tanager-1) | swath, spectral resolution, 64 to 126 kg/h | {cite:p}`duren2025` |
| EnMAP, PRISMA | about 1,000 kg/h; 414 to 2,000 kg/h | {cite:p}`sherwin2024,jacob2022` |
| EMIT | swath of 80 km | [Thorpe et al. (2023)](https://doi.org/10.1126/sciadv.adh2391) |
| EMIT | half seen at 700 kg/h (targeted) and 2,220 kg/h (survey) | [Jervis (2025), slides](https://ceos.org/document_management/Virtual_Constellations/AC-VC/Meetings/AC-VC-21/Presentations/IWGGGMS-21%20ACVC%20Joint%20Meeting/1.05_Jervis.pdf) |
| MethaneSAT | pixel, swath, resolution, precision, 500 kg/h in low wind | {cite:p}`guanter2025,chanmiller2026` |
| GOSAT | spacing, precision | {cite:p}`jacob2022` |
| TROPOMI | pixel, precision, 8 to 25 t/h | {cite:p}`schuit2023,jacob2022` |
| GOSAT-GW | launch, instrument, bands, pixels, swaths | {cite:p}`gosat_gw` |

## References

Per-row citations are indexed in the table's `Ref` column. Full bibliographic entries live in `docs/references.bib`; the keys used here are: {cite:p}`landsat45,landsat7,sentinel2,ghgsat,landsat89,carbon_mapper,gaofen5,ziyuan1,enmap,prisma,emit,viirs,sentinel3,goes_abi,mtg,tango,co2image,sbg,chime,sciamachy,methanesat,gosat,s5p_tropomi,gosat_gw,s5_metop_sg,co2m,merlin`.
