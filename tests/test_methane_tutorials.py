"""The tutorials in ``docs/methane/`` ask only for figures that they have.

A page names its figures in the JSON of an ``{anywidget}`` block, and the docs build
does not look inside it, so a wrong name would leave an empty box on the site.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs

METHANE = Path(__file__).resolve().parents[1] / "docs/methane"
# the pages `ftm_<name>.md`, each with its module `figures/<name>.mjs`, made in geobench
TUTORIALS = (
    "amortised",
    "area",
    "at_least_one",
    "backwards",
    "between_passes",
    "beyond_colour",
    "blur_pixels_noise",
    "boxes",
    "bright_deserts",
    "broken_plumes",
    "burn",
    "changing_leak",
    "clear_looks",
    "closures",
    "clusters",
    "conditions",
    "count_tanks",
    "covariance",
    "decide",
    "detection_curve",
    "drifting_rate",
    "eddy_memory",
    "effective_wind",
    "emission_maps",
    "emulator",
    "ensemble",
    "error_into_gas",
    "excursion",
    "fair",
    "film",
    "fit_plume",
    "five_models",
    "flat_prior",
    "flux_lines",
    "fools",
    "fools_back",
    "footprint",
    "forest",
    "found_leaking",
    "four_backgrounds",
    "from_above",
    "global_statistics",
    "globe",
    "ground_and_lid",
    "gusts_by_height",
    "haze",
    "heavy_tails",
    "hot_gas",
    "how_complete",
    "how_many_clusters",
    "how_many_particles",
    "implant",
    "isotopes",
    "labels",
    "large_eddies",
    "late_peak",
    "layers",
    "leaks_or_oh",
    "learned_ground",
    "learned_transport",
    "level_sets",
    "light_path",
    "line_by_line",
    "lines",
    "local_filter",
    "local_windows",
    "many_scenes",
    "many_sites",
    "many_sources",
    "mask_cost",
    "mass_enhancement",
    "matched_filter",
    "metered",
    "morphology",
    "neighbours",
    "network_masks",
    "new_country",
    "next_leak",
    "no_slopes",
    "nobody",
    "null",
    "on_and_off",
    "one_box",
    "one_each",
    "one_fit",
    "one_pass",
    "one_puff",
    "one_sets_off",
    "one_site",
    "one_slab",
    "one_threshold",
    "open_maps",
    "optimal_estimation",
    "other_bands",
    "pieces",
    "plume_formula",
    "plume_or_artefact",
    "positive",
    "posterior",
    "pretrain",
    "prior",
    "random_paths",
    "rate_or_wind",
    "ratio",
    "recharge",
    "reference_day",
    "regions",
    "same_hour",
    "scan_the_world",
    "score_masks",
    "seeds",
    "seen_k_of_n",
    "several_gases",
    "shape",
    "share_to_rate",
    "simulated_ground",
    "since_last_year",
    "six_letters",
    "slab_or_layers",
    "slopes",
    "smallest_plume",
    "smooth",
    "sources_and_oh",
    "sparse",
    "spectral_response",
    "stack_the_days",
    "sun_to_sensor",
    "target",
    "tile",
    "tip_and_cue",
    "together",
    "touching",
    "two_bands",
    "two_boxes",
    "two_leaks",
    "two_passes",
    "two_satellites",
    "two_thresholds",
    "unet",
    "units_and_sizes",
    "up_and_over",
    "voigt_tables",
    "wavy_axis",
    "what_a_cut_buys",
    "what_it_sees",
    "where",
    "where_it_bends",
    "which",
    "which_wind",
    "who_sees_what",
    "whole",
    "wind",
    "wind_cone",
    "wind_profile",
    "winds",
)
WIDGET = re.compile(
    r"^:::\{anywidget\} figures/(\w+)\.mjs\n:css: figures/start\.css\n\n(\{.*?\n\})\n:::$",
    re.MULTILINE | re.DOTALL,
)


def test_every_tutorial_is_listed() -> None:
    assert {p.stem for p in METHANE.glob("*.md")} == {f"ftm_{n}" for n in TUTORIALS}
    assert {p.stem for p in METHANE.glob("figures/*.mjs")} == set(TUTORIALS)


@pytest.mark.parametrize("name", TUTORIALS)
def test_a_tutorial_and_its_module_hold_the_same_figures(name: str) -> None:
    module = (METHANE / "figures" / f"{name}.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^const FIGURES = \{(.*?)\};$", module, re.MULTILINE)
    assert listed is not None
    text = (METHANE / f"ftm_{name}.md").read_text(encoding="utf-8")
    blocks = WIDGET.findall(text)
    assert len(blocks) == text.count("{anywidget}")
    figures = [json.loads(model) for source, model in blocks if source == name]
    assert len(figures) == len(blocks)
    assert all(figure["alt"] for figure in figures)
    assert {f["figure"] for f in figures} == {
        one.split(":")[0].strip() for one in listed[1].split(",")
    }


def test_every_reference_is_closed() -> None:
    """One missing brace in ``references.bib`` breaks the citations of every page."""
    entries = re.split(
        r"^(?=@)", (METHANE.parent / "references.bib").read_text(), flags=re.M
    )
    still_open = [e.split(",")[0] for e in entries[1:] if e.count("{") != e.count("}")]
    assert not still_open
