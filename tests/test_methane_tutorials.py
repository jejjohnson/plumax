"""The tutorials in ``docs/methane/`` ask only for figures that their modules have.

A page names its figures in the JSON of an ``{anywidget}`` block, and the docs build
does not look inside it, so a wrong name would leave an empty box on the site.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs

FOLDER = Path(__file__).resolve().parents[1] / "docs/methane"
# the pages `ftm_<name>.md`, whose modules `figures/<name>.mjs` are written in geobench
TUTORIALS = (
    "blur_pixels_noise",
    "spectral_response",
    "who_sees_what",
)
WIDGET = re.compile(
    r"\{anywidget\} figures/([\w-]+)\.mjs\n.*?\n\n(\{.*?\n\})\n:::", re.DOTALL
)


def test_every_page_is_listed() -> None:
    pages = {page.stem.removeprefix("ftm_") for page in FOLDER.glob("ftm_*.md")}
    assert pages == set(TUTORIALS)


@pytest.mark.parametrize("name", TUTORIALS)
def test_a_tutorial_and_its_module_hold_the_same_figures(name: str) -> None:
    module = (FOLDER / "figures" / f"{name}.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^const FIGURES = \{(.*?)\};$", module, re.MULTILINE)
    assert listed is not None
    text = (FOLDER / f"ftm_{name}.md").read_text(encoding="utf-8")
    blocks = WIDGET.findall(text)
    assert len(blocks) == text.count("{anywidget}")
    asked = set()
    for source, model in blocks:
        assert source == name
        figure = json.loads(model)
        assert figure["alt"]
        asked.add(figure["figure"])
    assert asked == {one.strip() for one in listed[1].split(",")}
