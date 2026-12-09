"""Theme tokens: config.toml matches theme.py, fonts are self-hosted, contrast is AA, CSS stays small."""

import re
import tomllib
from pathlib import Path

import pytest

from querycompass.ui import theme

ROOT = Path(__file__).resolve().parent.parent
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
STATIC = ROOT / "src" / "querycompass" / "ui" / "static"


def luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_config_toml_repeats_the_tokens():
    t = CONFIG["theme"]
    assert t["primaryColor"] == theme.ACCENT
    assert t["backgroundColor"] == theme.CANVAS
    assert t["secondaryBackgroundColor"] == theme.SURFACE
    assert t["textColor"] == theme.INK
    assert t["borderColor"] == theme.RULE
    assert t["font"] == theme.FONT_SANS
    assert t["codeFont"] == theme.FONT_MONO
    assert t["baseFontSize"] == theme.TEXT["body"]
    assert t["baseRadius"] == f"{theme.RADIUS}px"


def test_chrome_is_hidden_and_static_serving_is_on():
    assert CONFIG["client"]["toolbarMode"] == "minimal"
    assert CONFIG["server"]["enableStaticServing"] is True
    assert CONFIG["browser"]["gatherUsageStats"] is False


def test_fonts_are_self_hosted_with_licences():
    faces = CONFIG["theme"]["fontFaces"]
    assert {f["family"] for f in faces} == {theme.FONT_SANS, theme.FONT_MONO}
    for face in faces:
        assert face["url"].startswith("app/static/"), "fonts must not come from a CDN"
        assert (STATIC / face["url"].removeprefix("app/static/")).is_file()
    for licence in ("InstrumentSans-OFL.txt", "SplineSansMono-OFL.txt"):
        assert "SIL OPEN FONT LICENSE" in (STATIC / "fonts" / licence).read_text()


PAIRS = [
    (theme.INK, theme.CANVAS),
    (theme.INK, theme.SURFACE),
    (theme.INK_2, theme.CANVAS),
    (theme.INK_2, theme.SURFACE),
    (theme.ACCENT, theme.SURFACE),
    (theme.ACCENT, theme.ACCENT_TINT),
    (theme.WARNING, theme.SURFACE),
    (theme.WARNING, theme.WARNING_TINT),
]


@pytest.mark.parametrize(("fg", "bg"), PAIRS)
def test_text_contrast_is_at_least_aa(fg, bg):
    assert contrast(fg, bg) >= 4.5


def test_css_uses_only_token_colours_and_no_decoration():
    css = theme.css()
    tokens = {
        v.lower()
        for k, v in vars(theme).items()
        if k.isupper() and isinstance(v, str) and v.startswith("#")
    }
    assert {c.lower() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", css)} <= tokens
    assert "gradient" not in css and "shadow" not in css and "$" not in css


def test_css_is_short_and_avoids_generated_class_names():
    assert len(theme.CSS.template.strip().splitlines()) < 150
    assert not re.search(r"\.(st-|css-|e[0-9a-z]{7,})", theme.css())
    assert "data-testid" in theme.css()


def test_spacing_is_on_the_eight_pixel_grid():
    assert all(v % 8 == 0 or v == 4 for v in theme.SPACE.values())
