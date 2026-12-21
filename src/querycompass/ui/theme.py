"""Design tokens and the dashboard's CSS. Every colour, size and space used by the UI comes from here.

The same colours are repeated in .streamlit/config.toml (Streamlit reads the theme from there);
tests/test_ui_theme.py fails if the two drift apart. Only data-testid selectors are used for
Streamlit's own elements; classes starting with qc- belong to the HTML written in components.py.
"""

from __future__ import annotations

from string import Template

import streamlit as st

# Colour tokens. Contrast of each text pairing is checked in tests/test_ui_theme.py (WCAG AA).
CANVAS = "#F5F6F7"
SURFACE = "#FFFFFF"
INK = "#171A1F"
INK_2 = "#505762"
RULE = "#DADEE3"
ACCENT = "#0F766E"  # one meaning everywhere: this changed, or this passed
ACCENT_TINT = "#E3F1EF"
WARNING = "#8F5F00"  # the only other hue: a measured regression
WARNING_TINT = "#F8EFD8"

FONT_SANS = "Instrument Sans"
FONT_MONO = "Spline Sans Mono"  # numbers, SQL and identifiers only, never labels

# Spacing on an 8px grid (4px for hairline gaps) and the type scale, in px.
SPACE = {1: 4, 2: 8, 3: 16, 4: 24, 5: 32, 6: 48}
TEXT = {"caption": 12, "table": 13, "body": 14, "heading": 16, "title": 20}
RADIUS = 4
CONTENT_WIDTH = 1280

CSS = Template(
    """
[data-testid="stToolbar"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] {
  max-width: ${width}px; padding: ${s3}px ${s5}px ${s6}px; }
[data-testid="stApp"] { font-variant-numeric: tabular-nums; }
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3 {
  font-weight: 600; letter-spacing: 0; padding: 0; }
[data-testid="stApp"] h2 { font-size: ${heading}px; line-height: ${s4}px; margin: ${s3}px 0 ${s1}px; }
:focus-visible { outline: 2px solid ${accent}; outline-offset: 2px; }

.qc-num, .qc-code, .qc-node-meta { font-family: "${mono}", monospace; font-variant-numeric: tabular-nums; }
.qc-muted { color: ${ink2}; }

.qc-brand { display: flex; align-items: center; gap: ${s2}px; font-size: ${heading}px;
  font-weight: 600; white-space: nowrap; }
.qc-logo { width: 10px; height: 10px; border: 2px solid ${accent}; transform: rotate(45deg);
  margin: 0 ${s1}px; flex: none; }
.qc-tag { font-size: ${caption}px; font-weight: 500; color: ${ink2}; border-left: 1px solid ${rule};
  padding-left: ${s2}px; }
.qc-meta { font-size: ${table}px; color: ${ink2}; }
.qc-meta b { color: ${ink}; font-weight: 500; }
.qc-right { text-align: right; }
[data-testid="stPageLink-NavLink"], .qc-nav-current { padding: ${s1}px 0; border-radius: 0; min-height: 0;
  background: transparent !important; border-bottom: 2px solid transparent; }
[data-testid="stPageLink-NavLink"] p { font-size: ${body}px; font-weight: 500; color: ${ink2}; }
[data-testid="stPageLink-NavLink"]:hover p { color: ${ink}; }
.qc-nav-current { display: inline-block; font-size: ${body}px; font-weight: 600; line-height: ${s4}px;
  border-bottom-color: ${accent}; white-space: nowrap; }
.qc-line { border-bottom: 1px solid ${rule}; margin: 0; }

.qc-intro { margin: ${s4}px 0 ${s1}px; }
.qc-title { font-size: ${title}px; font-weight: 600; line-height: ${s5}px; }
.qc-lede { font-size: ${body}px; color: ${ink2}; max-width: 760px; margin-top: ${s1}px; }
.qc-fig { font-variant-numeric: tabular-nums; }
.qc-card { background: ${surface}; border: 1px solid ${rule}; border-radius: ${radius}px;
  padding: ${s3}px ${s4}px; }

.qc-strip { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; background: ${surface};
  border: 1px solid ${rule}; border-radius: ${radius}px; margin: ${s3}px 0; }
.qc-cell { padding: ${s3}px ${s4}px; border-left: 1px solid ${rule}; min-width: 0; }
.qc-cell:first-child { border-left: 0; }
.qc-cell-label { font-size: ${table}px; color: ${ink2}; }
.qc-cell-value { font-size: ${title}px; font-weight: 600; margin-top: ${s1}px; white-space: nowrap; }
.qc-cell-sub { font-size: ${caption}px; color: ${ink2}; margin-top: ${s1}px; }
.qc-cell-wide { grid-column: span 2; }
.qc-strip.is-compact .qc-cell-value { font-size: ${heading}px; }
.qc-cell-value.qc-stmt { font-family: "${mono}", monospace; font-size: ${table}px; font-weight: 400;
  white-space: pre-wrap; word-break: break-word; line-height: ${s3}px; margin-top: ${s2}px; }

.qc-code { background: ${surface}; border: 1px solid ${rule}; border-radius: ${radius}px;
  padding: ${s3}px; font-size: ${table}px; line-height: ${s3}px; white-space: pre-wrap; margin: 0; }
.qc-panel-title { font-size: ${heading}px; font-weight: 600; margin: ${s3}px 0 ${s2}px; }
.qc-card .qc-panel-title { margin-top: 0; }
.qc-card .qc-code { border: 0; padding: 0; }
.qc-facts { display: grid; grid-template-columns: max-content 1fr; gap: ${s1}px ${s3}px;
  font-size: ${table}px; margin: 0; }
.qc-facts dt { color: ${ink2}; }
.qc-facts dd { margin: 0; }

.qc-plan { border-left: 1px solid ${rule}; padding-left: ${s3}px; }
.qc-node { background: ${surface}; border: 1px solid ${rule}; border-radius: ${radius}px;
  padding: ${s2}px ${s3}px; margin-bottom: ${s2}px; }
.qc-node.is-changed { border-color: ${accent}; border-left-width: 3px; }
.qc-node-title { font-size: ${body}px; font-weight: 600; }
.qc-node-title .qc-rel { font-weight: 400; color: ${ink2}; }
.qc-node-meta { display: flex; gap: ${s3}px; font-size: ${caption}px; color: ${ink2}; margin: ${s1}px 0 ${s2}px; }
.qc-rule { height: ${s1}px; background: ${rule}; border-radius: 2px; }
.qc-rule > i { display: block; height: 100%; background: ${ink2}; border-radius: 2px; }
.qc-node.is-changed .qc-rule > i { background: ${accent}; }
.qc-plan-head { font-size: ${heading}px; font-weight: 600; margin: 0 0 ${s1}px; }
.qc-plan-sub { font-size: ${table}px; color: ${ink2}; margin-bottom: ${s3}px; }

.qc-chip { display: inline-flex; align-items: center; gap: ${s2}px; font-size: ${caption}px;
  font-weight: 500; padding: 2px ${s2}px; border: 1px solid ${rule}; border-radius: ${radius}px;
  background: ${surface}; color: ${ink2}; white-space: nowrap; }
.qc-chip.is-passed { color: ${accent}; border-color: ${accent}; background: ${accent_tint}; }
.qc-chip.is-regressed { color: ${warning}; border-color: ${warning}; background: ${warning_tint}; }
.qc-mark { display: inline-block; width: ${s2}px; height: ${s2}px; box-sizing: border-box; flex: none; }
.qc-mark.is-passed { background: ${accent}; border-radius: 50%; }
.qc-mark.is-held { background: ${surface}; border: 2px solid ${ink2}; border-radius: 50%; }
.qc-mark.is-regressed { background: ${warning}; transform: rotate(45deg) scale(0.9); }

.qc-gate { background: ${surface}; border: 1px solid ${rule}; border-radius: ${radius}px;
  padding: ${s3}px ${s4}px; margin: ${s3}px 0; }
.qc-gate-grid { display: grid; grid-template-columns: max-content 1fr; column-gap: ${s5}px; padding-top: ${s4}px; }
.qc-gate-labels div { display: flex; align-items: center; font-size: ${table}px; color: ${ink2}; white-space: nowrap; }
.qc-plot { position: relative; }
.qc-zone { position: absolute; left: 0; top: -${s3}px; bottom: ${s4}px; background: ${canvas}; }
.qc-zone span { position: absolute; left: ${s2}px; top: ${s1}px; font-size: ${caption}px; color: ${ink2}; }
.qc-gate-labels b { font-weight: 600; color: ${ink}; margin-left: ${s2}px; }
.qc-lane { position: relative; }
.qc-lane::before { content: ""; position: absolute; left: 0; right: 0; top: 50%; border-top: 1px solid ${rule}; }
.qc-dot { position: absolute; transform: translate(-50%, -50%); line-height: 0; }
.qc-dot .qc-mark { width: ${s3}px; height: ${s3}px; }
.qc-axis { position: relative; height: ${s4}px; }
.qc-axis span { position: absolute; top: ${s1}px; transform: translateX(-50%); font-size: ${caption}px; color: ${ink2}; }
.qc-threshold { position: absolute; top: -${s3}px; bottom: ${s4}px; border-left: 2px solid ${ink}; }
.qc-threshold span { position: absolute; top: -${s2}px; right: ${s2}px; transform: translateY(-100%);
  font-size: ${caption}px; font-weight: 500; white-space: nowrap; }
.qc-gate-legend { display: flex; gap: ${s3}px; margin-top: ${s2}px; flex-wrap: wrap; }

.qc-empty { background: ${surface}; border: 1px solid ${rule}; border-radius: ${radius}px;
  padding: ${s4}px; margin: ${s3}px 0; max-width: 640px; }
.qc-empty-title { font-size: ${heading}px; font-weight: 600; margin-bottom: ${s1}px; }
.qc-empty code { font-family: "${mono}", monospace; font-size: ${table}px; }
"""
)


def css() -> str:
    """The stylesheet with the tokens filled in."""
    return CSS.substitute(
        {f"s{k}": v for k, v in SPACE.items()}
        | TEXT
        | {
            "width": CONTENT_WIDTH,
            "radius": RADIUS,
            "accent": ACCENT,
            "accent_tint": ACCENT_TINT,
            "warning": WARNING,
            "warning_tint": WARNING_TINT,
            "surface": SURFACE,
            "canvas": CANVAS,
            "ink": INK,
            "ink2": INK_2,
            "rule": RULE,
            "mono": FONT_MONO,
            "sans": FONT_SANS,
        }
    )


def inject() -> None:
    """Write the stylesheet into the page (once per run, from the entry point)."""
    st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)


def chart_config() -> dict:
    """Vega-Lite config so charts use the same fonts, rules and ink as the rest of the UI."""
    return {
        "background": SURFACE,
        "font": FONT_SANS,
        "view": {"stroke": RULE},
        "axis": {
            "labelColor": INK_2,
            "titleColor": INK_2,
            "labelFont": FONT_SANS,
            "titleFont": FONT_SANS,
            "labelFontSize": TEXT["caption"],
            "titleFontSize": TEXT["table"],
            "titleFontWeight": 400,
            "gridColor": RULE,
            "domainColor": RULE,
            "tickColor": RULE,
        },
        "legend": {
            "labelColor": INK,
            "titleColor": INK_2,
            "labelFont": FONT_SANS,
            "labelFontSize": TEXT["table"],
            "titleFontSize": TEXT["table"],
            "titleFontWeight": 400,
        },
    }
