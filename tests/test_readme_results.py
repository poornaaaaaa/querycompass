"""README.md must show the saved results and the ER diagram exactly as the files hold them."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "readme_results.py"
spec = importlib.util.spec_from_file_location("readme_results", SCRIPT)
assert spec is not None and spec.loader is not None
readme_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readme_results)

README = (ROOT / "README.md").read_text()


def test_results_block_equals_what_the_result_files_give():
    block = readme_results.render()
    assert block in README, (
        "README results are stale: run uv run python scripts/readme_results.py --write"
    )


def test_er_block_equals_docs_er_diagram():
    assert readme_results.er_block() in README, (
        "run uv run python scripts/readme_results.py --write"
    )


def test_results_come_first_and_sections_are_in_order():
    headings = re.findall(r"^## (.+)$", README, re.MULTILINE)
    assert headings[:5] == [
        "Results",
        "Architecture",
        "ER diagram",
        "Setup",
        "Limitations",
    ]
    assert "```mermaid\nflowchart" in README


def test_rendered_numbers_are_the_csv_values():
    """Spot checks against the raw CSV text, so a bug in render() cannot hide behind itself."""
    rows = readme_results.read("results.csv")
    whatif = next(
        r
        for r in rows
        if r["method"] == "hypopg_whatif"
        and r["budget_pct"] == "10"
        and r["direction"].startswith("synthetic")
    )
    block = readme_results.render()
    assert (
        f"| What-if (HypoPG) | 10% | {whatif['n_indexes']} | {float(whatif['workload_speedup']):.2f} |"
        in block
    )
    assert f"{float(whatif['spearman']):.3f}" in block
    summary = readme_results.read("verifier_summary.csv")
    assert all(f"{float(s['measured_total_speedup']):.2f}" in block for s in summary)


def test_proposed_equals_held_back_plus_rejected_plus_shown():
    block = readme_results.render()
    verifier = block[block.index("**Verifier.**") :]
    for line in verifier.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 9 and cells[1].endswith("%"):
            proposed, held, rejected, shown = map(int, cells[2:6])
            assert proposed == held + rejected + shown, line


def test_headline_results_are_the_final_scale_factor_1_run():
    """The protocol puts headline numbers at SF 1 only, so the README must read the final run."""
    assert readme_results.RESULTS == ROOT / "docs" / "results_sf1"
    assert "TPC-H at scale factor 1 " in README and "docs/results_sf1/" in README
    assert "not done yet" not in README


def test_replace_block_refuses_a_readme_without_markers():
    import pytest

    with pytest.raises(ValueError):
        readme_results.replace_block("no markers here", "x")


def test_prewarm_block_equals_what_the_rerun_files_give():
    block = readme_results.render_prewarm()
    assert block in README, (
        "README re-run tables are stale: run uv run python scripts/readme_results.py --write"
    )
    assert readme_results.PREWARM == ROOT / "docs" / "results_sf1_prewarm"


def test_prewarm_block_reads_the_rerun_not_the_headline_run():
    """The two runs measured the TPC-H what-if set at 10% differently; each block must show its own."""
    block = readme_results.render_prewarm()
    for folder, text in (
        (readme_results.RESULTS, readme_results.render()),
        (readme_results.PREWARM, block),
    ):
        row = next(
            r
            for r in readme_results.read("results.csv", folder)
            if r["method"] == "hypopg_whatif"
            and r["budget_pct"] == "10"
            and r["direction"].startswith("synthetic")
        )
        assert (
            f"| What-if (HypoPG) | 10% | {row['n_indexes']} | {float(row['workload_speedup']):.2f} |"
            in text
        )
    assert "**Ranking quality" not in block  # same labels and models: not repeated


def test_prewarm_proposed_equals_held_back_plus_rejected_plus_shown():
    block = readme_results.render_prewarm()
    rows = 0
    for line in block[block.index("**Verifier.**") :].splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 9 and cells[1].endswith("%"):
            proposed, held, rejected, shown = map(int, cells[2:6])
            assert proposed == held + rejected + shown, line
            rows += 1
    assert rows == 4


def test_readme_screenshots_exist():
    for name in re.findall(r"\]\((docs/screenshots/[^)]+)\)", README):
        assert (ROOT / name).is_file(), name
