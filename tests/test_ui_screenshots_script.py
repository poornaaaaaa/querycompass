"""scripts/ui_screenshots.py: the --workload option picks a workload by its header label."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ui_screenshots.py"
spec = importlib.util.spec_from_file_location("ui_screenshots", SCRIPT)
assert spec is not None and spec.loader is not None
shots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shots)


class FakeLocator:
    def __init__(self, page, kind, count=1):
        self.page, self.kind, self._count = page, kind, count

    def count(self):
        return self._count

    @property
    def first(self):
        return self

    def click(self):
        self.page.clicks.append(self.kind)


class FakePage:
    def __init__(self, has_select_box):
        self.has_select_box = has_select_box
        self.clicks, self.roles, self.evaluated = [], [], []

    def wait_for_selector(self, selector, timeout):
        assert "stSelectbox" in selector and "stButtonGroup" in selector

    def get_by_role(self, role, name, exact=False):
        self.roles.append((role, name))
        if role == "combobox":
            return FakeLocator(self, role, 1 if self.has_select_box else 0)
        return FakeLocator(self, f"{role}:{name}")

    def evaluate(self, script):
        self.evaluated.append(script)

    def wait_for_timeout(self, ms):
        pass


def test_select_box_is_opened_and_the_labelled_option_chosen():
    page = FakePage(has_select_box=True)
    shots.choose_workload(page, "tpch_templates_seed42")
    assert page.clicks == ["combobox", "option:TPC-H, seed 42"]
    assert any("blur" in s for s in page.evaluated)  # no focused box in the picture


def test_two_workloads_are_buttons():
    page = FakePage(has_select_box=False)
    shots.choose_workload(page, "synthetic_skew_seed42")
    assert page.clicks == ["button:Synthetic, seed 42"]


def test_an_unformatted_name_is_used_as_is():
    page = FakePage(has_select_box=True)
    shots.choose_workload(page, "tpch")
    assert page.clicks == ["combobox", "option:tpch"]
