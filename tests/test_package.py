"""Placeholder test: checks that the package and every pipeline stage can be imported."""

import importlib

import pytest

STAGES = [
    "collector",
    "workload",
    "candidates",
    "baselines",
    "labels",
    "features",
    "model",
    "selector",
    "verifier",
    "ui",
]


@pytest.mark.parametrize("stage", STAGES)
def test_stage_imports(stage):
    module = importlib.import_module(f"querycompass.{stage}")
    assert module.__doc__, f"querycompass.{stage} should have a docstring"
