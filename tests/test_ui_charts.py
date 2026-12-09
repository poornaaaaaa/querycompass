"""The predicted-vs-verified chart: every point must have a colour and a shape."""

import pandas as pd
import pytest

from querycompass.ui import charts, logic


def frame():
    rows = [
        ("a", 29.6, 6.5, 0.97, logic.PASSED),
        ("b", 3.1, 3.4, 0.84, logic.PASSED),
        ("c", 2.4, 0.8, 0.88, logic.REGRESSED),
    ]
    return pd.DataFrame(
        {
            "label": [r[0] for r in rows],
            "predicted": [r[1] for r in rows],
            "verified": [r[2] for r in rows],
            "confidence": [r[3] for r in rows],
            "status_label": [logic.STATUS_LABELS[r[4]] for r in rows],
        }
    )


def point_layer(spec):
    return next(layer for layer in spec["layer"] if layer["mark"]["type"] == "point")


def test_every_encoded_value_is_in_its_scale_domain():
    """A value missing from the domain gets no colour or shape, so the point silently disappears."""
    data = frame()
    layer = point_layer(
        charts.predicted_vs_verified(
            data, logic.worst_miss(data.to_dict("records"))
        ).to_dict()
    )
    for channel in ("color", "shape"):
        domain = layer["encoding"][channel]["scale"]["domain"]
        field = layer["encoding"][channel]["field"]
        assert set(data[field]) <= set(domain), channel


def test_axes_share_one_log_scale_that_contains_all_values_and_the_diagonal():
    data = frame()
    spec = charts.predicted_vs_verified(data, None).to_dict()
    x = point_layer(spec)["encoding"]["x"]["scale"]
    y = point_layer(spec)["encoding"]["y"]["scale"]
    assert x == y and x["type"] == "log"
    low, high = x["domain"]
    assert low <= data["verified"].min() and high >= data["predicted"].max()


def test_worst_miss_adds_a_text_layer_only_when_given():
    data = frame()
    without = charts.predicted_vs_verified(data, None).to_dict()["layer"]
    worst = logic.worst_miss(data.to_dict("records"))
    with_note = charts.predicted_vs_verified(data, worst).to_dict()["layer"]
    assert len(with_note) == len(without) + 1
    assert any(layer["mark"]["type"] == "text" for layer in with_note)
    assert worst["label"] == "a"


@pytest.mark.parametrize("bad", [logic.HELD_BACK])
def test_held_back_rows_are_not_a_drawn_status(bad):
    assert bad not in charts.DRAWN
