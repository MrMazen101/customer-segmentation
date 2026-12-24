from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from segments import PRODUCTS, Segmenter, channel_agreement, compare_sizes, load_data

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def customers():
    return load_data()


@pytest.fixture(scope="module")
def segmenter(customers):
    return Segmenter(2).fit(customers)


def test_removes_only_repeated_outliers(segmenter):
    assert list(segmenter.outliers_) == [65, 66, 75, 128, 154]


def test_two_segments_score_best(customers):
    assert compare_sizes(customers).idxmax() == 2


def test_segments_match_the_real_channel(customers, segmenter):
    assert channel_agreement(customers, segmenter) > 0.85


def test_segments_are_ordered_by_grocery(segmenter):
    assert segmenter.typical_spending()["Grocery"].is_monotonic_increasing


def test_predict_agrees_with_fitted_labels(customers, segmenter):
    kept = customers.loc[segmenter.labels_.index]
    assert np.array_equal(segmenter.predict(kept), segmenter.labels_)


def test_typical_customers_land_in_their_own_segment(segmenter):
    assert list(segmenter.predict(segmenter.typical_spending()[PRODUCTS])) == [0, 1]


def test_app_runs_and_reacts():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    for i, value in enumerate([3500, 7800, 12200, 870, 4700, 960]):
        app.number_input[i].set_value(value)
    assert app.run().metric[0].value == "Grocery buyers"
    for i, value in enumerate([8950, 2100, 2750, 2075, 350, 730]):
        app.number_input[i].set_value(value)
    assert app.run().metric[0].value == "Fresh-food buyers"
