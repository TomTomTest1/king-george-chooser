import numpy as np
import pandas as pd
import pytest

from chooser.features import FEATURES, build_features, going_number, versus_field


@pytest.mark.parametrize(
    ("text", "number"),
    [("Good", 2), ("Good To Soft", 3), ("Soft", 4), ("Heavy", 5), ("Good To Firm", 1),
     ("Yielding To Soft", 4), ("Soft To Heavy", 5), ("Firm", 0)],
)  # fmt: skip
def test_going_number(text, number):
    assert going_number(text) == number


def test_changing_results_on_or_after_a_day_never_changes_that_days_features(runs):
    """The guard against leakage: rewrite the present and future, and compare the features."""
    cutoff = runs["date"].quantile(0.6)
    altered, later = runs.copy(), runs["date"] >= cutoff
    rng = np.random.default_rng(0)
    altered.loc[later, "position"] = rng.integers(1, 12, later.sum()).astype(float)
    altered.loc[later, "won"] = rng.random(later.sum()) < 0.3
    altered.loc[later, "rpr"] = 999.0
    altered.loc[later, "sp"] = 1.01
    before, after = build_features(runs), build_features(altered)
    known = before["date"] <= cutoff
    pd.testing.assert_frame_equal(before.loc[known, FEATURES], after.loc[known, FEATURES])


def test_starting_price_is_not_a_feature(runs):
    altered = build_features(runs.assign(sp=5.0))
    pd.testing.assert_frame_equal(build_features(runs)[FEATURES], altered[FEATURES])
    assert not {"sp", "position", "won", "rpr", "beat"} & set(FEATURES)


def test_form_figures_by_hand(features):
    horse = features[features["horse"] == features["horse"].iloc[0]].reset_index(drop=True)
    assert horse.loc[0, "runs"] == 0 and np.isnan(horse.loc[0, "beat_3"])
    assert horse.loc[1, "rating_last"] == horse.loc[0, "rpr"]
    assert horse.loc[4, "beat_3"] == pytest.approx(horse.loc[1:3, "beat"].mean())
    assert horse.loc[3, "rating_best"] == horse.loc[0:2, "rpr"].max()


def test_field_comparisons_average_to_zero_and_have_no_gaps(features):
    x = versus_field(features)
    assert not x.isna().any().any()
    assert x["weight"].groupby(features["race_id"]).mean().abs().max() < 1e-9
