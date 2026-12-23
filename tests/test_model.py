import numpy as np
import pytest

from chooser.features import FAMILIES
from chooser.model import (
    Blend,
    FormModel,
    TreeModel,
    market_probability,
    race_codes,
    race_losses,
    race_softmax,
    win_share,
)


@pytest.fixture(scope="module")
def split(features):
    train, test = features["race_id"] < 550, features["race_id"] >= 550
    return features[train].reset_index(drop=True), features[test].reset_index(drop=True)


def loss(p, races):
    return race_losses(p, win_share(races), race_codes(races["race_id"])).mean()


@pytest.mark.parametrize("make_model", [FormModel, TreeModel])
def test_models_beat_guessing_and_add_up_to_one(split, make_model):
    train, test = split
    codes = race_codes(test["race_id"])
    p = make_model().fit(train).predict(test)
    assert np.allclose(np.bincount(codes, p), 1) and (p > 0).all()
    assert loss(p, test) < loss(1 / np.bincount(codes)[codes], test)


def test_softmax_survives_extreme_scores():
    p = race_softmax([1000.0, 0.0, -1000.0, 5.0], np.array([0, 0, 0, 1]))
    assert np.allclose(p, [1, 0, 0, 1])


def test_a_bigger_penalty_gives_smaller_weights(split):
    small, large = (np.abs(FormModel(p).fit(split[0]).weights).sum() for p in (1, 100))
    assert large < small


def test_market_margin_is_removed(features):
    race = features[features["race_id"] == 5]
    raw = 1 / race["sp"]
    assert np.allclose(market_probability(race), raw / raw.sum())


def test_blend_does_no_worse_than_the_market_where_it_was_fitted(split):
    train, _ = split
    form = FormModel().fit(train).predict(train)
    blended = Blend().fit(train, form).predict(train, form)
    assert loss(blended, train) <= loss(market_probability(train), train) + 1e-3


def test_dead_heat_is_shared(features):
    race = features[features["race_id"] == 5].copy()
    race["won"] = [True, True] + [False] * (len(race) - 2)
    assert win_share(race)[:3].tolist() == [0.5, 0.5, 0.0]


def test_reasons_multiply_up_to_the_odds(split):
    """The explanation is the model itself, so it must reproduce the prediction."""
    train, test = split
    model = FormModel().fit(train)
    race = test[test["race_id"] == test["race_id"].iloc[0]]
    reasons, p = model.reasons(race), model.predict(race)
    assert list(reasons) == list(FAMILIES)
    product = reasons.prod(axis=1).to_numpy()
    assert np.allclose(product / product.sum(), p)
