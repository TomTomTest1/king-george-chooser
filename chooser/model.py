"""The models. All of them give each race a set of win probabilities that adds up to one."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from chooser.features import FAMILIES, versus_field


def race_codes(race_id) -> np.ndarray:
    return pd.factorize(np.asarray(race_id))[0]


def race_softmax(scores, codes) -> np.ndarray:
    """Turn scores into probabilities that add up to one within each race."""
    scores = np.asarray(scores, dtype=float)
    top = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(top, codes, scores)
    weights = np.exp(scores - top[codes])
    return weights / np.bincount(codes, weights)[codes]


def win_share(df) -> np.ndarray:
    """1 for the winner and 0 for the rest. A dead heat is shared."""
    won = df["won"].to_numpy(dtype=float)
    codes = race_codes(df["race_id"])
    return won / np.bincount(codes, won)[codes]


def race_losses(probability, share, codes) -> np.ndarray:
    """Log loss of each race: minus the log of the probability given to the winner."""
    logs = np.log(np.clip(probability, 1e-12, 1))
    return -np.bincount(codes, share * logs)


def market_probability(df) -> np.ndarray:
    """Starting prices as probabilities, with the bookmakers' margin removed in proportion."""
    codes = race_codes(df["race_id"])
    raw = 1 / df["sp"].to_numpy(dtype=float)
    return raw / np.bincount(codes, raw)[codes]


def fit_race_weights(x, share, codes, penalty) -> np.ndarray:
    """Find the weights that give the actual winners the most probability.

    This is a conditional logit. `penalty` shrinks the weights, which stops a small dataset
    from producing wild ones.
    """

    def loss(weights):
        p = race_softmax(x @ weights, codes)
        value = race_losses(p, share, codes).sum() + penalty / 2 * weights @ weights
        return value, x.T @ (p - share) + penalty * weights

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


class FormModel:
    """A conditional logit on form only, with no betting odds.

    An ordinary classifier treats runners as unrelated. This one learns from whole races:
    which horse won, against the horses it actually faced.
    """

    def __init__(self, penalty=5.0):
        self.penalty = penalty

    def fit(self, races):
        x = versus_field(races)
        self.scale = x.std().to_numpy()
        self.weights = fit_race_weights(
            x.to_numpy() / self.scale, win_share(races), race_codes(races["race_id"]), self.penalty
        )
        return self

    def contributions(self, races) -> pd.DataFrame:
        """What each feature adds to each runner's score. The score is exactly their sum."""
        return versus_field(races) / self.scale * self.weights

    def predict(self, races) -> np.ndarray:
        scores = self.contributions(races).sum(axis=1)
        return race_softmax(scores, race_codes(races["race_id"]))

    def reasons(self, races) -> pd.DataFrame:
        """How much each group of features multiplies a horse's odds against an average rival."""
        parts = self.contributions(races)
        return pd.DataFrame(
            {name: np.exp(parts[cols].sum(axis=1)) for name, cols in FAMILIES.items()}
        )


class TreeModel:
    """LightGBM on the same features and the same race-by-race loss, as a challenger."""

    PARAMS = {
        "learning_rate": 0.04, "num_leaves": 6, "min_data_in_leaf": 60,
        "min_sum_hessian_in_leaf": 2.0, "feature_fraction": 0.6, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambda_l2": 10.0, "seed": 7, "deterministic": True,
        "force_row_wise": True, "verbose": -1,
    }  # fmt: skip

    def __init__(self, rounds=80):
        self.rounds = rounds

    def fit(self, races):
        codes, share = race_codes(races["race_id"]), win_share(races)

        def objective(scores, _):
            p = race_softmax(scores, codes)
            return p - share, np.maximum(p * (1 - p), 1e-6)

        data = lgb.Dataset(versus_field(races), share)
        self.booster = lgb.train({**self.PARAMS, "objective": objective}, data, self.rounds)
        return self

    def predict(self, races) -> np.ndarray:
        return race_softmax(self.booster.predict(versus_field(races)), race_codes(races["race_id"]))


class Blend:
    """Weighs up the market and the form model on the log scale (Benter's method).

    If the form weight is no better than zero, form adds nothing the price did not contain.
    """

    @staticmethod
    def _inputs(races, form):
        return np.column_stack([np.log(market_probability(races)), np.log(form)])

    def fit(self, races, form):
        codes = race_codes(races["race_id"])
        self.weights = fit_race_weights(self._inputs(races, form), win_share(races), codes, 1.0)
        return self

    def predict(self, races, form) -> np.ndarray:
        return race_softmax(self._inputs(races, form) @ self.weights, race_codes(races["race_id"]))
