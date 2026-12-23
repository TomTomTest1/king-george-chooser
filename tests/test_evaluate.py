import numpy as np
import pandas as pd
import pytest

from chooser.evaluate import betting_return, calibration, score_table, top_picks, walk_forward


@pytest.fixture
def two_races():
    return pd.DataFrame(
        {"race_id": [1, 1, 2, 2], "won": [True, False, False, True], "sp": [3.0, 1.5, 2.0, 2.0]}
    )


def test_log_loss_by_hand(two_races):
    table = score_table(
        two_races, {"Market": np.array([0.5] * 4), "Sharp": np.array([0.8, 0.2, 0.2, 0.8])}
    )
    assert table.loc["Market", "log_loss"] == pytest.approx(np.log(2))
    assert table.loc["Sharp", "gap"] == pytest.approx(np.log(0.5 / 0.8))


def test_betting_return_by_hand(two_races):
    result = betting_return(two_races, [True, False, True, False])
    assert result["bets"] == 2
    assert result["return"] == pytest.approx(0.5)  # £2 staked, £3 returned


def test_top_picks_takes_one_runner_a_race(two_races):
    assert top_picks([0.6, 0.4, 0.1, 0.9], two_races["race_id"]).tolist() == [
        True,
        False,
        False,
        True,
    ]


def test_calibration_counts_every_runner():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.5, 5000)
    table = calibration(p, rng.random(5000) < p)
    assert table["runners"].sum() == 5000
    assert (table["predicted"] - table["actual"]).abs().max() < 0.06


def test_walk_forward_trains_only_on_earlier_years():
    seen = {}

    class Spy:
        def fit(self, races):
            self.latest = races["date"].dt.year.max()
            return self

        def predict(self, races):
            seen[int(races["date"].dt.year.iloc[0])] = int(self.latest)
            return np.ones(len(races))

    dates = pd.to_datetime([f"{year}-06-01" for year in range(2018, 2023)])
    out = walk_forward(pd.DataFrame({"date": dates}), [2021, 2022], Spy)
    assert seen == {2021: 2020, 2022: 2021}
    assert np.isnan(out[:3]).all() and (out[3:] == 1).all()
