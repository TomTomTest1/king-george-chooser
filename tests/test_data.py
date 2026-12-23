import numpy as np
import pandas as pd
import pytest

from chooser.data import careers, check, decimal_odds, furlongs, name_key, pounds, tidy, top_chases


@pytest.mark.parametrize(
    ("function", "text", "value"),
    [
        (furlongs, "4m2½f", 34.5),
        (furlongs, "2m", 16),
        (furlongs, "2m½f", 16.5),
        (furlongs, "7½f", 7.5),
        (decimal_odds, "33/1", 34),
        (decimal_odds, "13/2F", 7.5),
        (decimal_odds, "100/30", 1 + 100 / 30),
        (decimal_odds, "EvensF", 2),
        (pounds, "11-8", 162),
    ],
)
def test_reading_racing_notation(function, text, value):
    assert function(text) == pytest.approx(value)


def test_unreadable_values_are_missing_and_not_zero():
    assert np.isnan(furlongs("")) and np.isnan(decimal_odds("nan")) and np.isnan(pounds("-"))


def test_names_spelled_two_ways_match():
    assert name_key("Celebre D'Allen (FR)") == name_key("Celebre dAllen (FR)")


def raw_race(course="Kempton", race_id=1, date="2025-04-05", **changes):
    race = {
        "date": date, "course": course, "race_id": race_id, "race_name": "A Chase",
        "pattern": "Grade 1", "type": "Chase", "dist": "3m",
        "going": "Good", "ran": 4, "pos": ["1", "2", "PU", "3"],
        "horse": ["A", "B", "C", "D"], "age": 8, "wgt": "11-0",
        "sp": ["2/1F", "3/1", "4/1", "7/2"], "jockey": "J", "trainer": "T", "or": "–", "rpr": "120",
    }  # fmt: skip
    return pd.DataFrame({**race, **changes})


def test_tidy_keeps_non_finishers_without_a_position():
    df = tidy(raw_race())
    assert df["won"].tolist() == [True, False, False, False]
    assert np.isnan(df["position"][2]) and df["field_size"].eq(4).all()


def test_two_races_sharing_an_id_are_kept_apart():
    df = tidy(pd.concat([raw_race(), raw_race(course="Ayr", date="2025-04-06")]))
    assert df["race_id"].nunique() == 2


def test_abandoned_races_are_dropped():
    assert tidy(raw_race(pos=["-"] * 4, wgt="0-0")).empty


def test_only_top_british_and_irish_chases_are_used():
    races = [
        raw_race(),
        raw_race(course="Cork (IRE)", race_id=2),
        raw_race(course="Auteuil (FR)", race_id=3),
        raw_race(race_id=4, date="2025-04-06", type="Hurdle"),
        raw_race(race_id=5, date="2025-04-07", sp=["2/1", "3/1", None, "7/2"]),
        raw_race(race_id=6, date="2025-04-08", race_name="A Handicap Chase"),
        raw_race(race_id=7, date="2025-04-09", pattern=None),
    ]
    used = top_chases(tidy(pd.concat(races)))
    assert set(used["course"]) == {"Kempton", "Cork (IRE)"} and used["race_id"].nunique() == 2


def test_careers_keep_every_run_of_the_horses_involved():
    minor = raw_race(race_id=2, date="2025-01-01", pattern=None, horse=["A", "B", "X", "Y"])
    runs = tidy(pd.concat([raw_race(), minor]))
    kept = careers(runs, top_chases(runs))
    assert len(kept) == 6 and not {"X", "Y"} & set(kept["horse"])


def test_check_stops_on_bad_data():
    good = tidy(raw_race())
    with pytest.raises(ValueError, match="weights are impossible"):
        check(good.assign(weight=0.0))
    with pytest.raises(ValueError, match="twice"):
        check(pd.concat([good, good]))
