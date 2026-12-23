"""Turn raw results into features that were knowable before each race.

Every figure uses earlier days only. The starting price is never a feature, so the model
has to earn its opinion without copying the market.
"""

import numpy as np
import pandas as pd

GOING_WORDS = [  # checked in order, so longer phrases come before the words inside them
    ("heavy", 5), ("yielding to soft", 4), ("good to soft", 3), ("good to yielding", 3),
    ("yielding", 3), ("good to firm", 1), ("soft", 4), ("slow", 4), ("holding", 4),
    ("firm", 0), ("hard", 0), ("good", 2), ("standard", 2),
]  # fmt: skip

FAMILIES = {
    "Ratings": ["rating_best", "rating_3", "rating_last", "official_rating"],
    "Recent form": ["beat_3", "win_rate"],
    "Jumping": ["completion"],
    "Age and weight": ["age", "weight"],
    "Course, distance and ground": ["course_fit", "distance_fit", "ground_fit"],
    "Jockey and trainer": ["jockey_rate", "trainer_rate"],
}
FEATURES = [name for names in FAMILIES.values() for name in names]


def going_number(text: str) -> float:
    """Map a going description to 0 (firm) to 5 (heavy)."""
    text = str(text).lower()
    for words, number in GOING_WORDS:
        if words in text:
            return float(number)
    return np.nan


def _past_rate(df, key, days, prior_rate, prior_weight) -> pd.Series:
    """Win rate of each `key` over the previous `days`, excluding today.

    Small samples are pulled towards `prior_rate`, so one lucky ride does not look like genius.
    """
    daily = df.groupby([key, "date"])["won"].agg(["sum", "count"]).reset_index()
    rolled = (
        daily.set_index("date")
        .groupby(key)[["sum", "count"]]
        .rolling(f"{days}D", closed="left")
        .sum()
        .fillna(0)
    )
    rate = (rolled["sum"] + prior_rate * prior_weight) / (rolled["count"] + prior_weight)
    keys = pd.MultiIndex.from_frame(df[[key, "date"]])
    return pd.Series(rate.reindex(keys).to_numpy(), index=df.index)


def build_features(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the graded races in `runs`, with one column per name in FEATURES.

    `runs` must hold the whole careers of the horses involved, not only the graded races.
    """
    df = runs.sort_values(["date", "race_id", "horse"], kind="stable").reset_index(drop=True)
    horse = df["horse_key"]
    # Share of rivals beaten: 1 for the winner, 0 for last or not finishing.
    beaten = (df["field_size"] - df["position"]) / (df["field_size"] - 1).clip(lower=1)
    df["beat"] = beaten.clip(0, 1).fillna(0.0)
    past = df.groupby("horse_key", sort=False)
    last_beat, last_rating = past["beat"].shift(), past["rpr"].shift()

    def rolling(values, window, how):
        rolled = values.groupby(horse, sort=False).rolling(window, min_periods=1).agg(how)
        return rolled.reset_index(level=0, drop=True).reindex(df.index)

    def total_before(values, keys=horse):
        values = values.astype(float)
        return values.groupby(keys, sort=False).cumsum() - values

    df["runs"] = past.cumcount()
    df["days_off"] = (df["date"] - past["date"].shift()).dt.days
    df["rating_last"] = last_rating
    df["rating_3"] = rolling(last_rating, 3, "mean")
    df["rating_best"] = rolling(last_rating, 8, "max")
    df["beat_3"] = rolling(last_beat, 3, "mean")
    df["win_rate"] = (total_before(df["won"]) + 0.5) / (df["runs"] + 5)

    chase = df["race_type"].eq("Chase")
    df["chase_runs"] = total_before(chase)
    df["completion"] = (total_before(chase & df["position"].notna()) + 4) / (df["chase_runs"] + 5)

    # Results in similar conditions compared with the horse's results overall. A horse with
    # few such runs stays close to zero.
    overall = (total_before(df["beat"]) + 1) / (df["runs"] + 2)
    going = df["going_text"].map({t: going_number(t) for t in df["going_text"].unique()})
    conditions = {
        "course_fit": df["course"],
        "distance_fit": pd.cut(df["distance"], [0, 18.5, 21.9, 26.5, 99], labels=False),
        "ground_fit": pd.cut(going.fillna(2), [-1, 2.5, 3.5, 6], labels=False),
    }
    for name, condition in conditions.items():
        keys = [horse, condition]
        similar_runs = df.groupby(keys, sort=False).cumcount()
        similar = (total_before(df["beat"], keys) + overall * 2) / (similar_runs + 2)
        df[name] = similar - overall

    races = df[df["graded"] & chase].copy()
    # Records in these big races only, over three years.
    races["jockey_rate"] = _past_rate(races, "jockey_key", 1095, 0.13, 15)
    races["trainer_rate"] = _past_rate(races, "trainer_key", 1095, 0.13, 15)
    return races.reset_index(drop=True)


def versus_field(races: pd.DataFrame) -> pd.DataFrame:
    """Each feature minus the average of the field, because a race is a contest.

    A missing figure counts as average.
    """
    values = races[FEATURES].astype(float)
    return (values - values.groupby(races["race_id"]).transform("mean")).fillna(0.0)
