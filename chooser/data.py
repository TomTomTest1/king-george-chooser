"""Download the real race results, tidy them and check them."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATASET = "deltaromeo/horse-racing-results-ukireland-2015-2025"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/raceform%2Fraceform.parquet"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "raceform.parquet"

COLUMNS = [
    "date", "course", "race_id", "race_name", "type", "dist", "going", "ran", "pos",
    "horse", "age", "wgt", "sp", "jockey", "trainer", "or", "rpr", "pattern",
]  # fmt: skip
FRACTIONS = {"¼": 0.25, "½": 0.5, "¾": 0.75}
NON_GB_IRE = re.compile(r"\((?!IRE\)|AW\)|July\))[A-Z]+\)")


def download(path: Path = RAW) -> Path:
    """Fetch the results file (about 115 MB). Kaggle needs no login for this public dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for block in response.iter_content(1 << 20):
                file.write(block)
    partial.replace(path)
    return path


def furlongs(text: str) -> float:
    """'4m2½f' becomes 34.5."""
    match = re.fullmatch(r"(?:(\d+)m)?(?:(\d*)([¼½¾])?f)?", str(text).strip())
    if not match or not match.group(0):
        return np.nan
    miles, whole, part = match.groups()
    return int(miles or 0) * 8 + int(whole or 0) + FRACTIONS.get(part, 0)


def decimal_odds(text: str) -> float:
    """'33/1' becomes 34.0 and '13/2F' becomes 7.5: the total returned for a stake of 1."""
    text = re.sub(r"[FJC]\d?$", "", str(text).strip())
    if text.lower() in {"evs", "evens", "even", "ev"}:
        return 2.0
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    return 1 + int(match.group(1)) / int(match.group(2)) if match else np.nan


def pounds(text: str) -> float:
    """'11-8' (stones and pounds) becomes 162."""
    match = re.fullmatch(r"(\d+)-(\d+)", str(text).strip())
    return int(match.group(1)) * 14 + int(match.group(2)) if match else np.nan


def name_key(name: str) -> str:
    """The source spells some names two ways, such as "D'allen" and "dAllen"."""
    return re.sub(r"[^a-z]", "", str(name).lower())


def _convert(column: pd.Series, function, kind=float) -> pd.Series:
    return column.map({value: function(value) for value in column.unique()}).astype(kind)


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per runner in every jumps race, with numbers as numbers."""
    df = raw[raw["type"].isin(["Chase", "Hurdle", "NH Flat"])]
    df = df[df["pos"].ne("-")]  # abandoned meetings and early declarations: nobody ran
    # A few race ids in the source are shared by two different races, so build our own.
    df = df.assign(race_id=df.groupby(["date", "course", "race_id", "race_name"]).ngroup())
    df = df.drop_duplicates(["race_id", "horse"])
    position = pd.to_numeric(df["pos"], errors="coerce")
    return pd.DataFrame(
        {
            "race_id": df["race_id"],
            "date": pd.to_datetime(df["date"]),
            "course": df["course"],
            "race_name": df["race_name"],
            "race_type": df["type"],
            "distance": _convert(df["dist"], furlongs),
            "going_text": df["going"].fillna(""),
            "field_size": df.groupby("race_id")["horse"].transform("size"),
            "graded": df["pattern"].astype(str).str.fullmatch(r"Grade [123]")
            & ~df["race_name"].str.contains("handicap", case=False),
            "horse": df["horse"],
            "jockey": df["jockey"],
            "trainer": df["trainer"],
            "horse_key": _convert(df["horse"], name_key, str),
            "jockey_key": _convert(df["jockey"], name_key, str),
            "trainer_key": _convert(df["trainer"], name_key, str),
            "age": df["age"].astype(float),
            "weight": _convert(df["wgt"], pounds),
            "official_rating": pd.to_numeric(df["or"], errors="coerce"),
            "rpr": pd.to_numeric(df["rpr"], errors="coerce"),
            "position": position.where(position > 0),
            "outcome": df["pos"],
            "won": position.eq(1),
            "sp": _convert(df["sp"], decimal_odds),
        }
    ).reset_index(drop=True)


def usable_chases(df: pd.DataFrame) -> pd.DataFrame:
    """British and Irish steeplechases where every runner has a price and somebody won."""
    foreign = df["course"].map({c: bool(NON_GB_IRE.search(c)) for c in df["course"].unique()})
    df = df[df["race_type"].eq("Chase") & ~foreign]
    races = df.groupby("race_id")
    priced = races["sp"].transform("count") == races["sp"].transform("size")
    # Prices should add up to a little over 1. Far outside that, some must be wrong.
    total = (1 / df["sp"]).groupby(df["race_id"]).transform("sum")
    sensible = total.between(1.0, 1.7)
    won = races["won"].transform("sum") > 0
    return df[priced & sensible & won & (df["field_size"] >= 3)]


def top_chases(df: pd.DataFrame) -> pd.DataFrame:
    """The small dataset the model learns from: Grade 1, 2 and 3 chases that are not handicaps.

    These are the races most like the King George, where the best horses meet at level weights.
    """
    return usable_chases(df)[lambda races: races["graded"]]


def careers(df: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Every jumps run by a horse that appears in `races`, to work out its form."""
    return df[df["horse_key"].isin(races["horse_key"])]


def check(df: pd.DataFrame) -> None:
    """Stop if the data looks wrong. There is no fallback to invented data."""
    problems = []
    if df.duplicated(["race_id", "horse"]).any():
        problems.append("a horse appears twice in a race")
    if df[["distance", "weight", "date"]].isna().mean().max() > 0.01:
        problems.append("distances, weights or dates could not be read")
    if not df["weight"].dropna().between(100, 200).all():
        problems.append("some weights are impossible")
    chases = usable_chases(df)
    if chases.groupby("race_id")["won"].sum().gt(1).mean() > 0.01:
        problems.append("too many races have more than one winner")
    margin = (1 / chases["sp"]).groupby(chases["race_id"]).sum()
    if not 1.05 < margin.median() < 1.4:
        problems.append(f"starting prices imply a median total of {margin.median():.2f}")
    if problems:
        raise ValueError("Data check failed: " + "; ".join(problems))


def load(until: str, path: Path = RAW) -> pd.DataFrame:
    """Results up to and including the day `until`. Anything later is never read in."""
    raw = pd.read_parquet(path, columns=COLUMNS)
    df = tidy(raw[pd.to_datetime(raw["date"]) <= until])
    check(df)
    return df
