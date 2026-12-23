"""The 2025 King George VI Chase, run at Kempton on Boxing Day."""

import re

import pandas as pd

from chooser.data import RAW, name_key

DATE = "2025-12-26"
FENCES = 18

# How far each horse was behind the leader, in lengths, at points in the race. The points are
# fences jumped, so 15.6 is on the final turn before the third last. The finishing figures are the
# official margins. The rest are estimates read from the published race notes, such as "led
# narrowly last" or "headed on turn before 3 out", and are used only to draw the replay.
CHECKPOINTS = [0, 2, 8, 12, 15, 15.6, 16, 17, 18, "finish"]
REPLAY = {
    "The Jukebox Man": [1, 1.5, 1.5, 1.5, 1, 0, 0, 0, 0.3],
    "Banbridge": [3, 4, 5, 4, 3.5, 3, 1.5, 0.8, 0],
    "Gaelic Warrior": [1.5, 2, 2, 2, 2, 1, 1, 0.6, 0.2],
    "Jango Baie": [3, 4, 4.5, 2.5, 2.5, 1.8, 1.2, 0.4, 0.6],
    "Djelo": [6, 8, 8, 9, 5, 4, 3, 4.5, 6],
    "Fact To File": [5, 7, 6, 6, 5.5, 4.5, 4.5, 6, 8],
    "Master Chewy": [7, 9, 9, 10, 10, 12, 16, 24, 31],
    "Il Est Francais": [0, 0, 0, 0, 0, 0.5, 4, 20, 20],
}
PULLED_UP_AT = {"Il Est Francais": 17}  # two out


def is_king_george(df) -> pd.Series:
    """The 2025 race only."""
    return (
        df["date"].eq(DATE)
        & df["course"].eq("Kempton")
        & df["race_name"].str.contains("King George VI Chase")
    )


def readable(name: str) -> str:
    """Drop the country code and put back apostrophes that the source leaves out."""
    name = re.sub(r"\s*\([A-Z]+\)$", "", name)
    return re.sub(r"\bO([A-Z][a-z])", r"O'\1", name)


def race_card(runners: pd.DataFrame) -> pd.DataFrame:
    """Add facts the model does not use: racecard number, price as printed and margins."""
    columns = ["date", "race_name", "horse", "num", "ovr_btn", "wgt", "sp"]
    raw = pd.read_parquet(RAW, columns=columns, filters=[("course", "==", "Kempton")])
    raw = raw.assign(horse_key=raw["horse"].map(name_key), date=pd.to_datetime(raw["date"]))
    raw = raw.rename(columns={"sp": "price", "wgt": "weight_text", "num": "number"})
    raw["beaten_by"] = pd.to_numeric(raw["ovr_btn"], errors="coerce")
    raw["price"] = raw["price"].str.replace(r"[FJC]\d?$", "", regex=True)
    keep = ["date", "race_name", "horse_key", "number", "price", "weight_text", "beaten_by"]
    card = runners.merge(
        raw[keep], on=["date", "race_name", "horse_key"], how="left", validate="one_to_one"
    )
    card["name"] = card["horse"].map(readable)
    if set(card["name"]) != set(REPLAY):
        raise ValueError("The runners do not match the replay notes")
    return card
