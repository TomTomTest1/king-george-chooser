"""A small invented racing world, used only for tests. The project's results use real data."""

import numpy as np
import pandas as pd
import pytest

from chooser.features import build_features


def make_runs(races=700, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, 260)
    rows = []
    for race in range(races):
        field = rng.choice(260, size=rng.integers(6, 13), replace=False)
        strength = ability[field] + rng.gumbel(size=len(field))
        order = (-strength).argsort().argsort() + 1
        chance = np.exp(ability[field]) / np.exp(ability[field]).sum()
        for horse, place, p in zip(field, order, chance, strict=True):
            fell = place > 1 and rng.random() < 0.15
            rows.append(
                {
                    "race_id": race,
                    "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=race // 2),
                    "course": "Testbury",
                    "race_name": "Test Chase",
                    "race_type": "Chase",
                    "distance": float(rng.choice([16, 20, 24])),
                    "going_text": ["Good", "Soft", "Good To Soft"][race % 3],
                    "field_size": len(field),
                    "graded": True,
                    "horse": f"Horse {horse}",
                    "jockey": f"Jockey {horse % 25}",
                    "trainer": f"Trainer {horse % 15}",
                    "age": 7 + horse % 5,
                    "weight": 150 + horse % 18,
                    "official_rating": 130 + 8 * ability[horse] + rng.normal(0, 4),
                    "rpr": 130 + 8 * ability[horse] + rng.normal(0, 5),
                    "position": np.nan if fell else float(place),
                    "won": place == 1,
                    "sp": min(200.0, 1 / (p * 1.15)),
                }
            )
    df = pd.DataFrame(rows)
    return df.assign(**{f"{who}_key": df[who] for who in ("horse", "jockey", "trainer")})


@pytest.fixture(scope="session")
def runs():
    return make_runs()


@pytest.fixture(scope="session")
def features(runs):
    return build_features(runs)
