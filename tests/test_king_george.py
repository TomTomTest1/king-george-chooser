import json
import re

import pandas as pd

from chooser import site
from chooser.king_george import CHECKPOINTS, FENCES, PULLED_UP_AT, REPLAY, is_king_george, readable
from chooser.model import FormModel, market_probability


def test_readable_names():
    assert readable("Joseph Patrick OBrien") == "Joseph Patrick O'Brien"
    assert readable("The Jukebox Man (IRE)") == "The Jukebox Man"


def test_only_the_2025_race_counts():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-12-26", "2024-12-26", "2025-12-26"]),
            "course": "Kempton",
            "race_name": ["Ladbrokes King George VI Chase", "King George VI Chase", "A Hurdle"],
        }
    )
    assert is_king_george(df).tolist() == [True, False, False]


def test_replay_has_a_position_for_every_checkpoint():
    assert all(len(gaps) == len(CHECKPOINTS) - 1 for gaps in REPLAY.values())
    for point in zip(*REPLAY.values(), strict=True):
        assert min(point) == 0  # somebody is always in front
    assert set(PULLED_UP_AT) <= set(REPLAY) and CHECKPOINTS[-2] == FENCES


def test_page_holds_valid_data(features, tmp_path):
    train, race = features[features["race_id"] < 600], features[features["race_id"] == 699]
    race = race.head(len(REPLAY)).reset_index(drop=True)
    model = FormModel().fit(train)
    card = race.assign(
        form_probability=model.predict(race), market_probability=market_probability(race),
        name=list(REPLAY)[: len(race)], number=range(1, len(race) + 1), weight_text="11-10",
        price="5/1", beaten_by=0.0,
    )  # fmt: skip
    payload = site.build_payload({"note": "</script>"}, card, model.reasons(card), {})
    site.build_page(payload, tmp_path / "docs" / "index.html")
    html = (tmp_path / "docs" / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (.*);\n", html).group(1))
    assert len(data["runners"]) == len(race)
    assert data["runners"][0]["form"] == max(r["form"] for r in data["runners"])
    assert html.count("</script>") == 1 and "/*DATA*/" not in html
