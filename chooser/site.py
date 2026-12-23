"""Build the interactive page. The data is written into the HTML, so it is one file."""

import json
from pathlib import Path

import pandas as pd

from chooser.king_george import CHECKPOINTS, FENCES, PULLED_UP_AT, REPLAY, readable

TEMPLATE = Path(__file__).resolve().parents[1] / "web" / "template.html"
FACTS = ["rating_best", "official_rating", "beat_3", "runs", "chase_runs", "days_off", "win_rate"]


def _number(value, digits=4):
    # NaN is not valid JSON, so missing values become null.
    return None if pd.isna(value) else round(float(value), digits)


def _runner(runner, reasons) -> dict:
    name = runner["name"]
    return {
        "horse": name,
        "number": int(runner["number"]),
        "jockey": readable(runner["jockey"]),
        "trainer": readable(runner["trainer"]),
        "age": int(runner["age"]),
        "weight": runner["weight_text"],
        "price": runner["price"],
        "form": _number(runner["form_probability"], 5),
        "market": _number(runner["market_probability"], 5),
        "position": _number(runner["position"], 0),
        "beaten_by": _number(runner["beaten_by"], 2),
        "gaps": REPLAY[name],
        "exit": PULLED_UP_AT.get(name),
        "why": [_number(value, 2) for value in reasons],
        "facts": {fact: _number(runner[fact], 3) for fact in FACTS},
    }


def build_payload(metrics, card, why, curves) -> dict:
    """Collect everything the page shows into plain lists and dictionaries."""
    ranked = card.sort_values("form_probability", ascending=False)
    return {
        "metrics": metrics,
        "families": list(why.columns),
        "fences": FENCES,
        "checkpoints": CHECKPOINTS[:-1],
        "runners": [_runner(runner, why.loc[index]) for index, runner in ranked.iterrows()],
        "calibration": {
            name: {column: list(curve[column].round(4)) for column in curve}
            for name, curve in curves.items()
        },
    }


def build_page(payload: dict, path: Path) -> None:
    data = json.dumps(payload, allow_nan=False, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    path.parent.mkdir(exist_ok=True)
    path.write_text(html, encoding="utf-8")
