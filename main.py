"""Run the whole project: data, features, model, scoring, charts and the interactive page."""

import argparse
import json
from pathlib import Path

import numpy as np

from chooser import data, evaluate, king_george, plots, site
from chooser.features import build_features
from chooser.model import Blend, FormModel, TreeModel, market_probability

ROOT = Path(__file__).resolve().parent
OUT, PAGE = ROOT / "outputs", ROOT / "docs" / "index.html"
# 2015 only builds up each horse's history. The first two scored years set the penalty and the
# number of trees. The rest are the test, each predicted from earlier years only.
FIRST_YEAR, CHOOSE, TEST = 2016, [2018, 2019], list(range(2020, 2026))
PENALTIES, ROUNDS = [1, 5, 20, 50, 100], [30, 50, 80, 120, 200]


def choose_setting(races, make_model, settings):
    """The setting with the lowest log loss in the years set aside for choosing."""
    scored = races["date"].dt.year.isin(CHOOSE).to_numpy()

    def loss(setting):
        form = evaluate.walk_forward(races, CHOOSE, lambda: make_model(setting))
        return evaluate.mean_loss(races[scored], form[scored])

    return min(settings, key=loss)


def blend_forward(races, form) -> np.ndarray:
    """Mix form and market, with the weights for each year set on the years before it."""
    year = races["date"].dt.year.to_numpy()
    out = np.full(len(races), np.nan)
    for target in TEST:
        past, now = (year >= CHOOSE[0]) & (year < target), year == target
        out[now] = Blend().fit(races[past], form[past]).predict(races[now], form[now])
    return out


def run(refresh=False):
    if refresh or not data.RAW.exists():
        print("Downloading race results from Kaggle (about 115 MB)")
        data.download()
    runs = data.load(until=king_george.DATE)
    top = data.top_chases(runs)
    careers = data.careers(runs, top)
    races = build_features(careers)
    races = races[races["race_id"].isin(top["race_id"])]
    races = races[races["date"].dt.year >= FIRST_YEAR].reset_index(drop=True)

    penalty = choose_setting(races, FormModel, PENALTIES)
    rounds = choose_setting(races, TreeModel, ROUNDS)
    form = evaluate.walk_forward(races, CHOOSE + TEST, lambda: FormModel(penalty))
    trees = evaluate.walk_forward(races, TEST, lambda: TreeModel(rounds))
    both = blend_forward(races, form)

    tested = races["date"].dt.year.isin(TEST).to_numpy()
    test, form_test = races[tested].reset_index(drop=True), form[tested]
    market = market_probability(test)
    predictions = {
        "Even chances": 1 / test["field_size"].to_numpy(),
        "LightGBM": trees[tested],
        "Form model": form_test,
        "Market": market,
        "Market and form": both[tested],
    }
    scores = evaluate.score_table(test, predictions)
    sp = test["sp"].to_numpy()
    bets = {
        "Model's top pick": evaluate.top_picks(form_test, test["race_id"]),
        "Favourite": evaluate.top_picks(market, test["race_id"]),
        "Every horse the model calls good value": form_test * sp > 1,
        "Every horse": np.ones(len(test), dtype=bool),
    }
    returns = {name: evaluate.betting_return(test, chosen) for name, chosen in bets.items()}
    curves = {
        "Form model": evaluate.calibration(form_test, test["won"], bins=8),
        "Market": evaluate.calibration(market, test["won"], bins=8),
    }

    # The model that predicts the 2025 race has seen nothing after 2024.
    model = FormModel(penalty).fit(races[races["date"].dt.year < 2025])
    race = test[king_george.is_king_george(test)].reset_index(drop=True)
    race = race.assign(
        form_probability=model.predict(race), market_probability=market_probability(race)
    )
    card = king_george.race_card(race)
    why = model.reasons(card)

    metrics = {
        "races": int(races["race_id"].nunique()),
        "runners": len(races),
        "career_runs": len(careers),
        "train_races": int(races.loc[races["date"].dt.year < 2025, "race_id"].nunique()),
        "test_races": int(test["race_id"].nunique()),
        "penalty": penalty,
        "tree_rounds": rounds,
        "scores": scores.to_dict("index"),
        "returns": returns,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    columns = ["name", "jockey", "trainer", "price", "outcome", "form_probability"]
    ranked = card.sort_values("form_probability", ascending=False)
    ranked[[*columns, "market_probability"]].to_csv(
        OUT / "king_george_2025.csv", index=False, float_format="%.4f"
    )
    plots.race_chart(card, OUT / "king_george_2025.png")
    plots.calibration_chart(curves, OUT / "calibration.png")
    plots.weights_chart(model, OUT / "weights.png")
    site.build_page(site.build_payload(metrics, card, why, curves), PAGE)

    print(f"{metrics['races']} races, {metrics['test_races']} in the test; penalty {penalty}")
    print(scores.round(4).to_string())
    for name, result in returns.items():
        print(f"{name}: {result['return']:+.1%} ({result['low']:+.1%} to {result['high']:+.1%})")
    print(ranked[[*columns, "market_probability"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="download the results file again")
    run(**vars(parser.parse_args()))
