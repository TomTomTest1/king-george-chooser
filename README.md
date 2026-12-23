# King George chooser

[![Tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

**Can a model that knows only the horses' past form pick the winner of the 2025 King George VI Chase, and can it beat the betting market?**

![Replay of the last three fences](outputs/replay.gif)

**[Open the interactive version](https://tomtomtest1.github.io/king-george-chooser/)** to replay the race, back your own horse and see why the model rates each runner as it does. You can also download [`docs/index.html`](docs/index.html) and open it in a browser.

## Summary

- The model picked **Gaelic Warrior**, at 32%. He came third, beaten by about a tenth of a length.
- The winner, **The Jukebox Man** at 7/1, had a 5% chance according to the model and 11% according to the market. He had won all three of his earlier chases, but his best rating was 157, against 174 for the model's pick.
- One race says little, so the real test is **551 top chases**. Form alone got 84% of the way from guessing to the market's accuracy. It did not beat the market.
- A simple model did better than a more complex one on this small dataset.

![Chance of winning, model against market](outputs/king_george_2025.png)

## Data

[UK and Irish racing results on Kaggle](https://www.kaggle.com/datasets/deltaromeo/horse-racing-results-ukireland-2015-2025), shared under the Community Data License Agreement (Sharing, 1.0). The file is downloaded when the project runs and is not stored here.

Only a small part of it is used: **927 races** from 2016 to Boxing Day 2025. These are the Grade 1, 2 and 3 chases in Britain and Ireland that are not handicaps, because they are the races most like the King George. The earlier runs of the horses in them are used to work out their form.

Cleaning removes abandoned races, separates different races that share an id, and matches names spelled two ways. If a check fails, the run stops. It never falls back to made-up data.

## Method

**Features.** Fourteen figures covering ratings, recent form, jumping, age, weight, course, distance, ground, jockey and trainer. Each is compared with the average of the field, and uses earlier days only.

**The odds are not a feature.** With them, the model would mostly copy the market. Without them, it has its own opinion, which can then be tested against the market's.

**Form model.** A conditional logit. It learns from whole races which horse won against the rivals it actually faced, so the chances in each race add up to 100%. A penalty keeps the weights small, which matters with so few races. It is also easy to explain: each prediction is a sum of fourteen numbers.

**LightGBM.** A more flexible model on the same features, to check whether the simple one misses anything.

**Market.** Starting prices turned into probabilities, with the bookmakers' margin removed in proportion.

**Market and form.** A weighted mix of the two, known as Benter's method. If form knew something the price did not, this would beat the market.

**Testing.** Each year from 2020 to 2025 is predicted by a model trained only on the years before it. The model that predicts the 2025 King George has seen nothing after 2024. The settings were chosen on 2018 and 2019, which are not in the test.

## Results

| Model | Log loss | Gap to market (95% interval) | Top pick won |
|---|---|---|---|
| Equal chances | 1.742 | +0.454 (0.401 to 0.511) | 18% |
| LightGBM | 1.400 | +0.112 (0.072 to 0.154) | 44% |
| Form model | 1.359 | +0.072 (0.033 to 0.112) | 46% |
| **Market** | **1.288** | | **48%** |
| Market and form | 1.278 | −0.010 (−0.028 to 0.010) | 49% |

Log loss measures how much probability went to the actual winner. Lower is better. Intervals come from resampling whole races.

Mixing form with the market gave the best score, but the interval includes zero, so the improvement could be chance.

![Calibration](outputs/calibration.png)

**Betting £1 at starting price**

| Bet | Bets | Return (95% interval) |
|---|---|---|
| Model's top pick | 551 | −1% (−11% to +9%) |
| Favourite | 551 | −6% (−15% to +3%) |
| Every horse the model calls good value | 1,262 | −18% (−33% to −2%) |
| Every horse | 3,306 | −27% (−33% to −20%) |

There is no evidence of a betting edge. Where the model and the market disagree most, the market is usually right.

**What the model looks for.** A horse's best recent rating matters most. Some smaller weights should not be read one by one, because the features overlap. For example, completing more chases appears to count against a horse once its ratings are known.

![Weights](outputs/weights.png)

## Limitations

- **Small dataset.** With 551 test races the intervals are wide.
- **Improving horses are underrated.** The model relies on ratings already earned, which is why it missed The Jukebox Man.
- **Ratings may have been revised.** Racing Post Ratings can change after a race, and the file holds the current version.
- **Starting prices are only final at the off.** Someone betting earlier would have faced different prices.
- **The replay is partly a sketch.** The finishing order and margins are official. Earlier positions are estimated from the published race notes.

## Run it

Needs Python 3.13. The first run downloads about 115 MB, with no Kaggle account needed, and then takes a few seconds.

```bash
pip install -r requirements-dev.txt
python main.py
pytest
```

Charts and scores are written to `outputs/`, and the interactive page to `docs/index.html`.

## Tests

The most important test rewrites every result from a chosen day onwards and confirms that no feature up to that day changes, so the model cannot see the future. Others check the reading of racing notation, the scoring sums, the year-by-year training and the page. They use a small invented dataset, so they need no download.

## Layout

```
main.py                 runs the whole project
chooser/data.py         download, cleaning, checks and choice of races
chooser/features.py     form figures, using earlier days only
chooser/model.py        form model, LightGBM, market probabilities and the mix
chooser/evaluate.py     year-by-year testing, log loss, calibration and betting returns
chooser/king_george.py  the 2025 race card and replay
chooser/plots.py        charts for this page
chooser/site.py         builds the interactive page from web/template.html
tests/                  automated tests
```

A demonstration project, not betting advice.
