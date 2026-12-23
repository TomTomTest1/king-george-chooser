"""Score win probabilities against what happened, and against the betting market."""

import numpy as np
import pandas as pd

from chooser.model import race_codes, race_losses, win_share


def walk_forward(races, years, make_model) -> np.ndarray:
    """Predict each year with a model trained only on the years before it.

    Returns one probability per row of `races`, and NaN for years not asked for.
    """
    year = races["date"].dt.year
    out = np.full(len(races), np.nan)
    for target in years:
        model = make_model().fit(races[year < target])
        out[year == target] = model.predict(races[year == target])
    return out


def mean_loss(races, probability) -> float:
    codes = race_codes(races["race_id"])
    return race_losses(probability, win_share(races), codes).mean()


def score_table(test, predictions, baseline="Market", draws=2000, seed=1) -> pd.DataFrame:
    """Log loss per race for each model, with a 95% interval for its gap to the market.

    Whole races are resampled, because runners in one race are not independent.
    """
    codes, share = race_codes(test["race_id"]), win_share(test)
    losses = {name: race_losses(p, share, codes) for name, p in predictions.items()}
    n = codes.max() + 1
    samples = np.random.default_rng(seed).integers(0, n, (draws, n))
    rows = {}
    for name, loss in losses.items():
        gap = loss - losses[baseline]
        low, high = np.percentile(gap[samples].mean(axis=1), [2.5, 97.5])
        top = pd.Series(predictions[name]).groupby(codes).idxmax().to_numpy()
        rows[name] = {
            "log_loss": loss.mean(),
            "gap": gap.mean(),
            "gap_low": low,
            "gap_high": high,
            "top_pick_wins": share[top].mean(),
        }
    return pd.DataFrame(rows).T


def calibration(probability, won, bins=10) -> pd.DataFrame:
    """Predicted against actual win rate, in groups holding about the same number of runners."""
    df = pd.DataFrame({"p": np.asarray(probability), "won": np.asarray(won, dtype=float)})
    groups = df.groupby(pd.qcut(df["p"], bins, labels=False, duplicates="drop"))
    table = groups.agg(predicted=("p", "mean"), actual=("won", "mean"), runners=("won", "size"))
    error = 1.96 * np.sqrt(table["actual"] * (1 - table["actual"]) / table["runners"])
    table["low"], table["high"] = (table["actual"] - error).clip(lower=0), table["actual"] + error
    return table.reset_index(drop=True)


def betting_return(test, chosen, draws=2000, seed=1) -> dict:
    """Return on £1 level stakes at starting price on the `chosen` runners."""
    codes = race_codes(test["race_id"])
    chosen = np.asarray(chosen, dtype=float)
    paid = chosen * test["sp"].to_numpy(dtype=float) * win_share(test)
    stakes, returns = np.bincount(codes, chosen), np.bincount(codes, paid)
    n = len(stakes)
    samples = np.random.default_rng(seed).integers(0, n, (draws, n))
    totals = stakes[samples].sum(axis=1)
    resampled = returns[samples].sum(axis=1)[totals > 0] / totals[totals > 0] - 1
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "bets": int(stakes.sum()),
        "return": float(returns.sum() / stakes.sum() - 1),
        "low": float(low),
        "high": float(high),
    }


def top_picks(probability, race_id) -> np.ndarray:
    """True for the most likely runner in each race."""
    best = pd.Series(probability).groupby(race_codes(race_id)).idxmax()
    chosen = np.zeros(len(probability), dtype=bool)
    chosen[best.to_numpy()] = True
    return chosen
