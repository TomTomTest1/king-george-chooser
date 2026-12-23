"""Charts for the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from chooser.features import FEATURES

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
LABELS = {
    "rating_best": "Best recent rating", "rating_3": "Average of last three ratings",
    "rating_last": "Last rating", "official_rating": "Official handicap rating",
    "beat_3": "Share of rivals beaten, last three runs", "win_rate": "Career win rate",
    "completion": "Chases completed", "age": "Age", "weight": "Weight carried",
    "course_fit": "Record at this course", "distance_fit": "Record at this distance",
    "ground_fit": "Record on this ground", "jockey_rate": "Jockey's big-race record",
    "trainer_rate": "Trainer's big-race record",
}  # fmt: skip
plt.rcParams.update(
    {
        "font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)  # fmt: skip


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def race_chart(card: pd.DataFrame, path) -> None:
    """Every runner's chance according to the model, beside the market's view."""
    card = card.sort_values("form_probability").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for offset, column, colour, label in (
        (0.19, "form_probability", BLUE, "Form model"),
        (-0.19, "market_probability", ORANGE, "Market"),
    ):
        bars = ax.barh(card.index + offset, card[column], 0.34, color=colour, label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in card[column]], padding=4, color=INK, fontsize=10)
    places = {1: "won", 2: "2nd", 3: "3rd"}
    results = [
        "pulled up" if pd.isna(p) else places.get(int(p), f"{p:.0f}th") for p in card["position"]
    ]
    names = [f"{name} ({result})" for name, result in zip(card["name"], results, strict=True)]
    ax.set_yticks(card.index, names)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("2025 King George VI Chase: chance of winning")
    ax.legend(loc="lower right")
    _save(fig, path)


def calibration_chart(curves: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True)
    for ax, (name, curve), colour in zip(axes, curves.items(), (BLUE, ORANGE), strict=True):
        ax.plot([0, 0.6], [0, 0.6], color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)))
        spread = [curve["actual"] - curve["low"], curve["high"] - curve["actual"]]
        ax.errorbar(
            curve["predicted"], curve["actual"], spread, color=colour, marker="o", linewidth=2
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted chance of winning")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("How often they won")
    _save(fig, path)


def weights_chart(model, path) -> None:
    """The model's weights: how much one standard deviation better than the field is worth."""
    weights = pd.Series(model.weights, index=[LABELS[name] for name in FEATURES]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(weights.index, weights, 0.55, color=[BLUE if w > 0 else ORANGE for w in weights])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_title("What the model has learned to look for")
    below = {"transform": ax.get_xaxis_transform(), "color": MUTED, "va": "top"}
    ax.text(-0.02, -0.02, "Counts against", ha="right", **below)
    ax.text(0.02, -0.02, "Counts in favour", ha="left", **below)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    _save(fig, path)
