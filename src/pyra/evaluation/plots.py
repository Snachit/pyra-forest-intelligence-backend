"""
Figures for the evaluation reports.

matplotlib is a development dependency (requirements-dev.txt): it is imported
inside the functions so that the API container, which never draws figures,
does not need it.

Colours: one validated palette (blue = PYRA model, orange = baseline).
"""

from pathlib import Path

import numpy as np
import pandas as pd

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOUR, BASELINE_COLOUR = "#257de0", "#f47230"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False,
    })
    return plt


def predicted_vs_actual(y_true_ha, y_pred_ha, is_anomaly, path: Path, title: str) -> None:
    """Log-log scatter: a useful model follows the diagonal; a useless one is a flat band."""
    plt = _pyplot()
    true_log, pred_log = np.log1p(y_true_ha), np.log1p(y_pred_ha)
    is_anomaly = np.asarray(is_anomaly, dtype=bool)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for mask, colour, label in ((~is_anomaly, MODEL_COLOUR, "normal region-years"),
                                (is_anomaly, BASELINE_COLOUR, "anomaly region-years")):
        ax.scatter(true_log[mask], pred_log[mask], s=7, color=colour, alpha=0.45, linewidths=0,
                   label=f"{label} ({mask.sum():,})")
    low, high = min(true_log.min(), pred_log.min()) - 0.3, max(true_log.max(), pred_log.max()) + 0.3
    ax.plot([low, high], [low, high], color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.text(high - 2.2, high - 1.6, "perfect prediction", color=TEXT_2, ha="right", rotation=38)
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Actual log1p(burned area in ha)",
           ylabel="Predicted log1p(burned area in ha)", title=title)
    ax.legend(loc="upper left", markerscale=2.5)
    fig.savefig(path)
    plt.close(fig)


def error_by_group(table: pd.DataFrame, path: Path, title: str) -> None:
    """Dot plot of rmse_log per subgroup, model vs baseline (one shared axis)."""
    plt = _pyplot()
    groups = table["group"].drop_duplicates().tolist()[::-1]
    y = {group: i for i, group in enumerate(groups)}
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(groups) + 1.2))
    for predictor, colour, offset in (("PYRA model", MODEL_COLOUR, 0.12), ("Baseline", BASELINE_COLOUR, -0.12)):
        part = table[table["predictor"] == predictor]
        ax.scatter(part["rmse_log"], [y[g] + offset for g in part["group"]], s=34, color=colour,
                   edgecolor="white", linewidth=1, label=predictor, zorder=3)
    labels = [f"{g}  (n={int(table[table['group'] == g]['n'].iloc[0]):,})" for g in groups]
    ax.set_yticks(range(len(groups)), labels)
    ax.set(xlabel="rmse_log (lower is better)", title=title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def horizontal_bars(labels, values, path: Path, title: str, xlabel: str, highlight_first: bool = True) -> None:
    """Simple labelled horizontal bars (first bar = the honest model, in blue)."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(labels) + 1.2))
    colours = [MODEL_COLOUR if (i == 0 and highlight_first) else BASELINE_COLOUR for i in range(len(labels))]
    positions = np.arange(len(labels))[::-1]
    ax.barh(positions, values, color=colours, height=0.6)
    for position, value in zip(positions, values):
        ax.text(max(value, 0) + 0.01, position, f"{value:.2f}", va="center", color=TEXT_2)
    ax.set_yticks(positions, labels)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set(xlabel=xlabel, title=title, xlim=(min(0, min(values)) - 0.05, 1.08))
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def confusion_heatmap(confusion: pd.DataFrame, path: Path, title: str) -> None:
    """Row-normalised size-class confusion matrix (one blue ramp), counts written in each cell."""
    plt = _pyplot()
    counts = confusion.to_numpy()
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    short = ["Small\n<1k ha", "Medium\n1k–10k", "Large\n10k–50k", "Very large\n>50k"]
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, f"{counts[i, j]:,}\n{shares[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if shares[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.set(xlabel="Predicted size class", ylabel="Actual size class", title=title)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="share of the actual class")
    fig.savefig(path)
    plt.close(fig)


def train_vs_validation_curves(panels: list[dict], path: Path, title: str) -> None:
    """
    One panel per model: training error and cross-validated error against one setting.
    panels: [{"name", "x_label", "x": [...], "train": [...], "cv": [...], "chosen": x, "baseline": float}]
    """
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 3.6), sharey=True)
    for ax, panel in zip(np.atleast_1d(axes), panels):
        positions = np.arange(len(panel["x"]))
        ax.plot(positions, panel["train"], color=MODEL_COLOUR, linewidth=2, marker="o", markersize=5,
                label="training error")
        ax.plot(positions, panel["cv"], color=BASELINE_COLOUR, linewidth=2, marker="o", markersize=5,
                label="validation error (CV)")
        ax.axhline(panel["baseline"], color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.text(positions[-1], panel["baseline"] + 0.01, "baseline", color=TEXT_2, ha="right", va="bottom")
        chosen = panel["x"].index(panel["chosen"])
        ax.axvline(chosen, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.text(chosen, min(panel["train"]) - 0.02, " chosen", color=TEXT_2,
                va="top")
        ax.set_xticks(positions, [str(x) for x in panel["x"]])
        ax.set(title=panel["name"], xlabel=panel["x_label"])
    np.atleast_1d(axes)[0].set_ylabel("rmse_log (lower is better)")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10, y=1.03)
    fig.savefig(path)
    plt.close(fig)


def learning_curves(panels: list[dict], path: Path, title: str) -> None:
    """panels: [{"name", "sizes": [...], "train": [...], "cv": [...], "baseline": float}]"""
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.6), sharey=True)
    for ax, panel in zip(np.atleast_1d(axes), panels):
        ax.plot(panel["sizes"], panel["train"], color=MODEL_COLOUR, linewidth=2, marker="o", markersize=5,
                label="training error")
        ax.plot(panel["sizes"], panel["cv"], color=BASELINE_COLOUR, linewidth=2, marker="o", markersize=5,
                label="validation error (CV)")
        ax.axhline(panel["baseline"], color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.text(panel["sizes"][-1], panel["baseline"] + 0.01, "baseline", color=TEXT_2, ha="right", va="bottom")
        ax.set(title=panel["name"], xlabel="training events")
    np.atleast_1d(axes)[0].set_ylabel("rmse_log (lower is better)")
    np.atleast_1d(axes)[0].legend(loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10, y=1.03)
    fig.savefig(path)
    plt.close(fig)
