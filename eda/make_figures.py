"""
Generate every figure of the EDA chapters (eda/figures/*.png) and print the
numbers quoted in the text. Read-only: the CSV is never modified.

    .venv/bin/python eda/make_figures.py

Colours follow one validated palette: blue / orange / aqua for categories,
one blue ramp (light → dark) for ordered levels such as severity.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyra.data.loader import load_raw_dataset

FIGURES = Path(__file__).resolve().parent / "figures"

# ---- palette (validated) ----------------------------------------------------
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEVERITY_RAMP = {"Low": "#84b9f3", "Moderate": "#338ced", "High": "#1b64be", "Extreme": "#0e3d7e"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  saved figures/{name}")


def eta_squared(values: pd.Series, groups: pd.Series) -> float:
    group_mean = values.groupby(groups).transform("mean")
    return float(((group_mean - values.mean()) ** 2).sum() / ((values - values.mean()) ** 2).sum())


# ---- figures ----------------------------------------------------------------
def fig01_target(df):
    fig, (raw, logged) = plt.subplots(1, 2, figsize=(9, 3.2))
    raw.hist(df["burn_area_hectares"] / 1e6, bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    raw.set(title="Burned area as recorded", xlabel="Burned area (million ha)", ylabel="Events")
    raw.annotate("almost every fire is in this first bar;\nthe tail reaches 39 million ha",
                 xy=(1.5, 8500), xytext=(9, 6000), color=TEXT_2, arrowprops={"arrowstyle": "->", "color": TEXT_2})
    logged.hist(df["log_area"], bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    logged.set(title="After log1p: close to symmetric", xlabel="log1p(burned area in ha)", ylabel="Events")
    for value, label in ((np.log1p(1e3), "1,000 ha"), (np.log1p(1e5), "100,000 ha")):
        logged.axvline(value, color=TEXT_2, linewidth=0.8, linestyle=":")
        logged.text(value + 0.15, logged.get_ylim()[1] * 0.92, label, color=TEXT_2)
    save(fig, "fig01_target_distribution.png")
    print(f"    skew raw {df['burn_area_hectares'].skew():.1f}, log {df['log_area'].skew():.2f}")


def fig02_months(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, (hemisphere, colour) in zip(axes, (("North", BLUE), ("South", ORANGE))):
        counts = df[df["hemisphere"] == hemisphere]["month"].value_counts().reindex(range(1, 13), fill_value=0)
        ax.bar(counts.index, counts.values, color=colour, width=0.7)
        ax.set(title=f"{hemisphere}ern Hemisphere ({counts.sum():,} events)", xlabel="Month",
               xticks=range(1, 13))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Events")
    save(fig, "fig02_events_by_month_and_hemisphere.png")


def fig03_regions(df):
    stats = df.groupby("region_name")["log_area"].quantile([0.25, 0.5, 0.75]).unstack().sort_values(0.5)
    fig, ax = plt.subplots(figsize=(7, 8.5))
    y = np.arange(len(stats))
    ax.hlines(y, stats[0.25], stats[0.75], color="#b6d5f8", linewidth=4)
    ax.plot(stats[0.5], y, "o", color=BLUE, markersize=5)
    ax.set_yticks(y, stats.index)
    ax.set(title="Burned area by region: median (dot) and middle 50 % (bar)",
           xlabel="log1p(burned area in ha)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig03_burned_area_by_region.png")
    print(f"    eta2 region = {eta_squared(df['log_area'], df['region_id']):.3f}")


LEAKY = {"co2_emissions_tonnes", "co_emissions_tonnes", "ch4_emissions_tonnes", "pm25_emissions_tonnes",
         "pm10_emissions_tonnes", "evacuation_orders", "people_evacuated", "fire_radiative_power_mw",
         "structures_threatened", "structures_destroyed", "climate_anomaly_year", "fire_duration_days",
         "contained", "human_caused"}


def fig04_correlations(df):
    numeric = df.select_dtypes("number").columns.drop(["burn_area_hectares", "burn_area_km2", "log_area"])
    rho = df[numeric].corrwith(df["log_area"], method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colours = [ORANGE if c in LEAKY else BLUE for c in rho.index]
    ax.barh(rho.index, rho.values, color=colours, height=0.65)
    for i, value in enumerate(rho.values):
        ax.text(value + (0.01 if value >= 0 else -0.01), i, f"{value:.2f}", va="center",
                ha="left" if value >= 0 else "right", color=TEXT_2, fontsize=8)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set(title="Spearman correlation with log burned area", xlabel="Spearman ρ", xlim=(-0.15, 1.1))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["known only during / after the fire (or hindsight)", "plausibly known before the fire"],
              loc="lower right")
    save(fig, "fig04_correlation_with_target.png")
    return rho


def fig05_severity_rule(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    for level, colour in SEVERITY_RAMP.items():
        part = df[df["severity"] == level]
        ax.scatter(part["burn_area_hectares"], part["fire_radiative_power_mw"], s=6, color=colour,
                   alpha=0.7, linewidths=0, label=f"{level} ({len(part):,})")
    for area in (1e3, 1e4, 5e4):
        ax.axvline(area, color=TEXT_2, linewidth=0.8, linestyle=":")
    for frp in (200, 800, 2000):
        ax.axhline(frp, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set(xscale="log", yscale="log", xlabel="Burned area (ha, log scale)",
           ylabel="Fire radiative power (MW, log scale)",
           title="Severity is a rule on burned area and FRP, not an independent measurement")
    ax.legend(title="severity", loc="upper left", markerscale=2.5)
    save(fig, "fig05_severity_is_derived_from_target.png")


def fig06_drought(df):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for flag, colour, label in ((0, BLUE, "normal region-years"), (1, ORANGE, "anomaly region-years")):
        part = df[df["climate_anomaly_year"] == flag]
        ax.scatter(part["drought_index"], part["log_area"], s=5, color=colour, alpha=0.25, linewidths=0)
        bins = pd.cut(part["drought_index"], np.linspace(0.2, 1.0, 9))
        trend = part.groupby(bins, observed=True)["log_area"].median()
        centres = [interval.mid for interval in trend.index]
        ax.plot(centres, trend.values, color=colour, linewidth=2, marker="o", markersize=4)
        rho = part["drought_index"].corr(part["log_area"], method="spearman")
        ax.text(1.02, trend.values[-1], f"{label}\nρ = {rho:.2f}", color=TEXT, va="center")
    ax.set(xlim=(0.18, 1.18), xlabel="drought_index", ylabel="log1p(burned area in ha)",
           title="Drought vs burned area: no slope within each group, only a jump between them")
    save(fig, "fig06_drought_only_matters_through_anomaly_years.png")


def fig07_anomaly_by_year(df):
    share = df.groupby("year")["climate_anomaly_year"].mean()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(share.index, share.values * 100, color=BLUE, width=0.7)
    for start, end, label in ((2000.5, 2020.5, "train"), (2020.5, 2022.5, "validation"), (2022.5, 2026.5, "test")):
        ax.axvspan(start, end, color=GRID if label != "validation" else "#f4f4f4", alpha=0.5, zorder=0)
        ax.text((start + end) / 2, 47, label, ha="center", color=TEXT_2)
    ax.set(ylim=(0, 52), xlabel="Year", ylabel="% of events in anomaly region-years",
           title="Exceptional seasons are rare early and frequent late: the test years are harder")
    ax.grid(axis="x", visible=False)
    save(fig, "fig07_anomaly_share_by_year.png")


def fig08_weather(df):
    columns = (("air_temp_celsius", "Air temperature (°C)"), ("relative_humidity_pct", "Relative humidity (%)"),
               ("wind_speed_kmh", "Wind speed (km/h)"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (column, label) in zip(axes, columns):
        ax.hexbin(df[column], df["log_area"], gridsize=30, cmap="Blues", mincnt=1, linewidths=0)
        rho = df[column].corr(df["log_area"], method="spearman")
        ax.set(xlabel=label, title=f"ρ = {rho:.3f}")
    axes[0].set_ylabel("log1p(burned area in ha)")
    fig.suptitle("Weather vs burned area: flat clouds, no relationship", x=0.01, ha="left",
                 fontweight="bold", fontsize=10, y=1.02)
    save(fig, "fig08_weather_vs_burned_area.png")


def fig09_region_transfer(df):
    train = df[df["year"] <= 2020].groupby("region_name")["log_area"].mean()
    later = df[df["year"].between(2021, 2022)].groupby("region_name")["log_area"].mean()
    both = pd.DataFrame({"train": train, "later": later}).dropna()
    r = both["train"].corr(both["later"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(both["train"], both["later"], s=40, color=BLUE, edgecolor="white", linewidth=1)
    low, high = both.min().min() - 0.2, both.max().max() + 0.2
    ax.plot([low, high], [low, high], color=TEXT_2, linewidth=0.8, linestyle=":")
    for name in ("New South Wales", "Victoria", "Yakutia", "Attica", "KwaZulu-Natal"):
        if name in both.index:
            ax.annotate(name, both.loc[name, ["train", "later"]], xytext=(5, 4),
                        textcoords="offset points", color=TEXT_2, fontsize=8)
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Mean log area per region, 2001–2020",
           ylabel="Mean log area per region, 2021–2022",
           title=f"Regional averages are only weakly stable over time (r = {r:.2f})")
    save(fig, "fig09_region_effect_does_not_transfer.png")
    print(f"    region means train vs 2021-22: r = {r:.2f}")


def print_vif(df):
    """VIF of the numeric predictors analysed in R, with latitude included this time."""
    columns = ["latitude", "longitude", "enso_phase", "climate_anomaly_year", "air_temp_celsius",
               "relative_humidity_pct", "wind_speed_kmh", "year", "month", "day_of_year", "drought_index"]
    X = df[columns].astype(float)
    print("    VIF (numeric, latitude included):")
    for column in columns:
        others = np.column_stack([np.ones(len(X)), X.drop(columns=column).to_numpy()])
        coef, *_ = np.linalg.lstsq(others, X[column].to_numpy(), rcond=None)
        residual = X[column].to_numpy() - others @ coef
        r2 = 1 - residual.var() / X[column].var(ddof=0)
        print(f"      {column:24s} {1 / (1 - r2):10.2f}")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    df = load_raw_dataset()
    df["log_area"] = np.log1p(df["burn_area_hectares"])
    df["hemisphere"] = np.where(df["latitude"] < 0, "South", "North")
    print("Generating EDA figures:")
    fig01_target(df)
    fig02_months(df)
    fig03_regions(df)
    fig04_correlations(df)
    fig05_severity_rule(df)
    fig06_drought(df)
    fig07_anomaly_by_year(df)
    fig08_weather(df)
    fig09_region_transfer(df)
    print_vif(df)


if __name__ == "__main__":
    main()
