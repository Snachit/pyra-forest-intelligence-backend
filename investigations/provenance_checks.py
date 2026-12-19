"""
PYRA — Step 1.1: dataset provenance checks (read-only).

Purpose
-------
Reproduce every number quoted in reports/dataset_provenance.md.
This script only READS the CSV. It never writes to it, and it trains no model.

Run from anywhere:
    .venv/bin/python investigations/provenance_checks.py

Paths are resolved from this file's location, not from the current working
directory. Set PYRA_DATA_PATH to point to another copy of the CSV.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --------------------------------------------------------------------------- #
# Paths: anchored on this file, never on the current working directory
# --------------------------------------------------------------------------- #
BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BACKEND_ROOT / "Data" / "wildfire_events.csv"
DATA_PATH = Path(os.environ.get("PYRA_DATA_PATH", DEFAULT_DATA_PATH)).resolve()

# File timestamp recorded inside the download (see report §2). Used as a cut-off:
# an observation cannot be dated after the file that contains it was written.
FILE_MTIME_UTC = pd.Timestamp("2026-05-31 09:31:28")
DOWNLOAD_DATE_UTC = pd.Timestamp("2026-10-30 21:53:54")

# Public launch dates of the satellites named in `detection_satellite`
# (first satellite of each family; Landsat 9 launched later, 2021-09-27).
LAUNCH_DATES = {
    "MODIS Terra": "1999-12-18",
    "MODIS Aqua": "2002-05-04",
    "Landsat 8/9": "2013-02-11",
    "Sentinel-3": "2016-02-16",
    "VIIRS S-NPP": "2011-10-28",
    "VIIRS NOAA-20": "2017-11-18",
}

WEATHER = ["air_temp_celsius", "relative_humidity_pct", "wind_speed_kmh", "drought_index"]
FIRE_OUTCOMES = ["fire_radiative_power_mw", "fire_duration_days", "burn_area_hectares"]


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df["log_area"] = np.log1p(df["burn_area_hectares"])
    return df


def check_location(df: pd.DataFrame) -> None:
    title("1. Location")
    print("Backend root :", BACKEND_ROOT)
    print("Dataset path :", DATA_PATH, "| exists:", DATA_PATH.exists())
    print("Brief's path (../Data) exists:", (BACKEND_ROOT.parent / "Data" / "wildfire_events.csv").exists())
    print("Shape        :", df.shape)


def check_generation_order(df: pd.DataFrame) -> None:
    """Row order often reveals how a file was produced (loops vs. real feeds)."""
    title("2. Row order")
    blocks = (df["region_id"] != df["region_id"].shift()).sum()
    print("Contiguous blocks of one region in file order:", blocks,
          "| region-years in data:", df.groupby(["region_id", "year"]).ngroups)
    print("First 3 blocks:", df.loc[df["region_id"] != df["region_id"].shift(), ["region_id", "year"]].head(3).values.tolist())
    year_sorted = df.groupby("region_id")["year"].apply(lambda s: s.is_monotonic_increasing).mean()
    date_sorted = df.groupby("region_id")["date"].apply(lambda s: s.is_monotonic_increasing).mean()
    print(f"Share of regions whose rows are ordered by year: {year_sorted:.2f}; by full date: {date_sorted:.2f}")


def check_timing_vs_file(df: pd.DataFrame) -> None:
    title("3. Event dates vs. file timestamps")
    after_mtime = df[df["date"] > FILE_MTIME_UTC]
    print("Events dated after the file's own modification time (2026-05-31):", len(after_mtime))
    print("  by month:", after_mtime["date"].dt.month.value_counts().sort_index().to_dict())
    print("Events dated after the download (2026-10-30):", (df["date"] > DOWNLOAD_DATE_UTC).sum())
    print("Latest date:", df["date"].max().date())


def check_weather_timing(df: pd.DataFrame) -> None:
    """
    No column records WHEN weather was measured, so timing is tested indirectly:
      a) Real weather tied to a place and day should be similar for fires in the
         same region on the same date, and should follow region and season.
      b) Weather measured DURING a fire should relate to fire behaviour (FRP,
         duration, area). Weather measured BEFORE could too, but more weakly.
    """
    title("4. Weather / drought timing tests")

    same_day = df[df.duplicated(["region_id", "date"], keep=False)]
    print(f"Events sharing (region, date) with another event: {len(same_day)}")
    print("  Mean standard deviation of each column inside groups of increasing precision.")
    print("  If values were tied to a real place and day, SD inside a region-day would be near 0.")
    for col in WEATHER:
        sd_day = same_day.groupby(["region_id", "date"])[col].std().mean()
        sd_region_year = df.groupby(["region_id", "year"])[col].std().mean()
        sd_region = df.groupby("region_id")[col].std().mean()
        print(f"  {col:24s} region: {sd_region:6.3f} | region-year: {sd_region_year:6.3f} | "
              f"region-day: {sd_day:6.3f} | overall: {df[col].std():6.3f}")

    # Fairer test (SD of 2-value groups is biased low): compare the mean absolute
    # difference between two fires of the same region on the SAME day with two
    # fires of the same region on DIFFERENT days of the same year.
    print("\n  Mean |difference| between two fires of the same region:")
    rng = np.random.default_rng(0)
    first_two = same_day.sort_values("event_id").groupby(["region_id", "date"]).head(2)
    pairs = first_two.groupby(["region_id", "date"]).filter(lambda g: len(g) == 2)
    for col in WEATHER:
        same = pairs.groupby(["region_id", "date"])[col].apply(lambda s: abs(s.iloc[0] - s.iloc[1])).mean()
        diffs = []
        for (_, _), g in df.groupby(["region_id", "year"]):
            if len(g) >= 2:
                a, b = rng.choice(len(g), size=2, replace=False)
                if g["date"].iloc[a] != g["date"].iloc[b]:
                    diffs.append(abs(g[col].iloc[a] - g[col].iloc[b]))
        print(f"  {col:24s} same day: {same:6.3f} | different days, same region-year: {np.mean(diffs):6.3f}")

    print("\nShare of variance explained by region (eta^2) and by month:")
    for col in WEATHER:
        total = ((df[col] - df[col].mean()) ** 2).sum()
        for key in ["region_id", "month"]:
            group_mean = df.groupby(key)[col].transform("mean")
            eta2 = ((group_mean - df[col].mean()) ** 2).sum() / total
            print(f"  {col:24s} by {key:9s}: {eta2:.3f}")

    print("\nSpearman correlation with fire behaviour:")
    table = pd.DataFrame(
        {out: [df[w].corr(df[out], method="spearman") for w in WEATHER] for out in FIRE_OUTCOMES},
        index=WEATHER,
    )
    print(table.round(3))

    print("\nCorrelation of drought_index with the region-year anomaly flag:",
          round(df["drought_index"].corr(df["climate_anomaly_year"], method="spearman"), 3))
    lag = df.sort_values(["region_id", "date"]).groupby("region_id")["drought_index"].apply(
        lambda s: s.autocorr(lag=1)).mean()
    print("Mean lag-1 autocorrelation of drought_index between consecutive fires of a region:", round(lag, 3))

    print("\nShape of the distributions (10 equal bins between min and max):")
    for col in ["relative_humidity_pct", "wind_speed_kmh", "air_temp_celsius"]:
        counts, _ = np.histogram(df[col], bins=10)
        print(f"  {col:24s} min={df[col].min()} max={df[col].max()} counts={counts.tolist()}")
    print("  wind_direction counts:", df["wind_direction"].value_counts().to_dict())

    print("\nMean temperature by region (lowest / highest):")
    by_region = df.groupby("region_id")["air_temp_celsius"].mean().sort_values()
    print("  ", by_region.head(3).round(1).to_dict(), "...", by_region.tail(3).round(1).to_dict())


def check_burn_area(df: pd.DataFrame) -> None:
    title("5. Impossible burned areas")
    # Total areas of US states (US Census Bureau, total area incl. water).
    state_area_ha = {"us_wa": 18_482_700, "us_co": 26_959_600, "us_fl": 17_031_200}
    for region, area in state_area_ha.items():
        largest = df.loc[df["region_id"] == region, "burn_area_hectares"].max()
        print(f"  {region}: largest event {largest:,.0f} ha = {largest / area:.0%} of the whole state")
    for limit in [1e6, 5e6, 1e7]:
        print(f"  events > {limit:,.0f} ha: {(df['burn_area_hectares'] > limit).sum()}")


def check_satellites(df: pd.DataFrame) -> None:
    title("6. Satellite launch dates")
    for sat, launch in LAUNCH_DATES.items():
        rows = df["detection_satellite"] == sat
        early = (df.loc[rows, "date"] < pd.Timestamp(launch)).sum()
        print(f"  {sat:14s} launched {launch}: {early:5d} of {rows.sum():5d} events dated earlier")
    share = pd.crosstab(pd.cut(df["year"], [2000, 2010, 2017, 2026]), df["detection_satellite"], normalize="index")
    print("Share of each satellite by period (should change as satellites launch):")
    print(share.round(2))


def check_seasons(df: pd.DataFrame) -> None:
    title("7. Season labels")
    hemisphere = np.where(df["latitude"] < 0, "South", "North")
    print(pd.crosstab([hemisphere, df["month"]], df["season"]))
    north_rule = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                  6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
    swap_summer_winter = {"Summer": "Winter", "Winter": "Summer", "Spring": "Spring", "Autumn": "Autumn"}
    guess = df["month"].map(north_rule)
    guess = np.where(hemisphere == "South", guess.map(swap_summer_winter), guess)
    print("Rule 'northern seasons, swap only Summer/Winter in the south' matches:",
          f"{(guess == df['season']).mean():.4f}")
    correct = df["month"].map(north_rule)
    full_swap = {"Summer": "Winter", "Winter": "Summer", "Spring": "Autumn", "Autumn": "Spring"}
    correct = np.where(hemisphere == "South", correct.map(full_swap), correct)
    print("Events whose label differs from correct meteorological seasons:", int((correct != df["season"]).sum()))


def check_enso(df: pd.DataFrame) -> None:
    title("8. ENSO values")
    per_year = df.groupby("year")["enso_phase"].agg(["nunique", "first"])
    print("Distinct enso_phase values within any single year:", per_year["nunique"].max())
    years = per_year.index.to_numpy() - 2001
    best = min(np.linspace(0.5, 3.0, 25001),
               key=lambda a: np.abs(np.round(np.sin(a * years), 3) - per_year["first"].to_numpy()).max())
    error = np.abs(np.round(np.sin(best * years), 3) - per_year["first"].to_numpy()).max()
    print(f"Best fit enso_phase = round(sin({best:.4f} * (year - 2001)), 3); max abs error = {error:.4f}")
    print(per_year["first"].round(3).to_dict())


# Annual mean of NOAA CPC Oceanic Nino Index (12 overlapping 3-month seasons),
# from https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt (ANOM column),
# retrieved 2026-12-17. 2026 is excluded because the year is incomplete.
NOAA_ONI_ANNUAL_MEAN = {
    2001: -0.29, 2002: 0.51, 2003: 0.24, 2004: 0.39, 2005: 0.03, 2006: 0.04, 2007: -0.61,
    2008: -0.81, 2009: 0.26, 2010: -0.43, 2011: -0.77, 2012: -0.07, 2013: -0.26, 2014: 0.23,
    2015: 1.48, 2016: 0.49, 2017: -0.06, 2018: 0.14, 2019: 0.65, 2020: -0.21, 2021: -0.65,
    2022: -0.78, 2023: 0.81, 2024: 0.41, 2025: -0.28,
}


def compare_enso_with_noaa(df: pd.DataFrame) -> None:
    title("9. enso_phase vs. NOAA ONI")
    per_year = df.groupby("year")["enso_phase"].first()
    noaa = pd.Series(NOAA_ONI_ANNUAL_MEAN)
    both = pd.DataFrame({"enso_phase": per_year, "noaa_oni": noaa}).dropna()
    print("Pearson r :", round(both["enso_phase"].corr(both["noaa_oni"]), 3))
    print("Spearman  :", round(both["enso_phase"].corr(both["noaa_oni"], method="spearman"), 3))
    same_sign = (np.sign(both["enso_phase"]) == np.sign(both["noaa_oni"])).mean()
    print(f"Same sign in {same_sign:.0%} of years")
    print(both.loc[[2010, 2011, 2015, 2020, 2021, 2022, 2023]])


def main() -> None:
    df = load()
    check_location(df)
    check_generation_order(df)
    check_timing_vs_file(df)
    check_weather_timing(df)
    check_burn_area(df)
    check_satellites(df)
    check_seasons(df)
    check_enso(df)
    compare_enso_with_noaa(df)


if __name__ == "__main__":
    main()
