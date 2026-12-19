# 3. Time and place

← [2. The target](02_target_burned_area.md) · next: [4. Relationships and leakage](04_relationships_and_leakage.md) →

## When fires happen

![Events per month, by hemisphere](figures/fig02_events_by_month_and_hemisphere.png)

- **Northern Hemisphere** (5,753 events): a sharp summer peak. July to September holds 69 % of events.
- **Southern Hemisphere** (3,524 events): two humps, August to October (the dry season of the tropics and southern Africa) and December to February (the Australian summer). **Not a single event in April, May or June.**

**Lesson:** the same month means opposite things in each hemisphere. A model that only sees "month = 1" cannot tell a January bushfire in Victoria from a rare winter fire in Oregon. It also needs to know **which hemisphere** the fire is in.

## Three columns, one piece of information: `month`, `day_of_year`, `season`

| Check | Result | Meaning |
|---|---|---|
| Spearman(month, day_of_year) | **0.988** | They tell the same story; `month` is just a coarser day_of_year |
| VIF with both in the model | **≈ 103 each** | Severe multicollinearity (VIF > 10 is the usual alarm) |
| `season` | **wrong for 1,775 Southern-Hemisphere events** | South of the equator, only Summer and Winter were swapped; Spring and Autumn were not |

> **About the R VIF table.** In R, the numeric VIFs were all close to 1. That was correct for what was computed, but `day_of_year` was not in that list, and `latitude` was the response of the auxiliary model, so it had no VIF. Recomputed with both `month` and `day_of_year`, their VIFs are about 103 (`make_figures.py`).

**Decision:** we keep **one** representation of the date, the day of the year encoded as a point on a circle:

```
doy_sin = sin(2π · day_of_year / 365)
doy_cos = cos(2π · day_of_year / 365)
```

On a plain number line, 31 December (365) and 1 January (1) look 364 days apart. On the circle they are neighbours, as in reality. A flag `is_southern_hemisphere` (latitude < 0) is added so the model can "flip" the seasons.

## Where fires are largest

![Burned area by region](figures/fig03_burned_area_by_region.png)

- Regions differ: New South Wales and Victoria have the largest typical fires, KwaZulu-Natal and the Ethiopian Rift the smallest.
- **But look at the bars**: the middle 50 % of every region spans about 3 log units, a factor of about 20 in hectares. **Variation within a region is much larger than variation between regions.**
- Measured: **region explains only 5.5 % of the variance** in log area (η² = 0.055).

> **η² (eta squared)** = the share of the variation explained by group averages. 0 means the groups have identical means; 1 means everything is explained by the group.

## Does a region's past predict its future?

![Regional averages: 2001–2020 vs 2021–2022](figures/fig09_region_effect_does_not_transfer.png)

Each dot is a region: its average (log) fire size in the training years against its average in 2021–2022. If regional differences were stable, the dots would follow the dotted diagonal.
- The correlation is only **r = 0.38**.
- Attica and Yakutia were ordinary before 2021, then had exceptional seasons.
- New South Wales and Victoria were exceptional before (2009, 2019) and ordinary after.

This is why the per-region baseline in step 4 **did no better than one global value** on the later years.

## Exceptional seasons are not spread evenly in time

![Share of events in anomaly years](figures/fig07_anomaly_share_by_year.png)

`climate_anomaly_year` marks famous disaster seasons (Europe 2003, Australia 2009 and 2019, US West 2020, Siberia and Turkey 2021, Canada 2023…).
- In anomaly years the typical fire is **about 7 times larger**: mean log 10.77 vs 8.77, and e² ≈ 7.4.
- They become much more frequent towards the end: **8 % of events in the training years, 17 % in validation, 25 % in the test years.**

**Two consequences:**
1. The test years are *harder* than the training years. They are not a random sample of the same conditions, and results must be read with that in mind (step 6 reports anomaly and normal years separately).
2. We **cannot use the anomaly flag as an input**. Nobody knows on 1 June that this summer will become "a famous disaster season". The flag is written afterwards.
