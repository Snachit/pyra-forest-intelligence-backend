# PYRA study guide: understand the project in 30 minutes

Read this first. The other documents add detail, but everything rests on the ideas below.

---

## 1. The project in 5 sentences

1. We have a table of **9,277 wildfires**, one row per fire, 39 columns.
2. We want to estimate **how many hectares a fire will burn**, using only what is known **before it starts**.
3. Most columns describe the fire *after* it happened, so they cannot be used. Only **6 columns** are left.
4. With those 6 columns, the model learns a **typical fire size for each place and season**, and almost nothing more. It is only slightly better than always guessing the same number.
5. That is an **honest result**, measured carefully. The value of the project is the *method*: avoiding cheating, testing on the future, explaining the limits.

---

## 2. How we went from 38 columns to 6

Every column had to answer **one question**:

> **"At the moment I make the prediction, before the fire starts, would I know this value?"**

Think of a weather forecast for tomorrow: you can use today's temperature, but not tomorrow's rain measurement. That would be cheating.

### The funnel

```
38 columns
 │
 ├─ 17 are about the fire ITSELF or its consequences ──────────► NO (cheating)
 │     severity, duration, fire power (FRP), contained, emissions (5),
 │     evacuations (2), structures (2), burn_area_km2, satellite (2), human_caused
 │     → they only exist once the fire is burning or over
 │
 ├─ 2 are FAKE or written AFTERWARDS ──────────────────────────► NO
 │     enso_phase (a generated sine wave), climate_anomaly_year (a list of famous
 │     disaster seasons, known only after the season)
 │
 ├─ 5 are DUPLICATES or an ID ─────────────────────────────────► NO (redundant)
 │     month and season (day_of_year says the same thing, and season is wrong for 1,775 rows),
 │     region_name and country (same as the region), event_id (just a number)
 │
 ├─ 6 are UNCERTAIN: we don't know when they were measured ───► TESTED SEPARATELY
 │     temperature, humidity, wind speed, wind direction, drought, region_id
 │     → tested in step 6: none gave a significant improvement, so left out
 │
 ├─ 2 are used to SPLIT the data by time, not as inputs ───────► date, year
 │
 └─ 6 are KNOWN BEFORE THE FIRE ───────────────────────────────► YES, the model uses these
       day_of_year, latitude, longitude, continent, climate_zone, vegetation_type
```

**Why it matters, in one number.** With the cheating columns, the same model scores **R² = 0.99**, which looks perfect. With the honest 6 columns, it scores about **0.05**. The 0.99 model would be useless in real life: the day before a fire, nobody knows its emissions or its duration.

---

## 3. How the model behaves (the intuition)

Imagine an experienced firefighter who has only seen this table, and you tell them:

> "A fire starts in Attica, Greece, in August, in Mediterranean pine shrubland. How big will it get?"

They can only say: **"Fires there, at that time of year, are typically around 9,000 hectares."** They cannot know whether *this* fire will be put out in an hour or burn for weeks, because that depends on things not in the 6 inputs: tomorrow's wind, the firefighters, luck.

**That is exactly what the model does.** It learned:
- **vegetation** matters most: eucalyptus forests have about ×2.5 larger fires, grassland smaller ones;
- **continent** matters: Oceania about ×2;
- **season** matters a little: about ±30 %;
- **location** matters a little.

So changing one input changes the answer only a little (10–30 %, sometimes ×2–3). **That is normal behaviour, not a bug.**

**Why the range is so wide.** Real fires in the *same* place and season vary from tiny to enormous. The model therefore gives a range: "80 % of real fires ended up between 0.09× and 18× the estimate". For Attica: **784 to 165,676 ha**. That width is the honest uncertainty.

### What happens inside, in 4 steps

```
Attica, 10 August  ──►  1. date → position on a "year circle" (so 31 Dec is next to 1 Jan)
                        2. numbers rescaled; text values (Europe, Maquis/Pine…) → 0/1 switches
                        3. Ridge adds up: a starting value + a small amount per input
                        4. convert back to hectares  ──►  ≈ 8,961 ha
```

---

## 4. Why this model and not another

We tried **three models**, from simple to complex:

| Model | Idea in one line |
|---|---|
| **Ridge** | a weighted sum of the inputs (simple, explainable) |
| **Random Forest** | many decision trees voting |
| **XGBoost** | trees built one after another, each fixing the previous one's errors |

**How we chose, avoiding overfitting.**
- Each model was trained on **past years** and checked on **later years** it had never seen. That's like studying with old exams, then being graded on a new exam.
- **Overfitting** is memorising the old exams: perfect on them, bad on the new one. The complex XGBoost settings did that: very good on training years (1.52), worse on new years (2.25). They were rejected automatically.
- **Underfitting** is not learning enough. All the models are near the baseline, *because the 6 inputs contain little information*, not because the models are too simple. Proof: more complex models only got worse, and more data didn't help (flat learning curves).
- All three ended up **about equal**, so we kept **Ridge**: the simplest and easiest to explain.

---

## 5. How we know it is honest

| Protection | What it prevents |
|---|---|
| Only the 6 "known before the fire" inputs; the code refuses the others | cheating with leakage |
| Split **by year**: train 2001–2020, choose on 2021–2022, final test on 2023–2026 | fooling ourselves (a random split inflated the score from −0.18 to +0.09) |
| Final test **done once**, nothing changed afterwards | tuning on the exam |
| Compared with a **baseline** ("always guess the same typical size") | calling a useless model "good" |
| **Bootstrap** test ("could this difference be luck?") | celebrating noise |

**The final result** (test years 2023–2026): slightly but significantly better than the baseline, explaining **4.7 %** of the variation. Small, real, and fragile: it helps when disasters hit the same regions as before.

---

## 6. Ten questions the jury may ask, with short answers

1. **Why only 6 features?** Only those are known before a fire. The others describe the fire itself or its consequences. Using them is leakage: R² 0.99 on paper, useless in reality.
2. **Why not the weather?** We don't know when it was measured (before or during the fire). We tested it anyway: no gain. In this dataset it is unrelated to fire size.
3. **Your model is weak, isn't that a failure?** No. It is a correctly measured result. A strong score built on leakage would be the real failure. I can show both.
4. **Why the log of the area?** Fire sizes range from 4 ha to 39 million ha. On the log scale, errors are relative ("twice too big") and a few giant fires don't dominate.
5. **Why not a random train/test split?** Fires in the same region and year are similar. A random split lets the model "peek" and inflates the score. We split by year, as in real use.
6. **How did you avoid overfitting?** Settings were chosen on years not used for training. Complex settings that memorised the past were rejected automatically. The chosen ones show no excess gap.
7. **Why Ridge?** All three models were equally good statistically. Ridge is the simplest and its effects can be explained one by one.
8. **Can it predict whether a fire will start?** No. The data contains only fires, with no "no-fire" examples, so it can only estimate size *given* a fire.
9. **Is the data real?** Probably not: exact rules, impossible values (a fire larger than its state), events dated in the future. We treat it as a teaching dataset and present the method, not real-world predictions.
10. **What would you do next?** Use real data (NASA FIRMS fires, ERA5 weather recorded before ignition), add verified pre-season drought, and track experiments with MLflow.

---

## 7. Suggested reading order (about 2 hours in total)

1. **This guide** (30 min), then try the API in Swagger with the examples in `docs/how_the_model_works.md` §5.
2. `eda/06_from_eda_to_model.md`: one table, every finding → decision (15 min).
3. `reports/figures/experiment_leakage_ladder.png`: the 0.99 vs 0.05 picture (5 min).
4. `docs/how_to_test.md` §3: overfitting and underfitting with real numbers (20 min).
5. `docs/how_the_model_works.md`: one prediction, step by step (20 min).
6. Re-answer the 10 questions above **without looking**, out loud.
