# Fleet Hazard Model Comparison

**A constant annualized failure rate outperformed both age-aware hazard models** on Backblaze Drive Stats, posting lower Poisson deviance on the held-out test year (**896 against 948** for Weibull) and on the development split (**140 against 257** for Weibull and **281** for age bands). Every age-aware model over-predicted next-period failures by about **16%**, against **8%** for the constant rate, and the development split chose the constant rate by deviance, so the test year needed no second look.

## Data Pipeline and SMART 9 Unwrapping

The dataset is **Backblaze Drive Stats** (cited as the source, since Backblaze asks for citation and forbids selling the data itself) across **ten quarters from Q1 2024 to Q2 2026**. Daily ingestion produces one row per drive per day (**25.2 to 32.0 million rows per quarter**), with day counts matching the calendar (**91 days** in Q1 2024, a leap year). Quarters **Q1 2024 to Q2 2025** form the development set, while **Q3 2025 to Q2 2026** form the held-out test year, built only when scored.

Each drive's age is its power-on hours (**SMART 9**), and the hazard models account for late entry by drives already running at the window's start. Older Seagate models (`ST8000DM002` and `ST6000DX000`) wrap SMART 9 near **78,180 hours** and restart near zero, so any fall of more than **10,000 hours** between days is read as a wrap and unwrapped. Unwrapping cut drives dropped for falling hours in development from **4,442 to 117** (with **447** more lacking hours), leaving **352,832 drives** and **6,758 of 6,791 failures**.

## Constant-Rate, Weibull, and Age-Band Models

Every drive model with at least **1,000 drives** and **20 failures** is fit with three hazard models:

- **Constant rate (baseline):** Backblaze's annualized failure rate per drive model, in failures per drive-year.
- **Weibull hazard:** A Weibull hazard by age per drive model, fit with late entry using `lifelines`.
- **Age-band hazard:** Failures per drive-year in each one-year age band per drive model, pulled toward the fleet's band rate by a prior worth **two failures**.

Each predicts a drive's expected failures over its observed span and is scored per drive model by **Poisson deviance** and by whether the predicted count falls inside the **exact Poisson interval** of the observed count.

## Held-Out Test Year Evaluation

The held-out test year (Q3 2025 to Q2 2026) was scored once across **24 drive models** and **4,599 failures**.

| Model | Expected Failures | Poisson Deviance | Inside Poisson Interval |
| :--- | ---: | ---: | ---: |
| Constant rate | 4,599 | 896 | 9 of 24 |
| Weibull | 5,248 | 948 | 7 of 24 |

Four Weibull fits collapsed to a shape near zero (`ST24000NM002H`, `TOSHIBA MG10ACA20TE`, `WDC WUH721816ALE6L4`, and `WDC WUH722222ALE6L4`). Weibull still scored lower deviance on those four (**152 against 288**), but it lost on the other **20** (**796 against 609**), over-predicting **4,406 against 3,765**. On overall deviance and interval coverage, Weibull performed worse than the constant rate.

## Development Split Evaluation

To choose a model without re-scoring the test year, each candidate was fit on **2024** and scored on **H1 2025** across **21 drive models** and **2,029 failures**.

| Model | Expected Failures | Poisson Deviance | Inside Poisson Interval |
| :--- | ---: | ---: | ---: |
| Constant rate | 2,201 | 140 | 10 of 21 |
| Weibull | 2,350 | 257 | 12 of 21 |
| Weibull (median exit age, shape 1 start) | 2,350 | 257 | 12 of 21 |
| Age bands | 2,351 | 281 | 11 of 21 |

Starting Weibull at the median exit age and shape **1** produced the same totals and deviance, and **three fits** still collapsed, so the start did not fix them. Because the split chose the **constant rate** already scored on the test year, no second look at the test year was needed.

## Why Age-Aware Models Over-Predicted

Among drives leaving in **2024** without failing, the exit share by age is **0.1% to 0.6%** below age five, **10.7%** at six, **16.5%** at seven, **60.2%** at eight, and **95.1%** at nine. Failure share by age peaks at six (**6.35%**) and falls afterward. Backblaze retires old drives before they fail, and failure does not keep rising with age among the drives that remain.

Every age-aware model over-predicted next-period failures by about **16%**, and the constant rate by **8%**, so the shortfall is not caused by the age shape.

## Untested Hypotheses and Next Checks

Two candidate explanations for the remaining error have not been tested:

- **Calendar-time decline within age bands:** Failure rates may fall over calendar time within an age band. Comparing each band's rate between the two halves of **2024** would test whether rates decline over calendar time.
- **Period-to-period overdispersion:** Per-model rates may move between periods by more than Poisson noise, since the constant rate falls inside the exact Poisson interval for only about half the models in both checks (**9 of 24** and **10 of 21**). Measuring overdispersion across quarters would test whether per-model rates vary beyond Poisson noise.

## Limits of the Data

Two limits bound these findings. First, the fleet consists mostly of hard drives, with SSD boot drives a small share, and the data contains SMART attributes rather than the error-management step counts of the Micron paper. Second, one fleet's practice of retiring drives shapes the old ages.
