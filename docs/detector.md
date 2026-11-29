# Unsupervised ECOD Drive Failure Detector Evaluation

This document records the comparison between per-model **ECOD** and a counter-sum baseline for ranking hard drives by 30-day failure risk on Backblaze Drive Stats. On the held-out year (Q3 2025 to Q2 2026, 23 models, 3,363 failures within 30 days), **ECOD outperformed the counter sum at every review budget**, reaching **14.0%**, **31.7%**, and **40.3% recall** against **8.5%**, **22.2%**, and **32.8%** at the top 0.1%, 0.5%, and 1% budgets, with **0.089 mean average precision** against **0.064**.

## Ranking Drives Under a Monthly Review Budget

A reliability team reviewing drives each month needs to decide which drives to inspect before they fail. In Backblaze's analysis ("Hard Drive SMART Stats"), current practice flags a hard drive when any of SMART 5, 187, 188, 197, or 198 is above zero, and Backblaze notes that no single stat appears in every failed drive. Because that rule outputs only a yes or no with no ranking, a team cannot order flagged drives.

## Backblaze Checkpoint Data and Splits

The data comes from **Backblaze Drive Stats** reduced to monthly checkpoints, where each checkpoint is a hard drive's reading on the last day of each month. A checkpoint is labeled `1` when the drive's first failure falls within the next 30 days. Checkpoints whose 30-day window runs past the last day of data are dropped, as are checkpoints after a drive's failure. Drive models are kept as hard drives when SMART 5 and 197 are present on over 90% of their checkpoint rows.

The timeline splits into the **2024 fit split** (3,072,297 checkpoints, 3,974 failing within 30 days, 68 models, 11 months), the **H1 2025 validation split** (1,520,112 checkpoints, 1,658 failing, 58 models, 5 months), and the **Q3 2025 to Q2 2026 held-out year**, scored once. Chronological splits separate fitting, feature selection, and final evaluation.

## Unsupervised ECOD Scoring and Counter-Sum Baseline

**ECOD** from PyOD is fit per drive model on unlabeled checkpoints using `log(1 + count)` of the attributes, for models with at least 1,000 fit checkpoints and 10 failures in evaluation. PyOD scores new rows against the empirical distributions of the fit rows plus the new rows, without labels. For each attribute, PyOD takes the largest of its left-tail, right-tail, and skew-chosen scores and sums across attributes, whereas the ECOD paper (Li and colleagues, TKDE 2023) takes the largest of the three sums. The two agree when one tail dominates every attribute.

The baseline ranks checkpoints by the sum of the rule's five counters, breaking ties in a fixed order. Both methods are evaluated on **recall of failures within 30 days** at review budgets of the top **0.1%**, **0.5%**, and **1%** of each model's checkpoints (pooled across models with **Wilson 95% intervals**) and on **mean average precision** across models. As the next section explains, fixed budgets replaced an earlier flag-count comparison.

## Why the Flag-Count Comparison Was Dropped

The first design compared ECOD with Backblaze's rule at the rule's own flag count, but that comparison is circular. Because the rule flags every checkpoint with any counter above zero, every other checkpoint is all zeros and gets ECOD's lowest score, so ECOD's top rows at that count are the rule's rows. On validation, both tied exactly at **76.5% recall**, so review budgets replaced that comparison.

## Five-Attribute Feature Selection on Validation

On H1 2025 validation (**19 models, 1,613 failures**), ECOD with the rule's five attributes reached **0.101 average precision** and recall of **13.8%** at 0.1%, **30.5%** at 0.5%, and **41.2%** at 1%. Adding SMART 199 and 12 lowered every metric to **0.097 average precision** and recall of **12.9%**, **30.1%**, and **38.7%**. On the same models, the counter sum scored **0.051 average precision** and recall of **6.6%**, **21.2%**, and **31.7%**. Because the five attributes scored higher on every metric, they were chosen and recorded before the held-out year was scored.

## Held-Out Year Results

On Q3 2025 to Q2 2026 (**23 models, 3,363 failures within 30 days**, base rate **0.18%** of checkpoints), scored once with the five chosen attributes, ECOD outperformed the counter sum on every metric.

| Metric | Checkpoints | ECOD (95% CI) | Counter Sum (95% CI) |
| --- | ---: | ---: | ---: |
| Recall at top 0.1% | 3,506 | **14.0%** (12.9% to 15.3%) | 8.5% (7.6% to 9.5%) |
| Recall at top 0.5% | 17,511 | **31.7%** (30.2% to 33.3%) | 22.2% (20.8% to 23.6%) |
| Recall at top 1% | 35,032 | **40.3%** (38.7% to 42.0%) | 32.8% (31.2% to 34.4%) |
| Mean average precision | All | **0.089** | 0.064 |

On the same split, Backblaze's rule flags **289,326 checkpoints**, catching **71.2%** (69.6% to 72.7%) at **0.83% precision**. Across both splits, the Wilson 95% intervals do not overlap at any budget.

## Scope and Limits

Three limits bound these results:

- **Hardware and telemetry:** The evaluation covers hard drives and SMART counters, not the error-management step counts of the Micron paper.
- **Failure label:** A failure within 30 days is Backblaze's failure flag, not a failure analysis.
- **Per-attribute scores:** ECOD computes per-attribute scores that show which counter drove a flag, but those scores are not yet reported per drive.

Within those bounds, per-model ECOD on the five SMART counters provides a reproducible ranking improvement over summing the counters.
