# Identifying haloacetic acid peaks in drinking water

Core Python analysis of site and date selection in the fourth U.S. Unregulated
Contaminant Monitoring Rule (UCMR 4). It compares the five regulated haloacetic
acids with four additional brominated acids, reconstructs concentrations at
held-out sites, and evaluates how reporting limits affect peak identification.

## Data

Download the following two public ZIP archives. Keep them compressed and store
them outside the repository.

1. On the [EPA occurrence data page](https://www.epa.gov/dwucmr/occurrence-data-unregulated-contaminant-monitoring-rule),
   choose **UCMR 4 Occurrence Data Text Files**, the national release. The
   analysis reads UCMR4_All.txt, UCMR4_HAA_Indicators.txt and
   UCMR4_HAA_AddtlDataElem.txt.
2. Download the [individual acid data archive](https://github.com/wraseman/haa-cytotoxicity-occurrence/archive/e0dd19e8f392ac08aa3a00e6c09622014d074e7c.zip)
   accompanying [Peterson et al. (2023)](https://doi.org/10.1002/aws2.1351).
   The analysis reads four workbooks in the UCMR4 FOIA folder of this
   [repository snapshot](https://github.com/wraseman/haa-cytotoxicity-occurrence/tree/e0dd19e8f392ac08aa3a00e6c09622014d074e7c).

## Run

Use Python 3.13.2 in a clean environment. From the repository root, replace
the three paths with your two downloads and a new or empty output directory.

    python -m pip install -r requirements.txt
    python src/run.py /path/to/ucmr4.zip /path/to/assays.zip /path/to/results

The analysis runs locally with one thread per numerical library. It writes
intermediate Parquet files and tabular results to the chosen directory.
No network connection is needed after installation and data download.

## Analysis and output

- aggregate.py, match.py and build.py link the two sources and construct
  repeated site histories. The matched data contain 63,432 samples from
  4,924 systems. The synchronized panel contains 1,030 systems with four
  sites on each of four dates.
- learn.py, score.py and evaluate.py fit four sets of models and score
  held-out predictions. H uses history, A adds concurrent HAA4 at a
  reference site, X adds the local HAA5 profiles, and AX adds both.
  Each site serves once as the reference on the last date. Check scores.csv
  for concentration errors and identification rates.
- contrasts.py and shortfall.py compare selecting a site on a given date
  with selecting a date for a given site. switches.py counts improvements
  and losses in identification relative to history, averaging over ties.
  Each three-site comparison contributes one row to the paired calculation.
- timing.py replays site selection using prior versus same-day HAA5 on
  visits 2 through 4. validation.py repeats the final-visit contrast outside
  the main panel in 2,529 systems with 2–22 fixed sites. The additional
  systems have at least two synchronized visits, one analytical method and
  consistent totals. See timing.csv and validation.csv. Differences subtract
  the historical mean rule. A smaller gap is better. In validation.csv,
  lower and upper bound the **reduction** in gap over feasible concentrations.
  The lo and hi columns are 95% system bootstrap intervals.
- ranks.py and certify.py evaluate ranking rules, interval endpoints and
  unambiguous peaks. censor.py considers the 75 possible rankings of four
  sites including ties. check_peaks.py independently verifies the critical
  site ranges and writes threshold_bootstrap.csv.

The assertions use the linked data releases above. Changes to the public
records can change the matched cohort. The historical archive comparisons
and Ontario analyses are outside the scope of this repository.

## Four-site screening and rank constraints

The pipeline runs screen.py and rank_check.py after reconstruction.
The first evaluates every subset size from one to four (strategies.csv),
absolute and relative losses (thresholds.csv), covariance scales
(scale_corr.csv), exploratory monitoring strata (strata.csv and
stratum_contrasts.csv), eligibility (representation.csv) and extra systems
(four_extra.csv). HAA5 is fixed. Reported HAA4 sets nondetects to zero.
Coverage counts any selected maximum and averages over tied subsets.
Feasible miss ranges reflect censoring, whereas percentile intervals
resample systems. The second script verifies the ranges using all 15
possible sets of maximizers, then compares optimizing each rotation
separately with applying one feasible site ranking to all four rotations
(coupling.csv). Gains compare the joint model with history alone.
These analyses use the U.S. inputs only.

## Retesting and analytical sensitivity

The U.S. scripts use the existing matched measurements and replay files.
Run them through the pipeline or pass the output directory to each script.
The analysis includes all sites on eligible four-site dates, without rotating
a reference site.

- `adaptive.py` chooses between batches, pairs and singles using a depth-three
  regression tree on coarsened measurements. schedule_cost.csv includes fivefold
  system validation (primary), a pooled limit sensitivity analysis and a
  later-system time split. schedule_oof.csv and schedule_later.csv give decisions
  by date. Action codes 0, 1 and 2 mean batch, pairs and singles. Columns upper,
  pair and rounds record outcomes for evaluation only. The saved and extra
  columns are predicted differences from a batch. The ratio is the fixed cost
  per round divided by the incremental cost of a test. Intervals resample
  systems with fitted predictions fixed. schedule_tree.txt is descriptive,
  fitted on all primary dates with a choice. Its three raw leaf outputs give
  tests avoided by pairs and singles and rounds avoided by pairs relative to
  completing every eligible test in pairs. See the script for feasibility bounds.
- `paired.py` compares descending HAA4 upper bounds with HAA5 using the
  same stopping rule. It retains native nondetect intervals, repeats the
  calculation without HAA5 priority scores and resamples systems in pairs
  across strategies. Outputs are retest_paired.csv, paired_dates.csv,
  paired_systems.csv and round_costs.csv. A positive saved count means fewer
  tests under descending upper bounds. Costs assume separate rounds for
  each system date. The cost ratio is fixed overhead per round divided by
  marginal cost per test. Subgroups overlap.
- `retest.py` masks one measured constituent and restores its archived result
  only when the selection rule requests a test. It considers a batch of all
  eligible samples, pairs and sequential orders. Counts include tests on dates
  remaining unresolved. The hindsight minimum applies only to resolvable dates.
  The script enumerates subsets and verifies the upper-bound order uses at
  most one extra determination per resolvable date under nested intervals and
  one equal-cost refinement per site. It writes retest.csv, precision.csv,
  requirements.csv and heldout_limits.csv. The last table selects reporting
  limits with one system excluded and scores that system.
- `precision_design.py` evaluates conditional reductions in reporting limits
  assuming continued nondetection (continued_nd.csv) and counts decisions
  affected by joint rankings (decision_gain.csv).

Test counts describe retrospective calculations on archived results. They
exclude collection, holding-time constraints, batching overhead and assay costs.
