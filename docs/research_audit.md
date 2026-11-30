# Exploratory research audit and figures

These optional tools reproduce the reusable robustness checks and figure design
from the research review. They read an existing integrated panel and write to a
separate, new or empty directory. They do not modify the source data, crosswalk,
primary estimator, or integration policy. No research data or personal documents
are included with these tools.

## Run

Install the repository requirements, build the panel using the existing pipeline,
then run from the repository root:

```bash
python src/research_audit.py \
  --dataset data/processed/model_dataset.csv \
  --output-dir reports/research_audit \
  --test-start-year 2009 --random-state 42

python src/research_figures.py \
  --audit-dir reports/research_audit \
  --output-dir reports/research_figures \
  --original-metrics reports/model_analysis/model_metrics.csv \
  --dpi 300 --font-size 12

python -m unittest discover -s tests -p 'test_research_audit.py' -v
```

Omit `--original-metrics` if the original prediction models have not been run.
The figure will then contain only the new conflict and temporal validation.
All paths are supplied by the caller; there are no workstation-specific paths,
credentials, author details, or fixed empirical estimates in these scripts.

## Scope and statistical interpretation

- The input is the continuing-active-dyad sample, with one unique `(dyad_id,
  year)` key and exact prior-year exposures. Core missing values fail validation;
  they are not imputed or reclassified as no support. Use the same frozen input
  across the alternative models. This tool does not validate the upstream source
  crosswalk or extend data coverage.
- The primary association is confirmed support-type breadth in a logit with
  prior intensity, prior conflict type, prior episode age, and centered year.
  The all-recorded sensitivity **explicitly selects `n_support_types_all`**.
  The existing `analyze_models.py` uses confirmed columns: passing a differently
  named dataset alone does not change its exposure. This separate audit provides
  the corrected breadth comparison; it does not implement all-recorded H2/H3.
- Other diagnostics cluster by conflict, omit conflict type, exclude auxiliary
  troop presence from breadth, and compare troop models with/without conflict
  type. Omission changes the conditioning set, not merely numerical stability.
  Troop support may overlap heavily with internationalized conflict coding.
- The centered quadratic profile and leave-one-conflict-out quadratic fits are
  exploratory functional-form diagnostics. The profile standardizes over all
  observed covariates and displays pointwise delta-method intervals, clipped to
  the probability range. It is not a causal dose-response function. Even observed
  breadth values can imply unsupported covariate combinations; inspect sparse
  tails and do not select a preferred specification by significance.
- Cluster-robust normal intervals can be unreliable with few clusters. The
  exported `p_t_Gminus1` is a heuristic sensitivity using a t reference with
  cluster count minus one degrees of freedom, **not** a small-sample correction
  to the covariance or a substitute for a suitable cluster bootstrap. These
  exploratory checks are not an additional confirmatory hypothesis family.
- Invalid, rank-deficient, separated, or non-converged fits retain diagnostics
  and suppress inference. Missing plot estimates are labeled, not silently zeroed.

## Predictive settings and comparability

Baseline and extended models use identical held-out observations. Each fold fits
its own `StandardScaler` on the training sample only, followed by L2 logistic
regression (`C=1`, `solver=liblinear`, `max_iter=1000`, seed 42 by default).
Hyperparameters are fixed, not selected on the test observations. The two schemes
hold out a complete conflict or train before the selected temporal cutoff and
test at/after it. A temporal split can share dyads across periods; it asks a
different generalization question from holding out conflicts.

AP and ROC-AUC are left missing when undefined. A failed fold makes the pooled
scheme incomplete; pooled performance is then suppressed rather than computed on
only the successful folds. Brier score accompanies AP because discrimination can
look favorable even when probabilities are poorly calibrated after a prevalence
shift. The optional original dyad-CV AP is read from `model_metrics.csv` and is a
mean-fold/repetition statistic; new AP is pooled across held-out predictions.
The chart labels this difference. Compare baseline versus extended **within**
each scheme, not absolute AP across different samples or aggregation methods.

## Outputs and publication

- `sensitivity_coefficients.csv`: coefficients, OR intervals, inference status,
  cluster counts and diagnostic p-values.
- `average_adjusted_predictions.csv`: created only for an estimable quadratic fit.
- `observed_breadth.csv`, `troops_type_outcome.csv`: distribution/overlap checks.
- `new_validation_metrics.csv`, `new_validation_predictions.csv`,
  `new_validation_pooled.csv`: fold diagnostics, predictions and pooled summaries.
  Prediction `row_id` is a zero-based input position, not a globally stable key.
- `audit_summary.json`, `source_hash_manifest.json`, `environment.json`: settings,
  sample summary, content fingerprint and package versions. The fingerprint uses
  a fixed input role; neither absolute paths nor input filenames are serialized.
- Figures: editable-vector PDF and 300-dpi PNG by default, with readable labels,
  log-scale odds ratios, visible confidence intervals and explanatory notes.
  Forest limits expand to include all valid confidence intervals. Validation
  plots never substitute remembered or hard-coded results for missing input.

Run on locally obtained data according to the source terms. Generated outputs
contain empirical summaries and observation-level predictions; review them before
sharing. They are not part of this code-only contribution. The test suite uses
synthetic data and is not evidence for any substantive hypothesis.

Country succession repairs (including Yemen), recipient-side matching checks,
and document/presentation generation are outside this portable module. They
require source-specific review and are not silently incorporated here.
