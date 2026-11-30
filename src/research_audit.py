"""Portable, exploratory robustness checks on an already integrated dyad-year panel."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

BASE = ["lag_intensity", "lag_conflict_type", "lag_episode_age_years", "year_c"]
REQUIRED = ["dyad_id", "conflict_id", "year", "lag_year", "war_t",
            *BASE[:-1], "n_support_types_confirmed", "n_support_types_all",
            "ext_p_confirmed", "ext_x_confirmed"]


def prepare_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Fail on invalid keys, timing, or missing core values; never zero-fill."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = frame.copy().reset_index(drop=True)
    values = d[REQUIRED].apply(pd.to_numeric, errors="raise")
    if values.empty or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Core audit columns must be nonempty, finite, and complete.")
    if not np.equal(values, np.floor(values)).all().all():
        raise ValueError("Core identifiers, years, categories, and counts must be integers.")
    d[REQUIRED] = values
    if d.duplicated(["dyad_id", "year"]).any():
        raise ValueError("Duplicate dyad-year keys.")
    if not (d.year - d.lag_year).eq(1).all():
        raise ValueError("Every exposure must refer to the exact previous year.")
    if set(d.war_t.unique()) != {0, 1}:
        raise ValueError("The outcome must contain both binary classes.")
    for column in ["ext_p_confirmed", "ext_x_confirmed"]:
        if not d[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be binary.")
    if not d.lag_intensity.isin([1, 2]).all():
        raise ValueError("Expected UCDP minor/war lagged intensity codes 1/2.")
    if not d.lag_conflict_type.isin([3, 4]).all():
        raise ValueError("This audit is defined for internal conflict types 3/4.")
    if not d.lag_episode_age_years.ge(1).all():
        raise ValueError("Lagged episode age must be positive.")
    for column in ["n_support_types_confirmed", "n_support_types_all"]:
        if not d[column].between(0, 10).all():
            raise ValueError("Known support-type breadth must lie between 0 and 10.")
    if (d.n_support_types_all < d.n_support_types_confirmed).any():
        raise ValueError("All-recorded breadth cannot be below confirmed breadth.")
    if (d.n_support_types_confirmed < d.ext_p_confirmed + d.ext_x_confirmed).any():
        raise ValueError("Confirmed breadth must include the observed known types.")
    d["year_c"] = d.year - 2000
    d["breadth"] = d.n_support_types_confirmed
    # Select explicitly: changing a dataset filename does not select this exposure.
    d["breadth_all"] = d.n_support_types_all
    d["breadth_no_p"] = d.breadth - d.ext_p_confirmed
    d["breadth_c"] = d.breadth - d.breadth.mean()
    d["breadth_sq"] = d.breadth_c ** 2
    return d


def fit_spec(frame, features, name, focus, cluster="dyad_id"):
    """Return diagnostics for every requested term, suppressing invalid inference."""
    metadata = {"model": name, "n": len(frame), "war_n": int(frame.war_t.sum()),
                "clusters": int(frame[cluster].nunique()), "cluster": cluster}
    result = None
    status = "invalid_design"
    warning_types = []
    x = sm.add_constant(frame[features].astype(float), has_constant="add")
    if (metadata["clusters"] >= 2 and frame.war_t.nunique() == 2
            and len(x) > x.shape[1] and np.linalg.matrix_rank(x) == x.shape[1]):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = sm.Logit(frame.war_t, x).fit(
                    disp=False, maxiter=500, cov_type="cluster",
                    cov_kwds={"groups": frame[cluster]})
            warning_types = sorted({w.category.__name__ for w in caught})
            separation = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
            valid = (result.mle_retvals["converged"] and not separation
                     and np.isfinite(result.params).all()
                     and np.isfinite(result.bse).all() and (result.bse > 0).all()
                     and np.isfinite(result.cov_params()).all().all())
            status = "ok" if valid else "non_estimable"
        except (ValueError, np.linalg.LinAlgError, RuntimeError, PerfectSeparationError) as error:
            # Do not serialize exception messages, which can contain local paths.
            status = type(error).__name__
    rows = []
    for term in focus:
        row = {**metadata, "term": term, "status": status,
               "converged": status == "ok", "warning_types": ";".join(warning_types)}
        row.update({key: np.nan for key in
                    ["estimate", "se", "or", "ci_lo", "ci_hi", "p_normal",
                     "p_t_Gminus1", "aic"]})
        if status == "ok":
            coefficient, se = float(result.params[term]), float(result.bse[term])
            ci = result.conf_int().loc[term]
            with np.errstate(over="ignore"):
                odds = np.exp([coefficient, ci.iloc[0], ci.iloc[1]])
            row.update(estimate=coefficient, se=se, p_normal=float(result.pvalues[term]),
                       p_t_Gminus1=float(2 * t.sf(abs(coefficient / se), metadata["clusters"] - 1)),
                       aic=float(result.aic))
            if np.isfinite(odds).all() and (odds > 0).all():
                row.update(zip(["or", "ci_lo", "ci_hi"], odds))
            else:
                row["status"] = "odds_ratio_not_representable"
        rows.append(row)
    return rows, result if status == "ok" else None


def adjusted_profile(frame, result):
    """Average over observed covariates, with pointwise delta-method intervals."""
    rows = []
    center = frame.breadth.mean()
    for breadth in range(int(frame.breadth.min()), int(frame.breadth.max()) + 1):
        z = frame.copy()
        z["breadth_c"] = breadth - center
        z["breadth_sq"] = z.breadth_c ** 2
        x = sm.add_constant(z[BASE + ["breadth_c", "breadth_sq"]], has_constant="add")
        p = np.asarray(result.predict(x))
        gradient = np.asarray(x).T @ (p * (1 - p)) / len(z)
        variance = float(gradient @ np.asarray(result.cov_params()) @ gradient)
        if not np.isfinite(variance) or variance < -1e-12:
            raise ValueError("Invalid variance for an adjusted probability.")
        se = np.sqrt(max(0, variance))
        rows.append({"breadth": breadth, "average_adjusted_probability": p.mean(),
                     "lo": max(0, p.mean() - 1.96 * se), "hi": min(1, p.mean() + 1.96 * se),
                     "observed_n": int(frame.breadth.eq(breadth).sum())})
    return pd.DataFrame(rows)


def validation_splits(frame, test_start_year):
    """Keep conflicts intact; temporal split uses only earlier training years."""
    if frame.conflict_id.nunique() >= 2:
        for fold, (train, test) in enumerate(LeaveOneGroupOut().split(
                frame, frame.war_t, frame.conflict_id), start=1):
            yield "leave_conflict_out", fold, train, test
    yield f"temporal_{test_start_year}", 1, np.flatnonzero(frame.year < test_start_year), np.flatnonzero(frame.year >= test_start_year)


def probability_metrics(y, probability):
    return {"ap": average_precision_score(y, probability) if np.sum(y) > 0 else np.nan,
            "brier": brier_score_loss(y, probability),
            "auc": roc_auc_score(y, probability) if pd.Series(y).nunique() == 2 else np.nan}


def validate_prediction(frame, test_start_year=2009, random_state=42):
    metrics, predictions = [], []
    for scheme, fold, train, test in validation_splits(frame, test_start_year):
        for spec, features in [("baseline", BASE), ("extended", BASE + ["breadth"])]:
            row = {"scheme": scheme, "fold": fold, "spec": spec,
                   "train_n": len(train), "test_n": len(test),
                   "war_n": int(frame.iloc[test].war_t.sum()), "status": "invalid_split"}
            if len(train) and len(test) and frame.iloc[train].war_t.nunique() == 2:
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=1, solver="liblinear", max_iter=1000, random_state=random_state))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(frame.iloc[train][features], frame.iloc[train].war_t)
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    row["status"] = "non_converged"
                else:
                    p = model.predict_proba(frame.iloc[test][features])[:, 1]
                    row.update(status="ok", **probability_metrics(frame.iloc[test].war_t, p))
                    predictions.extend({"scheme": scheme, "fold": fold, "spec": spec,
                                        "row_id": int(i), "war_t": int(frame.iloc[i].war_t),
                                        "p": float(prob)} for i, prob in zip(test, p))
            metrics.append(row)
    metrics = pd.DataFrame(metrics)
    predictions = pd.DataFrame(predictions, columns=["scheme", "fold", "spec", "row_id", "war_t", "p"])
    pooled = []
    for (scheme, spec), folds in metrics.groupby(["scheme", "spec"]):
        p = predictions[(predictions.scheme == scheme) & (predictions.spec == spec)]
        complete = folds.status.eq("ok").all() and len(p) == folds.test_n.sum() and len(p) > 0
        row = {"scheme": scheme, "spec": spec, "status": "ok" if complete else "incomplete",
               "expected_n": int(folds.test_n.sum()), "n": len(p), "war": int(p.war_t.sum()),
               "ap": np.nan, "brier": np.nan, "auc": np.nan}
        if complete:
            row.update(probability_metrics(p.war_t, p.p))
        pooled.append(row)
    return metrics, predictions, pd.DataFrame(pooled)


def source_fingerprint(path, role):
    """Store a fixed input role, size and digest, never a host path or filename."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"role": role, "sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def run_audit(dataset, output_dir, test_start_year=2009, random_state=42):
    d = prepare_panel(pd.read_csv(dataset))
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new or empty to avoid stale results.")
    out.mkdir(parents=True, exist_ok=True)
    coefficients = []
    specifications = [
        (BASE + ["breadth"], "replication_M1", ["breadth"], "dyad_id"),
        (BASE + ["breadth"], "conflict_cluster_sensitivity", ["breadth"], "conflict_id"),
        ([f for f in BASE if f != "lag_conflict_type"] + ["breadth"], "omit_conflict_type", ["breadth"], "dyad_id"),
        (BASE + ["breadth_all"], "all_recorded_corrected", ["breadth_all"], "dyad_id"),
        (BASE + ["breadth_no_p"], "exclude_auxiliary_troop_presence", ["breadth_no_p"], "dyad_id"),
        (BASE + ["ext_x_confirmed"], "troops_original", ["ext_x_confirmed"], "dyad_id"),
        ([f for f in BASE if f != "lag_conflict_type"] + ["ext_x_confirmed"], "troops_without_type", ["ext_x_confirmed"], "dyad_id"),
        (BASE + ["breadth_c", "breadth_sq"], "quadratic_full", ["breadth_c", "breadth_sq"], "dyad_id"),
        (BASE + ["breadth_c", "breadth_sq"], "quadratic_conflict_cluster", ["breadth_sq"], "conflict_id"),
    ]
    for features, name, focus, cluster in specifications:
        rows, result = fit_spec(d, features, name, focus, cluster)
        coefficients.extend(rows)
        if name == "quadratic_full" and result is not None:
            adjusted_profile(d, result).to_csv(out / "average_adjusted_predictions.csv", index=False)
    for conflict in sorted(d.conflict_id.unique()):
        rows, _ = fit_spec(d[d.conflict_id != conflict], BASE + ["breadth_c", "breadth_sq"],
                           f"quadratic_omit_{int(conflict)}", ["breadth_sq"])
        coefficients.extend(rows)
    pd.DataFrame(coefficients).to_csv(out / "sensitivity_coefficients.csv", index=False)
    pd.crosstab([d.ext_x_confirmed, d.lag_conflict_type], d.war_t).to_csv(out / "troops_type_outcome.csv")
    d.groupby("breadth").war_t.agg(["size", "mean"]).reset_index().to_csv(out / "observed_breadth.csv", index=False)
    for name, result in zip(["new_validation_metrics", "new_validation_predictions", "new_validation_pooled"],
                            validate_prediction(d, test_start_year, random_state)):
        result.to_csv(out / f"{name}.csv", index=False)
    summary = {"n": len(d), "war": int(d.war_t.sum()), "dyads": int(d.dyad_id.nunique()),
               "conflicts": int(d.conflict_id.nunique()), "year_min": int(d.year.min()),
               "year_max": int(d.year.max()), "test_start_year": test_start_year,
               "random_state": random_state,
               "all_vs_confirmed_breadth_changed_rows": int(d.breadth.ne(d.breadth_all).sum()),
               "interpretation": "Exploratory associations; not causal effects or confirmatory tests."}
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "source_hash_manifest.json").write_text(json.dumps(
        [source_fingerprint(dataset, "model_dataset")], indent=2), encoding="utf-8")
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "pandas", "statsmodels", "scipy", "scikit-learn", "matplotlib"]}
    (out / "environment.json").write_text(json.dumps(
        {"python": platform.python_version(), "packages": versions}, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-start-year", type=int, default=2009)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_audit(args.dataset, args.output_dir, args.test_start_year, args.random_state), indent=2))


if __name__ == "__main__":
    main()
