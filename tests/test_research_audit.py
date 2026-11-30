"""Synthetic regression tests; no downloaded data or personal files required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import research_audit as audit
from src import research_figures as figures


def synthetic_panel():
    rng = np.random.default_rng(42)
    n = 180
    troops = rng.integers(0, 2, n)
    presence = rng.integers(0, 2, n)
    breadth = troops + presence + rng.integers(0, 6, n)
    return pd.DataFrame({
        "dyad_id": np.repeat(np.arange(30), 6),
        "conflict_id": np.repeat(np.arange(6), 30),
        "year": np.tile(np.arange(2006, 2012), 30),
        "lag_year": np.tile(np.arange(2005, 2011), 30),
        "war_t": rng.binomial(1, 0.35, n),
        "lag_intensity": rng.integers(1, 3, n),
        "lag_conflict_type": rng.integers(3, 5, n),
        "lag_episode_age_years": rng.integers(1, 20, n),
        "n_support_types_confirmed": breadth,
        "n_support_types_all": breadth + rng.integers(0, 3, n),
        "ext_p_confirmed": presence,
        "ext_x_confirmed": troops,
    })


class ResearchAuditTests(unittest.TestCase):
    def test_all_recorded_exposure_does_not_reuse_confirmed_column(self):
        original = synthetic_panel()
        d = audit.prepare_panel(original)
        pd.testing.assert_series_equal(d.breadth_all, original.n_support_types_all, check_names=False)
        self.assertTrue(d.breadth_all.ne(d.breadth).any())
        self.assertNotIn("breadth", original)

    def test_invalid_keys_timing_missingness_and_counts_fail(self):
        for column, value in [("lag_year", 1990), ("n_support_types_all", np.nan),
                              ("n_support_types_confirmed", 20), ("war_t", 2)]:
            d = synthetic_panel()
            d[column] = d[column].astype(float)
            d.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                audit.prepare_panel(d)
        d = synthetic_panel()
        with self.assertRaises(ValueError):
            audit.prepare_panel(pd.concat([d, d.iloc[:1]]))

    def test_splits_prevent_conflict_and_future_leakage(self):
        d = audit.prepare_panel(synthetic_panel())
        held_out = []
        for scheme, _, train, test in audit.validation_splits(d, 2009):
            self.assertFalse(set(train) & set(test))
            if scheme == "leave_conflict_out":
                self.assertFalse(set(d.iloc[train].conflict_id) & set(d.iloc[test].conflict_id))
                held_out.extend(test)
            else:
                self.assertLess(d.iloc[train].year.max(), d.iloc[test].year.min())
        self.assertEqual(sorted(held_out), list(range(len(d))))

    def test_invalid_fit_keeps_diagnostic_without_effect_estimate(self):
        d = audit.prepare_panel(synthetic_panel())
        d["breadth"] = 1  # Collinear with the intercept.
        rows, result = audit.fit_spec(d, audit.BASE + ["breadth"], "test", ["breadth"])
        self.assertIsNone(result)
        self.assertEqual(rows[0]["status"], "invalid_design")
        self.assertTrue(np.isnan(rows[0]["or"]))

    def test_incomplete_cv_is_not_reported_as_complete_pooled_performance(self):
        d = audit.prepare_panel(synthetic_panel())
        d["war_t"] = (d.conflict_id == 0).astype(int)
        _, _, pooled = audit.validate_prediction(d)
        held_out = pooled[pooled.scheme == "leave_conflict_out"]
        self.assertTrue(held_out.status.eq("incomplete").all())
        self.assertTrue(held_out.ap.isna().all())

    def test_source_manifest_omits_directory_and_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private-input.csv"
            path.write_text("synthetic", encoding="utf-8")
            record = audit.source_fingerprint(path, "model_dataset")
            self.assertEqual(set(record), {"role", "sha256", "bytes"})
            self.assertNotIn(tmp, str(record))
            self.assertNotIn(path.name, str(record))

    def test_original_validation_estimates_are_loaded_not_hardcoded(self):
        original = pd.DataFrame({"method": ["predictive_group_cv"] * 2,
                                 "model": ["l2_logistic"] * 2, "status": ["ok"] * 2,
                                 "specification": ["baseline", "extended"],
                                 "average_precision_mean": [0.31, 0.42]})
        pooled = pd.DataFrame(columns=["scheme", "spec", "status", "ap"])
        result = figures.validation_comparisons(pooled, original)
        self.assertEqual(result[0][1:], (0.31, 0.42))

    def test_end_to_end_and_no_overwriting_previous_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "synthetic.csv"
            synthetic_panel().to_csv(dataset, index=False)
            out = root / "audit"
            summary = audit.run_audit(dataset, out)
            self.assertEqual(summary["n"], 180)
            pooled = pd.read_csv(out / "new_validation_pooled.csv")
            self.assertTrue(pooled.status.eq("ok").all())
            self.assertEqual(set(pooled.loc[pooled.scheme == "leave_conflict_out", "n"]), {180})
            names = figures.render_figures(out, root / "figures", dpi=72)
            self.assertEqual(set(names), {"breadth_forest", "validation_comparison", "breadth_shape"})
            for name in names:
                self.assertTrue((root / "figures" / f"{name}.pdf").is_file())
            with self.assertRaises(ValueError):
                audit.run_audit(dataset, out)


if __name__ == "__main__":
    unittest.main()
