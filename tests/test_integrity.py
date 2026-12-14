"""Independent integrity checks; synthetic fixtures never enter research outputs.

Run: python -m unittest discover -s tests -v
The checks exercise boundary labels, archived splits, real fit inputs, cache
invalidation, independent statistical formulas, numerical derivatives, and
serialized prediction equivalence. No full repeated-CV experiment is run.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safety_repro import data, criterion, ml, psychometrics as pm
from safety_repro.selectors import SurveySelector


def toy_dataset():
    """A deliberately non-research fixture with unique IDs in its first column."""
    rng = np.random.default_rng(86173)
    X = rng.integers(1, 6, size=(90, 54)).astype(float)
    X[:, 0] = np.arange(90) + 1000  # Enables exact observation tracing at fit().
    y = np.tile(np.array([0, 1, 2]), 30)
    train = np.flatnonzero(np.arange(90) % 5 != 0)
    test = np.flatnonzero(np.arange(90) % 5 == 0)
    return X, y, train, test


def small_config():
    return ml.effective_config({
        "n_jobs": 1,
        "models": ["logistic_regression"],
        "model_specs": {
            "logistic_regression": {
                "fixed": {"max_iter": 1000},
                "grid": {"C": [0.1, 1.0], "class_weight": [None]},
            }
        },
    })


class DataAndSplitIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, arrays = data.load_data(ROOT / "data/analysis_input.csv", ROOT / "data/data_manifest.json")
        cls.X, cls.y, cls.units, cls.incident, cls.row_ids = arrays
        cls.splits = json.loads((ROOT / "protocol/splits.json").read_text())

    def test_thresholds_without_premature_rounding(self):
        # Exact and nearby score means catch <= versus < and premature rounding.
        score = np.array([3.50, 3.500001, 3.5099, 4.25, 4.250001])
        X = np.repeat(score[:, None], 54, axis=1)
        np.testing.assert_array_equal(data.labels_from_items(X), [0, 1, 1, 1, 2])
        self.assertEqual(int(np.sum(self.X.mean(axis=1) == 3.5)), 2)

    def test_source_counts_and_incident_table(self):
        self.assertEqual(self.X.shape, (1597, 54))
        np.testing.assert_array_equal(np.bincount(self.y, minlength=3), [33, 409, 1155])
        self.assertEqual(int(self.incident.sum()), 32)
        np.testing.assert_array_equal([self.incident[self.y == c].sum() for c in range(3)], [4, 8, 20])
        self.assertEqual(len(np.unique(self.units)), 7)

    def test_development_validation_cover_and_preserve_unit_proportions(self):
        dev = np.asarray(self.splits["development"])
        val = np.asarray(self.splits["validation"])
        self.assertEqual((len(dev), len(val)), (798, 799))
        self.assertEqual(len(np.intersect1d(dev, val)), 0)
        np.testing.assert_array_equal(np.sort(np.r_[dev, val]), np.arange(1597))
        for unit in np.unique(self.units):
            total = np.count_nonzero(self.units == unit)
            development = np.count_nonzero(self.units[dev] == unit)
            self.assertLessEqual(abs(development - total * 798 / 1597), 1.0)

    def test_outer_exact_coverage_once_each_repeat_five_overall(self):
        self.assertEqual(len(self.splits["outer"]), 25)
        coverage = np.zeros((5, 1597), dtype=int)
        for entry in self.splits["outer"]:
            tr, te = np.asarray(entry["train"]), np.asarray(entry["test"])
            self.assertEqual(len(np.intersect1d(tr, te)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(1597))
            self.assertEqual(len(np.unique(te)), len(te))
            coverage[entry["repeat"] - 1, te] += 1
            self.assertEqual(set(self.y[tr]), {0, 1, 2})
            self.assertEqual(set(self.y[te]), {0, 1, 2})
        np.testing.assert_array_equal(coverage, np.ones((5, 1597), dtype=int))
        np.testing.assert_array_equal(coverage.sum(axis=0), np.full(1597, 5))

    def test_precomputed_split_reproduces_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev, val, outer = data.create_splits(self.y, self.units, tmp, seed=self.splits["seed"])
        np.testing.assert_array_equal(dev, self.splits["development"])
        np.testing.assert_array_equal(val, self.splits["validation"])
        for actual, saved in zip(outer, self.splits["outer"], strict=True):
            np.testing.assert_array_equal(actual[0], saved["train"])
            np.testing.assert_array_equal(actual[1], saved["test"])

    def test_balanced_selector_quota_and_transformation(self):
        dev = np.asarray(self.splits["development"])
        sel = SurveySelector().fit(self.X[dev], self.y[dev])
        self.assertEqual(sel.n_training_observations_, 798)
        self.assertEqual(len(np.unique(sel.selected_indices_)), 15)
        np.testing.assert_array_equal(sel.domain_counts_, [5, 6, 4])
        self.assertEqual(set(sel.selected_indices_) & set(range(50, 54)), set(range(50, 54)))
        np.testing.assert_array_equal(sel.transform(self.X[:4]), self.X[:4, sel.selected_indices_])


class TrainingAndPredictionIntegrity(unittest.TestCase):
    def test_actual_fit_inputs_exclude_inner_and_outer_test(self):
        X, y, train, test = toy_dataset()
        original_fit = SurveySelector.fit
        observed = []

        def spy_fit(selector, fit_X, fit_y):
            observed.append((np.asarray(fit_X)[:, 0].copy(), np.asarray(fit_y).copy()))
            return original_fit(selector, fit_X, fit_y)

        with patch.object(SurveySelector, "fit", new=spy_fit):
            result = ml._fold_model(X, y, train, test, np.arange(90), "logistic_regression",
                                    "balanced_mi", small_config(), {"fold": 1})
        self.assertEqual(len(observed), 4)  # Three inner fits and one outer refit.
        audited = result["inner_selections"] + [result["outer_selection"]]
        for (observed_ids, observed_y), record in zip(observed, audited, strict=True):
            actual_rows = observed_ids.astype(int) - 1000
            np.testing.assert_array_equal(actual_rows, record["training_row_ids"])
            np.testing.assert_array_equal(observed_y, y[actual_rows])
            self.assertEqual(len(np.intersect1d(actual_rows, record["excluded_test_row_ids"])), 0)
            self.assertEqual(len(np.intersect1d(actual_rows, test)), 0)

    def test_heldout_perturbation_cannot_change_tuning_or_selection(self):
        X, y, train, test = toy_dataset()
        cfg = small_config()
        first = ml._fold_model(X, y, train, test, np.arange(90), "logistic_regression", "balanced_mi", cfg, {"fold": 1})
        changed_X, changed_y = X.copy(), y.copy()
        changed_X[test] += 10000
        changed_y[test] = (changed_y[test] + 1) % 3
        second = ml._fold_model(changed_X, changed_y, train, test, np.arange(90), "logistic_regression", "balanced_mi", cfg, {"fold": 1})
        self.assertEqual(first["best_params"], second["best_params"])
        self.assertEqual(first["outer_selection"]["selected_items"], second["outer_selection"]["selected_items"])
        for a, b in zip(first["cv_results"], second["cv_results"], strict=True):
            self.assertEqual(a["mean_inner_macro_f1"], b["mean_inner_macro_f1"])
        selected = [r for r in first["cv_results"] if r["selected"]]
        self.assertEqual(len(selected), 1)
        self.assertEqual(json.loads(selected[0]["candidate_params"]), first["best_params"])
        self.assertEqual(selected[0]["mean_inner_macro_f1"], max(r["mean_inner_macro_f1"] for r in first["cv_results"]))

    def test_cache_signature_changes_for_data_labels_config_and_partition(self):
        X, y, train, test = toy_dataset()
        cfg = small_config()
        descriptor = [train, test]
        initial = ml._signature(X, y, cfg, descriptor)
        self.assertEqual(initial, ml._signature(X.copy(), y.copy(), cfg, descriptor))
        X2 = X.copy(); X2[0, 2] += 1
        y2 = y.copy(); y2[0] = 1
        cfg2 = ml.effective_config(cfg); cfg2["seed"] += 1
        for changed in [ml._signature(X2, y, cfg, descriptor), ml._signature(X, y2, cfg, descriptor),
                        ml._signature(X, y, cfg2, descriptor), ml._signature(X, y, cfg, [test, train])]:
            self.assertNotEqual(initial, changed)

    def test_majority_vote_with_two_two_one_ties(self):
        rows = []
        for row_id, mean_probability in [(1, [0.30, 0.50, 0.20]), (2, [0.40, 0.40, 0.20])]:
            for pred in [0, 0, 1, 1, 2]:
                rows.append({"model": "test", "row_id": row_id, "y_true": 1, "y_pred": pred,
                             **{f"probability_{k}": v for k, v in enumerate(mean_probability)}})
        aggregated, _ = ml.aggregate_oof(rows)
        self.assertEqual([r["y_pred"] for r in aggregated], [1, 0])
        self.assertTrue(all(r["vote_tie"] and r["n_predictions"] == 5 for r in aggregated))

    def test_serialized_pipeline_predictions_match_export(self):
        X, y, train, test = toy_dataset()
        cfg = small_config()
        cfg["model_specs"]["logistic_regression"]["grid"] = {"C": [1.0], "class_weight": [None]}
        with tempfile.TemporaryDirectory() as tmp:
            report = ml.run_locked_panel(X, y, train, test, cfg, tmp, np.arange(90))
            saved = joblib.load(Path(tmp) / "locked_logistic_regression.joblib")
            predictions = pd.read_csv(Path(tmp) / "validation_predictions.csv")
            np.testing.assert_array_equal(saved.predict(X[test]), predictions.y_pred)
            np.testing.assert_allclose(saved.predict_proba(X[test]), predictions[[f"probability_{k}" for k in range(3)]], atol=1e-14)
            self.assertEqual(report["validation_evaluations_per_model"], 1)
            self.assertEqual(len(predictions), len(test))


class StatisticalIntegrity(unittest.TestCase):
    def test_fisher_and_wald_interval_against_independent_formulas(self):
        _, (X, y, _, incident, _) = data.load_data(ROOT / "data/analysis_input.csv", ROOT / "data/data_manifest.json")
        panel = [data.ITEMS.index(item) for item in data.PAPER_PANEL]
        with tempfile.TemporaryDirectory() as tmp:
            result = criterion.run_criterion(X, y, incident, panel, tmp)["fisher"]
        self.assertEqual(result["counts"], [[4, 29], [28, 1536]])
        self.assertAlmostEqual(result["odds_ratio_cross_product"], (4 * 1536) / (29 * 28), places=13)
        def logchoose(n, k):
            return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        # Enumerate the conditional fixed-margin hypergeometric sample space.
        k = np.arange(0, 33)
        probabilities = np.exp(logchoose(32, k) + logchoose(1565, 33 - k) - logchoose(1597, 33))
        expected_p = probabilities[probabilities <= probabilities[4] * (1 + 1e-10)].sum()
        self.assertAlmostEqual(result["p_value_fisher_two_sided"], expected_p, places=11)
        odds = (4 * 1536) / (29 * 28)
        logse = math.sqrt(1 / 4 + 1 / 29 + 1 / 28 + 1 / 1536)
        expected_ci = np.exp(np.log(odds) + np.array([-1, 1]) * 1.959963984540054 * logse)
        np.testing.assert_allclose([result["ci95_low"], result["ci95_high"]], expected_ci, rtol=1e-13)

    def test_normal_quadrature_against_closed_form_quadrant(self):
        quad = pm.BivariateNormalQuadrature(192)
        for rho in [-0.999, -0.7, 0.0, 0.5, 0.999]:
            actual = quad.cdf_grid(np.array([0.0]), np.array([0.0]), rho)[0, 0]
            expected = 0.25 + math.asin(rho) / (2 * math.pi)
            self.assertAlmostEqual(actual, expected, places=9)

    def test_ordinal_probabilities_conserve_marginals_with_empty_categories(self):
        X = np.array([[2, 1], [2, 5], [5, 1], [5, 5], [5, 5]], dtype=int)
        cuts, counts = pm.empirical_thresholds(X)
        quad = pm.BivariateNormalQuadrature(192)
        for rho in [-0.5, 0, 0.8]:
            prob = quad.table_probabilities(cuts[0], cuts[1], rho)
            self.assertGreaterEqual(prob.min(), -1e-12)
            self.assertAlmostEqual(prob.sum(), 1.0, places=12)
            np.testing.assert_allclose(prob.sum(axis=1), counts[0] / len(X), atol=1e-12)
            np.testing.assert_allclose(prob.sum(axis=0), counts[1] / len(X), atol=1e-12)

    def test_cfa_gradient_against_independent_finite_difference_objective(self):
        for q, p in [(1, 6), (3, 9)]:
            groups = np.zeros(p, dtype=int) if q == 1 else np.repeat(np.arange(3), 3)
            sample = np.eye(p) * 0.45 + np.ones((p, p)) * 0.55
            params = np.r_[np.linspace(0.51, 0.79, p), np.log(np.linspace(0.24, 0.42, p))]
            if q == 3: params = np.r_[params, [0.25, -0.35, 0.45]]
            def independent_objective(x):
                loading = np.zeros((p, q)); loading[np.arange(p), groups] = x[:p]
                phi = np.ones((1, 1))
                if q == 3:
                    a, b, c = np.tanh(x[2 * p:])
                    d = a * b + c * np.sqrt((1 - a * a) * (1 - b * b))
                    phi = np.array([[1, a, b], [a, 1, d], [b, d, 1]])
                sigma = loading @ phi @ loading.T + np.diag(np.exp(x[p:2 * p]))
                return np.linalg.slogdet(sigma)[1] + np.trace(np.linalg.solve(sigma, sample)) - np.linalg.slogdet(sample)[1] - p
            actual_value, actual_gradient = pm._cfa_objective(params, sample, groups, q, np.linalg.slogdet(sample)[1])
            self.assertAlmostEqual(actual_value, independent_objective(params), places=11)
            numerical = np.empty_like(params)
            for j in range(len(params)):
                step = np.zeros_like(params); step[j] = 1e-6
                numerical[j] = (independent_objective(params + step) - independent_objective(params - step)) / 2e-6
            np.testing.assert_allclose(actual_gradient, numerical, atol=2e-7, rtol=2e-6)

    def test_cfa_parameter_count_and_positive_definite_correlation(self):
        p, q = 9, 3
        R = np.eye(p) * 0.4 + np.ones((p, p)) * 0.6
        indices = pm._fit_indices(0, R, R, 500, 2 * p + q * (q - 1) // 2)
        self.assertEqual(indices["df"], 24)
        self.assertEqual(indices["baseline_df"], 36)
        self.assertEqual(indices["CFI"], 1.0)
        self.assertEqual(indices["RMSEA"], 0.0)
        self.assertAlmostEqual(indices["SRMR"], 0.0, places=14)
        indefinite = np.array([[1, .9, .9], [.9, 1, -.1], [.9, -.1, 1]])
        repaired, diagnostic = pm.positive_definite_correlation(indefinite)
        np.testing.assert_allclose(repaired, repaired.T, atol=1e-14)
        np.testing.assert_allclose(np.diag(repaired), 1.0, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(repaired).min(), 0.0)
        self.assertGreater(diagnostic["frobenius_change"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
