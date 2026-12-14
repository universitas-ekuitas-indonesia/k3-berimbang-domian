"""Training-only item selectors for the JTIIK reconstruction.

These explicit settings are reconstruction decisions, not recovered historical
hyperparameters. All seven selectors operate on the same Q01--Q54 order.
"""
from __future__ import annotations

from copy import deepcopy
import warnings
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FactorAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

ITEM_CODES = [f"Q{i:02d}" for i in range(1, 55)]
DOMAIN_INDICES = [np.arange(0, 25), np.arange(25, 50), np.arange(50, 54)]
METHODS = ["balanced_mi", "unconstrained_mi", "l1_logistic", "rfe_logistic",
           "rf_importance", "shap_xgboost", "factor_communality"]


def default_selector_options():
    return {
        "quota": [5, 6, 4],
        "mi_discrete_features": True,
        "l1_C": 0.1, "l1_max_iter": 5000, "l1_class_weight": "balanced",
        "rfe_C": 1.0, "rfe_max_iter": 3000, "rfe_step": 1,
        "rfe_class_weight": "balanced",
        "rf_n_estimators": 200, "rf_max_depth": None,
        "rf_min_samples_leaf": 1, "rf_class_weight": "balanced_subsample",
        "shap_n_estimators": 200, "shap_max_depth": 3,
        "shap_learning_rate": 0.1, "shap_min_child_weight": 1,
        "factor_components": 3, "factor_max_iter": 1000,
        "factor_tol": 0.0001,
    }


def exact_tree_shap(estimator, X):
    """Exact native TreeSHAP, n_observations x n_classes x (p+1).

    The last column is the expected-value/bias contribution. Summation is
    checked against raw model margins, not probabilities.
    """
    import xgboost as xgb
    dm = xgb.DMatrix(np.asarray(X, dtype=float))
    booster = estimator.get_booster()
    contributions = booster.predict(dm, pred_contribs=True, approx_contribs=False,
                                    strict_shape=True)
    margins = booster.predict(dm, output_margin=True, strict_shape=True)
    if contributions.ndim != 3:
        raise ValueError(f"Unexpected TreeSHAP shape: {contributions.shape}")
    maximum_error = float(np.max(np.abs(contributions.sum(axis=2) - margins)))
    if not np.allclose(contributions.sum(axis=2), margins, atol=0.0002, rtol=0.00002):
        raise AssertionError(f"TreeSHAP additivity check failed: {maximum_error}")
    return contributions, margins, maximum_error


class SurveySelector(TransformerMixin, BaseEstimator):
    """Fit a selector only on the observations explicitly passed to fit."""

    def __init__(self, method="balanced_mi", k=15, seed=20261001, options=None):
        self.method = method
        self.k = k
        self.seed = seed
        self.options = options

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or X.shape[1] != 54 or len(X) != len(y):
            raise ValueError("Selectors require X[n,54] and aligned y[n].")
        if not np.isfinite(X).all() or not np.isin(y, [0, 1, 2]).all():
            raise ValueError("Invalid or nonfinite training input.")
        if self.method not in METHODS:
            raise ValueError(f"Unknown selector: {self.method}")
        if not 1 <= self.k <= 54:
            raise ValueError("k must be between 1 and 54.")
        cfg = default_selector_options()
        cfg.update(deepcopy(self.options or {}))
        self.effective_options_ = cfg
        self.n_features_in_ = X.shape[1]
        self.n_training_observations_ = len(X)
        self.estimator_parameters_ = {}
        self.warnings_ = []
        self.shap_additivity_error_ = None
        # Capture convergence warnings in the audit payload, rather than hide
        # evidence of an unreliable ranking.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if self.method in ("balanced_mi", "unconstrained_mi"):
                scores = mutual_info_classif(
                    X, y, discrete_features=cfg["mi_discrete_features"],
                    random_state=self.seed,
                )
            elif self.method == "rf_importance":
                model = RandomForestClassifier(
                    n_estimators=cfg["rf_n_estimators"],
                    max_depth=cfg["rf_max_depth"],
                    min_samples_leaf=cfg["rf_min_samples_leaf"],
                    class_weight=cfg["rf_class_weight"],
                    random_state=self.seed, n_jobs=1,
                ).fit(X, y)
                scores = model.feature_importances_
                self.estimator_parameters_ = model.get_params(deep=True)
            elif self.method == "l1_logistic":
                scaler = StandardScaler().fit(X)
                model = OneVsRestClassifier(LogisticRegression(
                    C=cfg["l1_C"], penalty="l1", l1_ratio=1.0, solver="liblinear",
                    max_iter=cfg["l1_max_iter"],
                    class_weight=cfg["l1_class_weight"],
                    random_state=self.seed,
                ), n_jobs=1).fit(scaler.transform(X), y)
                scores = np.abs(np.vstack([m.coef_[0] for m in model.estimators_])).sum(axis=0)
                self.estimator_parameters_ = model.estimator.get_params(deep=True)
            elif self.method == "rfe_logistic":
                scaler = StandardScaler().fit(X)
                base = LogisticRegression(
                    C=cfg["rfe_C"], solver="lbfgs", max_iter=cfg["rfe_max_iter"],
                    class_weight=cfg["rfe_class_weight"], random_state=self.seed,
                )
                model = RFE(base, n_features_to_select=self.k,
                            step=cfg["rfe_step"]).fit(scaler.transform(X), y)
                # Preserve exactly the subset chosen by RFE. Importance among
                # retained items only determines its displayed within-panel order.
                scores = -model.ranking_.astype(float)
                retained = np.flatnonzero(model.support_)
                magnitude = np.abs(model.estimator_.coef_).sum(axis=0)
                scores[retained] = 1.0 + magnitude / (1.0 + magnitude.max())
                self.estimator_parameters_ = base.get_params(deep=True)
            elif self.method == "shap_xgboost":
                from xgboost import XGBClassifier
                model = XGBClassifier(
                    n_estimators=cfg["shap_n_estimators"],
                    max_depth=cfg["shap_max_depth"],
                    learning_rate=cfg["shap_learning_rate"],
                    min_child_weight=cfg["shap_min_child_weight"],
                    objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                    subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0,
                    reg_lambda=1.0, gamma=0.0, max_bin=256,
                    tree_method="hist", device="cpu", random_state=self.seed,
                    n_jobs=1, verbosity=0,
                ).fit(X, y)
                shap, _, error = exact_tree_shap(model, X)
                scores = np.abs(shap[:, :, :-1]).mean(axis=(0, 1))
                self.shap_additivity_error_ = error
                self.estimator_parameters_ = model.get_params(deep=True)
            else:
                scaler = StandardScaler().fit(X)
                model = FactorAnalysis(
                    n_components=cfg["factor_components"], rotation=None,
                    max_iter=cfg["factor_max_iter"], tol=cfg["factor_tol"],
                    svd_method="lapack", random_state=self.seed,
                ).fit(scaler.transform(X))
                scores = np.square(model.components_).sum(axis=0)
                self.estimator_parameters_ = model.get_params(deep=True)
            self.warnings_ = sorted(set(
                f"{type(w.message).__name__}: {w.message}" for w in caught
                if not isinstance(w.message, (FutureWarning, DeprecationWarning))
            ))
        self.scores_ = np.asarray(scores, dtype=float)
        if not np.isfinite(self.scores_).all():
            raise ValueError("Nonfinite feature-selection scores.")
        # Stable item-code tie break (Q01, Q02, ...).
        ranking = np.lexsort((np.arange(54), -self.scores_))
        if self.method == "balanced_mi":
            quota = cfg["quota"]
            if len(quota) != 3 or sum(quota) != self.k:
                raise ValueError("Balanced MI quotas must sum to k.")
            selected = []
            for group, take in zip(DOMAIN_INDICES, quota):
                if not 0 <= take <= len(group):
                    raise ValueError("Invalid domain quota.")
                selected.extend([j for j in ranking if j in group][:take])
            self.selected_indices_ = np.asarray(selected, dtype=int)
        else:
            self.selected_indices_ = ranking[:self.k].astype(int)
        self.ranking_ = ranking.astype(int)
        self.selected_codes_ = [ITEM_CODES[j] for j in self.selected_indices_]
        self.domain_counts_ = [int(np.isin(self.selected_indices_, g).sum()) for g in DOMAIN_INDICES]
        assert len(set(self.selected_indices_)) == self.k
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_indices_")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Prediction input must have the same 54-item order.")
        return X[:, self.selected_indices_]

    def get_support(self, indices=False):
        check_is_fitted(self, "selected_indices_")
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(54, dtype=bool)
        mask[self.selected_indices_] = True
        return mask

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_indices_")
        names = np.asarray(ITEM_CODES if input_features is None else input_features)
        return names[self.selected_indices_]
