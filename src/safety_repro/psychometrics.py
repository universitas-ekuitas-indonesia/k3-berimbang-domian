"""Measurement diagnostics and explicitly reconstructed polychoric-ML CFA.

The paper specifies CFA by ML discrepancy on a positive-definite polychoric
correlation matrix, with factor variances fixed to one. It explicitly disclaims
robust WLSMV. This module follows that design; it does not implement WLSMV and
does not identify its reconstructed numerical settings as the authors' settings.

Polychoric correlations use a two-step estimator: empirical marginal thresholds
are fixed before maximizing each 5-by-5 bivariate normal table likelihood over
rho. See the primary polycor manual, section polychor, Details:
https://cran.r-project.org/web/packages/polycor/polycor.pdf

All quantities are computed from input arrays. No manuscript target numbers are
used in estimation or optimization. Original reported results must be compared
outside this module.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr, ndtri
from scipy.stats import chi2


DOMAIN_NAMES = ["Keselamatan Individu", "Kepemimpinan Keselamatan", "Sistem Keselamatan"]


def default_config() -> dict[str, Any]:
    """Return all reconstructed settings; none are inferred author parameters."""
    return {
        "seed": 20261001,
        "polychoric": {
            "estimator": "two_step_empirical_thresholds_bounded_likelihood_rho",
            "categories": [1, 2, 3, 4, 5],
            "threshold_pseudocount": 0.0,
            "rho_bound": 0.999,
            "quadrature_nodes": 192,
            "likelihood_probability_floor": 1e-14,
            "xatol": 1e-6,
            "maxiter": 150,
            "jobs": 2,
        },
        "positive_definite": {
            "method": "symmetric_eigenvalue_floor_then_diagonal_rescaling",
            "eigenvalue_floor": 1e-6,
            "panel_matrix": "repair_raw_panel_submatrix_separately",
        },
        "cfa": {
            "estimator": "ML_discrepancy_on_polychoric_correlation_not_WLSMV",
            "factor_variance": 1.0,
            "cross_loadings": 0.0,
            "correlated_residuals": False,
            "positive_loadings": True,
            "loading_bounds": [1e-6, 2.0],
            "residual_variance_bounds": [1e-6, 5.0],
            "latent_partial_z_bounds": [-5.0, 5.0],
            "start_loadings": [0.60, 0.80, 0.95],
            "start_factor_correlations": [0.50, 0.80, 0.90],
            "optimizer": "L-BFGS-B",
            "maxiter": 3000,
            "maxls": 50,
            "ftol": 1e-11,
            "gtol": 1e-6,
            "chi_square_multiplier": "n_minus_1",
            "srmr": "root_mean_square_lower_triangle_including_diagonal_of_R_minus_standardized_implied_R",
        },
        "verbose": True,
    }


def _merge(base: dict, supplied: dict | None) -> dict:
    out = deepcopy(base)
    if supplied:
        if "psychometrics" in supplied:
            supplied = supplied["psychometrics"]
        for key, value in supplied.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = _merge(out[key], value)
            else:
                out[key] = value
    return out


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _signature(X: np.ndarray, settings: dict, extra: Any = None) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(X, dtype="<f8").tobytes(order="C"))
    h.update(json.dumps(settings, sort_keys=True).encode())
    h.update(json.dumps(extra, sort_keys=True).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def _matrix_csv(path: Path, a: np.ndarray, labels: list[str]) -> None:
    pd.DataFrame(a, index=labels, columns=labels).to_csv(path, index_label="item")


def _progress(settings: dict, event: str, **kwargs: Any) -> None:
    if settings.get("verbose", True):
        print(json.dumps({"stage": "psychometrics", "event": event, **kwargs}), flush=True)


class BivariateNormalQuadrature:
    """Deterministic bivariate normal CDF via integration over correlation.

    Uses Phi2(a,b;rho) = Phi(a)Phi(b) + integral_0^rho phi2(a,b;t) dt.
    Gauss-Legendre integration avoids randomized multivariate-normal CDF calls.
    Boundary infinities are handled exactly. The result is a full grid of CDFs.
    """

    def __init__(self, nodes: int = 192):
        self.nodes, self.weights = leggauss(nodes)

    def cdf_grid(self, a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        pa, pb = ndtr(a), ndtr(b)
        out = pa[:, None] * pb[None, :]
        ia, ib = np.flatnonzero(np.isfinite(a)), np.flatnonzero(np.isfinite(b))
        if rho == 0.0 or not len(ia) or not len(ib):
            return out
        aa = a[ia, None, None]
        bb = b[None, ib, None]
        t = (rho / 2.0) * (self.nodes + 1.0)
        one_minus = 1.0 - t * t
        density = np.exp(-(aa * aa - 2.0 * aa * bb * t + bb * bb) / (2.0 * one_minus))
        density /= 2.0 * np.pi * np.sqrt(one_minus)
        increment = (rho / 2.0) * np.sum(density * self.weights, axis=2)
        values = out[np.ix_(ia, ib)] + increment
        # Enforce exact Frechet bounds against tiny numerical roundoff only.
        lower = np.maximum(pa[ia, None] + pb[None, ib] - 1.0, 0.0)
        upper = np.minimum(pa[ia, None], pb[None, ib])
        out[np.ix_(ia, ib)] = np.clip(values, lower, upper)
        return out

    def table_probabilities(self, tx: np.ndarray, ty: np.ndarray, rho: float) -> np.ndarray:
        cdf = self.cdf_grid(tx, ty, rho)
        return np.diff(np.diff(cdf, axis=0), axis=1)


def empirical_thresholds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X)
    if X.ndim != 2 or not np.isin(X, [1, 2, 3, 4, 5]).all():
        raise ValueError("Polychoric input must be a complete matrix of integers 1..5.")
    n, p = X.shape
    counts = np.array([np.bincount(X[:, j].astype(int) - 1, minlength=5) for j in range(p)])
    if np.any(np.count_nonzero(counts, axis=1) < 2):
        raise ValueError("A constant ordinal item prevents correlation estimation.")
    cumulative = np.cumsum(counts, axis=1)[:, :4] / n
    cuts = ndtri(cumulative)
    return np.column_stack([np.full(p, -np.inf), cuts, np.full(p, np.inf)]), counts


def _polychoric_pair(X: np.ndarray, tx: np.ndarray, ty: np.ndarray, i: int, j: int,
                     settings: dict, quadrature: BivariateNormalQuadrature) -> tuple[int, int, dict]:
    codes = 5 * (X[:, i].astype(int) - 1) + X[:, j].astype(int) - 1
    table = np.bincount(codes, minlength=25).reshape(5, 5)
    observed = table > 0
    count = table[observed]
    min_probability = settings["likelihood_probability_floor"]

    def objective(rho: float) -> float:
        probs = quadrature.table_probabilities(tx, ty, rho)
        return float(-np.dot(count, np.log(np.maximum(probs[observed], min_probability))))

    bound = float(settings["rho_bound"])
    fit = minimize_scalar(objective, method="bounded", bounds=(-bound, bound),
                          options={"xatol": settings["xatol"], "maxiter": settings["maxiter"]})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Polychoric optimization failed for item pair {i},{j}: {fit.message}")
    rho = float(fit.x)
    probabilities = quadrature.table_probabilities(tx, ty, rho)
    result = {
        "rho": rho,
        "negative_log_likelihood": float(fit.fun),
        "success": bool(fit.success),
        "n_evaluations": int(fit.nfev),
        "boundary_estimate": bool(abs(rho) >= bound - 10.0 * settings["xatol"]),
        "zero_count_cells": int(np.count_nonzero(table == 0)),
        "minimum_raw_cell_probability": float(probabilities.min()),
        "probability_floor_used_in_observed_cells": bool(np.any(probabilities[observed] < min_probability)),
    }
    return i, j, result


def polychoric_matrix(X: np.ndarray, item_names: list[str] | None = None,
                      settings: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Compute raw two-step polychoric correlations and pair-level diagnostics."""
    cfg = default_config()["polychoric"]
    cfg.update(settings or {})
    if cfg["threshold_pseudocount"] != 0.0:
        raise ValueError("Pseudocounts are not implemented; the protocol requires empirical margins.")
    X = np.asarray(X, dtype=float)
    _, p = X.shape
    names = item_names or [f"Q{i + 1:02d}" for i in range(p)]
    cuts, counts = empirical_thresholds(X)
    q = BivariateNormalQuadrature(cfg["quadrature_nodes"])
    pairs = [(i, j) for i in range(p) for j in range(i)]

    def worker(pair: tuple[int, int]):
        i, j = pair
        return _polychoric_pair(X, cuts[i], cuts[j], i, j, cfg, q)

    if int(cfg["jobs"]) > 1:
        with ThreadPoolExecutor(max_workers=int(cfg["jobs"])) as pool:
            values = list(pool.map(worker, pairs))
    else:
        values = list(map(worker, pairs))
    matrix, details = np.eye(p), []
    for i, j, result in values:
        matrix[i, j] = matrix[j, i] = result["rho"]
        details.append({"item_i": names[i], "item_j": names[j], **result})
    return matrix, cuts, counts, details


def positive_definite_correlation(matrix: np.ndarray, eigenvalue_floor: float = 1e-6) -> tuple[np.ndarray, dict]:
    """Eigenvalue-floor repair followed by unit-diagonal normalization."""
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    clipped = np.maximum(eigenvalues, float(eigenvalue_floor))
    if np.any(eigenvalues < eigenvalue_floor):
        repaired = (eigenvectors * clipped) @ eigenvectors.T
        scaling = np.sqrt(np.diag(repaired))
        repaired /= scaling[:, None] * scaling[None, :]
        repaired = (repaired + repaired.T) / 2.0
        np.fill_diagonal(repaired, 1.0)
    else:
        repaired = a.copy()
    after = np.linalg.eigvalsh(repaired)
    info = {
        "method": "eigenvalue_floor_then_diagonal_rescaling",
        "eigenvalue_floor_before_rescaling": float(eigenvalue_floor),
        "minimum_eigenvalue_before": float(eigenvalues.min()),
        "minimum_eigenvalue_after": float(after.min()),
        "eigenvalues_modified": int(np.count_nonzero(eigenvalues < eigenvalue_floor)),
        "frobenius_change": float(np.linalg.norm(repaired - a, ord="fro")),
        "maximum_absolute_change": float(np.max(np.abs(repaired - a))),
        "condition_number_after": float(after.max() / after.min()),
    }
    if after.min() <= 0:
        raise RuntimeError("The corrected correlation matrix is not positive definite.")
    return repaired, info


def _factor_correlation(z: np.ndarray, q: int) -> tuple[np.ndarray, list[np.ndarray]]:
    if q == 1:
        return np.ones((1, 1)), []
    if q != 3:
        raise ValueError("Only the prespecified one- and three-factor CFA models are supported.")
    a, b, c = np.tanh(z)
    sa, sb = np.sqrt(1 - a * a), np.sqrt(1 - b * b)
    r23 = a * b + c * sa * sb
    phi = np.array([[1, a, b], [a, 1, r23], [b, r23, 1]], dtype=float)
    derivatives = []
    for which in range(3):
        d = np.zeros((3, 3))
        if which == 0:
            d[0, 1] = d[1, 0] = 1 - a * a
            d[1, 2] = d[2, 1] = (b - c * a * sb / sa) * (1 - a * a)
        elif which == 1:
            d[0, 2] = d[2, 0] = 1 - b * b
            d[1, 2] = d[2, 1] = (a - c * b * sa / sb) * (1 - b * b)
        else:
            d[1, 2] = d[2, 1] = sa * sb * (1 - c * c)
        derivatives.append(d)
    return phi, derivatives


def _cfa_objective(params: np.ndarray, sample_correlation: np.ndarray,
                   groups: np.ndarray, q: int, logdet_sample: float) -> tuple[float, np.ndarray]:
    p = len(groups)
    loadings = params[:p]
    residuals = np.exp(params[p:2 * p])
    phi, derivatives = _factor_correlation(params[2 * p:], q)
    lam = np.zeros((p, q))
    lam[np.arange(p), groups] = loadings
    sigma = lam @ phi @ lam.T + np.diag(residuals)
    chol, lower = cho_factor(sigma, lower=True, check_finite=False)
    inverse = cho_solve((chol, lower), np.eye(p), check_finite=False)
    logdet_sigma = 2.0 * np.log(np.diag(chol)).sum()
    discrepancy = logdet_sigma + np.sum(sample_correlation * inverse.T) - logdet_sample - p
    G = inverse - inverse @ sample_correlation @ inverse
    dload = 2.0 * (G @ lam @ phi)[np.arange(p), groups]
    dresid = np.diag(G) * residuals
    H = lam.T @ G @ lam
    dlatent = [np.sum(H * dphi) for dphi in derivatives]
    gradient = np.concatenate([dload, dresid, np.asarray(dlatent)])
    return float(discrepancy), gradient


def _fit_indices(discrepancy: float, sample_correlation: np.ndarray, implied_covariance: np.ndarray,
                 n: int, parameter_count: int) -> dict:
    p = len(sample_correlation)
    df = p * (p + 1) // 2 - parameter_count
    df_baseline = p * (p - 1) // 2
    logdet = np.linalg.slogdet(sample_correlation)[1]
    chi_square = (n - 1) * max(float(discrepancy), 0.0)
    baseline_discrepancy = -float(logdet)
    baseline_chi_square = (n - 1) * baseline_discrepancy
    excess, baseline_excess = max(chi_square - df, 0.0), max(baseline_chi_square - df_baseline, 0.0)
    cfi_denominator = max(excess, baseline_excess)
    cfi = 1.0 - excess / cfi_denominator if cfi_denominator > 0 else 1.0
    tli_denominator = baseline_chi_square / df_baseline - 1.0
    tli = (baseline_chi_square / df_baseline - chi_square / df) / tli_denominator if tli_denominator else None
    rmsea = np.sqrt(max((chi_square - df) / (df * (n - 1)), 0.0))
    d = np.sqrt(np.diag(implied_covariance))
    implied_correlation = implied_covariance / (d[:, None] * d[None, :])
    residual = sample_correlation - implied_correlation
    srmr = np.sqrt(np.mean(residual[np.tril_indices(p)] ** 2))
    return {
        "n": int(n), "items": int(p), "parameters": int(parameter_count), "df": int(df),
        "discrepancy": float(discrepancy), "chi_square_descriptive": float(chi_square),
        "baseline_discrepancy": float(baseline_discrepancy),
        "baseline_chi_square_descriptive": float(baseline_chi_square), "baseline_df": int(df_baseline),
        "CFI": float(cfi), "TLI": None if tli is None else float(tli),
        "RMSEA": float(rmsea), "SRMR": float(srmr),
        "robust_correction": "none; indices are descriptive and not equivalent to ordinal WLSMV",
        "df_formula": "p*(p+1)/2 - [2*p + q*(q-1)/2]",
        "chi_square_formula": "(n-1) * F_ML",
        "srmr_formula": "sqrt(mean((R - cov2cor(Sigma))[lower_triangle_including_diagonal]**2))",
    }


def fit_cfa(sample_correlation: np.ndarray, n: int, groups: np.ndarray,
            settings: dict | None = None) -> dict:
    """Fit prespecified simple CFA structure using analytic ML gradients.

    `groups` assigns each item to one of either one or three factors. Factor
    variances are fixed at one, residual variances are freely estimated and
    positive, and cross-loadings/correlated residuals are fixed to zero.
    """
    cfg = default_config()["cfa"]
    cfg.update(settings or {})
    R = np.asarray(sample_correlation, dtype=float)
    groups = np.asarray(groups, dtype=int)
    p, q = len(groups), len(np.unique(groups))
    if not np.array_equal(np.unique(groups), np.arange(q)) or q not in (1, 3):
        raise ValueError("Factor groups must be contiguous labels starting at zero, with one or three factors.")
    if np.any(np.bincount(groups) < 3):
        raise ValueError("Each CFA factor requires at least three items in this reconstruction.")
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0 or np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError("CFA requires a positive-definite input correlation matrix.")
    bounds = [tuple(cfg["loading_bounds"])] * p
    bounds += [(float(np.log(cfg["residual_variance_bounds"][0])),
                float(np.log(cfg["residual_variance_bounds"][1])))] * p
    bounds += [tuple(cfg["latent_partial_z_bounds"])] * (q * (q - 1) // 2)
    candidates, log = [], []
    start_pairs = list(zip(cfg["start_loadings"], cfg["start_factor_correlations"], strict=True))
    for index, (loading, factor_correlation) in enumerate(start_pairs):
        start = np.r_[np.full(p, loading), np.full(p, np.log(max(1 - loading ** 2, 0.05)))]
        if q == 3:
            # Three equal marginal correlations r imply partial r/(1+r).
            start = np.r_[start, np.arctanh([factor_correlation, factor_correlation,
                                            factor_correlation / (1 + factor_correlation)])]
        begin = time.monotonic()
        result = minimize(_cfa_objective, start, args=(R, groups, q, float(logdet)), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": cfg["maxiter"], "ftol": cfg["ftol"],
                                   "gtol": cfg["gtol"], "maxls": cfg["maxls"]})
        candidates.append(result)
        log.append({"start_index": index, "start_loading": loading,
                    "start_factor_correlation": factor_correlation if q == 3 else None,
                    "success": bool(result.success), "message": str(result.message),
                    "iterations": int(result.nit), "evaluations": int(result.nfev),
                    "discrepancy": float(result.fun),
                    "gradient_infinity_norm": float(np.max(np.abs(result.jac))),
                    "elapsed_seconds": time.monotonic() - begin})
    finite = [i for i, r in enumerate(candidates) if np.isfinite(r.fun)]
    if not finite:
        raise RuntimeError("All CFA starting points returned non-finite objectives.")
    converged = [i for i in finite if candidates[i].success]
    chosen = min(converged or finite, key=lambda i: candidates[i].fun)
    result = candidates[chosen]
    lam = np.zeros((p, q)); lam[np.arange(p), groups] = result.x[:p]
    residuals = np.exp(result.x[p:2 * p])
    phi, _ = _factor_correlation(result.x[2 * p:], q)
    sigma = lam @ phi @ lam.T + np.diag(residuals)
    std = np.sqrt(np.diag(sigma))
    implied_correlation = sigma / (std[:, None] * std[None, :])
    indices = _fit_indices(result.fun, R, sigma, n, 2 * p + q * (q - 1) // 2)
    indices.update({"factors": int(q), "converged": bool(result.success), "chosen_start": int(chosen),
                    "gradient_infinity_norm": float(np.max(np.abs(result.jac))),
                    "loading_at_lower_bound": int(np.count_nonzero(np.isclose(result.x[:p], cfg["loading_bounds"][0], atol=1e-7))),
                    "loading_at_upper_bound": int(np.count_nonzero(np.isclose(result.x[:p], cfg["loading_bounds"][1], atol=1e-7))),
                    "residual_at_lower_bound": int(np.count_nonzero(np.isclose(residuals, cfg["residual_variance_bounds"][0], atol=1e-7))),
                    "factor_correlation_minimum_eigenvalue": float(np.linalg.eigvalsh(phi).min()),
                    "implied_covariance_minimum_eigenvalue": float(np.linalg.eigvalsh(sigma).min())})
    return {"indices": indices, "loadings": lam, "standardized_loadings": lam / std[:, None],
            "residual_variances": residuals, "factor_correlations": phi,
            "implied_covariance": sigma, "implied_correlation": implied_correlation,
            "correlation_residual": R - implied_correlation, "optimization": log,
            "parameters": result.x, "settings": cfg}


def measurement_diagnostics(X: np.ndarray, item_names: list[str] | None = None) -> dict:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 54 or not np.isfinite(X).all():
        raise ValueError("Diagnostics expect 54 complete numeric items.")
    n, p = X.shape
    names = item_names or [f"Q{i + 1:02d}" for i in range(p)]
    scores = X.mean(axis=1)
    rows = []
    for label, idx in [(DOMAIN_NAMES[0], np.arange(25)), (DOMAIN_NAMES[1], np.arange(25, 50)),
                       (DOMAIN_NAMES[2], np.arange(50, 54)), ("Instrumen keseluruhan", np.arange(54))]:
        a = X[:, idx]; k = len(idx); score = a.mean(axis=1)
        alpha = k / (k - 1) * (1 - a.var(axis=0, ddof=1).sum() / a.sum(axis=1).var(ddof=1))
        rows.append({"scale": label, "items": k, "n": n, "mean": float(score.mean()),
                     "SD": float(score.std(ddof=1)), "alpha": float(alpha),
                     "pooled_response_SD_for_audit_only": float(a.ravel().std(ddof=1))})
    pearson = np.corrcoef(X, rowvar=False)
    inv = np.linalg.inv(pearson)
    partial = -inv / np.sqrt(np.diag(inv)[:, None] * np.diag(inv)[None, :])
    r2 = pearson ** 2; partial2 = partial ** 2
    np.fill_diagonal(r2, 0); np.fill_diagonal(partial2, 0)
    kmo = r2.sum() / (r2.sum() + partial2.sum())
    kmo_item = r2.sum(axis=0) / (r2.sum(axis=0) + partial2.sum(axis=0))
    bartlett = -(n - 1 - (2 * p + 5) / 6) * np.linalg.slogdet(pearson)[1]
    df = p * (p - 1) // 2
    eigenvalues = np.linalg.eigvalsh(pearson)[::-1]
    total = X.sum(axis=1)
    item_stats = []
    for j, name in enumerate(names):
        item_stats.append({"item": name, "mean": float(X[:, j].mean()), "SD": float(X[:, j].std(ddof=1)),
                           "corrected_item_total_correlation": float(np.corrcoef(X[:, j], total - X[:, j])[0, 1]),
                           "KMO_item": float(kmo_item[j]),
                           "proportion_response_5": float(np.mean(X[:, j] == 5))})
    return {"scale_statistics": rows, "item_statistics": item_stats, "pearson": pearson,
            "summary": {"n": n, "items": p, "missing_item_values": int(np.isnan(X).sum()),
                        "KMO": float(kmo), "Bartlett_chi_square": float(bartlett), "Bartlett_df": df,
                        "Bartlett_p": float(chi2.sf(bartlett, df)),
                        "Bartlett_p_note": "A stored zero denotes numerical underflow; report p<0.001.",
                        "score_mean": float(scores.mean()), "score_SD_sample": float(scores.std(ddof=1)),
                        "ceiling_exactly_5_count": int(np.count_nonzero(scores == 5)),
                        "ceiling_exactly_5_proportion": float(np.mean(scores == 5)),
                        "ceiling_at_least_4_8_count": int(np.count_nonzero(scores >= 4.8)),
                        "ceiling_at_least_4_8_proportion": float(np.mean(scores >= 4.8)),
                        "first_component_variance_proportion": float(eigenvalues[0] / p),
                        "eigenvalues_above_one": int(np.count_nonzero(eigenvalues > 1)),
                        "variance_proportion_eigenvalues_above_one": float(eigenvalues[eigenvalues > 1].sum() / p),
                        "eigenvalues": eigenvalues.tolist(),
                        "diagnostic_correlation_type": "Pearson; ordinal sensitivity is evaluated separately by polychoric CFA"}}


def run_psychometrics(X: np.ndarray, development_indices: np.ndarray, validation_indices: np.ndarray,
                      panel_item_indices: np.ndarray, output_dir: str | Path, config: dict | None = None) -> dict:
    """Run all diagnostics and eight CFA models, with auditable matrix caching.

    Parameters use zero-based row and item indices. The panel is passed in from
    the development-only ML selection, never selected using CFA validation fit.
    Raw 54-item correlations are computed once per subset. The 15-item raw
    submatrix is then repaired independently to avoid the full-matrix repair
    influencing the selected panel covariance matrix.
    """
    cfg = _merge(default_config(), config)
    X = np.asarray(X, dtype=float)
    dev, val = np.asarray(development_indices, dtype=int), np.asarray(validation_indices, dtype=int)
    panel = np.asarray(panel_item_indices, dtype=int)
    if X.shape[1] != 54 or not np.isin(X, [1, 2, 3, 4, 5]).all():
        raise ValueError("Expected 54 complete Likert items with values 1..5.")
    if len(np.intersect1d(dev, val)) or len(np.union1d(dev, val)) != len(X):
        raise ValueError("Development and validation indices must be disjoint and cover the dataset.")
    if len(panel) != 15 or len(np.unique(panel)) != 15 or np.any((panel < 0) | (panel >= 54)):
        raise ValueError("Expected a unique, in-range, 15-item development-selected panel.")
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    names = [f"Q{i + 1:02d}" for i in range(54)]
    _json(output / "psychometrics_settings.json", cfg)
    begin = time.monotonic()
    diagnostics = measurement_diagnostics(X, names)
    pd.DataFrame(diagnostics["scale_statistics"]).to_csv(output / "table1_measurement_diagnostics.csv", index=False)
    pd.DataFrame(diagnostics["item_statistics"]).to_csv(output / "item_diagnostics.csv", index=False)
    _matrix_csv(output / "pearson_full.csv", diagnostics["pearson"], names)
    _json(output / "measurement_summary.json", diagnostics["summary"])
    summary, pd_changes = [], []
    for subset, row_indices in [("development", dev), ("validation", val)]:
        sub = output / subset; sub.mkdir(exist_ok=True)
        data = X[row_indices]
        signature = _signature(data, cfg["polychoric"], {"subset": subset, "items": names})
        cache_path, metadata_path = sub / "polychoric_raw.npy", sub / "polychoric_cache.json"
        cached = False
        if cache_path.exists() and metadata_path.exists():
            cached = json.loads(metadata_path.read_text())["signature"] == signature
        if cached:
            raw = np.load(cache_path, allow_pickle=False)
            _progress(cfg, "polychoric_cache_hit", subset=subset)
        else:
            _progress(cfg, "polychoric_start", subset=subset, n=len(data), pairs=1431)
            started = time.monotonic()
            raw, thresholds, counts, details = polychoric_matrix(data, names, cfg["polychoric"])
            np.save(cache_path, raw)
            _matrix_csv(sub / "polychoric_raw.csv", raw, names)
            pd.DataFrame(thresholds, index=names, columns=["minus_inf", "cut_1", "cut_2", "cut_3", "cut_4", "plus_inf"]).to_csv(sub / "thresholds.csv", index_label="item")
            pd.DataFrame(counts, index=names, columns=["response_1", "response_2", "response_3", "response_4", "response_5"]).to_csv(sub / "category_counts.csv", index_label="item")
            pd.DataFrame(details).to_csv(sub / "polychoric_pair_diagnostics.csv", index=False)
            _json(metadata_path, {"signature": signature, "n": len(data), "pairs": len(details),
                                  "elapsed_seconds": time.monotonic() - started,
                                  "boundary_estimates": sum(d["boundary_estimate"] for d in details),
                                  "observed_probability_floor_pairs": sum(d["probability_floor_used_in_observed_cells"] for d in details),
                                  "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
            _progress(cfg, "polychoric_done", subset=subset, seconds=round(time.monotonic() - started, 2))
        for instrument, item_indices in [("54_items", np.arange(54)), ("15_items", panel)]:
            selected_names = [names[j] for j in item_indices]
            R, correction = positive_definite_correlation(raw[np.ix_(item_indices, item_indices)], cfg["positive_definite"]["eigenvalue_floor"])
            pd_changes.append({"subset": subset, "instrument": instrument, **correction})
            target = sub / instrument; target.mkdir(exist_ok=True)
            _matrix_csv(target / "polychoric_pd.csv", R, selected_names)
            _json(target / "positive_definite_repair.json", correction)
            for q in [1, 3]:
                groups = np.zeros(len(item_indices), dtype=int) if q == 1 else np.where(item_indices < 25, 0, np.where(item_indices < 50, 1, 2))
                _progress(cfg, "cfa_start", subset=subset, instrument=instrument, factors=q)
                fitted = fit_cfa(R, len(row_indices), groups, cfg["cfa"])
                folder = target / f"{q}_factor"; folder.mkdir(exist_ok=True)
                _json(folder / "fit.json", fitted["indices"])
                _json(folder / "optimization_starts.json", fitted["optimization"])
                _json(folder / "settings.json", fitted["settings"])
                columns = [f"factor_{j + 1}" for j in range(q)]
                pd.DataFrame(fitted["loadings"], index=selected_names, columns=columns).to_csv(folder / "loadings.csv", index_label="item")
                pd.DataFrame(fitted["standardized_loadings"], index=selected_names, columns=columns).to_csv(folder / "standardized_loadings.csv", index_label="item")
                pd.DataFrame({"item": selected_names, "factor": groups + 1, "residual_variance": fitted["residual_variances"]}).to_csv(folder / "residual_variances.csv", index=False)
                _matrix_csv(folder / "factor_correlations.csv", fitted["factor_correlations"], columns)
                for label in ["implied_covariance", "implied_correlation", "correlation_residual"]:
                    _matrix_csv(folder / f"{label}.csv", fitted[label], selected_names)
                np.save(folder / "optimizer_parameters.npy", fitted["parameters"])
                summary.append({"subset": subset, "instrument": instrument, **fitted["indices"]})
                _progress(cfg, "cfa_done", subset=subset, instrument=instrument, factors=q,
                          converged=fitted["indices"]["converged"], CFI=round(fitted["indices"]["CFI"], 5))
    pd.DataFrame(summary).to_csv(output / "table2_cfa_fit.csv", index=False)
    pd.DataFrame(pd_changes).to_csv(output / "positive_definite_repairs.csv", index=False)
    report = {"measurement_summary": diagnostics["summary"], "cfa_models": summary,
              "positive_definite_repairs": pd_changes, "elapsed_seconds": time.monotonic() - begin,
              "panel_items": [names[j] for j in panel],
              "limitations": ["Polychoric thresholds are estimated in a two-step procedure, not joint threshold-correlation ML.",
                              "CFA is ML discrepancy applied to repaired polychoric matrices, not robust WLSMV.",
                              "Reported chi-square-derived indices are descriptive; no CFA significance p-values or standard errors are claimed.",
                              "Positive loadings, numerical bounds, PD repair, and optimization starts are reconstruction decisions.",
                              "Development and validation fits estimate model parameters separately; this is a structural sensitivity analysis, not prediction on held-out outcomes."]}
    _json(output / "psychometrics_summary.json", report)
    return report


def numerical_self_test() -> dict:
    """Independent numerical checks for the custom correlation/CFA routines.

    Synthetic arrays here are software tests only. They are never substituted
    for the empirical survey or included among the research experiment results.
    """
    from scipy.integrate import quad

    q = BivariateNormalQuadrature(default_config()["polychoric"]["quadrature_nodes"])
    cdf_error = 0.0
    for rho in [-0.999, -0.95, 0.3, 0.99, 0.999]:
        for a, b in [(-3.0, -3.0), (-2.9, -3.0), (-1.0, -1.0), (0.0, 0.0), (0.5, 0.5), (-3.0, 1.0)]:
            estimate = q.cdf_grid(np.array([a]), np.array([b]), rho)[0, 0]
            reference = quad(lambda x: np.exp(-x*x/2) / np.sqrt(2*np.pi)
                             * ndtr((b-rho*x) / np.sqrt(1-rho*rho)),
                             -np.inf, a, epsabs=1e-11, epsrel=1e-11, limit=250)[0]
            cdf_error = max(cdf_error, abs(estimate-reference))
    assert cdf_error < 1e-9, ("Bivariate normal quadrature", cdf_error)
    p = 9
    groups = np.repeat(np.arange(3), 3)
    phi, _ = _factor_correlation(np.array([0.4, 0.6, 0.2]), 3)
    lam = np.zeros((p, 3)); lam[np.arange(p), groups] = np.linspace(0.65, 0.85, p)
    R = lam @ phi @ lam.T + np.diag(1 - np.sum(lam*lam, axis=1))
    logdet = np.linalg.slogdet(R)[1]
    params = np.r_[np.full(p, 0.7), np.full(p, np.log(0.4)), [0.2, 0.3, 0.1]]
    _, gradient = _cfa_objective(params, R, groups, 3, logdet)
    numerical = np.zeros_like(params)
    step = 1e-5
    for j in range(len(params)):
        delta = np.zeros_like(params); delta[j] = step
        numerical[j] = (_cfa_objective(params+delta, R, groups, 3, logdet)[0]
                        - _cfa_objective(params-delta, R, groups, 3, logdet)[0]) / (2*step)
    gradient_error = float(np.max(np.abs(gradient-numerical)))
    assert gradient_error < 1e-6, ("CFA analytic gradient", gradient_error)
    fit = fit_cfa(R, 1000, groups)
    assert fit["indices"]["converged"] and fit["indices"]["discrepancy"] < 1e-8
    rng = np.random.default_rng(20261001)
    latent = rng.multivariate_normal([0, 0], [[1, 0.65], [0.65, 1]], size=8000)
    ordinal = np.digitize(latent, [-1.0, -0.3, 0.3, 1.0]) + 1
    corr, _, _, _ = polychoric_matrix(ordinal, settings={"jobs": 1})
    assert abs(corr[0, 1]-0.65) < 0.03
    repaired, pd_info = positive_definite_correlation(np.array([[1, .9, .9], [.9, 1, -.1], [.9, -.1, 1]]))
    assert np.linalg.eigvalsh(repaired).min() > 0 and np.allclose(np.diag(repaired), 1)
    return {"status": "passed", "cdf_vs_adaptive_quadrature_max_absolute_error": float(cdf_error),
            "cfa_gradient_vs_central_difference_max_absolute_error": gradient_error,
            "known_covariance_cfa_discrepancy": fit["indices"]["discrepancy"],
            "synthetic_correlation_expected": 0.65, "synthetic_correlation_estimated": float(corr[0, 1]),
            "positive_definite_repair_test": pd_info,
            "note": "All synthetic inputs in this self-test are unit-test fixtures, not research data."}
