"""Post-hoc numerical sensitivity of 54-item CFA to the PD eigenvalue floor.

This diagnostic does not choose a floor by agreement with the manuscript. The
primary reconstruction remains at 1e-6. Each scenario uses the same cached raw
polychoric matrix and the same CFA optimization settings as the primary run.

Command from the package root:
    PYTHONPATH=src python -m safety_repro.cfa_sensitivity \
        --output-dir results/full_run/cfa_sensitivity
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from . import psychometrics


def default_config() -> dict[str, Any]:
    return {
        "eigenvalue_floors": [1e-6, 1e-5, 1e-4, 1e-3],
        "primary_floor": 1e-6,
        "subsets": ["development", "validation"],
        "items": 54,
        "factors": 3,
        "analysis_status": "post_hoc_numerical_sensitivity_only",
        "source_psychometrics_dir": None,
    }


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_sensitivity(output_dir: str | Path, config: dict | None = None) -> dict:
    cfg = default_config()
    if config:
        cfg.update(config.get("cfa_sensitivity", config))
    output = Path(output_dir)
    source = Path(cfg["source_psychometrics_dir"]) if cfg["source_psychometrics_dir"] else output.parent / "psychometrics"
    primary_settings_path = source / "psychometrics_settings.json"
    primary_settings = json.loads(primary_settings_path.read_text())
    primary_floor = float(primary_settings["positive_definite"]["eigenvalue_floor"])
    if primary_floor != float(cfg["primary_floor"]):
        raise ValueError("Sensitivity primary floor does not match the frozen primary settings.")
    if cfg["items"] != 54 or cfg["factors"] != 3:
        raise ValueError("This diagnostic is prespecified for the 54-item, three-factor model only.")
    floors = [float(x) for x in cfg["eigenvalue_floors"]]
    if not floors or any(x <= 0 for x in floors) or len(set(floors)) != len(floors):
        raise ValueError("Eigenvalue floors must be unique positive values.")
    if primary_floor not in floors:
        raise ValueError("The primary floor must be included as a deterministic reproduction check.")
    output.mkdir(parents=True, exist_ok=True)
    names = [f"Q{i:02d}" for i in range(1, 55)]
    groups = np.r_[np.zeros(25, dtype=int), np.ones(25, dtype=int), np.full(4, 2, dtype=int)]
    module_hash_before = _sha256(Path(psychometrics.__file__))
    protocol = {
        "purpose": "Assess a concrete numerical-choice sensitivity in repaired polychoric 54-item CFA.",
        "analysis_status": cfg["analysis_status"],
        "primary_analysis": "The eigenvalue floor 1e-6 remains the primary reconstruction. No result is selected by agreement with the original paper.",
        "rationale": "Both raw 54-item polychoric matrices have negative eigenvalues. The ML discrepancy contains -logdet(R), which can respond strongly to the repair floor even when individual correlations and SRMR change little.",
        "varied_quantity": "Minimum eigenvalue before unit-diagonal rescaling, following the frozen repair algorithm.",
        "fixed_quantities": "Input data, split, empirical thresholds, raw polychoric estimates, three-factor simple structure, loading/residual bounds, factor-variance constraints, optimizer and deterministic starts.",
        "settings": cfg,
        "source_psychometrics_directory": str(source),
        "primary_settings_sha256": _sha256(primary_settings_path),
        "psychometrics_module_sha256": module_hash_before,
        "sensitivity_module_sha256": _sha256(Path(__file__)),
        "cfa_settings": primary_settings["cfa"],
        "inferential_limit": "All fit indices remain descriptive ML-on-polychoric indices, not robust ordinal WLSMV test statistics.",
        "source_files": {},
    }
    rows, logs = [], []
    start_all = time.monotonic()
    for subset in cfg["subsets"]:
        raw_path = source / subset / "polychoric_raw.npy"
        cache_path = source / subset / "polychoric_cache.json"
        raw = np.load(raw_path, allow_pickle=False)
        cache = json.loads(cache_path.read_text())
        if raw.shape != (54, 54):
            raise ValueError(f"Wrong raw polychoric matrix shape for {subset}: {raw.shape}")
        if cache["module_sha256"] != module_hash_before:
            raise ValueError("The cached primary run refers to a different psychometrics source version.")
        n = int(cache["n"])
        primary_fit = json.loads((source / subset / "54_items" / "3_factor" / "fit.json").read_text())
        protocol["source_files"][subset] = {
            "raw_matrix_sha256": _sha256(raw_path),
            "cache_metadata_sha256": _sha256(cache_path),
            "input_signature": cache["signature"],
            "n": n,
        }
        for floor in floors:
            started = time.monotonic()
            R, repair = psychometrics.positive_definite_correlation(raw, floor)
            fitted = psychometrics.fit_cfa(R, n, groups, primary_settings["cfa"])
            indices = fitted["indices"]
            logdet_R = float(np.linalg.slogdet(R)[1])
            logdet_sigma = float(np.linalg.slogdet(fitted["implied_covariance"])[1])
            trace_term = float(np.trace(np.linalg.solve(fitted["implied_covariance"], R)))
            if floor == primary_floor:
                for metric in ["discrepancy", "CFI", "TLI", "RMSEA", "SRMR"]:
                    if abs(indices[metric] - primary_fit[metric]) > 1e-7:
                        raise RuntimeError(f"Primary-floor reproduction discrepancy in {subset} {metric}.")
            label = f"{floor:.0e}".replace("-0", "-")
            folder = output / subset / f"floor_{label}"; folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(R, index=names, columns=names).to_csv(folder / "polychoric_pd.csv", index_label="item")
            pd.DataFrame(fitted["loadings"], index=names, columns=["factor_1", "factor_2", "factor_3"]).to_csv(folder / "loadings.csv", index_label="item")
            pd.DataFrame(fitted["factor_correlations"], index=["factor_1", "factor_2", "factor_3"], columns=["factor_1", "factor_2", "factor_3"]).to_csv(folder / "factor_correlations.csv", index_label="factor")
            _save_json(folder / "fit.json", indices)
            _save_json(folder / "repair.json", repair)
            _save_json(folder / "convergence.json", fitted["optimization"])
            row = {
                "subset": subset, "eigenvalue_floor": floor,
                "is_primary": floor == primary_floor, "n": n,
                "raw_negative_eigenvalues": int(np.count_nonzero(np.linalg.eigvalsh(raw) < 0)),
                **repair,
                "logdet_repaired_R": logdet_R,
                "logdet_implied_Sigma": logdet_sigma,
                "trace_inverse_Sigma_R": trace_term,
                "objective_without_minus_logdet_R": logdet_sigma + trace_term - len(R),
                **indices,
                "CFI_difference_from_primary": indices["CFI"] - primary_fit["CFI"],
                "RMSEA_difference_from_primary": indices["RMSEA"] - primary_fit["RMSEA"],
                "SRMR_difference_from_primary": indices["SRMR"] - primary_fit["SRMR"],
                "elapsed_seconds": time.monotonic() - started,
            }
            rows.append(row)
            for log in fitted["optimization"]:
                logs.append({"subset": subset, "eigenvalue_floor": floor, **log})
            print(json.dumps({"stage": "cfa_sensitivity", "subset": subset, "floor": floor,
                              "CFI": indices["CFI"], "RMSEA": indices["RMSEA"],
                              "SRMR": indices["SRMR"], "converged": indices["converged"]}), flush=True)
    if _sha256(Path(psychometrics.__file__)) != module_hash_before:
        raise RuntimeError("The frozen primary psychometrics source changed during sensitivity analysis.")
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "cfa_eigenvalue_floor_sensitivity.csv", index=False)
    pd.DataFrame(logs).to_csv(output / "convergence_all_starts.csv", index=False)
    ranges = []
    for subset, group in frame.groupby("subset", sort=False):
        ranges.append({"subset": subset, "CFI_min": float(group.CFI.min()), "CFI_max": float(group.CFI.max()),
                       "RMSEA_min": float(group.RMSEA.min()), "RMSEA_max": float(group.RMSEA.max()),
                       "SRMR_min": float(group.SRMR.min()), "SRMR_max": float(group.SRMR.max()),
                       "max_abs_CFI_change_from_primary": float(group.CFI_difference_from_primary.abs().max()),
                       "max_abs_SRMR_change_from_primary": float(group.SRMR_difference_from_primary.abs().max())})
    summary = {
        "status": "completed", "all_converged": bool(frame.converged.all()),
        "primary_floor_reproduced_within_1e_minus_7": True,
        "primary_results_unchanged": True,
        "scenarios": len(rows), "elapsed_seconds": time.monotonic() - start_all,
        "metric_ranges": ranges,
        "interpretation": "Changing the positive-definite repair floor changes the log determinant of the repaired correlation matrix and can substantially change chi-square-derived fit indices. This is sensitivity to an undocumented numerical choice, not evidence that the paper used a particular floor. Report the primary result and all sensitivity scenarios without selecting the closest manuscript match.",
        "results": rows,
    }
    _save_json(output / "sensitivity_protocol.json", protocol)
    _save_json(output / "sensitivity_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/full_run/cfa_sensitivity"))
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    settings = {"source_psychometrics_dir": str(args.source_dir)} if args.source_dir else None
    result = run_sensitivity(args.output_dir, settings)
    print(json.dumps({key: result[key] for key in ["status", "all_converged", "scenarios", "metric_ranges"]}, indent=2))


if __name__ == "__main__":
    main()
