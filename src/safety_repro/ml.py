"""Auditable ML experiments for the JTIIK reconstruction.

No reported manuscript metric is used for tuning. The protocol fixes balanced
MI as the primary reconstructed family before looking at rerun results.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, recall_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .selectors import (ITEM_CODES, METHODS, SurveySelector,
                        default_selector_options, exact_tree_shap)

MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]
METRIC_NAMES = ["accuracy", "macro_f1", "balanced_accuracy", "mcc", "low_recall"]


def default_config():
    """Complete protocol-level choices, disclosed as newly specified settings."""
    return {
        "seed": 20261001, "n_jobs": 4, "inner_folds": 3, "outer_folds": 5,
        "outer_repeats": 5, "primary_selector": "balanced_mi", "panel_size": 15,
        "selector_methods": METHODS.copy(), "models": MODEL_NAMES.copy(),
        "selector_options": default_selector_options(),
        "comparison_evaluator": {
            "n_estimators": 200, "criterion": "gini", "max_depth": None,
            "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": "sqrt", "bootstrap": True,
            "class_weight": "balanced_subsample", "n_jobs": 1,
        },
        "model_specs": {
            "logistic_regression": {
                "fixed": {"solver": "lbfgs", "max_iter": 5000, "tol": 0.0001,
                          "fit_intercept": True, "warm_start": False},
                "grid": {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
            },
            "random_forest": {
                "fixed": {"n_estimators": 200, "criterion": "gini",
                          "min_samples_split": 2, "max_features": "sqrt",
                          "bootstrap": True, "oob_score": False, "n_jobs": 1},
                "grid": {"max_depth": [None, 6, 12], "min_samples_leaf": [1, 3],
                         "class_weight": [None, "balanced_subsample"]},
            },
            "xgboost": {
                "fixed": {"n_estimators": 200, "objective": "multi:softprob",
                          "num_class": 3, "eval_metric": "mlogloss", "subsample": 1.0,
                          "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0,
                          "gamma": 0.0, "max_bin": 256, "tree_method": "hist",
                          "device": "cpu", "n_jobs": 1, "verbosity": 0},
                "grid": {"max_depth": [2, 4], "learning_rate": [0.05, 0.1],
                         "min_child_weight": [1, 3]},
            },
        },
        "tuning_metric": "macro_f1", "inner_shuffle": True,
        "candidate_tie_break": "first in sklearn ParameterGrid order",
        "oof_vote_tie_break": "mean probability among tied classes, then lowest class code",
        "metric_class_order": [0, 1, 2], "zero_division": 0,
        "selection_policy": "fit on each training partition; never on its test partition",
        "shap_backend": "XGBoost native exact TreeSHAP, raw margins, all three classes",
    }


def _merge(base, updates):
    result = deepcopy(base)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def effective_config(config=None):
    return _merge(default_config(), config)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list, set)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        # XGBoost's documented missing-value sentinel is NaN. Preserve its
        # meaning as text in parameter provenance while emitting strict JSON.
        return "NaN" if np.isnan(obj) else ("Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _source_hash():
    h = hashlib.sha256()
    for path in [Path(__file__), Path(__file__).with_name("selectors.py")]:
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def _signature(X, y, config, descriptor):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    h.update(json.dumps(_jsonable(config), sort_keys=True).encode())
    h.update(json.dumps(_jsonable(descriptor), sort_keys=True).encode())
    h.update(_source_hash().encode())
    return h.hexdigest()


def _cached(path, signature, function):
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            print(f"Resuming cached {path.name}", flush=True)
            return previous["result"]
    result = function()
    _dump(path, {"signature": signature, "created_at": datetime.now(timezone.utc).isoformat(),
                 "source_sha256": _source_hash(), "result": result})
    return result


def _prepare(X, y, row_ids):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    if X.ndim != 2 or X.shape[1] != 54 or len(X) != len(y):
        raise ValueError("Expected aligned X[n,54] and y[n].")
    if not np.isfinite(X).all() or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Nonfinite input or invalid class code.")
    row_ids = np.arange(1, len(y)+1) if row_ids is None else np.asarray(row_ids)
    if len(row_ids) != len(y) or len(set(row_ids.tolist())) != len(y):
        raise ValueError("row_ids must be unique and align with X.")
    return X, y, row_ids


def _validate_partition(train, test, n, require_all=True):
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
        raise ValueError("Duplicate rows in a partition.")
    if len(np.intersect1d(train, test)):
        raise ValueError("Train/test overlap: data leakage.")
    if not len(train) or not len(test) or min(train.min(), test.min()) < 0 or max(train.max(), test.max()) >= n:
        raise ValueError("Invalid or empty split.")
    if require_all and len(train)+len(test) != n:
        raise ValueError("Split must cover all provided observations.")
    return train, test


def metrics(y_true, y_pred):
    recalls = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "balanced_accuracy": float(np.mean(recalls)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "low_recall": float(recalls[0]),
        "low_n": int(np.sum(np.asarray(y_true) == 0)),
        "low_correct": int(np.sum((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 0))),
        "n_test": len(y_true),
    }


def _make_model(name, config, candidate=None):
    spec = config["model_specs"][name]
    params = {**deepcopy(spec["fixed"]), **(candidate or {}), "random_state": config["seed"]}
    if name == "logistic_regression":
        return Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(**params))])
    if name == "random_forest":
        return RandomForestClassifier(**params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    raise ValueError(name)


def _selector(method, cfg):
    return SurveySelector(method=method, k=cfg["panel_size"], seed=cfg["seed"],
                          options=cfg["selector_options"])


def _selector_record(sel, train_row_ids, test_row_ids, **metadata):
    return {**metadata, "selector_method": sel.method,
            "training_row_ids": np.asarray(train_row_ids).tolist(),
            "excluded_test_row_ids": np.asarray(test_row_ids).tolist(),
            "n_training": sel.n_training_observations_,
            "selected_indices_zero_based": sel.selected_indices_.tolist(),
            "selected_items": sel.selected_codes_, "domain_counts": sel.domain_counts_,
            "feature_scores": dict(zip(ITEM_CODES, sel.scores_.tolist())),
            "ranking": [ITEM_CODES[j] for j in sel.ranking_],
            "options": sel.effective_options_, "estimator_parameters": sel.estimator_parameters_,
            "warnings": sel.warnings_, "shap_additivity_max_error": sel.shap_additivity_error_}


def _fit_with_warnings(model, X, y):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    messages = sorted(set(f"{type(w.message).__name__}: {w.message}" for w in caught
                          if not isinstance(w.message, (FutureWarning, DeprecationWarning))))
    return model, messages


def _predict_records(estimator, Xtest, ytest, row_ids, **metadata):
    predictions = np.asarray(estimator.predict(Xtest), dtype=int)
    probabilities = np.asarray(estimator.predict_proba(Xtest), dtype=float)
    classes = np.asarray(estimator.classes_, dtype=int)
    if not np.array_equal(classes, [0, 1, 2]):
        raise ValueError(f"Training omitted one or more classes: {classes}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Predicted probabilities do not sum to one.")
    records = [{**metadata, "row_id": _jsonable(r), "y_true": int(y), "y_pred": int(p),
                **{f"probability_{k}": float(v[k]) for k in range(3)}}
               for r, y, p, v in zip(row_ids, ytest, predictions, probabilities)]
    return predictions, records


def _summary(records, key):
    frame = pd.DataFrame(records)
    rows = []
    for group, sub in frame.groupby(key, sort=False):
        row = {key: group, "n_evaluations": len(sub)}
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = float(sub[metric].mean())
            row[f"{metric}_sd"] = float(sub[metric].std(ddof=1)) if len(sub)>1 else 0.0
        rows.append(row)
    return rows


def _candidate_score(name, candidate_id, candidate, inner_sets, cfg):
    fold_scores, messages = [], []
    started = time.monotonic()
    for inner in inner_sets:
        model, warn = _fit_with_warnings(_make_model(name, cfg, candidate), inner["X_train"], inner["y_train"])
        pred = model.predict(inner["X_test"])
        fold_scores.append(metrics(inner["y_test"], pred))
        messages.extend(warn)
    row = {"model": name, "candidate_id": candidate_id,
           "candidate_params": json.dumps(_jsonable(candidate), sort_keys=True),
           "mean_inner_macro_f1": float(np.mean([m["macro_f1"] for m in fold_scores])),
           "sd_inner_macro_f1": float(np.std([m["macro_f1"] for m in fold_scores], ddof=1)),
           "fit_and_score_seconds": time.monotonic()-started,
           "warnings": json.dumps(sorted(set(messages)))}
    for i, values in enumerate(fold_scores, 1):
        for metric in METRIC_NAMES:
            row[f"inner_{i}_{metric}"] = values[metric]
    return row


def _tune_model(Xtrain, ytrain, train_row_ids, model_name, selector_method, cfg, metadata):
    if np.min(np.bincount(ytrain, minlength=3)) < cfg["inner_folds"]:
        raise ValueError("Too few training observations in a class for the specified inner CV.")
    cv = StratifiedKFold(n_splits=cfg["inner_folds"], shuffle=cfg["inner_shuffle"], random_state=cfg["seed"])
    inner_sets, selection_audit = [], []
    for inner_fold, (inner_train, inner_test) in enumerate(cv.split(Xtrain, ytrain), 1):
        _validate_partition(inner_train, inner_test, len(Xtrain))
        sel = _selector(selector_method, cfg).fit(Xtrain[inner_train], ytrain[inner_train])
        selection_audit.append(_selector_record(sel, train_row_ids[inner_train], train_row_ids[inner_test],
                                                **metadata, model=model_name, inner_fold=inner_fold))
        inner_sets.append({"X_train": sel.transform(Xtrain[inner_train]), "y_train": ytrain[inner_train],
                           "X_test": sel.transform(Xtrain[inner_test]), "y_test": ytrain[inner_test]})
    candidates = list(ParameterGrid(cfg["model_specs"][model_name]["grid"]))
    results = Parallel(n_jobs=cfg["n_jobs"], prefer="processes")(
        delayed(_candidate_score)(model_name, i, candidate, inner_sets, cfg)
        for i, candidate in enumerate(candidates)
    )
    # max returns the first exact tied optimum in deterministic grid order.
    best_index = max(range(len(results)), key=lambda j: results[j]["mean_inner_macro_f1"])
    for i, row in enumerate(results):
        row.update(metadata); row["selected"] = i == best_index
    return candidates[best_index], results, selection_audit


def _fold_model(X, y, train, test, row_ids, name, selector_method, cfg, metadata):
    started = time.monotonic()
    best, cv_results, inner_audit = _tune_model(X[train], y[train], row_ids[train], name,
                                               selector_method, cfg, metadata)
    selector = _selector(selector_method, cfg).fit(X[train], y[train])
    model, warn = _fit_with_warnings(_make_model(name, cfg, best), selector.transform(X[train]), y[train])
    predictions, records = _predict_records(model, selector.transform(X[test]), y[test], row_ids[test],
                                            **metadata, model=name)
    result = {
        "metrics": {**metadata, "model": name, **metrics(y[test], predictions),
                    "best_params": json.dumps(_jsonable(best), sort_keys=True),
                    "selected_items": ",".join(selector.selected_codes_),
                    "seconds": time.monotonic()-started},
        "predictions": records, "cv_results": cv_results, "inner_selections": inner_audit,
        "outer_selection": _selector_record(selector, row_ids[train], row_ids[test], **metadata, model=name),
        "model_parameters": _jsonable(model.get_params(deep=True)),
        "best_params": best, "warnings": warn,
    }
    return result


def run_selector_comparison(X, y, splits, config, output_dir, row_ids=None):
    """Compare seven training-only selectors with an identical fixed RF."""
    X, y, row_ids = _prepare(X, y, row_ids); cfg = effective_config(config)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    _dump(out/"effective_config.json", cfg)
    records, predictions, selection_records, evaluator_records = [], [], [], []
    for fold, (train, test) in enumerate(splits, 1):
        train, test = _validate_partition(train, test, len(X))
        metadata = {"fold": fold, "repeat": (fold-1)//cfg["outer_folds"]+1,
                    "fold_in_repeat": (fold-1)%cfg["outer_folds"]+1}
        def execute(method):
            signature = _signature(X, y, cfg, ["selector_comparison", metadata, method, train, test, row_ids])
            def build():
                started = time.monotonic()
                with threadpool_limits(limits=1):
                    sel = _selector(method, cfg).fit(X[train], y[train])
                params = {**cfg["comparison_evaluator"], "random_state": cfg["seed"]}
                evaluator, warn = _fit_with_warnings(RandomForestClassifier(**params), sel.transform(X[train]), y[train])
                pred, pr = _predict_records(evaluator, sel.transform(X[test]), y[test], row_ids[test],
                                            **metadata, selector=method)
                return {"metrics": {**metadata, "selector": method, **metrics(y[test], pred),
                                    "selected_items": ",".join(sel.selected_codes_), "seconds": time.monotonic()-started},
                        "predictions": pr, "selection": _selector_record(sel, row_ids[train], row_ids[test], **metadata),
                        "evaluator_parameters": evaluator.get_params(deep=True), "warnings": warn}
            return _cached(out/"cache"/f"fold_{fold:02d}_{method}.json", signature, build)
        # Each process has one estimator thread; FA/BLAS are likewise restricted.
        results = Parallel(n_jobs=cfg["n_jobs"], prefer="processes")(
            delayed(execute)(method) for method in cfg["selector_methods"])
        for result in results:
            records.append(result["metrics"]); predictions.extend(result["predictions"])
            selection_records.append(result["selection"])
            evaluator_records.append({"fold": result["metrics"]["fold"],
                                      "selector": result["metrics"]["selector"],
                                      "estimator_parameters": result["evaluator_parameters"],
                                      "warnings": result["warnings"]})
        _csv(out/"fold_metrics.csv", records)
        print(f"Selector comparison completed fold {fold}/{len(splits)}", flush=True)
    summary = _summary(records, "selector")
    _csv(out/"summary.csv", summary); _csv(out/"oof_predictions.csv", predictions)
    _dump(out/"selection_audit.json", selection_records)
    _dump(out/"evaluator_parameters.json", evaluator_records)
    winner = max(summary, key=lambda x:x["macro_f1_mean"])["selector"]
    result = {"summary": summary, "observed_highest_macro_f1_selector": winner,
              "primary_selector_for_reconstruction": cfg["primary_selector"],
              "primary_not_reselected_from_rerun": True}
    _dump(out/"result.json", result)
    return result


def aggregate_oof(prediction_rows):
    """Majority vote per respondent; ties use mean class probability."""
    data = pd.DataFrame(prediction_rows)
    aggregated = []
    for (model, row_id), group in data.groupby(["model", "row_id"], sort=False):
        if group.y_true.nunique() != 1:
            raise AssertionError("Inconsistent outcome for the same row_id.")
        counts = np.bincount(group.y_pred.to_numpy(int), minlength=3)
        tied = np.flatnonzero(counts == counts.max())
        means = group[[f"probability_{k}" for k in range(3)]].mean().to_numpy()
        chosen = int(tied[np.argmax(means[tied])])
        aggregated.append({"model": model, "row_id": _jsonable(row_id), "y_true": int(group.y_true.iloc[0]),
                           "y_pred": chosen, "n_predictions": len(group), "vote_tie": len(tied)>1,
                           **{f"votes_{k}": int(counts[k]) for k in range(3)},
                           **{f"mean_probability_{k}": float(means[k]) for k in range(3)}})
    reports = []
    for model, sub in pd.DataFrame(aggregated).groupby("model", sort=False):
        reports.append({"model": model, **metrics(sub.y_true, sub.y_pred),
                        "tie_count": int(sub.vote_tie.sum()),
                        "minimum_predictions_per_row": int(sub.n_predictions.min()),
                        "maximum_predictions_per_row": int(sub.n_predictions.max()),
                        "confusion_matrix": confusion_matrix(sub.y_true, sub.y_pred, labels=[0,1,2]).tolist()})
    return aggregated, reports


def run_nested_cv(X, y, splits, config, output_dir, row_ids=None, selector_method="balanced_mi"):
    X, y, row_ids = _prepare(X, y, row_ids); cfg = effective_config(config)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    _dump(out/"effective_config.json",cfg)
    results=[]
    for fold, (train,test) in enumerate(splits,1):
        train,test=_validate_partition(train,test,len(X))
        metadata={"fold":fold,"repeat":(fold-1)//cfg["outer_folds"]+1,
                  "fold_in_repeat":(fold-1)%cfg["outer_folds"]+1}
        for name in cfg["models"]:
            signature=_signature(X,y,cfg,["nested",metadata,name,selector_method,train,test,row_ids])
            result=_cached(out/"cache"/f"fold_{fold:02d}_{name}.json", signature,
                           lambda:_fold_model(X,y,train,test,row_ids,name,selector_method,cfg,metadata))
            results.append(result)
            _csv(out/"fold_metrics.csv",[r["metrics"] for r in results])
            print(f"Nested CV completed fold {fold}/{len(splits)} model={name} macro-F1={result['metrics']['macro_f1']:.6f}",flush=True)
    all_predictions=[p for r in results for p in r["predictions"]]
    summary=_summary([r["metrics"] for r in results],"model")
    aggregate,aggregate_reports=aggregate_oof(all_predictions)
    _csv(out/"summary.csv",summary);_csv(out/"oof_predictions.csv",all_predictions)
    _csv(out/"oof_majority_predictions.csv",aggregate)
    _dump(out/"oof_majority_metrics.json",aggregate_reports)
    _csv(out/"tuning_candidates.csv",[c for r in results for c in r["cv_results"]])
    _dump(out/"inner_selection_audit.json",[a for r in results for a in r["inner_selections"]])
    _dump(out/"outer_selection_audit.json",[r["outer_selection"] for r in results])
    _dump(out/"fitted_parameters.json",[{**r["metrics"],"estimator_parameters":r["model_parameters"],
                                        "warnings":r["warnings"]} for r in results])
    final={"summary":summary,"oof_majority":aggregate_reports,"selector_method":selector_method,
           "family_fixed_before_rerun":True,"outer_evaluations":len(splits)}
    _dump(out/"result.json",final)
    return final


def run_locked_panel(X,y,development_idx,validation_idx,config,output_dir,row_ids=None,
                     selector_method="balanced_mi"):
    X,y,row_ids=_prepare(X,y,row_ids);cfg=effective_config(config)
    train,test=_validate_partition(development_idx,validation_idx,len(X))
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    _dump(out/"effective_config.json",cfg)
    # The final panel is fitted once to development observations only. All model
    # tuning is completed before any validation prediction is requested.
    final_selector=_selector(selector_method,cfg).fit(X[train],y[train])
    selection=_selector_record(final_selector,row_ids[train],row_ids[test],stage="locked_panel")
    _dump(out/"panel_definition.json",selection)
    tuning={}
    for name in cfg["models"]:
        signature=_signature(X[train],y[train],cfg,["locked_tuning",name,selector_method,row_ids[train]])
        def tune(name=name):
            best,candidates,audit=_tune_model(X[train],y[train],row_ids[train],name,selector_method,cfg,
                                             {"stage":"locked_development"})
            return {"best_params":best,"cv_results":candidates,"inner_selections":audit}
        tuning[name]=_cached(out/"cache"/f"tuning_{name}.json",signature,tune)
    # Store the frozen choices before touching the validation inputs for scoring.
    _dump(out/"frozen_choices_before_validation.json",{
        "selected_items":final_selector.selected_codes_,
        "selection_training_row_ids":row_ids[train],
        "models":{name:r["best_params"] for name,r in tuning.items()},
        "validation_used_for_selection_or_tuning":False,
    })
    records=[];predictions=[];params={}
    for name in cfg["models"]:
        model,warn=_fit_with_warnings(_make_model(name,cfg,tuning[name]["best_params"]),
                                      final_selector.transform(X[train]),y[train])
        # No validation tuning, threshold optimization, or early stopping.
        pred,pr=_predict_records(model,final_selector.transform(X[test]),y[test],row_ids[test],model=name)
        records.append({"model":name,**metrics(y[test],pred),
                        "best_params":json.dumps(_jsonable(tuning[name]["best_params"]),sort_keys=True)})
        predictions.extend(pr)
        pipeline=Pipeline([("selector",deepcopy(final_selector)),("model",model)])
        joblib.dump(pipeline,out/f"locked_{name}.joblib",compress=3)
        params[name]={"best_params":tuning[name]["best_params"],
                      "estimator_parameters":_jsonable(model.get_params(deep=True)),"warnings":warn}
        if name=="xgboost":model.save_model(out/"locked_xgboost.json")
        _dump(out/f"confusion_{name}.json",confusion_matrix(y[test],pred,labels=[0,1,2]).tolist())
        print(f"Locked panel evaluated model={name} macro-F1={records[-1]['macro_f1']:.6f}",flush=True)
    _csv(out/"metrics.csv",records);_csv(out/"validation_predictions.csv",predictions)
    _csv(out/"tuning_candidates.csv",[c for r in tuning.values() for c in r["cv_results"]])
    _dump(out/"inner_selection_audit.json",[a for r in tuning.values() for a in r["inner_selections"]])
    _dump(out/"fitted_parameters.json",params)
    result={"metrics":records,"panel_indices":final_selector.selected_indices_.tolist(),
            "panel_items":final_selector.selected_codes_,"domain_counts":final_selector.domain_counts_,
            "n_development":len(train),"n_validation":len(test),
            "best_params":{name:r["best_params"] for name,r in tuning.items()},
            "validation_evaluations_per_model":1}
    _dump(out/"result.json",result)
    return result


def run_louo(X,y,unit_ids,config,output_dir,row_ids=None,selector_method="balanced_mi"):
    X,y,row_ids=_prepare(X,y,row_ids);cfg=effective_config(config)
    units=np.asarray(unit_ids)
    if len(units)!=len(y):raise ValueError("Unit identifiers are not aligned.")
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    _dump(out/"effective_config.json",cfg)
    results=[]
    for fold,unit in enumerate(sorted(set(units.tolist())),1):
        test=np.flatnonzero(units==unit);train=np.flatnonzero(units!=unit)
        _validate_partition(train,test,len(X))
        metadata={"fold":fold,"held_out_unit":str(unit)}
        signature=_signature(X,y,cfg,["louo",metadata,selector_method,train,test,row_ids])
        result=_cached(out/"cache"/f"unit_{unit}.json",signature,
                       lambda:_fold_model(X,y,train,test,row_ids,"random_forest",selector_method,cfg,metadata))
        results.append(result)
        _csv(out/"unit_metrics.csv",[r["metrics"] for r in results])
        print(f"LOUO completed held-out unit={unit} macro-F1={result['metrics']['macro_f1']:.6f}",flush=True)
    pred=[p for r in results for p in r["predictions"]]
    if len(pred)!=len(y) or len({p['row_id'] for p in pred})!=len(y):
        raise AssertionError("LOUO predictions do not cover each respondent exactly once.")
    pooled=metrics([p["y_true"] for p in pred],[p["y_pred"] for p in pred])
    pooled["confusion_matrix"]=confusion_matrix([p["y_true"] for p in pred],[p["y_pred"] for p in pred],labels=[0,1,2]).tolist()
    _csv(out/"predictions.csv",pred)
    _csv(out/"tuning_candidates.csv",[c for r in results for c in r["cv_results"]])
    _dump(out/"inner_selection_audit.json",[a for r in results for a in r["inner_selections"]])
    _dump(out/"outer_selection_audit.json",[r["outer_selection"] for r in results])
    _dump(out/"fitted_parameters.json",[{**r["metrics"],"estimator_parameters":r["model_parameters"],
                                        "warnings":r["warnings"]} for r in results])
    result={"pooled_metrics":pooled,"unit_metrics":[r["metrics"] for r in results],
            "n_units":len(results),"selector_method":selector_method}
    _dump(out/"result.json",result)
    return result


def run_shap_interpretation(X,y,panel_indices,best_params,config,output_dir,row_ids=None):
    """Refit the locked-panel XGBoost on all observations for interpretation only."""
    X,y,row_ids=_prepare(X,y,row_ids);cfg=effective_config(config)
    panel=np.asarray(panel_indices,dtype=int)
    if len(panel)!=cfg["panel_size"] or len(set(panel))!=len(panel):
        raise ValueError("Invalid locked panel.")
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    model,warn=_fit_with_warnings(_make_model("xgboost",cfg,best_params),X[:,panel],y)
    values,margins,error=exact_tree_shap(model,X[:,panel])
    feature_values=values[:,:,:-1]
    importance=np.abs(feature_values).mean(axis=(0,1))
    rank=np.lexsort((panel,-importance))
    rows=[]
    for order,j in enumerate(rank,1):
        rows.append({"rank":order,"item":ITEM_CODES[panel[j]],"mean_absolute_shap":float(importance[j]),
                     **{f"class_{c}_mean_absolute_shap":float(np.abs(feature_values[:,c,j]).mean()) for c in range(3)}})
    _csv(out/"global_importance.csv",rows)
    np.savez_compressed(out/"shap_values_and_margins.npz",values=values,raw_margins=margins,
                        row_ids=row_ids,panel_indices=panel)
    model.save_model(out/"interpretation_xgboost.json")
    joblib.dump(model,out/"interpretation_xgboost.joblib",compress=3)
    report={"n_observations":len(X),"n_classes":3,"panel_items":[ITEM_CODES[i] for i in panel],
            "model_parameters":_jsonable(model.get_params(deep=True)),"best_params_from_development":best_params,
            "backend":"native exact TreeSHAP from xgboost Booster.predict(pred_contribs=True)",
            "explanation_scale":"raw class margins", "importance_aggregation":"mean absolute value across observations and all 3 classes",
            "maximum_additivity_error":error,"additivity_passed":True,
            "interpretation_only_not_validation_performance":True,"warnings":warn,"ranking":rows}
    _dump(out/"result.json",report)
    return report
