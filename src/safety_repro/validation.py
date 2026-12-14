"""Independent result-integrity checks; no parameter search or model refitting.

Validation recomputes metrics directly from confusion counts, replays saved
models, checks partition provenance, and cross-checks native TreeSHAP with SHAP.
Passing computation checks is not evidence of external or prospective validity.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from threadpoolctl import threadpool_limits


class ValidationError(RuntimeError):
    pass


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _frame(path, **kwargs):
    # Preserve original IEEE values when auditing an exact grid-score tie.
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def _plain(value):
    if isinstance(value, dict): return {str(k): _plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_plain(v) for v in value]
    if isinstance(value, np.ndarray): return _plain(value.tolist())
    if isinstance(value, np.generic): return _plain(value.item())
    if isinstance(value, Path): return str(value)
    return value


def _assert(condition, message):
    if not condition: raise AssertionError(message)


def _close(actual, expected, label, atol=1e-11):
    _assert(np.allclose(actual,expected,atol=atol,rtol=1e-10),
            f"{label} mismatch: actual={actual}, expected={expected}")


def _confusion_metrics(truth, predicted):
    """Independent formulas, without calling the training metrics function."""
    a,b=np.asarray(truth,dtype=int),np.asarray(predicted,dtype=int)
    _assert(len(a)==len(b) and len(a)>0,"Empty or unaligned predictions.")
    _assert(np.isin(a,[0,1,2]).all() and np.isin(b,[0,1,2]).all(),"Invalid class code.")
    cm=np.zeros((3,3),dtype=np.int64);np.add.at(cm,(a,b),1)
    row,col=cm.sum(1),cm.sum(0);tp=np.diag(cm).astype(float);n=cm.sum()
    recall=np.divide(tp,row,out=np.zeros(3),where=row>0)
    f1=np.divide(2*tp,row+col,out=np.zeros(3),where=(row+col)>0)
    denominator=np.sqrt(float((n*n-np.dot(row,row))*(n*n-np.dot(col,col))))
    mcc=(float(np.trace(cm)*n-np.dot(row,col))/denominator) if denominator else 0.0
    return {"accuracy":float(np.trace(cm)/n),"macro_f1":float(f1.mean()),
            "balanced_accuracy":float(recall.mean()),"mcc":mcc,"low_recall":float(recall[0]),
            "n_test":int(n),"low_n":int(row[0]),"low_correct":int(cm[0,0]),
            "confusion_matrix":cm.tolist()}


_METRICS=["accuracy","macro_f1","balanced_accuracy","mcc","low_recall"]


def _metric_rows(predictions, reported, keys):
    tested=0
    for group, sub in predictions.groupby(keys,sort=False):
        group=group if isinstance(group,tuple) else (group,)
        mask=np.ones(len(reported),dtype=bool)
        for key,value in zip(keys,group):mask &= reported[key].to_numpy()==value
        match=reported.loc[mask]
        _assert(len(match)==1,f"Expected one metric row for {dict(zip(keys,group))}, got {len(match)}")
        actual=_confusion_metrics(sub.y_true,sub.y_pred)
        for metric in _METRICS:_close(float(match.iloc[0][metric]),actual[metric],f"{group} {metric}")
        for field in ["n_test","low_n","low_correct"]:
            if field in reported.columns:_assert(int(match.iloc[0][field])==actual[field],f"{group} {field} mismatch")
        tested+=1
    _assert(tested==len(reported),"Some reported metric rows have no prediction group.")
    return {"metric_groups_independently_recomputed":tested,"formula":"direct 3x3 confusion counts"}


def _summary_check(folds, summary, key):
    for name,sub in folds.groupby(key,sort=False):
        match=summary.loc[summary[key]==name]
        _assert(len(match)==1,f"Missing summary for {name}")
        for metric in _METRICS:
            _close(float(match.iloc[0][metric+"_mean"]),sub[metric].mean(),name+" "+metric+" mean")
            _close(float(match.iloc[0][metric+"_sd"]),sub[metric].std(ddof=1),name+" "+metric+" SD")
    return {"summary_groups":len(summary),"standard_deviation_ddof":1}


class _Checks:
    def __init__(self):self.rows=[]
    def run(self,identifier,title,function):
        try:
            detail=function()
            self.rows.append({"id":identifier,"check":title,"status":"PASS","detail":_plain(detail)})
        except Exception as exc:
            self.rows.append({"id":identifier,"check":title,"status":"FAIL",
                              "detail":{"error":repr(exc),"traceback":traceback.format_exc()}})
    def note(self,identifier,title,detail,status="INFO"):
        self.rows.append({"id":identifier,"check":title,"status":status,"detail":_plain(detail)})


def validate_run(ROOT,output_dir,config):
    ROOT=Path(ROOT);out=Path(output_dir);dest=out/"validation";dest.mkdir(parents=True,exist_ok=True)
    checks=_Checks();mlcfg=config["ml"]
    # These inputs must exist before any downstream checks are meaningful.
    data=_frame(ROOT/"data/analysis_input.csv")
    cols=[f"Q{i:02d}" for i in range(1,55)]
    X=data[cols].to_numpy(float);row_ids=data.row_id.to_numpy(int)
    sums=X.sum(axis=1)
    y=np.where(sums<=54*3.5,0,np.where(sums<=54*4.25,1,2)).astype(int)
    id_to_position={int(r):i for i,r in enumerate(row_ids)}
    splits=_read(out/"splits/splits.json")
    dev=np.array(splits["development"],dtype=int);val=np.array(splits["validation"],dtype=int)
    outer={int(s["fold"]):s for s in splits["outer"]}
    universe=set(row_ids.tolist());dev_ids=set(row_ids[dev]);val_ids=set(row_ids[val])

    def inputs_and_protocol():
        manifest=_read(ROOT/"data/data_manifest.json")
        _assert(config["schema_version"]=="1.0.0","Unexpected configuration schema.")
        _assert(config["historical_parameters_recovered"] is False,"Historical-code provenance incorrectly asserted.")
        _assert(config["primary_selector_fixed_before_model_results"]=="balanced_mi","Primary family changed.")
        _assert(config["seed"]==mlcfg["seed"]==20261001,"Seed changed.")
        _assert(_hash(ROOT/"data/analysis_input.csv")==manifest["analysis_input_sha256"],"Analytical data checksum mismatch.")
        _assert(manifest["source_data_sha256"]=="7b9526303dfba6337a41d6debd866cc7c62463aacb0f2fbb6a027e205c9c5293","Unexpected source-data identity.")
        _assert(manifest["source_dictionary_sha256"]=="e8c205c54154a24011b71a6402d66c09fce1fd58df665fd69d353eed39d559c0","Unexpected dictionary identity.")
        _assert(X.shape==(1597,54) and np.isfinite(X).all() and np.isin(X,[1,2,3,4,5]).all(),"Data dimensions or response values differ.")
        _assert(np.bincount(y,minlength=3).tolist()==[33,409,1155],"Recomputed profile counts differ.")
        _assert(int(np.sum(sums==189))==2,"Expected two respondents exactly at 3.50.")
        _assert(data.incident.isin([0,1]).all() and data.incident.sum()==32,"Incident coding/count differs.")
        _assert(len(dev)==798 and len(val)==799 and not dev_ids&val_ids and dev_ids|val_ids==universe,"Development/validation partitions are invalid.")
        _assert(len(outer)==25,"Expected 25 outer folds.")
        for repeat in range(1,6):
            tests=[]
            for split in [s for s in outer.values() if s['repeat']==repeat]:
                a,b=set(split['train']),set(split['test'])
                _assert(not a&b and a|b==set(range(1597)),"Outer partition overlap or incompleteness.")
                tests.extend(split['test'])
            _assert(len(tests)==1597 and len(set(tests))==1597,f"Repeat {repeat} does not test each row once.")
        return {"n":1597,"items":54,"class_counts":[33,409,1155],"boundary_3_50_count":2,
                "development":798,"validation":799,"analytical_data_sha256":manifest['analysis_input_sha256'],
                "raw_source_identity_note":"Original Excel identities are recorded in the manifest; this check verifies the packaged analytical bytes."}
    checks.run("V01","Input identity, target boundaries and partitions",inputs_and_protocol)

    def environment_and_stage_provenance():
        _assert(platform.python_version()==config['runtime']['python'],"Python reference version differs.")
        versions={}
        for name,expected in config['runtime']['packages'].items():
            actual=importlib.metadata.version(name);versions[name]=actual
            _assert(actual==expected,f"Dependency mismatch: {name}: {actual} vs {expected}")
        config_hash=_hash(ROOT/'protocol/reconstruction_config.json')
        for stage in ['psychometrics','selectors','nested','locked','louo','shap','criterion']:
            record=_read(out/'execution'/f'{stage}.json')
            _assert(record['status']=='completed',f"Stage {stage} is not completed.")
            _assert(record['config_sha256']==config_hash,f"Stage {stage} used a different config.")
            _assert(record['data_sha256']==_hash(ROOT/'data/analysis_input.csv'),f"Stage {stage} used different data.")
            relevant=['src/safety_repro/data.py']
            if stage in ['selectors','nested','locked','louo','shap']:
                relevant+=['src/safety_repro/ml.py','src/safety_repro/selectors.py']
            if stage=='psychometrics':relevant+=['src/safety_repro/psychometrics.py']
            if stage=='criterion':relevant+=['src/safety_repro/criterion.py']
            for relative in relevant:
                _assert(record['source_hashes'][relative]==_hash(ROOT/relative),f"Source changed since {stage}: {relative}")
        return {'python':platform.python_version(),'packages':versions,'completed_stages':7,'config_sha256':config_hash}
    checks.run('V02','Pinned environment and stage/config/source provenance',environment_and_stage_provenance)

    def predictions_valid(path,keys,expected_rows):
        frame=_frame(path)
        _assert(len(frame)==expected_rows,f"Unexpected prediction count in {path.name}: {len(frame)}")
        _assert(not frame.duplicated(keys).any(),f"Duplicate prediction keys in {path.name}")
        _assert(set(frame.row_id)<=universe,"Unknown row IDs in predictions.")
        expected=np.array([y[id_to_position[int(i)]] for i in frame.row_id])
        _assert(np.array_equal(expected,frame.y_true.to_numpy(int)),"Stored target does not match independent target definition.")
        p=frame[[f'probability_{i}' for i in range(3)]].to_numpy(float)
        _assert(np.isfinite(p).all() and (p>=-1e-8).all() and (p<=1+1e-8).all(),"Invalid probabilities.")
        _close(p.sum(1),np.ones(len(p)),"Probability row sums",atol=1e-6)
        return frame

    def selector_coverage():
        folds=_frame(out/'selectors/fold_metrics.csv')
        _assert(len(folds)==175 and not folds.duplicated(['selector','fold']).any(),"Expected 7 x 25 selector evaluations.")
        _assert(set(folds.selector)==set(mlcfg['selector_methods']),"Wrong selector set.")
        pred=predictions_valid(out/'selectors/oof_predictions.csv',['selector','fold','row_id'],1597*5*7)
        _assert((pred.groupby(['selector','row_id']).size()==5).all(),"Each selector must predict every respondent five times.")
        for (selector,fold),sub in pred.groupby(['selector','fold']):
            expected=set(row_ids[outer[int(fold)]['test']])
            _assert(set(sub.row_id)==expected,f"Selector {selector}, fold {fold}, test rows mismatch.")
        _metric_rows(pred,folds,['selector','fold'])
        _summary_check(folds,_frame(out/'selectors/summary.csv'),'selector')
        audit=_read(out/'selectors/selection_audit.json')
        _assert(len(audit)==175,"Expected 175 selector audit records.")
        _assert(len({(a['selector_method'],a['fold']) for a in audit})==175,"Duplicate selector audit keys.")
        for record in audit:
            split=outer[int(record['fold'])]
            _assert(set(record['training_row_ids'])==set(row_ids[split['train']]),"Selector training rows mismatch.")
            _assert(set(record['excluded_test_row_ids'])==set(row_ids[split['test']]),"Selector test rows mismatch.")
            _assert(len(set(record['selected_items']))==15,"Selector did not select 15 distinct items.")
            if record['selector_method']=='balanced_mi':_assert(record['domain_counts']==[5,6,4],"Balanced MI quota violation.")
        return {'selector_evaluations':175,'predictions':len(pred),'training_only_audit_records':175}
    checks.run('V03','Seven selectors: coverage, train-only fitting and independent metrics',selector_coverage)

    def nested_coverage():
        folds=_frame(out/'nested/fold_metrics.csv')
        _assert(len(folds)==75 and not folds.duplicated(['model','fold']).any(),"Expected 3 x 25 nested model evaluations.")
        _assert(set(folds.model)==set(mlcfg['models']),"Wrong nested model set.")
        pred=predictions_valid(out/'nested/oof_predictions.csv',['model','fold','row_id'],1597*5*3)
        _assert((pred.groupby(['model','row_id']).size()==5).all(),"Each nested model must predict every row five times.")
        for (name,fold),sub in pred.groupby(['model','fold']):
            _assert(set(sub.row_id)==set(row_ids[outer[int(fold)]['test']]),"Nested test rows mismatch.")
        _metric_rows(pred,folds,['model','fold'])
        _summary_check(folds,_frame(out/'nested/summary.csv'),'model')
        audit=_read(out/'nested/outer_selection_audit.json')
        _assert(len(audit)==75 and len({(a['model'],a['fold']) for a in audit})==75,"Incomplete nested outer-selection audit.")
        for record in audit:
            split=outer[int(record['fold'])]
            _assert(set(record['training_row_ids'])==set(row_ids[split['train']]),"Nested final selector training rows mismatch.")
            _assert(set(record['excluded_test_row_ids'])==set(row_ids[split['test']]),"Nested final selector test rows mismatch.")
            _assert(record['domain_counts']==[5,6,4] and len(set(record['selected_items']))==15,"Nested outer panel quota violation.")
        return {'nested_evaluations':75,'predictions':len(pred),'predictions_per_respondent_per_model':5}
    checks.run('V04','Nested CV: coverage and independent per-fold/summary metrics',nested_coverage)

    def audit_inner(stage,expected_count):
        records=_read(out/stage/'inner_selection_audit.json')
        _assert(len(records)==expected_count,f"Unexpected {stage} inner-selection count: {len(records)}")
        for record in records:
            if stage=='nested':outer_train=np.array(outer[int(record['fold'])]['train'],int)
            elif stage=='locked':outer_train=dev
            else:outer_train=np.flatnonzero(data.unit.to_numpy()!=record['held_out_unit'])
            allowed_ids=set(row_ids[outer_train]);train=set(record['training_row_ids']);test=set(record['excluded_test_row_ids'])
            _assert(not train&test and train|test==allowed_ids,f"Leakage/incomplete inner partition in {stage}")
            inner=StratifiedKFold(3,shuffle=True,random_state=20261001)
            expected=list(inner.split(X[outer_train],y[outer_train]))[int(record['inner_fold'])-1]
            _assert(record['training_row_ids']==row_ids[outer_train[expected[0]]].tolist(),"Inner training order differs from the specified splitter.")
            _assert(record['excluded_test_row_ids']==row_ids[outer_train[expected[1]]].tolist(),"Inner validation order differs from the specified splitter.")
            _assert(record['domain_counts']==[5,6,4] and len(set(record['selected_items']))==15,"Inner panel quota violation.")
            _assert(record['n_training']==len(train),"Selector fit sample count differs from audit IDs.")
        return {'inner_selection_records':len(records),'held_out_rows_present_in_training':0,'deterministic_split_order_verified':True}
    checks.run('V05','Nested inner folds exclude every corresponding outer-test row',lambda:audit_inner('nested',225))
    checks.run('V06','Locked-panel inner folds exclude all validation respondents',lambda:audit_inner('locked',9))
    checks.run('V07','LOUO inner folds exclude the held-out unit',lambda:audit_inner('louo',21))

    def candidates(stage,metric_file,group_keys,expected_rows):
        frame=_frame(out/stage/'tuning_candidates.csv');metrics_frame=_frame(out/stage/metric_file)
        _assert(len(frame)==expected_rows,f"Expected {expected_rows} candidate rows for {stage}, got {len(frame)}")
        chosen_count=0
        for group,sub in frame.groupby(group_keys,sort=False):
            group=group if isinstance(group,tuple) else (group,)
            key=dict(zip(group_keys,group));model=key['model'];sub=sub.sort_values('candidate_id')
            grid=list(ParameterGrid(mlcfg['model_specs'][model]['grid']))
            _assert(sub.candidate_id.tolist()==list(range(len(grid))),"Incomplete/duplicate candidate IDs.")
            _assert([json.loads(v) for v in sub.candidate_params]==grid,"Actual candidate grid differs from frozen protocol.")
            score_columns=[f'inner_{i}_macro_f1' for i in range(1,4)]
            raw=sub[score_columns].to_numpy(float)
            _assert(np.isfinite(raw).all(),"Nonfinite inner score.")
            _close(sub.mean_inner_macro_f1.to_numpy(),raw.mean(1),'Candidate mean macro-F1')
            _close(sub.sd_inner_macro_f1.to_numpy(),raw.std(1,ddof=1),'Candidate SD macro-F1')
            best=int(np.argmax(raw.mean(1)))
            flags=sub.selected.astype(str).str.lower().eq('true').to_numpy()
            _assert(flags.sum()==1 and bool(flags[best]),"Selected candidate is not deterministic macro-F1 argmax.")
            matched=metrics_frame
            for column,value in key.items():matched=matched.loc[matched[column]==value]
            _assert(len(matched)==1,"Missing final metric record for tuned model.")
            _assert(json.loads(matched.iloc[0].best_params)==grid[best],"Final chosen parameters differ from inner-CV selection.")
            chosen_count+=1
        return {'candidate_rows':len(frame),'inner_fold_fits':len(frame)*3,'best_parameter_selections_verified':chosen_count}
    checks.run('V08','Nested grid completeness and best-parameter argmax',lambda:candidates('nested','fold_metrics.csv',['model','fold'],650))
    checks.run('V09','Locked grid completeness and best-parameter argmax',lambda:candidates('locked','metrics.csv',['model'],26))
    checks.run('V10','LOUO grid completeness and best-parameter argmax',lambda:candidates('louo','unit_metrics.csv',['model','held_out_unit'],84))

    def majority_vote():
        pred=_frame(out/'nested/oof_predictions.csv');actual=_frame(out/'nested/oof_majority_predictions.csv')
        _assert(len(actual)==1597*3 and not actual.duplicated(['model','row_id']).any(),"Invalid majority-vote coverage.")
        lookup=actual.set_index(['model','row_id']);tie_count=0
        for (model,row_id),sub in pred.groupby(['model','row_id'],sort=False):
            counts=np.bincount(sub.y_pred.to_numpy(int),minlength=3)
            tied=np.flatnonzero(counts==counts.max());probs=sub[[f'probability_{i}' for i in range(3)]].mean().to_numpy()
            chosen=int(tied[np.argmax(probs[tied])]);record=lookup.loc[(model,row_id)]
            _assert(int(record.y_pred)==chosen and int(record.n_predictions)==5,"Majority voting/tie break differs.")
            _assert(bool(record.vote_tie)==(len(tied)>1),"Stored vote-tie flag differs.")
            tie_count+=len(tied)>1
        reports={x['model']:x for x in _read(out/'nested/oof_majority_metrics.json')}
        for model,sub in actual.groupby('model',sort=False):
            recalc=_confusion_metrics(sub.y_true,sub.y_pred)
            for k in _METRICS:_close(reports[model][k],recalc[k],f'{model} majority {k}')
            _assert(reports[model]['confusion_matrix']==recalc['confusion_matrix'],"Majority confusion matrix differs.")
        return {'aggregated_predictions':len(actual),'tie_count_all_models':int(tie_count),'independent_vote_and_metric_recomputation':True}
    checks.run('V11','OOF majority votes, tie handling and independent metrics',majority_vote)

    def locked_and_model_replay():
        pred=predictions_valid(out/'locked/validation_predictions.csv',['model','row_id'],799*3)
        reported=_frame(out/'locked/metrics.csv');_metric_rows(pred,reported,['model'])
        panel=_read(out/'locked/panel_definition.json');preliminary=_read(out/'development_panel.json')
        frozen=_read(out/'locked/frozen_choices_before_validation.json')
        _assert(set(panel['training_row_ids'])==dev_ids and set(panel['excluded_test_row_ids'])==val_ids,"Locked panel used wrong data partition.")
        _assert(panel['selected_items']==preliminary['selected_items']==frozen['selected_items'],"Panel differs across CFA/ML/frozen selection.")
        _assert(panel['domain_counts']==[5,6,4],"Locked domain quotas differ.")
        _assert(frozen['validation_used_for_selection_or_tuning'] is False,"Validation-use flag is wrong.")
        maximum_probability_error=0.0
        for model_name,sub in pred.groupby('model',sort=False):
            _assert(set(sub.row_id)==val_ids,f'{model_name} has wrong validation rows.')
            positions=np.array([id_to_position[int(i)] for i in sub.row_id])
            pipeline=joblib.load(out/'locked'/f'locked_{model_name}.joblib')
            with threadpool_limits(limits=1):
                replay=pipeline.predict(X[positions]);probs=pipeline.predict_proba(X[positions])
            _assert(np.array_equal(replay,sub.y_pred.to_numpy()),f'{model_name} serialized model predictions differ.')
            stored=sub[[f'probability_{i}' for i in range(3)]].to_numpy()
            _close(probs,stored,f'{model_name} serialized probabilities',atol=1e-8)
            maximum_probability_error=max(maximum_probability_error,float(np.max(np.abs(probs-stored))))
            _assert(pipeline.named_steps['selector'].selected_codes_==panel['selected_items'],"Serialized selector panel differs.")
            estimator=pipeline.named_steps['model']
            if model_name=='logistic_regression':estimator=estimator.named_steps['classifier']
            params=estimator.get_params()
            choices={**mlcfg['model_specs'][model_name]['fixed'],**frozen['models'][model_name],'random_state':20261001}
            for key,value in choices.items():_assert(params[key]==value,f'{model_name} fitted setting differs: {key}')
        return {'validation_predictions':len(pred),'serialized_models_replayed':3,
                'maximum_probability_difference':maximum_probability_error,'model_refits_during_verification':0}
    checks.run('V12','Locked metrics, frozen panel and serialized-model replay',locked_and_model_replay)

    def louo_integrity():
        pred=predictions_valid(out/'louo/predictions.csv',['row_id'],1597)
        reported=_frame(out/'louo/unit_metrics.csv');_assert(len(reported)==7,"Expected seven held-out units.")
        _metric_rows(pred,reported,['held_out_unit','model'])
        for unit,sub in pred.groupby('held_out_unit',sort=False):
            _assert(set(sub.row_id)==set(data.loc[data.unit==unit,'row_id']),"LOUO unit coverage differs.")
        saved=_read(out/'louo/result.json')['pooled_metrics'];recalc=_confusion_metrics(pred.y_true,pred.y_pred)
        for k in _METRICS:_close(saved[k],recalc[k],'LOUO pooled '+k)
        _assert(saved['confusion_matrix']==recalc['confusion_matrix'],"LOUO pooled confusion matrix differs.")
        audit=_read(out/'louo/outer_selection_audit.json')
        _assert(len(audit)==7,"Expected seven LOUO outer-selection records.")
        for record in audit:
            excluded=set(data.loc[data.unit==record['held_out_unit'],'row_id'])
            _assert(set(record['excluded_test_row_ids'])==excluded and set(record['training_row_ids'])==universe-excluded,"LOUO outer-training leakage.")
        return {'held_out_units':7,'predictions':len(pred),'pooled_metrics_independently_recomputed':True}
    checks.run('V13','LOUO coverage, exclusion and independent metrics',louo_integrity)

    def shap_integrity():
        import xgboost as xgb
        import shap
        saved=np.load(out/'shap/shap_values_and_margins.npz',allow_pickle=False)
        values=saved['values'];margins=saved['raw_margins'];panel=saved['panel_indices']
        _assert(values.shape==(1597,3,16) and margins.shape==(1597,3),"Unexpected SHAP tensor shape.")
        _assert(np.isfinite(values).all() and np.isfinite(margins).all(),"Nonfinite SHAP values/margins.")
        _assert(np.array_equal(saved['row_ids'],row_ids),"SHAP row order differs.")
        _close(values.sum(2),margins,'TreeSHAP additivity',atol=0.0002)
        locked=_read(out/'locked/result.json');_assert(panel.tolist()==locked['panel_indices'],"SHAP panel differs from locked panel.")
        model=joblib.load(out/'shap/interpretation_xgboost.joblib')
        # Stratified deterministic rows make the secondary check cover all classes.
        sampled=[]
        for c in range(3):sampled.extend(np.flatnonzero(y==c)[:10].tolist())
        sampled=np.array(sampled[:32],int);small=X[sampled][:,panel]
        replay=model.get_booster().predict(xgb.DMatrix(small),output_margin=True,strict_shape=True)
        _close(replay,margins[sampled],'Replayed XGBoost margins',atol=2e-6)
        with threadpool_limits(limits=1):
            explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
            alternative=explainer.shap_values(small,check_additivity=True)
        if isinstance(alternative,list):alternative=np.stack(alternative,axis=1)
        else:
            alternative=np.asarray(alternative)
            if alternative.shape==(len(sampled),15,3):alternative=alternative.transpose(0,2,1)
        _assert(alternative.shape==(len(sampled),3,15),'Unexpected TreeExplainer tensor layout.')
        _close(alternative,values[sampled,:,:-1],'SHAP TreeExplainer versus native TreeSHAP',atol=2e-5)
        _close(np.asarray(explainer.expected_value),values[sampled,:,-1][0], 'SHAP expected values',atol=2e-5)
        importance=np.abs(values[:,:,:-1]).mean(axis=(0,1));table=_frame(out/'shap/global_importance.csv').set_index('item')
        for j,index in enumerate(panel):_close(float(table.loc[cols[index],'mean_absolute_shap']),importance[j],'SHAP global importance')
        return {'native_additivity_max_error':float(np.max(np.abs(values.sum(2)-margins))),
                'treeexplainer_crosscheck_rows':len(sampled),'treeexplainer_max_difference':float(np.max(np.abs(alternative-values[sampled,:,:-1]))),
                'shap_version':shap.__version__,'model_refits_during_verification':0}
    checks.run('V14','TreeSHAP additivity, model replay and SHAP TreeExplainer cross-check',shap_integrity)

    def cfa_integrity():
        frame=_frame(out/'psychometrics/table2_cfa_fit.csv')
        _assert(len(frame)==8,"Expected eight CFA fits.")
        _assert(len(frame[['subset','instrument','factors']].drop_duplicates())==8,"Duplicate CFA model combinations.")
        _assert(frame.converged.astype(str).str.lower().eq('true').all(),"One or more CFA fits did not converge.")
        for field in ['CFI','TLI','RMSEA','SRMR','discrepancy']:_assert(np.isfinite(frame[field]).all(),f'Nonfinite CFA {field}')
        boundaries=[];high_gradient=[]
        for _,row in frame.iterrows():
            loc=out/'psychometrics'/row['subset']/row['instrument']/f"{int(row['factors'])}_factor"
            fit=_read(loc/'fit.json');starts=_read(loc/'optimization_starts.json')
            chosen=[s for s in starts if s['start_index']==fit['chosen_start']]
            _assert(len(chosen)==1 and chosen[0]['success'],"Chosen CFA optimizer start did not converge.")
            converged=[s for s in starts if s['success']]
            _close(fit['discrepancy'],min(s['discrepancy'] for s in converged),'CFA chosen-start objective',atol=1e-8)
            sigma=_frame(loc/'implied_covariance.csv',index_col=0).to_numpy(float)
            phi=_frame(loc/'factor_correlations.csv',index_col=0).to_numpy(float)
            _assert(np.linalg.eigvalsh(sigma).min()>0 and np.linalg.eigvalsh(phi).min()>0,"Non-PD CFA covariance/factor correlation.")
            if sum(fit[k] for k in ['loading_at_lower_bound','loading_at_upper_bound','residual_at_lower_bound']):boundaries.append(str(loc.relative_to(out)))
            if fit['gradient_infinity_norm']>1e-3:high_gradient.append(str(loc.relative_to(out)))
        if boundaries:checks.note('W_CFA_BOUNDARY','CFA boundary estimates require interpretation',boundaries,'WARN')
        if high_gradient:checks.note('W_CFA_GRADIENT','CFA gradient remains above audit threshold 1e-3',high_gradient,'WARN')
        repairs=_frame(out/'psychometrics/positive_definite_repairs.csv')
        _assert(len(repairs)==4 and (repairs.minimum_eigenvalue_after>0).all(),"Invalid PD repair output.")
        material=repairs.loc[(repairs.maximum_absolute_change>0.01)|(repairs.condition_number_after>1e8)]
        detail={'maximum_absolute_correlation_change':float(repairs.maximum_absolute_change.max()),
                'maximum_condition_number':float(repairs.condition_number_after.max()),
                'raw_matrices_requiring_repair':int((repairs.minimum_eigenvalue_before<=0).sum()),
                'audit_flags':{'max_absolute_change_threshold':0.01,'condition_number_threshold':1e8}}
        checks.note('W_PD_REPAIR','Positive-definite repair magnitude and conditioning',detail,'WARN' if len(material) else 'INFO')
        return {'cfa_fits':8,'converged':8,'boundary_models':len(boundaries),
                'interpretation':'Convergence is a numerical property; fit indices remain descriptive, not robust WLSMV.'}
    checks.run('V15','CFA convergence, feasible covariance matrices and PD-repair diagnostics',cfa_integrity)

    def descriptive_criterion():
        measurement=_read(out/'psychometrics/measurement_summary.json')
        score=X.mean(1);_close(measurement['score_mean'],score.mean(),'Full-score mean')
        _close(measurement['score_SD_sample'],score.std(ddof=1),'Full-score sample SD')
        _assert(measurement['ceiling_exactly_5_count']==int(np.sum(score==5)),'Exact ceiling count differs.')
        _assert(measurement['ceiling_at_least_4_8_count']==int(np.sum(score>=4.8)),'High ceiling count differs.')
        incident=data.incident.to_numpy(int);low=y==0
        counts=[[int(incident[low].sum()),int(low.sum()-incident[low].sum())],
                [int(incident[~low].sum()),int((~low).sum()-incident[~low].sum())]]
        saved=_read(out/'criterion/criterion_results.json')['fisher']
        _assert(saved['counts']==counts==[[4,29],[28,1536]],'Fisher contingency table differs.')
        a,b=counts[0];c,d=counts[1];_close(saved['odds_ratio_cross_product'],a*d/(b*c),'Fisher cross-product OR')
        return {'sample_SD':float(score.std(ddof=1)),'incident_contingency_table':counts,'odds_ratio':a*d/(b*c)}
    checks.run('V16','Independent descriptive SD and external-criterion counts',descriptive_criterion)

    failure=[r for r in checks.rows if r['status']=='FAIL'];warnings_=[r for r in checks.rows if r['status']=='WARN']
    report={'validated_utc':datetime.now(timezone.utc).isoformat(),'reconstruction_id':config['reconstruction_id'],
            'overall_status':'FAIL' if failure else ('PASS_WITH_WARNINGS' if warnings_ else 'PASS'),
            'passed_checks':sum(r['status']=='PASS' for r in checks.rows),'failed_checks':len(failure),
            'warning_checks':len(warnings_),'checks':checks.rows,
            'scope':'Computational integrity, leakage audit records, saved-model replay, and numerical consistency; no new tuning or refitting.',
            'scientific_limit':'Passing this audit does not establish equivalence to missing historical code, independent validation, prospective prediction, or psychometric replacement validity.'}
    (dest/'validation_report.json').write_text(json.dumps(_plain(report),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    pd.DataFrame([{**r,'detail':json.dumps(_plain(r['detail']),ensure_ascii=False)} for r in checks.rows]).to_csv(dest/'integrity_checklist.csv',index=False)
    print(f"VALIDATION {report['overall_status']}: {report['passed_checks']} passed; {len(failure)} failed; {len(warnings_)} warnings",flush=True)
    if failure:
        raise ValidationError('Integrity failures: '+', '.join(r['id']+' '+r['check'] for r in failure)+'. See validation/validation_report.json.')
    return report
