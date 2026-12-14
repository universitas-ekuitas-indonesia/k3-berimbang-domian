#!/usr/bin/env python3
"""Run the complete reconstruction or individually resumable experiment stages."""
from __future__ import annotations
import os
for variable in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(variable,'1')
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n',encoding='utf-8')
    temp.replace(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',nargs='+',default=['all'],choices=['all','psychometrics','cfa_sensitivity','selectors','nested','locked','louo','shap','criterion','report','validate','selftest'])
    parser.add_argument('--data',type=Path,default=ROOT/'data/analysis_input.csv')
    parser.add_argument('--config',type=Path,default=ROOT/'protocol/reconstruction_config.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/full_run')
    parser.add_argument('--prepare-from-excel',type=Path)
    parser.add_argument('--dictionary',type=Path)
    args=parser.parse_args()
    from safety_repro.data import load_data,create_splits,prepare_from_excel,sha256_file
    if args.prepare_from_excel:
        if not args.dictionary:parser.error('--dictionary is required with --prepare-from-excel')
        prepare_from_excel(args.prepare_from_excel,args.dictionary,ROOT/'data')
        print('Validated analytical input written to data/.');return
    config=json.loads(args.config.read_text(encoding='utf-8'))
    expected={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0','scikit-learn':'1.8.0','statsmodels':'0.14.6'}
    for package,version in expected.items():
        actual=importlib.metadata.version(package)
        if actual!=version:raise RuntimeError(f'{package} version mismatch: expected {version}, got {actual}; install the pinned requirements.')
    import xgboost,shap
    if xgboost.__version__!='3.1.3' or shap.__version__!='0.50.0':raise RuntimeError('Use XGBoost3.1.3 and SHAP0.50.0 as pinned.')
    if platform.python_version()!='3.13.5':
        print(f'NOTICE: Python {platform.python_version()} differs from reference Python3.13.5; execution version is recorded.',flush=True)
    _,(X,y,units,incident,row_ids)=load_data(args.data,args.data.with_name('data_manifest.json'))
    args.output.mkdir(parents=True,exist_ok=True)
    dev,val,outer=create_splits(y,units,args.output/'splits',config['seed'])
    from safety_repro.selectors import SurveySelector
    selector=SurveySelector('balanced_mi',k=15,seed=config['seed'],options=config['ml']['selector_options']).fit(X[dev],y[dev])
    panel=selector.selected_indices_
    dump(args.output/'development_panel.json',{'selected_indices':panel.tolist(),'selected_items':selector.selected_codes_,
         'domain_counts':selector.domain_counts_,'selection_data':'development only','n_development':len(dev),'n_validation':len(val)})
    source_hashes={p.relative_to(ROOT).as_posix():sha256_file(p) for p in sorted((ROOT/'src/safety_repro').glob('*.py'))}
    provenance={'reconstruction_id':config['reconstruction_id'],'date':config['date'],'config_sha256':sha256_file(args.config),
                'analytical_data_sha256':sha256_file(args.data),'source_hashes':source_hashes,'python':platform.python_version(),
                'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
                'source_data_verified':True,'primary_selector':'balanced_mi','historical_original_code_recovered':False,
                'paper_targets_used_for_training':False,'validation_is_historically_reused':True}
    dump(args.output/'run_provenance.json',provenance)
    stages=['selftest','psychometrics','cfa_sensitivity','selectors','nested','locked','louo','shap','criterion','report','validate'] if 'all' in args.stage else args.stage
    from safety_repro import ml,psychometrics
    from safety_repro.criterion import run_criterion
    for stage in stages:
        started=time.monotonic()
        record={'stage':stage,'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
                'config_sha256':provenance['config_sha256'],'data_sha256':provenance['analytical_data_sha256'],
                'source_hashes':source_hashes}
        dump(args.output/'execution'/f'{stage}.json',record)
        print(f'STAGE START {stage}',flush=True)
        try:
            if stage=='selftest':
                result=psychometrics.numerical_self_test();dump(args.output/'validation/numerical_selftest.json',result)
            elif stage=='psychometrics':
                psychometrics.run_psychometrics(X,dev,val,panel,args.output/'psychometrics',config['psychometrics'])
            elif stage=='cfa_sensitivity':
                from safety_repro.cfa_sensitivity import run_sensitivity
                run_sensitivity(args.output/'cfa_sensitivity',{'source_psychometrics_dir':str(args.output/'psychometrics'),
                    'eigenvalue_floors':[1e-6,1e-5,1e-4,1e-3],'primary_floor':1e-6})
            elif stage=='selectors':
                ml.run_selector_comparison(X,y,outer,config['ml'],args.output/'selectors',row_ids)
            elif stage=='nested':
                ml.run_nested_cv(X,y,outer,config['ml'],args.output/'nested',row_ids)
            elif stage=='locked':
                result=ml.run_locked_panel(X,y,dev,val,config['ml'],args.output/'locked',row_ids)
                if result['panel_indices']!=panel.tolist():raise AssertionError('Panel differs between CFA and locked ML stages.')
            elif stage=='louo':
                ml.run_louo(X,y,units,config['ml'],args.output/'louo',row_ids)
            elif stage=='shap':
                path=args.output/'locked/result.json'
                if not path.exists():raise RuntimeError('Run --stage locked before --stage shap.')
                locked=json.loads(path.read_text(encoding='utf-8'))
                ml.run_shap_interpretation(X,y,locked['panel_indices'],locked['best_params']['xgboost'],config['ml'],args.output/'shap',row_ids)
            elif stage=='criterion':
                run_criterion(X,y,incident,panel,args.output/'criterion')
            elif stage=='report':
                from safety_repro.reporting import build_results
                build_results(ROOT,args.output,config)
            elif stage=='validate':
                from safety_repro.validation import validate_run
                validate_run(ROOT,args.output,config)
            record.update({'status':'completed','elapsed_seconds':time.monotonic()-started,'finished_utc':datetime.now(timezone.utc).isoformat()})
            dump(args.output/'execution'/f'{stage}.json',record)
            print(f'STAGE DONE {stage} elapsed={record["elapsed_seconds"]:.2f}s',flush=True)
        except Exception as exc:
            record.update({'status':'failed','elapsed_seconds':time.monotonic()-started,'error':repr(exc),'traceback':traceback.format_exc()})
            dump(args.output/'execution'/f'{stage}.json',record)
            raise

if __name__=='__main__':
    main()
