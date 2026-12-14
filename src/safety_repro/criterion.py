"""Retrospective external-criterion analysis; no incident target is used for ML selection."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
import statsmodels.api as sm
from .data import ITEMS,PAPER_PANEL,labels_from_items

def logistic_per_sd(scores,incident,name):
    scores=np.asarray(scores,dtype=float);incident=np.asarray(incident,dtype=int)
    mean=float(scores.mean());sd=float(scores.std(ddof=1))
    z=(scores-mean)/sd
    fit=sm.GLM(incident,sm.add_constant(z),family=sm.families.Binomial()).fit()
    beta=float(fit.params[1]);se=float(fit.bse[1]);ci=np.exp(fit.conf_int()[1])
    return {'score':name,'n':len(scores),'events':int(incident.sum()),'mean_score':mean,'sample_sd_score':sd,
            'beta_per_sd':beta,'standard_error':se,'odds_ratio_per_sd':float(np.exp(beta)),
            'ci95_low':float(ci[0]),'ci95_high':float(ci[1]),'p_value_wald_two_sided':float(fit.pvalues[1]),
            'intercept':float(fit.params[0]),'log_likelihood':float(fit.llf),'converged':bool(fit.converged),
            'estimator':'Unpenalized binomial GLM logit; model-based covariance; Wald normal CI',
            'interpretation':'Retrospective association with a self-reported 2023 incident; survey in 2024'}

def run_criterion(X,y,incident,panel_indices,output_dir):
    X=np.asarray(X,dtype=float);y=np.asarray(y);incident=np.asarray(incident,dtype=int)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    names=['Rendah','Sedang','Tinggi']
    rows=[]
    for c,name in enumerate(names):
        mask=y==c;n=int(mask.sum());events=int(incident[mask].sum())
        rows.append({'profile':name,'n':n,'incidents':events,'non_incidents':n-events,'prevalence':events/n})
    prevalence=pd.DataFrame(rows);prevalence.to_csv(output_dir/'table6_incident_prevalence.csv',index=False)
    low=y==0
    table=np.array([[incident[low].sum(),low.sum()-incident[low].sum()],
                    [incident[~low].sum(),(~low).sum()-incident[~low].sum()]],dtype=int)
    statistic,p=fisher_exact(table,alternative='two-sided')
    logse=float(np.sqrt((1/table.astype(float)).sum()))
    ci=np.exp(np.log(statistic)+np.array([-1,1])*1.959963984540054*logse)
    fisher={'table_rows':['Low','Medium_or_High'],'table_columns':['Incident','No_incident'],
            'counts':table.tolist(),'odds_ratio_cross_product':float(statistic),
            'p_value_fisher_two_sided':float(p),'ci_method':'Wald log-odds interval, not conditional exact CI',
            'ci95_low':float(ci[0]),'ci95_high':float(ci[1])}
    original=[ITEMS.index(s) for s in PAPER_PANEL]
    regressions=[logistic_per_sd(X.mean(axis=1),incident,'full_54'),
                 logistic_per_sd(X[:,panel_indices].mean(axis=1),incident,'reconstructed_locked_15'),
                 logistic_per_sd(X[:,original].mean(axis=1),incident,'paper_reported_15_reference')]
    pd.DataFrame(regressions).to_csv(output_dir/'logistic_incident_per_sd.csv',index=False)
    result={'fisher':fisher,'logistic':regressions,'primary_panel':[ITEMS[i] for i in panel_indices],
            'reference_panel':PAPER_PANEL,'reference_panel_note':'Provided by paper, used only to compare the reported retrospective association.',
            'incident_not_used_for_selection':True}
    (output_dir/'criterion_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result
