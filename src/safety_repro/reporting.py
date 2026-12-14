"""Create tables, publication-ready figures, and a paper-versus-reanalysis audit.

This module is called only after estimation. Paper targets are never imported by
the training, selection or tuning modules.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SELECTOR_LABELS={'balanced_mi':'MI berimbang domain','unconstrained_mi':'MI tanpa kendala','l1_logistic':'Logistik L1',
 'rfe_logistic':'RFE Logistik','rf_importance':'Importance RF','shap_xgboost':'SHAP-XGBoost','factor_communality':'Komunalitas faktor'}
MODEL_LABELS={'logistic_regression':'Regresi Logistik','random_forest':'Random Forest','xgboost':'XGBoost'}

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def fmt(value,decimals=3):return f'{float(value):.{decimals}f}'.replace('.',',')
def md_table(headers,rows):
    def safe(x):return str(x).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(safe,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(safe,row))+' |' for row in rows])

def build_results(root,output_dir,config):
    root,base=Path(root),Path(output_dir)
    out=base/'report';fig=base/'figures';tables=base/'tables'
    for p in [out,fig,tables]:p.mkdir(parents=True,exist_ok=True)
    target=read_json(root/'protocol/paper_targets.json')
    t1=pd.read_csv(base/'psychometrics/table1_measurement_diagnostics.csv')
    t2=pd.read_csv(base/'psychometrics/table2_cfa_fit.csv')
    t3=pd.read_csv(base/'selectors/summary.csv')
    t4=pd.read_csv(base/'nested/summary.csv')
    t5=pd.read_csv(base/'locked/metrics.csv')
    t6=pd.read_csv(base/'criterion/table6_incident_prevalence.csv')
    measurement=read_json(base/'psychometrics/measurement_summary.json')
    selector=read_json(base/'selectors/result.json')
    nested=read_json(base/'nested/result.json')
    locked=read_json(base/'locked/result.json')
    louo=read_json(base/'louo/result.json')
    criterion=read_json(base/'criterion/criterion_results.json')
    shap=read_json(base/'shap/result.json')
    sensitivity=read_json(base/'cfa_sensitivity/sensitivity_summary.json') if (base/'cfa_sensitivity/sensitivity_summary.json').exists() else None
    oof={r['model']:r for r in nested['oof_majority']}
    all_comparisons=[]
    def compare(section,entity,metric,old,new,decimals=3):
        tol=0 if decimals==0 else 0.5*10**(-decimals)
        delta=float(new)-float(old)
        all_comparisons.append({'section':section,'entity':entity,'metric':metric,'paper':old,'reanalysis':new,
                               'difference_reanalysis_minus_paper':delta,'reported_decimals':decimals,
                               'matches_reported_rounding':abs(delta)<=tol+1e-12})
    for old in target['table_1']:
        new=t1[t1.scale==old['label']].iloc[0]
        for oldkey,newkey in [('mean','mean'),('sd','SD'),('cronbach_alpha','alpha')]:compare('Table1',old['label'],oldkey,old[oldkey],new[newkey])
        compare('Table1',old['label'],'items',old['n_items'],int(new['items']),0)
    for old in target['table_2']:
        new=t2[(t2.subset==old['split'])&(t2['items']==old['n_items'])&(t2.factors==old['n_factors'])].iloc[0]
        for metric in ['cfi','tli','rmsea','srmr']:compare('Table2',f"{old['n_items']}items/{old['split']}/{old['n_factors']}factors",metric,old[metric],new[metric.upper()])
    for old in target['table_3']:
        new=t3[t3.selector==old['selector']].iloc[0]
        for stat in ['mean','sd']:compare('Table3',old['selector'],'macro_f1_'+stat,old['macro_f1'][stat],new['macro_f1_'+stat])
        for a,b in [('balanced_accuracy','balanced_accuracy'),('mcc','mcc'),('recall_low','low_recall')]:compare('Table3',old['selector'],a,old[a],new[b+'_mean'])
    for old in target['table_4']:
        new=t4[t4.model==old['model']].iloc[0]
        for metric in ['accuracy','macro_f1']:
            for stat in ['mean','sd']:compare('Table4',old['model'],metric+'_'+stat,old[metric][stat],new[metric+'_'+stat])
        for a,b in [('balanced_accuracy','balanced_accuracy'),('mcc','mcc'),('recall_low','low_recall')]:compare('Table4',old['model'],a,old[a],new[b+'_mean'])
    for old in target['table_5']:
        new=t5[t5.model==old['model']].iloc[0]
        for a,b in [('accuracy','accuracy'),('macro_f1','macro_f1'),('balanced_accuracy','balanced_accuracy'),('mcc','mcc'),('recall_low','low_recall')]:compare('Table5',old['model'],a,old[a],new[b])
    for old in target['table_6']:
        new=t6[t6.profile==old['label']].iloc[0]
        compare('Table6',old['label'],'n',old['n'],int(new['n']),0)
        compare('Table6',old['label'],'incidents',old['incidents'],int(new.incidents),0)
        compare('Table6',old['label'],'prevalence_percent',old['prevalence_percent'],float(new.prevalence)*100,1)
    diagnostics=[('KMO',0.992,measurement['KMO'],3),('Bartlett_chi_square',103157.82,measurement['Bartlett_chi_square'],2),
                 ('Bartlett_df',1431,measurement['Bartlett_df'],0),('PCA_first_percent',66.40,measurement['first_component_variance_proportion']*100,2),
                 ('PCA_three_percent',72.98,measurement['variance_proportion_eigenvalues_above_one']*100,2),
                 ('ceiling_exactly5_percent',26.05,measurement['ceiling_exactly_5_proportion']*100,2),
                 ('ceiling_atleast4_8_percent',49.22,measurement['ceiling_at_least_4_8_proportion']*100,2)]
    for metric,old,new,dec in diagnostics:compare('Diagnostics','Full54',metric,old,new,dec)
    old=target['leave_one_unit_out_random_forest'];new=louo['pooled_metrics']
    for a,b in [('accuracy','accuracy'),('macro_f1','macro_f1'),('balanced_accuracy','balanced_accuracy'),('mcc','mcc'),('recall_low','low_recall')]:compare('LOUO','Random Forest',a,old[a],new[b])
    old=target['nested_oof_random_forest'];new=oof['random_forest']
    compare('OOF majority','Random Forest','macro_f1',old['macro_f1'],new['macro_f1'])
    compare('OOF majority','Random Forest','low_recall',old['recall_low'],new['low_recall'])
    for i in range(3):
        for j in range(3):compare('OOF confusion','Random Forest',f'actual{i}_pred{j}',old['matrix_rows_actual_columns_predicted'][i][j],new['confusion_matrix'][i][j],0)
    f=criterion['fisher'];tf=target['external_criterion']['fisher_low_vs_medium_high']
    for key,oldv,newv,dec in [('odds_ratio',tf['odds_ratio'],f['odds_ratio_cross_product'],2),('ci_low',tf['ci95_wald'][0],f['ci95_low'],2),('ci_high',tf['ci95_wald'][1],f['ci95_high'],2),('p_value',tf['p_two_sided'],f['p_value_fisher_two_sided'],4)]:compare('External criterion','Low versus Other',key,oldv,newv,dec)
    for which,tkey in [('full_54','logistic_univariate_full54_per_sd'),('reconstructed_locked_15','logistic_univariate_panel15_per_sd')]:
        reg=next(r for r in criterion['logistic'] if r['score']==which);old=target['external_criterion'][tkey]
        for metric,ov,nv,dec in [('OR',old['odds_ratio'],reg['odds_ratio_per_sd'],3),('CI_low',old['ci95'][0],reg['ci95_low'],3),('CI_high',old['ci95'][1],reg['ci95_high'],3),('p',old['p'],reg['p_value_wald_two_sided'],4)]:compare('External logistic',which,metric,ov,nv,dec)
    comparison=pd.DataFrame(all_comparisons)
    comparison.to_csv(out/'paper_vs_reanalysis.csv',index=False,encoding='utf-8-sig')
    for number,frame in enumerate([t1,t2,t3,t4,t5,t6],1):frame.to_csv(tables/f'table_{number}_reanalysis.csv',index=False)
    # Figures display actual recomputed values only; no target matching or clipping of data.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    def save(name):
        plt.savefig(fig/f'{name}.png',dpi=300);plt.savefig(fig/f'{name}.pdf');plt.close()
    order=t3.sort_values('macro_f1_mean',ascending=False)
    plt.figure(figsize=(7.5,4.5));pos=np.arange(len(order))
    plt.barh(pos,order.macro_f1_mean,xerr=order.macro_f1_sd,color='#9b9b9b',edgecolor='black',capsize=3)
    plt.yticks(pos,[SELECTOR_LABELS[x] for x in order.selector]);plt.gca().invert_yaxis();plt.xlabel('Macro-F1, rerata ± SD dari 25 fold');plt.xlim(0,1.02);plt.grid(axis='x',alpha=.2)
    save('figure1_selector_comparison')
    plt.figure(figsize=(6.2,4.5));pos=np.arange(len(t4))
    plt.bar(pos,t4.macro_f1_mean,yerr=t4.macro_f1_sd,color='#9b9b9b',edgecolor='black',capsize=4)
    plt.xticks(pos,[MODEL_LABELS[x].replace(' ','\n') for x in t4.model]);plt.ylabel('Macro-F1, rerata ± SD');plt.ylim(0,1.02);plt.grid(axis='y',alpha=.2)
    save('figure2_nested_cv')
    cm=np.asarray(oof['random_forest']['confusion_matrix'])
    plt.figure(figsize=(5.2,4.6));plt.imshow(cm,cmap='Greys',vmin=0);plt.xticks(range(3),['Rendah','Sedang','Tinggi']);plt.yticks(range(3),['Rendah','Sedang','Tinggi'])
    for i in range(3):
        for j in range(3):plt.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=13)
    plt.xlabel('Prediksi mayoritas lima OOF');plt.ylabel('Profil acuan');save('figure3_rf_oof_confusion')
    ranking=pd.DataFrame(shap['ranking']);plt.figure(figsize=(6.8,5.8));pos=np.arange(len(ranking))
    plt.barh(pos,ranking.mean_absolute_shap,color='#9b9b9b',edgecolor='black');plt.yticks(pos,ranking.item);plt.gca().invert_yaxis();plt.xlabel('Mean |SHAP|, raw margin, rerata tiga kelas');plt.grid(axis='x',alpha=.2)
    save('figure4_shap_global')
    plt.figure(figsize=(6.0,4.2));values=t6.prevalence.to_numpy()*100
    plt.bar(t6.profile,values,color='#9b9b9b',edgecolor='black')
    for i,v in enumerate(values):plt.text(i,v+.3,fmt(v,1)+'%',ha='center')
    plt.ylim(0,max(values)*1.25);plt.ylabel('Prevalensi riwayat insiden 2023 (%)');plt.xlabel('Profil acuan survei 2024');save('figure5_incident_prevalence')
    if sensitivity:
        sens=pd.DataFrame(sensitivity['results'])
        _,axes=plt.subplots(1,2,figsize=(8.5,3.6))
        for subset,style,label in [('development','o-','Pengembangan'),('validation','s--','Validasi')]:
            s=sens[sens.subset==subset]
            axes[0].semilogx(s.eigenvalue_floor,s.CFI,style,color='black',label=label)
            axes[1].semilogx(s.eigenvalue_floor,s.RMSEA,style,color='black',label=label)
        for ax,ylabel in zip(axes,['CFI','RMSEA']):
            ax.set_xlabel('Eigenvalue floor sebelum rescaling');ax.set_ylabel(ylabel);ax.grid(alpha=.2)
        axes[0].legend(frameon=False,fontsize=8);plt.tight_layout();save('figureS1_cfa_numerical_sensitivity')
    # An arithmetic diagnostic exposes the definition of the internally derived target.
    from .data import load_data,labels_from_items
    from .ml import metrics
    _,(X,y,units,incident,row_ids)=load_data(root/'data/analysis_input.csv',root/'data/data_manifest.json')
    splits=read_json(base/'splits/splits.json');validation=np.asarray(splits['validation'])
    arithmetic=metrics(y[validation],labels_from_items(X[validation][:,locked['panel_indices']]))
    write_json(out/'arithmetic_panel_diagnostic.json',{'status':'supplementary diagnostic, not a tuned model','panel':'same development-selected 15 items','validation_metrics':arithmetic,
         'full54_mean_classification_is_exact_by_definition':True,'note':'The target is derived from the same questionnaire. This diagnostic does not establish external accident prediction.'})
    summary={'reconstruction_id':config['reconstruction_id'],'dataset_n':1597,'panel_items':locked['panel_items'],
             'panel_matches_paper_order':locked['panel_items']==target['locked_panel']['items_ordered_as_reported'],
             'selector_winner':selector['observed_highest_macro_f1_selector'],'primary_selector':'balanced_mi',
             'selector_summary':t3.to_dict('records'),'nested_summary':t4.to_dict('records'),'locked_metrics':t5.to_dict('records'),
             'locked_best_params':locked['best_params'],'oof_rf':oof['random_forest'],'louo':louo['pooled_metrics'],
             'shap_top5':[r['item'] for r in shap['ranking'][:5]],'measurement':measurement,'fisher':f,'logistic':criterion['logistic'],
             'cfa':t2.to_dict('records'),'cfa_sensitivity':sensitivity,'arithmetic15_validation':arithmetic,
             'comparison_counts':{'numeric_fields':len(comparison),'same_reported_rounding':int(comparison.matches_reported_rounding.sum()),
               'different_reported_rounding':int((~comparison.matches_reported_rounding).sum()),'interpretation':'Descriptive numeric matching only; not a compliance or research-quality percentage.'}}
    write_json(out/'result_summary.json',summary)
    text=['# Analisis ulang dan reproduksi penelitian JTIIK','',
     'Tanggal: 13 Desember 2026. Identitas analisis: '+config['reconstruction_id']+'.','',
     '**Status: implementasi ulang metodologi dengan keputusan rekonstruksi yang terdokumentasi. Kode dan hiperparameter historis penulis belum dipulihkan.**','',
     '## Data dan rancangan','',
     'Dataset berisi 1.597 responden, 54 item lengkap, tujuh unit dan 32 riwayat insiden. Label dibentuk dari rerata 54 item: Rendah ≤3,50; Sedang >3,50 sampai ≤4,25; Tinggi >4,25. Seluruh unit analisis, label dan seed ditetapkan sebelum evaluasi ulang. Sumber data dan hash tercantum dalam data/data_manifest.json.','',
     'Pembagian development/validation memakai stratifikasi unit saja dan seed20261001: 798/799 responden. Seleksi, standardisasi, dan tuning hanya menggunakan bagian training terkait. Inner CV tiga-fold mengulang seleksi item. Balanced MI merupakan metode utama yang ditetapkan dari paper sebelum hasil baru diperiksa.','',
     '## Panel 15 item','',', '.join(locked['panel_items'])+'.','',
     'Panel ini dipilih ulang dari development saja, dengan kuota domain 5/6/4. Penilaian CFA tidak digunakan untuk memilih atau mengganti item.','',
     '## Perbandingan tujuh selektor','',
     md_table(['Metode','Macro-F1 rerata','SD','Balanced accuracy','Recall Rendah'],[[SELECTOR_LABELS[r.selector],fmt(r.macro_f1_mean),fmt(r.macro_f1_sd),fmt(r.balanced_accuracy_mean),fmt(r.low_recall_mean)] for r in t3.itertuples()]),'',
     'Metode dengan macro-F1 rerata tertinggi pada perhitungan ini: **'+SELECTOR_LABELS[selector['observed_highest_macro_f1_selector']]+'**. Rerata dan SD merupakan ringkasan fold yang saling bergantung; tidak diperlakukan sebagai uji signifikansi perbedaan metode.','',
     '## Validasi nested 5-fold × 5 pengulangan','',
     md_table(['Model','Akurasi','Macro-F1','SD F1','Balanced accuracy','Recall Rendah'],[[MODEL_LABELS[r.model],fmt(r.accuracy_mean),fmt(r.macro_f1_mean),fmt(r.macro_f1_sd),fmt(r.balanced_accuracy_mean),fmt(r.low_recall_mean)] for r in t4.itertuples()]),'',
     'Sumber: nested/summary.csv. Setiap model mempunyai 25 evaluasi luar. Parameter terbaik per fold dan seluruh kandidat tuning tersimpan di nested/fitted_parameters.json dan nested/tuning_candidates.csv.','',
     '## Validasi internal panel terkunci','',
     md_table(['Model','Akurasi','Macro-F1','Balanced accuracy','MCC','Recall Rendah'],[[MODEL_LABELS[r.model],fmt(r.accuracy),fmt(r.macro_f1),fmt(r.balanced_accuracy),fmt(r.mcc),fmt(r.low_recall)] for r in t5.itertuples()]),'',
     'Sumber: locked/metrics.csv. Data ini dipisahkan secara komputasional dalam rekonstruksi, tetapi telah digunakan dalam riwayat penelitian sebelumnya; tidak dinyatakan sebagai sampel konfirmatori baru yang belum pernah dilihat.','',
     '### Parameter final dari tuning development','']
    for name,params in locked['best_params'].items():text.extend(['- '+MODEL_LABELS[name]+': `'+json.dumps(params,sort_keys=True)+'`.'])
    text+=['','Seluruh parameter tetap serta hasil estimator.get_params tersimpan di locked/fitted_parameters.json. Konfigurasi ini adalah hasil analisis ulang, bukan klaim mengenai nilai historis yang tidak ditemukan.','',
     '## Uji antarunit dan SHAP','',
     'LOUO Random Forest menghasilkan akurasi '+fmt(louo['pooled_metrics']['accuracy'])+', macro-F1 '+fmt(louo['pooled_metrics']['macro_f1'])+', balanced accuracy '+fmt(louo['pooled_metrics']['balanced_accuracy'])+', MCC '+fmt(louo['pooled_metrics']['mcc'])+', dan recall Rendah '+fmt(louo['pooled_metrics']['low_recall'])+'. Angka berasal dari prediksi gabungan tujuh unit, dengan setiap responden diuji sekali.','',
     'Lima item dengan mean absolute SHAP terbesar: '+', '.join(summary['shap_top5'])+'. XGBoost dipasang kembali pada seluruh data hanya untuk interpretasi. Kontribusi dihitung pada skala raw margin dan dirata-ratakan lintas responden serta tiga kelas; tidak ditafsirkan sebagai kausalitas.','',
     '## Psikometri dan riwayat insiden','',
     'Rerata instrumen '+fmt(measurement['score_mean'])+', SD skor responden '+fmt(measurement['score_SD_sample'])+', KMO '+fmt(measurement['KMO'])+', Bartlett χ² '+fmt(measurement['Bartlett_chi_square'],2)+' (df=1.431; p<0,001). Nilai p Bartlett yang tersimpan nol merupakan underflow numerik.','',
     md_table(['Item','Subset','Faktor','CFI','TLI','RMSEA','SRMR'],[[int(r.items),r.subset,int(r.factors),fmt(r.CFI),fmt(r.TLI),fmt(r.RMSEA),fmt(r.SRMR)] for r in t2.itertuples()]),'',
     'Estimator CFA mengikuti fungsi discrepancy ML pada matriks polikorik, bukan WLSMV. Threshold, eigenvalue floor, parameterisasi dan optimizer yang tidak dijelaskan penulis ditetapkan eksplisit. Seluruh convergence log dan matriks disertakan.','',
     'Dua matriks polikorik 54 item memerlukan perbaikan positif-definit. Analisis utama menetapkan eigenvalue floor 1e-6. Analisis sensitivitas numerik tambahan menggunakan 1e-6, 1e-5, 1e-4, dan 1e-3; seluruh skenario dilaporkan tanpa mengganti pilihan utama berdasarkan kedekatan dengan angka paper. Hasil lengkap: cfa_sensitivity/cfa_eigenvalue_floor_sensitivity.csv.','',
     'OR Fisher Rendah versus Sedang/Tinggi = '+fmt(f['odds_ratio_cross_product'],2)+'; CI Wald95% '+fmt(f['ci95_low'],2)+'–'+fmt(f['ci95_high'],2)+'; p='+fmt(f['p_value_fisher_two_sided'],4)+'. Regresi logistik perSD tersimpan dalam criterion/logistic_incident_per_sd.csv.','',
     '## Perbandingan dengan paper','',
     'Berkas paper_vs_reanalysis.csv memuat nilai paper, hasil ulang, selisih, dan kecocokan pada ketelitian pembulatan yang dilaporkan. Angka paper hanya dibaca oleh modul pelaporan setelah model selesai. Perbedaan hasil tidak disembunyikan atau dihilangkan melalui pemilihan seed dan parameter.','',
     '## Diagnostik tambahan skor panel sederhana','',
     'Sebagai pemeriksaan tambahan setelah eksperimen utama, rerata aritmetika 15 item dengan ambang tetap yang sama menghasilkan akurasi '+fmt(arithmetic['accuracy'])+', macro-F1 '+fmt(arithmetic['macro_f1'])+', dan recall Rendah '+fmt(arithmetic['low_recall'])+' pada 799 responden validasi. Aturan ini tidak disetel terhadap validasi. Temuan mengharuskan kehati-hatian saat mengklaim nilai tambah algoritma ML: target memang diturunkan dari kuesioner yang sama, dan keuntungan atas skor sederhana belum terbukti secara inferensial. Diagnostik ini bukan eksperimen yang dilaporkan dalam paper asli.','',
     '## Batas interpretasi','',
     '1. Target diturunkan dari item yang sama; hasil menilai rekonstruksi profil internal, bukan prediksi kejadian keselamatan baru.',
     '2. Kelas Rendah berjumlah33 dan insiden32; hasil kelompok kecil dapat berubah antar-fold.',
     '3. Data validasi internal telah dipakai secara historis; validasi prospektif independen tetap diperlukan.',
     '4. Indeks CFA berbasis polikorik yang diperbaiki PD bersifat deskriptif dan sensitif pada keputusan numerik.',
     '5. Hiperparameter baru terdokumentasi lengkap; kesetaraan dengan implementasi historis tidak diklaim.','',
     '## Sumber teknis dan reproduksi','',
     '- Naskah sumber dan seluruh target: protocol/paper_targets.json, dengan hash naskah.',
     '- Dokumentasi nested CV scikit-learn1.8: https://scikit-learn.org/1.8/auto_examples/model_selection/plot_nested_cross_validation_iris.html',
     '- Dokumentasi TreeSHAP native XGBoost3.1.3: https://xgboost.readthedocs.io/en/release_3.1.0/python/python_api.html',
     '- Metode korelasi polikorik two-step: https://cran.r-project.org/web/packages/polycor/polycor.pdf',
     '- Jalankan ulang dari direktori paket: `python run_reproduction.py --stage all --output results/reproduced`.','']
    (out/'LAPORAN_HASIL_REPRODUKSI.md').write_text('\n'.join(text),encoding='utf-8')
    print('Created tables1–6, figures1–5 (PNG/PDF), complete numeric comparison and report.',flush=True)
    return summary
