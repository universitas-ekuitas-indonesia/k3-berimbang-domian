"""Validated input, deterministic splits and analytical data export.

The original respondent records are read only to construct the analytical fields.
No timestamp, free text, original site name or demographic identifier is exported.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ITEMS = [f'Q{i:02d}' for i in range(1,55)]
DOMAIN_INDICES = {'Individual': list(range(25)), 'Leadership': list(range(25,50)), 'System': list(range(50,54))}
PAPER_PANEL = ['Q20','Q25','Q19','Q24','Q10','Q36','Q40','Q35','Q27','Q46','Q43','Q52','Q54','Q53','Q51']
DATA_SHA256 = '7b9526303dfba6337a41d6debd866cc7c62463aacb0f2fbb6a027e205c9c5293'
DICTIONARY_SHA256 = 'e8c205c54154a24011b71a6402d66c09fce1fd58df665fd69d353eed39d559c0'

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def labels_from_items(X):
    """0 Low <=3.50, 1 Medium >3.50 and <=4.25, 2 High >4.25."""
    X=np.asarray(X,dtype=float)
    means=X.mean(axis=1)
    return np.where(means<=3.50,0,np.where(means<=4.25,1,2)).astype(int)

def validate_analytical(df):
    required=['row_id','unit','incident',*ITEMS]
    if list(df.columns)!=required:
        raise ValueError('Analytical input column names/order do not match the protocol.')
    X=df[ITEMS].to_numpy(dtype=float)
    if X.shape!=(1597,54) or not np.isfinite(X).all() or not np.isin(X,[1,2,3,4,5]).all():
        raise ValueError('Expected 1597 complete respondents with 54 integer Likert items in 1..5.')
    if df.row_id.tolist()!=list(range(1,1598)):
        raise ValueError('Row order/row IDs changed. Preserve the source row order.')
    if sorted(df.unit.unique().tolist())!=list('ABCDEFG'):
        raise ValueError('Expected seven anonymous unit codes A..G.')
    if not df.incident.isin([0,1]).all() or int(df.incident.sum())!=32:
        raise ValueError('Incident coding does not match the verified dataset.')
    y=labels_from_items(X)
    if np.bincount(y,minlength=3).tolist()!=[33,409,1155]:
        raise ValueError('Profile counts differ from the verified data.')
    return X,y,df.unit.to_numpy(),df.incident.to_numpy(dtype=int),df.row_id.to_numpy(dtype=int)

def prepare_from_excel(data_path,dictionary_path,output_dir):
    """Create the complete minimal analytical input without direct identity fields."""
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    if sha256_file(data_path)!=DATA_SHA256 or sha256_file(dictionary_path)!=DICTIONARY_SHA256:
        raise ValueError('Original input hash mismatch. Use the verified source versions.')
    raw=pd.read_excel(data_path,sheet_name='Sheet1')
    dictionary=pd.read_excel(dictionary_path,sheet_name='Sheet1')
    if dictionary.Kode_Variabel.tolist()!=ITEMS:
        raise ValueError('Unexpected item dictionary.')
    units=raw['Unit Kerja :'].astype(str).str.strip()
    levels=sorted(units.unique().tolist())
    unit_map={label:chr(65+i) for i,label in enumerate(levels)}
    incident_col=[c for c in raw.columns if str(c).startswith('26.')]
    if len(incident_col)!=1:raise ValueError('Cannot uniquely locate the separate incident question.')
    incident=raw[incident_col[0]].map({'Tidak pernah':0,'Pernah':1})
    if incident.isna().any():raise ValueError('Unexpected incident response.')
    analytical=pd.DataFrame({'row_id':np.arange(1,len(raw)+1),'unit':units.map(unit_map),'incident':incident.astype(int)})
    for c in ITEMS:analytical[c]=pd.to_numeric(raw[c],errors='raise').astype(int)
    validate_analytical(analytical)
    data_out=output_dir/'analysis_input.csv'
    analytical.to_csv(data_out,index=False,lineterminator='\n')
    item_dict=dictionary.rename(columns={'Kode_Variabel':'item','Pertanyaan_Asli':'question'}).copy()
    item_dict['domain']=['Individual']*25+['Leadership']*25+['System']*4
    item_dict.to_csv(output_dir/'item_dictionary.csv',index=False,lineterminator='\n')
    manifest={'source_data_filename':Path(data_path).name,'source_data_sha256':DATA_SHA256,
              'source_dictionary_filename':Path(dictionary_path).name,'source_dictionary_sha256':DICTIONARY_SHA256,
              'analysis_input_sha256':sha256_file(data_out),'n_rows':1597,'n_items':54,
              'unit_mapping':'Sorted stripped original unit labels mapped to A..G; original labels omitted.',
              'row_order':'Original Excel order, row_id=1..1597. No resorting or random shuffling during export.',
              'incident_coding':{'Tidak pernah':0,'Pernah':1},
              'scoring':'Equal-weight arithmetic mean of stored clean item values; no additional reverse scoring.',
              'excluded_columns':'Timestamp, free-text responses, original site labels and demographics.',
              'dataset_access':'Analytical records provided privately for this reproduction, not a public data release.'}
    (output_dir/'data_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return analytical

def load_data(input_path,manifest_path=None):
    input_path=Path(input_path)
    if manifest_path is not None:
        m=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        if sha256_file(input_path)!=m['analysis_input_sha256']:
            raise ValueError('Analytical data checksum mismatch.')
    df=pd.read_csv(input_path)
    arrays=validate_analytical(df)
    return df,arrays

def create_splits(y,units,output_dir,seed=20261001):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    n=len(y);indices=np.arange(n)
    development,validation=train_test_split(indices,test_size=0.5,stratify=units,random_state=seed)
    # Preserve splitter order. Sorting would change the later inner-CV randomization.
    outer=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=seed).split(indices,y))
    assert len(set(development)&set(validation))==0 and len(development)==798 and len(validation)==799
    assert len(outer)==25
    splits={'seed':seed,'indexing':'zero-based arrays; row_id=index+1',
            'holdout_stratification':'unit only, as specified in the paper',
            'development':development.tolist(),'validation':validation.tolist(),
            'outer':[{'fold':i+1,'repeat':i//5+1,'train':tr.tolist(),'test':te.tolist()} for i,(tr,te) in enumerate(outer)]}
    (output_dir/'splits.json').write_text(json.dumps(splits,indent=2)+'\n',encoding='utf-8')
    partition=np.full(n,'validation',dtype=object);partition[development]='development'
    pd.DataFrame({'row_id':indices+1,'unit':units,'profile':y,'partition':partition}).to_csv(output_dir/'split_assignments.csv',index=False)
    memberships=[]
    for k,(_,test) in enumerate(outer):
        memberships.extend({'repeat':k//5+1,'fold':k%5+1,'row_id':int(i+1)} for i in test)
    pd.DataFrame(memberships).to_csv(output_dir/'outer_test_membership.csv',index=False)
    return development,validation,outer
