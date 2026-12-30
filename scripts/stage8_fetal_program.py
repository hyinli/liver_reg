#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 (lightweight): test H1 candidate (c) fetal-like/progenitor state,
using a literature-curated fetal marker set on GSE326201 scRNA (already local).
Key question: is the fetal program elevated in tumour hepatocytes, and does it
survive correction for proliferation? Uses strict positional arrays.
"""
import json,pathlib,warnings
import numpy as np,pandas as pd,h5py
from scipy import sparse,stats
import statsmodels.api as sm
warnings.filterwarnings('ignore')
ROOT=pathlib.Path(__file__).resolve().parents[1]
RAW,RES=ROOT/'data'/'raw',ROOT/'results'
FETAL=json.load(open(RES/'stage8_fetal_gene_set.json'))
FILES={'T1':'GSM9625169_1T_filtered_feature_bc_matrix.h5','T2':'GSM9625171_2T_filtered_feature_bc_matrix.h5',
       'N1':'GSM9625168_1N_filtered_feature_bc_matrix.h5','N2':'GSM9625170_2N_filtered_feature_bc_matrix.h5'}
INDEP=["BUB1","CCNB1","CENPF","MCM2","MCM3","PCNA","TYMS"]

def main():
    D=pd.read_csv(RES/'stage6_celltype_scores.csv')
    D=D[D.ct=='hepatocyte'].copy();D['cell_idx']=D.groupby('sample').cumcount()
    rows=[]
    for lab,fn in FILES.items():
        with h5py.File(RAW/fn,'r') as f:
            m=f['matrix'];X=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=m['shape'][:])
            nm=np.array([x.decode() for x in m['features']['name'][:]])
        tot=np.asarray(X.sum(axis=0)).ravel()+1
        def sc(gl):
            idx=[int(np.where(nm==g)[0][0]) for g in gl if g in set(nm)]
            return np.log1p(X[idx,:].toarray().astype(float)/tot*1e4).mean(axis=0)
        rows.append(pd.DataFrame({'sample':lab,'cell_idx':range(X.shape[1]),
                                  'fetal':sc(FETAL),'indep_prolif':sc(INDEP)}))
    P=pd.concat(rows,ignore_index=True)
    H=D.merge(P,on=['sample','cell_idx'],how='left').dropna(subset=['fetal','indep_prolif']).reset_index(drop=True)
    H['grp']=(H['sample'].str[0]=='T').astype(int)
    f=H['fetal'].values.astype(float);pr=H['indep_prolif'].values.astype(float);g=H['grp'].values
    def cmp(v):
        _,p=stats.ttest_ind(v[g==1],v[g==0],equal_var=False)
        return float(p),float(v[g==1].mean()-v[g==0].mean()),float((v[g==1].mean()-v[g==0].mean())/v.std())
    p_f,d_f,dz_f=cmp(f)
    fit=sm.OLS(f,sm.add_constant(pr)).fit();res=fit.resid
    p_r,d_r,dz_r=cmp(res)
    out={'literature':'PMID 32976798 (onco-fetal HCC), 38168935 (onco-fetal neighborhoods)',
         'gene_set':FETAL,'n_T':int(g.sum()),'n_N':int((g==0).sum()),
         'fetal_raw_p':p_f,'fetal_raw_delta':round(d_f,4),'fetal_raw_cohen_d':round(dz_f,3),
         'fetal_residual_p_after_indep_prolif':p_r,'fetal_residual_delta':round(d_r,4),
         'fetal_residual_cohen_d':round(dz_r,3),
         'rho_fetal_vs_prolif':round(float(stats.spearmanr(f,pr).statistic),3),
         'interpretation':'candidate(c) supported only if fetal residual p<0.05 AND |d|>0.2'}
    (RES/'stage8_fetal_program.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
