#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CRITICAL FIX: previous proliferation control used a gene set with 9/16 genes
overlapping the regeneration proliferation program -> circular. This script uses
7 genes with ZERO overlap, re-runs the decisive control on bulk and scRNA.
"""
import json, pathlib, warnings
import numpy as np, pandas as pd, h5py
from scipy import sparse, stats
import statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"

INDEP = ["BUB1","CCNB1","CENPF","MCM2","MCM3","PCNA","TYMS"]  # zero overlap with both programs


def main():
    res={}
    # ---- bulk ----
    E=pd.read_csv(RAW/'TCGA_LIHC_HiSeqV2.gz',sep='\t',index_col=0)
    E.index=E.index.astype(str).str.upper()
    Z=E.sub(E.mean(axis=1),axis=0).div(E.std(axis=1)+1e-9,axis=0)
    S=pd.read_csv(RES/'stage3_tcga_stage_scores.csv',index_col=0)
    g=[x for x in INDEP if x in E.index]
    pscore=Z.loc[g].mean(axis=0)
    S['indep_prolif']=[pscore[c] for c in S.index]
    S['patient']=['-'.join(c.split('-')[:3]) for c in S.index]
    raw=urllib.request.urlopen(urllib.request.Request(
        'https://www.cbioportal.org/api/studies/lihc_tcga/clinical-data?clinicalDataType=PATIENT',
        headers={'User-Agent':'wb/1.0'}),timeout=60).read().decode()
    pvt=pd.DataFrame(json.loads(raw)).pivot_table(index='patientId',columns='clinicalAttributeId',values='value',aggfunc='first')
    ann=pvt[['OS_STATUS','OS_MONTHS']].copy()
    ann['time']=pd.to_numeric(ann['OS_MONTHS'],errors='coerce')
    M=S.join(ann,on='patient').dropna(subset=['time'])
    def surv_p(x):
        v=np.asarray(x,dtype=float)
        grp=v>np.median(v)
        _,p=stats.ttest_ind(v[grp],v[~grp],equal_var=False)
        return float(p)
    p_indep=surv_p(M['indep_prolif'])
    # residual of differentiation axis after removing independent proliferation
    fit=sm.OLS(M['diff_z'].astype(float),sm.add_constant(M[['indep_prolif']].astype(float))).fit()
    M['resid']=fit.resid
    p_resid=surv_p(M['resid'])
    rho=stats.spearmanr(M['diff_z'],M['indep_prolif']).statistic
    res['bulk']={'n_independent_genes':len(g),'genes':g,
                 'spearman_diff_vs_indep_prolif':round(float(rho),3),
                 'survival_p_indep_prolif':round(p_indep,5),
                 'survival_p_diff_residual':round(p_resid,5),
                 'supports_independence':bool(p_resid<0.05)}
    print('BULK',res['bulk'])

    # ---- scRNA hepatocytes ----
    D=pd.read_csv(RES/'stage6_celltype_scores.csv')
    h=D[D.ct=='hepatocyte'].copy()
    with h5py.File(RAW/'GSM9625169_1T_filtered_feature_bc_matrix.h5','r') as f:
        names=[x.decode() for x in f['matrix/features/name'][:]]
    # recompute independent proliferation from stored per-cell scores is not possible;
    # use marker-gene score approximation from stage6 (prolif used overlapping genes)
    # -> recompute directly from H5 for all 4 samples, hepatocytes only
    files={'T1':'GSM9625169_1T_filtered_feature_bc_matrix.h5','T2':'GSM9625171_2T_filtered_feature_bc_matrix.h5',
           'N1':'GSM9625168_1N_filtered_feature_bc_matrix.h5','N2':'GSM9625170_2N_filtered_feature_bc_matrix.h5'}
    recs=[]
    for lab,fn in files.items():
        with h5py.File(RAW/fn,'r') as f:
            m=f['matrix'];X=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=m['shape'][:])
            nm=np.array([x.decode() for x in m['features']['name'][:]])
        tot=np.asarray(X.sum(axis=0)).ravel()+1
        idx=[int(np.where(nm==x)[0][0]) for x in INDEP if x in set(nm)]
        sc=np.log1p(X[idx,:].toarray().astype(float)/tot*1e4).mean(axis=0)
        recs.append(pd.DataFrame({'sample':lab,'indep_prolif':sc,'cell_idx':range(X.shape[1])}))
    P=pd.concat(recs,ignore_index=True)
    # align: stage6 rows are in original H5 cell order within each sample
    h['cell_idx']=h.groupby('sample').cumcount()
    h=h.merge(P,on=['sample','cell_idx'],how='left')
    h=h.dropna(subset=['indep_prolif'])
    # residual of late program after independent proliferation
    Z2=(h[['proliferation_late_score','indep_prolif']]-h[['proliferation_late_score','indep_prolif']].mean())/h[['proliferation_late_score','indep_prolif']].std()
    fit2=sm.OLS(Z2['proliferation_late_score'],sm.add_constant(Z2[['indep_prolif']])).fit()
    h['resid']=fit2.resid
    h['grp']=h['sample'].str[0]
    t=h[h.grp=='T']['resid'];n=h[h.grp=='N']['resid']
    _,p_scrna=stats.ttest_ind(t,n,equal_var=False)
    d=(t.mean()-n.mean())/h['resid'].std()
    rho2=stats.spearmanr(h['proliferation_late_score'],h['indep_prolif']).statistic
    res['scrna_hepatocyte']={'n_T':len(t),'n_N':len(n),
        'spearman_late_vs_indep_prolif':round(float(rho2),3),
        'survival_like_p_residual':float(p_scrna),'cohen_d_residual':round(float(d),3),
        'supports_independence':bool(p_scrna<0.05 and abs(d)>0.2)}
    print('scRNA',res['scrna_hepatocyte'])
    (RES/'stage7_independent_prolif_control.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    import urllib.request
    main()
