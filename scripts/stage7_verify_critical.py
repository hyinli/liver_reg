#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Critical verification: recompute the decisive proliferation-control with
fully positional arrays, three independent control gene sets, and print raw numbers.
This determines whether H1 rejection was an artefact of overlapping gene sets.
"""
import json, pathlib, urllib.request, warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT=pathlib.Path(__file__).resolve().parents[1]
RAW,RES=ROOT/'data'/'raw',ROOT/'results'

SETS={
 "overlap_16":["MKI67","PCNA","TOP2A","CCNB1","CCNB2","CCNA2","CDK1","CDC20","BIRC5","MCM2","MCM3","MCM5","CENPF","BUB1","RRM2","TYMS"],
 "independent_7":["BUB1","CCNB1","CENPF","MCM2","MCM3","PCNA","TYMS"],
 "independent_alt":["CDKN3","KIF11","KIF23","AURKA","PLK1","CENPA","UBE2C","HMMR","ASPM","DLGAP5"],
}

def main():
    E=pd.read_csv(RAW/'TCGA_LIHC_HiSeqV2.gz',sep='\t',index_col=0);E.index=E.index.astype(str).str.upper()
    Z=E.sub(E.mean(axis=1),axis=0).div(E.std(axis=1)+1e-9,axis=0)
    S=pd.read_csv(RES/'stage3_tcga_stage_scores.csv',index_col=0)
    S['patient']=['-'.join(c.split('-')[:3]) for c in S.index]
    raw=urllib.request.urlopen(urllib.request.Request(
      'https://www.cbioportal.org/api/studies/lihc_tcga/clinical-data?clinicalDataType=PATIENT',
      headers={'User-Agent':'wb/1.0'}),timeout=60).read().decode()
    pvt=pd.DataFrame(json.loads(raw)).pivot_table(index='patientId',columns='clinicalAttributeId',values='value',aggfunc='first')
    ann=pvt[['OS_MONTHS']].copy();ann['time']=pd.to_numeric(ann['OS_MONTHS'],errors='coerce')
    S['sample_id']=S.index
    M=S.join(ann,on='patient').dropna(subset=['time']).reset_index(drop=True)
    y=M['diff_z'].values.astype(float); t=M['time'].values.astype(float)
    def pval(v):
        hi=v>np.median(v);_,p=stats.ttest_ind(t[hi],t[~hi],equal_var=False);return float(p)
    out={'n':len(M),'p_diff_raw':pval(y),'sets':{}}
    print('N',len(M),'p_diff_raw',out['p_diff_raw'])
    for name,gl in SETS.items():
        g=[x for x in gl if x in E.index]
        ps=Z.loc[g].mean(axis=0).reindex(M['sample_id']).values.astype(float)
        rho=stats.spearmanr(y,ps).statistic
        fit=sm.OLS(y,sm.add_constant(ps)).fit();res=fit.resid
        out['sets'][name]={'n_genes':len(g),'genes':g,
          'rho':round(float(rho),3),'p_prolif':pval(ps),'p_residual':pval(res),
          'r2':round(float(fit.rsquared),3)}
        print(name,out['sets'][name])
    (RES/'stage7_critical_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
