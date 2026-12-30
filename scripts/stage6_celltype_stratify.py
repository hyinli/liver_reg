#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1: stratify GSE326201 scRNA by cell type, re-project regeneration programs,
and re-run proliferation-matched control. Tests whether the tumour>adjacent
signal comes from malignant hepatocytes or from non-parenchymal cells.
Marker-based coarse annotation (no clustering dependency). Deterministic.
"""
import json, pathlib, warnings
import numpy as np, pandas as pd, h5py
from scipy import sparse, stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
FILES = {"T1":"GSM9625169_1T_filtered_feature_bc_matrix.h5","T2":"GSM9625171_2T_filtered_feature_bc_matrix.h5",
         "N1":"GSM9625168_1N_filtered_feature_bc_matrix.h5","N2":"GSM9625170_2N_filtered_feature_bc_matrix.h5"}
# canonical markers (human)
MARK = {
 "hepatocyte":["ALB","APOA1","APOA2","APOB","TTR","FGA","FGB","HP","SERPINA1","CYP2E1","ASGR1"],
 "myeloid":["PTPRC","LYZ","CD68","CD163","FCGR3A","CSF1R","AIF1","TYROBP"],
 "Tcell":["PTPRC","CD3D","CD3E","CD2","IL7R","CD8A","CD4"],
 "Bcell":["PTPRC","CD79A","MS4A1","CD19","IGHM"],
 "endothelial":["PECAM1","VWF","CDH5","KDR","FLT1","EMCN"],
 "fibroblast":["COL1A1","COL1A2","ACTA2","PDGFRB","DCN","LUM","THY1"],
}


def load(path):
    with h5py.File(path,'r') as f:
        m=f['matrix']
        X=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=m['shape'][:])
        names=np.array([x.decode() for x in m['features']['name'][:]])
    return X,names


def main():
    rows=[]
    for lab,fn in FILES.items():
        X,names=load(RAW/fn)
        tot=np.asarray(X.sum(axis=0)).ravel()+1
        Xl=np.log1p(X.toarray().astype(float)/tot*1e4)
        # marker scores (mean log expr per cell)
        scores={}
        for ct,gl in MARK.items():
            idx=[int(np.where(names==g)[0][0]) for g in gl if g in set(names)]
            scores[ct]=Xl[idx,:].mean(axis=0)
        S=pd.DataFrame(scores)
        ct=S.idxmax(axis=1).values
        # confidence: max score must exceed 0.15 and separation from 2nd
        srt=np.sort(S.values,axis=1)
        conf=(srt[:,-1]>0.15)&((srt[:,-1]-srt[:,-2])>0.05)
        ct=np.where(conf,ct,'unassigned')
        # regeneration programs (from stage2, human orthologs via static list - reuse saved TCGA gene sets indirectly)
        # load programme gene names saved in stage3 summary is not available; reconstruct from program csv via simple upper-case mapping
        progs={}
        for s in ['priming','proliferation_late']:
            p=pd.read_csv(RES/f"stage2_v2_program_{s}.csv",index_col=0)
            gl=[g.upper() for g in p.index]
            progs[s]=[g for g in gl if g in set(names)]
        for s,gl in progs.items():
            idx=[int(np.where(names==g)[0][0]) for g in gl]
            S[f"{s}_score"]=Xl[idx,:].mean(axis=0)-Xl.mean()
        prolif=[g for g in ["MKI67","PCNA","TOP2A","CCNB1","CCNA2","CDK1","BIRC5","RRM2","TYMS"] if g in set(names)]
        S['prolif']=Xl[[int(np.where(names==g)[0][0]) for g in prolif],:].mean(axis=0)-Xl.mean()
        S['ct']=ct;S['sample']=lab
        rows.append(S)
        print(lab,'cells',X.shape[1],dict(pd.Series(ct).value_counts()))
        del X,Xl
    D=pd.concat(rows,ignore_index=True)
    D.to_csv(RES/'stage6_celltype_scores.csv',index=False,encoding='utf-8')
    D['grp']=D['sample'].str[0]
    # re-run tumour vs adjacent within hepatocytes only
    out=[]
    for ct in ['hepatocyte','myeloid','Tcell','fibroblast','endothelial','unassigned']:
        sub=D[D.ct==ct]
        if len(sub)<50:continue
        t=sub[sub.grp=='T'];n=sub[sub.grp=='N']
        rec={'celltype':ct,'n_tumour':len(t),'n_adjacent':len(n)}
        for m in ['proliferation_late_score','priming_score']:
            if len(t)>5 and len(n)>5:
                _,p=stats.ttest_ind(t[m],n[m],equal_var=False)
                rec[f'{m}_p']=float(p);rec[f'{m}_delta']=float(t[m].mean()-n[m].mean())
        out.append(rec)
    O=pd.DataFrame(out)
    O.to_csv(RES/'stage6_celltype_projection.csv',index=False,encoding='utf-8')
    print('\n',O.to_string(index=False))
    # proliferation-matched within hepatocytes
    h=D[D.ct=='hepatocyte'].copy()
    import statsmodels.api as sm
    Z=(h[['proliferation_late_score','prolif']]-h[['proliferation_late_score','prolif']].mean())/h[['proliferation_late_score','prolif']].std()
    fit=sm.OLS(Z['proliferation_late_score'],sm.add_constant(Z[['prolif']])).fit()
    h['resid']=fit.resid
    t= h[h.grp=='T']['resid'];n=h[h.grp=='N']['resid']
    _,p=stats.ttest_ind(t,n,equal_var=False)
    summary={'residual_after_prolif_p':float(p),'residual_delta':float(t.mean()-n.mean()),
             'n_hepato_T':len(t),'n_hepato_N':len(n),
             'interpretation':'p>=0.05 => signal within hepatocytes is fully explained by proliferation'}
    (RES/'stage6_celltype_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n',json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
