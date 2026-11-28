#!/usr/bin/env python3
"""Reproducible M3 grouped validation, model comparison, calibration and 04 ranking."""
from __future__ import annotations
import hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import joblib
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/apmcm_m3_mplconfig')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/apmcm_m3_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'raw'
OUT = ROOT / 'modeling' / 'results' / 'surrogate'
TABLES = OUT / 'tables'
FIGURES = OUT / 'figures'
FILES = {'train':'02_castelli_train.csv','val':'03_castelli_val.csv','test':'04_castelli_test_holdout.csv'}
X_ORDER = ['O3','NO2','FO2','N2O','N3','O2S','FNO']
ALPHAS = [0.1, 1.0, 10.0, 100.0]
N_SPLITS = 5
REPEAT_SEEDS = [2026, 2027, 2028]
COVERAGE = 0.90
# Atomic number, IUPAC group (1-18), period. The data use only these 52 elements.
PERIODIC = {
 'Li':(3,1,2),'Be':(4,2,2),'B':(5,13,2),'Na':(11,1,3),'Mg':(12,2,3),'Al':(13,13,3),'Si':(14,14,3),
 'K':(19,1,4),'Ca':(20,2,4),'Sc':(21,3,4),'Ti':(22,4,4),'V':(23,5,4),'Cr':(24,6,4),'Mn':(25,7,4),
 'Fe':(26,8,4),'Co':(27,9,4),'Ni':(28,10,4),'Cu':(29,11,4),'Zn':(30,12,4),'Ga':(31,13,4),'Ge':(32,14,4),
 'As':(33,15,4),'Rb':(37,1,5),'Sr':(38,2,5),'Y':(39,3,5),'Zr':(40,4,5),'Nb':(41,5,5),'Mo':(42,6,5),
 'Ru':(44,8,5),'Rh':(45,9,5),'Pd':(46,10,5),'Ag':(47,11,5),'Cd':(48,12,5),'In':(49,13,5),'Sn':(50,14,5),
 'Sb':(51,15,5),'Te':(52,16,5),'Cs':(55,1,6),'Ba':(56,2,6),'La':(57,3,6),'Hf':(72,4,6),'Ta':(73,5,6),
 'W':(74,6,6),'Re':(75,7,6),'Os':(76,8,6),'Ir':(77,9,6),'Pt':(78,10,6),'Au':(79,11,6),'Hg':(80,12,6),
 'Tl':(81,13,6),'Pb':(82,14,6),'Bi':(83,15,6)
}
PHYS_TARGETS = ['e_form','gap','vbm','cbm']


def read_csv(name):
    return pd.read_csv(DATA / name, dtype={'id':str, 'A':str, 'B':str, 'X':str, 'formula':str})


def verify_hashes():
    expected = json.loads((DATA/'sha256_public.json').read_text(encoding='utf-8'))
    checks=[]
    for name in FILES.values():
        actual=hashlib.sha256((DATA/name).read_bytes()).hexdigest()
        checks.append({'file':name,'expected_sha256':expected[name],'actual_sha256':actual,'pass':actual==expected[name]})
    if not all(x['pass'] for x in checks):
        raise RuntimeError('Public data hash mismatch')
    return checks


def factor_matrix(df, mode, elements):
    amap={v:i for i,v in enumerate(elements)}; xmap={v:i for i,v in enumerate(X_ORDER)}
    a=df['A'].map(amap).to_numpy(np.int32); b=df['B'].map(amap).to_numpy(np.int32); x=df['X'].map(xmap).to_numpy(np.int32)
    if mode=='main':
        idx=np.column_stack((a,52+b,104+x)); width=111
    elif mode=='transfer':
        idx=np.column_stack((a,52+b,104+x,111+a*7+x,475+b*7+x)); width=839
    elif mode=='full':
        idx=np.column_stack((a,52+b,104+x,111+a*52+b,2815+a*7+x,3179+b*7+x)); width=3543
    else: raise ValueError(mode)
    n,k=idx.shape
    return csr_matrix((np.ones(n*k,dtype=np.float32),idx.ravel(),np.arange(0,n*k+1,k,dtype=np.int64)),shape=(n,width))


def descriptor_frame(df):
    vals={}
    block_names=['s','d','p']
    for side,col in [('A','A'),('B','B')]:
        z=[]; grp=[]; period=[]; blocks=[]
        for el in df[col].astype(str):
            if el not in PERIODIC: raise KeyError(f'Missing periodic descriptor for {el}')
            zi,gi,pi=PERIODIC[el]; z.append(zi); grp.append(gi); period.append(pi)
            blocks.append('s' if gi<=2 else ('d' if gi<=12 else 'p'))
        vals[f'{side}_atomic_number']=z; vals[f'{side}_group']=grp; vals[f'{side}_period']=period
        for block in block_names: vals[f'{side}_block_{block}']=[int(x==block) for x in blocks]
    for x in X_ORDER: vals[f'X_{x}']=(df['X'].astype(str)==x).astype(int).to_list()
    vals['a_eq_b']=(df['A'].astype(str)==df['B'].astype(str)).astype(int).to_list()
    return pd.DataFrame(vals)


def build_configs():
    configs=[]
    for family in ['main','transfer','full','descriptor']:
        for target in ['raw','log1p']:
            for alpha in ALPHAS:
                cid=f'{family}__{target}__a{alpha:g}'
                configs.append({'config_id':cid,'family':family,'target':target,'alpha':alpha})
    for alpha in ALPHAS:
        configs.append({'config_id':f'physical_transfer__derivedV__a{alpha:g}','family':'physical_transfer','target':'derivedV','alpha':alpha})
    return configs


def new_model(cfg):
    alpha=float(cfg['alpha'])
    ridge=Ridge(alpha=alpha,solver='lsqr',tol=1e-5,max_iter=2000)
    if cfg['family']=='descriptor':
        return Pipeline([('scale_raw',StandardScaler()),('poly2',PolynomialFeatures(degree=2,include_bias=False)),
                         ('scale_poly',StandardScaler()),('ridge',ridge)])
    return ridge


def config_X(cfg, mats, desc):
    if cfg['family']=='descriptor': return desc['descriptor'] if isinstance(desc,dict) else desc
    return mats['transfer' if cfg['family']=='physical_transfer' else cfg['family']]


def fit_cfg(cfg, x, rows):
    model=new_model(cfg)
    if cfg['family']=='physical_transfer':
        y=rows[PHYS_TARGETS].to_numpy(dtype=float)
    else:
        y=rows['V'].to_numpy(dtype=float)
        if cfg['target']=='log1p': y=np.log1p(y)
    model.fit(x,y)
    return model


def physics_to_v(p):
    p=np.asarray(p,dtype=float)
    ef,gap,vbm,cbm=p[:,0],np.maximum(p[:,1],0),p[:,2],p[:,3]
    return ((np.maximum(ef-0.21,0)/0.5)**2 + (np.maximum(1.4-gap,0)/0.5)**2 +
            (np.maximum(gap-3.1,0)/0.5)**2 + (np.maximum(5.73-vbm,0)/0.5)**2 +
            (np.maximum(cbm-4.50,0)/0.5)**2)


def predict_v(cfg, model, x, rows):
    raw=model.predict(x)
    if cfg['family']=='physical_transfer': return physics_to_v(raw)
    raw=np.asarray(raw,dtype=float).reshape(-1)
    return np.maximum(np.expm1(np.clip(raw,0,30)),0) if cfg['target']=='log1p' else np.maximum(raw,0)


def metrics(y, pred):
    y=np.asarray(y,dtype=float); pred=np.asarray(pred,dtype=float)
    order=np.argsort(pred,kind='mergesort'); k10=min(10,len(y)); k50=min(50,len(y))
    rho=float(spearmanr(y,pred).statistic) if len(y)>1 else float('nan')
    err=pred-y
    return {'mae_V':float(np.mean(np.abs(err))),'rmse_V':float(np.sqrt(np.mean(err**2))),
            'r2_V':float(1-np.sum(err**2)/np.sum((y-np.mean(y))**2)) if np.sum((y-np.mean(y))**2)>0 else float('nan'),
            'spearman':rho,'top10_mean_true_V':float(np.mean(y[order[:k10]])),
            'top50_mean_true_V':float(np.mean(y[order[:k50]])),
            'predicted_best_true_V':float(y[order[0]]),'top10_count_true_V_lt1':int(np.sum(y[order[:k10]]<1)),
            'best_regret_V':float(y[order[0]]-np.min(y))}


def group_splits(df):
    groups=(df['A'].astype(str)+'|'+df['B'].astype(str)).to_numpy()
    unique=np.unique(groups)
    for rep,seed in enumerate(REPEAT_SEEDS,1):
        shuffled=unique.copy(); np.random.default_rng(seed).shuffle(shuffled)
        fold={g:i%N_SPLITS for i,g in enumerate(shuffled)}
        f=np.fromiter((fold[g] for g in groups),dtype=np.int8,count=len(groups))
        for k in range(N_SPLITS):
            test=np.flatnonzero(f==k); train=np.flatnonzero(f!=k)
            yield rep,k+1,train,test,len(np.unique(groups[test]))


def factor_feature_names(mode,elements):
    names=[f'A_{e}' for e in elements]+[f'B_{e}' for e in elements]+[f'X_{x}' for x in X_ORDER]
    if mode=='transfer': names += [f'A_{a}_X_{x}' for a in elements for x in X_ORDER]+[f'B_{b}_X_{x}' for b in elements for x in X_ORDER]
    if mode=='full': names += [f'A_{a}_B_{b}' for a in elements for b in elements]+[f'A_{a}_X_{x}' for a in elements for x in X_ORDER]+[f'B_{b}_X_{x}' for b in elements for x in X_ORDER]
    return names


def save_model_coefficients(path,cfg,model,elements):
    payload={'selected_config':cfg,'feature_policy':'input features use composition only: A, B, X; no id/formula or physical-property inputs'}
    if cfg['family']=='descriptor':
        raw_names=list(descriptor_frame(pd.DataFrame({'A':elements[:1],'B':elements[:1],'X':[X_ORDER[0]]})).columns)
        names=model.named_steps['poly2'].get_feature_names_out(raw_names).tolist()
        ridge=model.named_steps['ridge']; payload.update({'feature_names':names,'coefficients':np.asarray(ridge.coef_).reshape(-1).tolist(),'intercept':np.asarray(ridge.intercept_).reshape(-1).tolist(),'input_feature_names':raw_names,
            'raw_scaler_mean':model.named_steps['scale_raw'].mean_.tolist(),'raw_scaler_scale':model.named_steps['scale_raw'].scale_.tolist(),'polynomial_scaler_mean':model.named_steps['scale_poly'].mean_.tolist(),'polynomial_scaler_scale':model.named_steps['scale_poly'].scale_.tolist()})
    elif cfg['family']=='physical_transfer':
        names=factor_feature_names('transfer',elements); payload.update({'target_names':PHYS_TARGETS,'feature_names':names,'coefficients':np.asarray(model.coef_).tolist(),'intercepts':np.asarray(model.intercept_).tolist(),'V_reconstruction':'exact task penalty formula applied to predicted e_form, gap, vbm, cbm'})
    else:
        names=factor_feature_names(cfg['family'],elements); payload.update({'feature_names':names,'coefficients':np.asarray(model.coef_).reshape(-1).tolist(),'intercept':float(np.asarray(model.intercept_).reshape(-1)[0])})
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    started=time.time(); TABLES.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    hash_checks=verify_hashes()
    frames={k:read_csv(v) for k,v in FILES.items()}
    train,val,test=frames['train'],frames['val'],frames['test']
    if len(train)!=11256 or len(val)!=3969 or len(test)!=3703: raise RuntimeError('Unexpected split row count')
    if 'V' in test.columns or any(c in test.columns for c in PHYS_TARGETS): raise RuntimeError('Holdout unexpectedly contains labels/physics')
    elements=sorted(set(train['A'])|set(train['B'])|set(val['A'])|set(val['B']))
    if len(elements)!=52 or any(e not in PERIODIC for e in elements): raise RuntimeError('Element descriptor coverage check failed')
    train=train.reset_index(drop=True); val=val.reset_index(drop=True); test=test.reset_index(drop=True)
    mats={m:factor_matrix(train,m,elements) for m in ['main','transfer','full']}
    # Build held-out feature matrices with the same fixed feature ordering.
    mats_val={m:factor_matrix(val,m,elements) for m in ['main','transfer','full']}
    mats_test={m:factor_matrix(test,m,elements) for m in ['main','transfer','full']}
    desc_train=descriptor_frame(train).to_numpy(float); desc_val=descriptor_frame(val).to_numpy(float)
    desc_test=descriptor_frame(test).to_numpy(float)
    desc={'descriptor':desc_train}
    cfgs=build_configs(); cfg_by={x['config_id']:x for x in cfgs}
    splits=list(group_splits(train)); cv_rows=[]
    n_total=len(cfgs)*len(splits); done=0
    for cfg in cfgs:
        x=config_X(cfg,mats,desc)
        for rep,fold,tr,te,ng in splits:
            model=fit_cfg(cfg,x[tr],train.iloc[tr])
            pred=predict_v(cfg,model,x[te],train.iloc[te])
            row={'config_id':cfg['config_id'],'family':cfg['family'],'target':cfg['target'],'alpha':cfg['alpha'],
                 'repeat':rep,'fold':fold,'n_test':len(te),'n_test_AB_groups':ng,**metrics(train['V'].to_numpy(float)[te],pred)}
            cv_rows.append(row); done+=1
        print(f'CV_CONFIG {done}/{n_total}: {cfg["config_id"]}',flush=True)
    cv=pd.DataFrame(cv_rows)
    cv.to_csv(TABLES/'M3_02_重复分组CV_逐折.csv',index=False,encoding='utf-8-sig')
    metrics_cols=['mae_V','rmse_V','r2_V','spearman','top10_mean_true_V','top50_mean_true_V','predicted_best_true_V','top10_count_true_V_lt1','best_regret_V']
    agg={}
    for col in metrics_cols:
        agg[col+'_mean']=(col,'mean'); agg[col+'_std']=(col,'std')
    summary=cv.groupby('config_id').agg(family=('family','first'),target=('target','first'),alpha=('alpha','first'),**agg).reset_index()
    sort_cols=['top10_mean_true_V_mean','top50_mean_true_V_mean','spearman_mean','mae_V_mean']
    summary=summary.sort_values(sort_cols,ascending=[True,True,False,True]).reset_index(drop=True)
    summary.to_csv(TABLES/'M3_02_重复分组CV_模型汇总.csv',index=False,encoding='utf-8-sig')
    selected_id=str(summary.iloc[0]['config_id']); cfg=cfg_by[selected_id]
    print('SELECTED_CONFIG='+selected_id,flush=True)
    # Fit selected model on 02, evaluate on 03, and calibrate simultaneous-by-(A,B) residuals.
    xtrain=config_X(cfg,mats,{'descriptor':desc_train})
    xval=desc_val if cfg['family']=='descriptor' else mats_val['transfer' if cfg['family']=='physical_transfer' else cfg['family']]
    model02=fit_cfg(cfg,xtrain,train)
    val_pred=predict_v(cfg,model02,xval,val)
    val_records=[]
    for xname,mask in [('ALL',np.ones(len(val),dtype=bool))]+[(x,(val['X'].to_numpy()==x)) for x in X_ORDER]:
        if np.any(mask): val_records.append({'subset':xname,'n':int(mask.sum()),**metrics(val.loc[mask,'V'].to_numpy(float),val_pred[mask])})
    pd.DataFrame(val_records).to_csv(TABLES/'M3_03_模型验证指标.csv',index=False,encoding='utf-8-sig')
    val_out=val[['id','formula','A','B','X','a_eq_b','V']].copy(); val_out['V_hat']=val_pred; val_out['residual_V_hat_minus_true']=val_pred-val['V'].to_numpy(float)
    val_out.to_csv(TABLES/'M3_03_验证集预测与残差.csv',index=False,encoding='utf-8-sig')
    group_col=val['A'].astype(str)+'|'+val['B'].astype(str)
    group_scores=pd.DataFrame({'AB_group':group_col,'abs_error':np.abs(val_pred-val['V'].to_numpy(float))}).groupby('AB_group',as_index=False)['abs_error'].max().sort_values('abs_error').reset_index(drop=True)
    rank=int(math.ceil((len(group_scores)+1)*COVERAGE)); q90=float(group_scores.iloc[min(rank-1,len(group_scores)-1)]['abs_error'])
    group_scores.to_csv(TABLES/'M3_03_按AB组最大绝对残差.csv',index=False,encoding='utf-8-sig')
    # Keep 03 disjoint from the fitted predictor so its grouped residuals can calibrate the interval.
    final_model=model02
    xtest=desc_test if cfg['family']=='descriptor' else mats_test['transfer' if cfg['family']=='physical_transfer' else cfg['family']]
    pred04=predict_v(cfg,final_model,xtest,test)
    pred_df=test[['id','formula','A','B','X','a_eq_b']].copy(); pred_df['V_hat']=pred04
    pred_df['V_lower_90']=np.maximum(0,pred04-q90); pred_df['V_upper_90']=pred04+q90
    pred_df['uncertainty_method']='nominal 90% grouped split-conformal; 03 max absolute residual by (A,B)'
    pred_df['model_config']=selected_id
    pred_df=pred_df.sort_values(['V_hat','id']).reset_index(drop=True); pred_df.insert(0,'rank',np.arange(1,len(pred_df)+1))
    pred_df.to_csv(TABLES/'M3_04_最终预测_3703行.csv',index=False,encoding='utf-8-sig')
    pred_df.head(50).to_csv(TABLES/'M3_04_Top50候选.csv',index=False,encoding='utf-8-sig')
    # Save reproducibility artifacts and coefficients.
    joblib.dump({'model':final_model,'config':cfg,'elements':elements,'X_order':X_ORDER,'periodic_descriptors':PERIODIC,'conformal_q90':q90},OUT/'M3_最终模型.joblib')
    save_model_coefficients(OUT/'M3_最终模型系数与特征.json',cfg,final_model,elements)
    cvbest=summary.iloc[0].to_dict(); valall=next(x for x in val_records if x['subset']=='ALL')
    val_group_fraction=float((group_scores['abs_error']<=q90).mean())
    meta={'selected_config':cfg,'cv_primary_rule':'lowest mean top-10 true V, then lowest top-50 mean true V, then highest Spearman, then lowest MAE; repeated grouped CV uses 02 only',
          'cv_repeats':len(REPEAT_SEEDS),'cv_folds_per_repeat':N_SPLITS,'cv_AB_groups':int(train.assign(_g=train['A'].astype(str)+'|'+train['B'].astype(str))['_g'].nunique()),
          'cv_selected_summary':cvbest,'validation_03_overall':valall,'calibration':{'method':'grouped split conformal with maximum absolute residual among seven X rows per (A,B) group','calibration_split':'03; model fit on 02','coverage_level':COVERAGE,'n_AB_groups':len(group_scores),'order_statistic_rank_1based':rank,'q90_V':q90,'fraction_calibration_groups_below_q90':val_group_fraction},
          'final_fit_rows':len(train),'holdout_rows':len(test),'holdout_label_status':'unlabeled; no true V or physical-property fields were read',
          'conformal_caveat':'The earlier provisional baseline had used 03 for model selection; current selection is based on 02-only grouped CV, but report the intervals as nominal rather than a pristine blind guarantee.',
          'important_limitation':'All 19 V=0 examples are in 04. Since no V=0 rows occur in 02/03, the model and residual intervals cannot be empirically validated for rare true-zero discovery.',
          'data_hash_checks':hash_checks,'input_features':'A, B, X only (descriptor family additionally uses deterministic atomic number/group/period/block and a_eq_b derived from A/B); never uses id, formula, or physical-property labels as predictors.'}
    (OUT/'M3_模型选择与不确定度口径.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    # Strict output matching and completeness checks.
    original=test[['id','formula','A','B','X','a_eq_b']].sort_values('id').reset_index(drop=True)
    exported=pred_df[['id','formula','A','B','X','a_eq_b']].sort_values('id').reset_index(drop=True)
    match=original.equals(exported)
    check_rows=[
      {'check':'data SHA256 02/03/04 match public manifest','pass':all(x['pass'] for x in hash_checks),'detail':'all three source hashes verified'},
      {'check':'04 output has exactly 3703 rows','pass':len(pred_df)==3703,'detail':str(len(pred_df))},
      {'check':'04 id is unique and set matches source','pass':pred_df['id'].is_unique and set(pred_df.id)==set(test.id),'detail':f'unique={pred_df.id.nunique()}; source={test.id.nunique()}'},
      {'check':'formula/composition fields match source exactly','pass':match,'detail':'id, formula, A, B, X, a_eq_b compared after id sort'},
      {'check':'no missing or infinite prediction values','pass':np.isfinite(pred_df[['V_hat','V_lower_90','V_upper_90']].to_numpy()).all(),'detail':'V_hat and interval columns'},
      {'check':'prediction and interval bounds are nonnegative and ordered','pass':bool((pred_df.V_lower_90>=0).all() and (pred_df.V_lower_90<=pred_df.V_hat).all() and (pred_df.V_hat<=pred_df.V_upper_90).all()),'detail':f'group conformal half-width q90={q90:.6f}'},
      {'check':'predictions ranked ascending with rank 1..3703','pass':bool(np.array_equal(pred_df['rank'].to_numpy(),np.arange(1,3704)) and pred_df.V_hat.is_monotonic_increasing),'detail':'ascending predicted V'},
      {'check':'Top-50 file has 50 unique rows from 04','pass':len(pred_df.head(50))==50 and pred_df.head(50).id.is_unique,'detail':'rank 1 to 50'},
      {'check':'holdout predictors contain no target/physics fields','pass':not any(c in test.columns for c in ['V']+PHYS_TARGETS),'detail':'04 source has only id/formula/A/B/X/a_eq_b'},
      {'check':'official contest prediction template available','pass':False,'detail':'No separate 04 prediction upload template was present; current CSV is an internally validated research output.'}
    ]
    pd.DataFrame(check_rows).to_csv(TABLES/'M3_04_输出校验.csv',index=False,encoding='utf-8-sig')
    # Figures.
    family_names={'main':'One-hot main','transfer':'Transferable pairwise','full':'Full pairwise','descriptor':'Periodic descriptors','physical_transfer':'Multi-output physics'}
    best_family=[]
    for fam,g in summary.groupby('family',sort=False): best_family.append(g.sort_values(sort_cols,ascending=[True,True,False,True]).iloc[0])
    bf=pd.DataFrame(best_family).reset_index(drop=True)
    fig,axs=plt.subplots(1,2,figsize=(13,5.2))
    labels=[family_names[x] for x in bf.family]
    axs[0].bar(np.arange(len(bf)),bf.top10_mean_true_V_mean,yerr=bf.top10_mean_true_V_std.fillna(0),capsize=4,color='#3b7895')
    axs[0].set_xticks(np.arange(len(bf)),labels,rotation=22,ha='right'); axs[0].set_ylabel('Mean true V among predicted top 10 (lower is better)'); axs[0].set_title('Repeated grouped CV: top-10 quality')
    axs[1].bar(np.arange(len(bf)),bf.spearman_mean,yerr=bf.spearman_std.fillna(0),capsize=4,color='#d8953e')
    axs[1].set_xticks(np.arange(len(bf)),labels,rotation=22,ha='right'); axs[1].set_ylabel('Spearman correlation (higher is better)'); axs[1].set_title('Repeated grouped CV: ranking correlation')
    fig.suptitle('Best configuration within each model family (15 grouped folds)'); fig.tight_layout(); fig.savefig(FIGURES/'M3_重复分组CV模型比较.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6)); hb=ax.hexbin(val_pred,val['V'].to_numpy(float),gridsize=48,mincnt=1,cmap='viridis')
    lim=max(float(np.max(val['V'])),float(np.max(val_pred))); ax.plot([0,lim],[0,lim],color='#b64040',lw=1.5,ls='--'); ax.set_xlim(0,lim); ax.set_ylim(0,lim)
    ax.set_xlabel('Predicted V'); ax.set_ylabel('Observed V in 03'); ax.set_title(f'03 grouped validation | Spearman={valall["spearman"]:.3f}'); fig.colorbar(hb,ax=ax,label='Records'); fig.tight_layout(); fig.savefig(FIGURES/'M3_03预测值与真实值.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    top=pred_df.head(20).sort_values('V_hat',ascending=False); fig,ax=plt.subplots(figsize=(9,7)); yy=np.arange(len(top))
    asym_xerr=np.vstack([top.V_hat-top.V_lower_90,top.V_upper_90-top.V_hat])
    ax.errorbar(top.V_hat,yy,xerr=asym_xerr,fmt='o',color='#3b7895',ecolor='#9ab8c4',capsize=2)
    ax.set_yticks(yy,top.formula); ax.set_xlabel('Predicted V with 90% grouped interval'); ax.set_title('Top 20 of the 04 holdout ranking (true labels unavailable)'); ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(FIGURES/'M3_04预测区间_Top20.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    # Human-readable report.
    lines=['# M3：代理模型、04 预测与不确定度','',
      '## 完成内容','',
      '- 3.1：用 Ridge 全 X 基线作参照；候选模型通过 02 内部按 (A,B) 分组验证选择。03 单独报告，但前序临时基线曾用 03 选模，因此本次 03 不是完全未接触过的盲验证集。',
      '- 3.2：在 02 的 1,608 个 (A,B) 组上做 5 折、3 次重复分组交叉验证，避免同一 (A,B) 的不同 X 同时落入训练和验证。',
      '- 3.3：比较主效应 one-hot Ridge、可迁移 A×X/B×X Ridge、全 pairwise Ridge、周期表数值描述符二次 Ridge、以及预测 e_form/gap/VBM/CBM 后按题目公式重建 V 的多输出模型。所有模型都不把 id、formula 或物理量标签当输入。',
      '- 3.4：以 03 的 (A,B) 组最大绝对残差作名义 90% group-conformal 区间校准；最终预测模型只用 02 拟合，保持校准组与拟合组分离。',
      '- 3.5：已输出 04 全部 3,703 行预测及 Top-50。',
      '- 3.6：内部格式检查完成；没有赛方单独的预测上传模板，因此当前 CSV 是内部研究输出，不声称已满足未知的正式上传格式。','',
      '## 选定模型','',
      f'- 配置：`{selected_id}`。',
      f'- CV 主选择规则：先比较 15 个 grouped folds 的 Top-10 平均真实 V（越低越好），再比较 Top-50 平均真实 V、Spearman、MAE。',
      f'- CV 平均：Spearman {float(cvbest["spearman_mean"]):.4f} ± {float(cvbest["spearman_std"]):.4f}；MAE {float(cvbest["mae_V_mean"]):.4f} ± {float(cvbest["mae_V_std"]):.4f}；Top-10 平均真实 V {float(cvbest["top10_mean_true_V_mean"]):.4f} ± {float(cvbest["top10_mean_true_V_std"]):.4f}。',
      f'- 03 的 3,969 行复核：Spearman {valall["spearman"]:.4f}，MAE {valall["mae_V"]:.4f}，RMSE {valall["rmse_V"]:.4f}。',
      f'- 名义 90% group-conformal 区间半宽：±{q90:.4f} V；按 567 个校准 AB 组的组最大残差计算。最终模型仅拟合 02，03 用于复核和校准。',
      '- 由于前序临时基线曾使用 03 选模，且 04 含有训练/校准中从未出现的 V=0 正例，本区间应视为名义经验区间，不宣称对零 V 极端尾部具有 90% 覆盖。','',
      '## 必须保留的限制','',
      '- 02、03 中 V=0 样本数均为 0；README 说明全部 19 个零 V 正例位于 04。模型无法从训练数据学习零 V 类的判别规律，Top-50 只是代理模型排序。',
      '- 04 不含任何 V 或物理量真值，无法计算最终 holdout MAE、真实命中率或验证区间覆盖率。',
      '- 03 在既有临时基线开发中曾被用于选模。本轮候选选择使用 02 内的重复 Group CV；03 作为复核/校准集，不称为全新盲测。',
      '- 90% 区间按 AB 组最大残差校准，但因既有模型开发曾接触 03，且零 V 正例只在 04，不声称有严格的盲测覆盖保证。','',
      '## 主要文件','',
      '- `tables/M3_02_重复分组CV_逐折.csv`：所有模型每折结果。',
      '- `tables/M3_02_重复分组CV_模型汇总.csv`：跨 15 折模型均值与标准差。',
      '- `tables/M3_03_模型验证指标.csv` 与 `tables/M3_03_验证集预测与残差.csv`：03 复核。',
      '- `tables/M3_04_最终预测_3703行.csv`：按 V_hat 升序排列，附 90% 区间。',
      '- `tables/M3_04_Top50候选.csv`：预测排序前 50。',
      '- `tables/M3_04_输出校验.csv`：数据哈希、行数、主键、字段匹配、缺失值和排序校验。',
      '- `M3_最终模型.joblib`、`M3_最终模型系数与特征.json`：模型和特征系数。',
      '- `scripts/M3_modeling.py`：完整复现脚本。','']
    (OUT/'M3_模型评估与04预测说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'OUTPUT={OUT}',flush=True); print(f'SELECTED={selected_id}',flush=True)
    print(f'CV_SPEARMAN={cvbest["spearman_mean"]:.6f} CV_TOP10={cvbest["top10_mean_true_V_mean"]:.6f} CV_MAE={cvbest["mae_V_mean"]:.6f}',flush=True)
    print(f'03_SPEARMAN={valall["spearman"]:.6f} 03_MAE={valall["mae_V"]:.6f} Q90={q90:.6f} GROUPS={len(group_scores)}',flush=True)
    print(f'04_ROWS={len(pred_df)} TOP50={len(pred_df.head(50))} CHECKS_PASS={sum(bool(x["pass"]) for x in check_rows)}/{len(check_rows)}',flush=True)
    print(f'ELAPSED_SECONDS={time.time()-started:.1f}',flush=True)

if __name__=='__main__': main()
