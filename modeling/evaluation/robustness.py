#!/usr/bin/env python3
"""Run reproducible M7 robustness analyses for APMCM D.

This script reuses the frozen M3 transfer Ridge model specification and the
M4 QUBO construction. It does not read or reconstruct the hidden 04 labels.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK3 = ROOT / 'modeling' / 'results' / 'surrogate'
TASK4 = ROOT / 'modeling' / 'results' / 'qubo'
TASK7 = ROOT / 'modeling' / 'results' / 'robustness'
DATA = ROOT / 'data' / 'raw'
TABLES = TASK7 / 'tables'
FIGURES = TASK7 / 'figures'
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/apmcm_m7_mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/apmcm_m7_cache')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


m3 = load_module('m3_source', ROOT / 'modeling' / 'surrogate' / 'train_surrogate.py')
m4 = load_module('m4_source', ROOT / 'modeling' / 'qubo' / 'analyze_qubo.py')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float('nan'), float('nan')
    phat = k / n
    den = 1 + z*z/n
    center = (phat + z*z/(2*n)) / den
    half = z * np.sqrt(phat*(1-phat)/n + z*z/(4*n*n)) / den
    return float(max(0, center-half)), float(min(1, center+half))


def candidate_lookup(mode: str) -> dict[tuple[str, str, str], dict]:
    name = f'M4_{mode}_full_pool_排名与标签.csv'
    df = pd.read_csv(TASK4 / 'tables' / name, dtype={'A':str,'B':str,'X':str})
    return {(r.A, r.B, r.X): r._asdict() for r in df.itertuples(index=False)}


def penalty_sweep() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_reads: list[dict] = []
    summaries: list[dict] = []
    ratios = [0.90, 0.99, 1.00, 1.01, 1.05, 1.25, 2.00]
    n_reads = 100
    seed0 = 2026112800
    model = m4.load_model()
    for mode in ['Q2', 'Q3']:
        problem = m4.make_problem(model, mode)
        analysis = m4.penalty_analysis(problem)
        threshold = float(analysis['threshold'])
        Pstar = float(analysis['pstar'])
        ranked = pd.read_csv(TASK4 / 'tables' / f'M4_{mode}_full_pool_排名与标签.csv',
                             dtype={'A':str,'B':str,'X':str})
        best_score = float(ranked['log1p_score'].min())
        exact_ids = set(ranked.loc[np.isclose(ranked['log1p_score'],best_score,rtol=0,atol=1e-10),'id'].astype(int))
        lookup = candidate_lookup(mode)
        group_a, group_b = problem['groups'][:2]
        group_x = problem['groups'][2] if len(problem['groups']) > 2 else None
        for ratio in ratios:
            p = threshold * ratio
            q, const = m4.add_penalty(problem, p)
            exact_ground = m4.exact_penalty_state(problem, p, analysis)
            byseed = []
            for j in range(n_reads):
                seed = seed0 + j
                bits = m4.metropolis_sa(q, p, problem['groups'], seed,
                                        temp_levels=48, sweeps_per_temp=2)
                counts = m4.counts_for(problem, bits)
                feasible = m4.violation_from_counts(counts) == 0
                obj = m4.qubo_energy(problem['q0'], bits, float(problem['const0']))
                rec = {
                    'problem':mode,'penalty_ratio_to_exact_threshold':ratio,
                    'penalty_P':p,'exact_threshold_P':threshold,'stored_M4_Pstar':Pstar,
                    'read':j+1,'seed':seed,'onehot_counts':'|'.join(map(str,counts)),
                    'feasible':feasible,'raw_log1p_objective':obj,
                    'objective_gap_if_feasible':(obj-best_score if feasible else ''),
                    'candidate_id':'','formula':'','P1_rank':'','exact_candidate_hit':False,
                }
                if feasible:
                    ai=int(np.flatnonzero(bits[group_a])[0])
                    bi=int(np.flatnonzero(bits[group_b])[0])
                    xi=0 if group_x is None else int(np.flatnonzero(bits[group_x])[0])
                    A=problem['a_elements'][ai] if 'a_elements' in problem else model['a'][ai]
                    B=problem['b_elements'][bi] if 'b_elements' in problem else model['b'][bi]
                    X=('NO2' if mode=='Q2' else ['O3','NO2','FO2'][xi])
                    found=lookup.get((A,B,X))
                    if found:
                        rec['candidate_id']=int(found['id'])
                        rec['formula']=str(found['formula'])
                        rec['P1_rank']=int(found['P1_rank'])
                        rec['exact_candidate_hit']=int(found['id']) in exact_ids
                raw_reads.append(rec)
                byseed.append(rec)
            feasible_rows=[r for r in byseed if r['feasible']]
            nfeas=len(feasible_rows)
            lo,hi=wilson(nfeas,n_reads)
            gaps=np.asarray([float(r['objective_gap_if_feasible']) for r in feasible_rows],dtype=float)
            exact_hits=sum(bool(r['exact_candidate_hit']) for r in feasible_rows)
            chosen=[str(r['candidate_id']) for r in feasible_rows]
            mode_id=(pd.Series(chosen).value_counts().index[0] if chosen else '')
            summaries.append({
                'problem':mode,'penalty_ratio_to_exact_threshold':ratio,'penalty_P':p,
                'exact_threshold_P':threshold,'stored_M4_Pstar':Pstar,
                'exact_penalized_ground_state_feasible':bool(exact_ground['exact_ground_feasible']),
                'reads':n_reads,'feasible_reads':nfeas,'feasibility_rate':nfeas/n_reads,
                'feasibility_Wilson95_low':lo,'feasibility_Wilson95_high':hi,
                'exact_candidate_hits_among_feasible_reads':exact_hits,
                'exact_candidate_hit_rate_all_reads':exact_hits/n_reads,
                'exact_candidate_hit_rate_given_feasible':(exact_hits/nfeas if nfeas else np.nan),
                'feasible_gap_mean_log1p':(float(gaps.mean()) if nfeas else np.nan),
                'feasible_gap_median_log1p':(float(np.median(gaps)) if nfeas else np.nan),
                'feasible_gap_p90_log1p':(float(np.quantile(gaps,.9)) if nfeas else np.nan),
                'feasible_gap_min_log1p':(float(gaps.min()) if nfeas else np.nan),
                'most_frequent_feasible_candidate_id':mode_id,
                'most_frequent_candidate_share_given_feasible':(max(pd.Series(chosen).value_counts())/nfeas if nfeas else np.nan),
            })
    raw_df=pd.DataFrame(raw_reads)
    sum_df=pd.DataFrame(summaries)
    raw_df.to_csv(TABLES/'M7_1_罚项随机种子逐次结果.csv',index=False,encoding='utf-8-sig')
    sum_df.to_csv(TABLES/'M7_1_罚项敏感性汇总.csv',index=False,encoding='utf-8-sig')
    return raw_df,sum_df


def quantization_sweep() -> pd.DataFrame:
    out=[]
    summary=json.loads((TASK4/'tables/M4_结果摘要.json').read_text(encoding='utf-8'))
    for mode in ['Q2','Q3']:
        coeff=json.loads((TASK4/'tables'/f'M4_{mode}_QUBO_coefficients.json').read_text(encoding='utf-8'))
        names=coeff['variable_order']+['reference_spin']
        j8df=pd.read_csv(TASK4/'tables'/f'M4_{mode}_Ising_8bit_integer.csv',index_col=0,encoding='utf-8-sig')
        j8df=j8df.loc[names,names]
        J8=j8df.to_numpy(dtype=float)
        scale8=float(coeff['kaiwu_precision_check']['penalty_preserving_scale'])
        pool=pd.read_csv(TASK4/'tables'/f'M4_{mode}_full_pool_排名与标签.csv',encoding='utf-8-sig',dtype={'A':str,'B':str,'X':str})
        ix={name:i for i,name in enumerate(names)}
        states=np.full((len(pool),len(names)),-1.0,dtype=np.float64)
        states[:,ix['reference_spin']]=1.0
        for r,row in enumerate(pool.itertuples(index=False)):
            states[r,ix[f'A_{row.A}']]=1.0
            states[r,ix[f'B_{row.B}']]=1.0
            if mode=='Q3': states[r,ix[f'X_{row.X}']]=1.0
        z=pool['log1p_score'].to_numpy(dtype=float)
        ids=pool['id'].to_numpy(dtype=int)
        ref_order=np.lexsort((ids,z))
        ref_rank={int(ids[i]):rank+1 for rank,i in enumerate(ref_order)}
        exact_id=int(ids[ref_order[0]])
        for bits in [4,6,8]:
            limit=2**(bits-1)-1
            if bits==8:
                factor=1.0
                Jq=J8.copy()
            else:
                factor=limit/float(np.max(np.abs(J8)))
                Jq=np.rint(J8*factor)
            effective_scale=scale8*factor
            qscore=-np.einsum('bi,ij,bj->b',states,Jq,states,optimize=True)/effective_scale
            order=np.lexsort((ids,qscore))
            pred_rank={int(ids[i]):rank+1 for rank,i in enumerate(order)}
            rho=float(spearmanr(z,qscore).statistic)
            centered_err=(qscore-qscore.mean())-(z-z.mean())
            top10_ref=set(map(int,ids[ref_order[:10]])); top10_q=set(map(int,ids[order[:10]]))
            top50_ref=set(map(int,ids[ref_order[:50]])); top50_q=set(map(int,ids[order[:50]]))
            min_q=round(float(qscore[order[0]]),10)
            n_tied=int(np.sum(np.round(qscore,10)==min_q))
            out.append({
                'problem':mode,'signed_precision_bits':bits,'quantization_basis':('saved M4 structured int8' if bits==8 else 'uniform rescale and round from saved M4 structured int8'),
                'matrix_integer_min':int(Jq.min()),'matrix_integer_max':int(Jq.max()),
                'effective_scale':effective_scale,'pool_size':len(pool),
                'spearman_vs_full_precision_log1p':rho,
                'top10_overlap_vs_full_precision':len(top10_ref&top10_q),
                'top50_overlap_vs_full_precision':len(top50_ref&top50_q),
                'full_precision_optimum_id':exact_id,
                'full_precision_optimum_rank_after_quantization':pred_rank[exact_id],
                'quantized_best_id':int(ids[order[0]]),
                'quantized_best_formula':str(pool.iloc[order[0]]['formula']),
                'quantized_minimum_tie_count':n_tied,
                'centered_log1p_error_mae':float(np.mean(np.abs(centered_err))),
                'centered_log1p_error_rmse':float(np.sqrt(np.mean(centered_err**2))),
                'centered_log1p_error_max_abs':float(np.max(np.abs(centered_err))),
            })
    df=pd.DataFrame(out)
    df.to_csv(TABLES/'M7_1_量化位宽敏感性.csv',index=False,encoding='utf-8-sig')
    return df


def metrics_row(y: np.ndarray, pred: np.ndarray, ids: np.ndarray, context: dict) -> dict:
    y=np.asarray(y,dtype=float); pred=np.asarray(pred,dtype=float); ids=np.asarray(ids)
    order=np.lexsort((ids,pred)); n=len(y)
    row={**context,
         'n_rows':n,'MAE_V':float(np.mean(np.abs(y-pred))),
         'RMSE_V':float(np.sqrt(np.mean((y-pred)**2))),
         'Spearman':float(spearmanr(y,pred).statistic) if n>1 else np.nan,
         'Top10_mean_true_V':float(np.mean(y[order[:min(10,n)]])),
         'Top50_mean_true_V':float(np.mean(y[order[:min(50,n)]]))}
    for tau in [0.01,0.1,1.0,5.0]:
        pos=y<tau; npos=int(pos.sum())
        for k in [10,50]:
            top=order[:min(k,n)]; hits=int(pos[top].sum())
            row[f'Vlt{tau:g}_positive_n']=npos
            row[f'Vlt{tau:g}_hits_top{k}']=hits
            row[f'Vlt{tau:g}_precision_top{k}']=hits/len(top) if len(top) else np.nan
            row[f'Vlt{tau:g}_recall_top{k}']=hits/npos if npos else np.nan
    row['Veq0_positive_n']=int(np.sum(y==0))
    return row


def model_sensitivity() -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    train=pd.read_csv(DATA/'02_castelli_train.csv',dtype={'id':str,'A':str,'B':str,'X':str,'formula':str})
    val=pd.read_csv(DATA/'03_castelli_val.csv',dtype={'id':str,'A':str,'B':str,'X':str,'formula':str})
    elements=sorted(set(train['A'])|set(train['B']))
    X_train=m3.factor_matrix(train,'transfer',elements)
    X_val=m3.factor_matrix(val,'transfer',elements)
    cfg={'config_id':'transfer__log1p__a10','family':'transfer','target':'log1p','alpha':10.0}
    group=(train['A'].astype(str)+'|'+train['B'].astype(str)).to_numpy()
    unique=np.unique(group)
    cv_rows=[]
    seeds=list(range(20261128,20261138))
    for seed in seeds:
        shuffled=unique.copy(); np.random.default_rng(seed).shuffle(shuffled)
        foldmap={g:i%5 for i,g in enumerate(shuffled)}
        f=np.fromiter((foldmap[g] for g in group),dtype=np.int8,count=len(group))
        seed_metrics=[]
        for fold in range(5):
            te=np.flatnonzero(f==fold); tr=np.flatnonzero(f!=fold)
            model=m3.fit_cfg(cfg,X_train[tr],train.iloc[tr])
            pred=m3.predict_v(cfg,model,X_train[te],train.iloc[te])
            row=metrics_row(train['V'].to_numpy(float)[te],pred,train['id'].iloc[te].to_numpy(dtype=int),
                            {'seed':seed,'fold':fold+1,'train_AB_groups':int(len(np.unique(group[tr]))),
                             'test_AB_groups':int(len(np.unique(group[te]))),'train_rows':len(tr)})
            cv_rows.append(row); seed_metrics.append(row)
    cv_df=pd.DataFrame(cv_rows)
    numeric=[c for c in cv_df.columns if c not in ['seed','fold'] and pd.api.types.is_numeric_dtype(cv_df[c])]
    byseed=cv_df.groupby('seed')[numeric].mean().reset_index()
    seed_summary=[]
    for col in numeric:
        seed_summary.append({'metric':col,'mean_across_10_seed_means':float(byseed[col].mean()),
                             'std_across_10_seed_means':float(byseed[col].std(ddof=1)),
                             'min_seed_mean':float(byseed[col].min()),'max_seed_mean':float(byseed[col].max()),
                             'n_group_split_seeds':len(seeds)})
    cv_df.to_csv(TABLES/'M7_2_模型种子敏感性_逐折.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(seed_summary).to_csv(TABLES/'M7_2_模型种子敏感性汇总.csv',index=False,encoding='utf-8-sig')

    # Nested group subsampling from 02; evaluate each fitted model on the same 03 rows.
    sample_rows=[]
    sample_seeds=list(range(20261128,20261138))
    fractions=[0.25,0.50,0.75,1.00]
    val_y=val['V'].to_numpy(float); val_ids=val['id'].to_numpy(dtype=int)
    for seed in sample_seeds:
        order=unique.copy(); np.random.default_rng(seed).shuffle(order)
        for frac in fractions:
            ng=max(1,int(round(len(unique)*frac)))
            chosen=set(order[:ng])
            idx=np.flatnonzero(np.isin(group,list(chosen)))
            model=m3.fit_cfg(cfg,X_train[idx],train.iloc[idx])
            pred=m3.predict_v(cfg,model,X_val,val)
            sample_rows.append(metrics_row(val_y,pred,val_ids,{
                'seed':seed,'training_fraction_of_AB_groups':frac,
                'training_AB_groups':ng,'training_rows':len(idx),'evaluation':'fixed 03, 3969 rows'}))
    sample_df=pd.DataFrame(sample_rows)
    sample_df.to_csv(TABLES/'M7_2_样本量敏感性_逐种子.csv',index=False,encoding='utf-8-sig')
    group_cols=['training_fraction_of_AB_groups']
    numcols=[c for c in sample_df.columns if pd.api.types.is_numeric_dtype(sample_df[c]) and c not in ['seed','training_fraction_of_AB_groups','training_AB_groups','training_rows']]
    sample_summary=sample_df.groupby(group_cols)[numcols].agg(['mean','std']).reset_index()
    sample_summary.columns=['_'.join([str(x) for x in col if str(x)]) if isinstance(col,tuple) else str(col) for col in sample_summary.columns]
    sample_summary['n_seeds']=len(sample_seeds)
    sample_summary.to_csv(TABLES/'M7_2_样本量敏感性汇总.csv',index=False,encoding='utf-8-sig')

    # Threshold sensitivity of the frozen full-02 selected model on visible 03 labels.
    model=m3.fit_cfg(cfg,X_train,train)
    pred=m3.predict_v(cfg,model,X_val,val)
    base=metrics_row(val_y,pred,val_ids,{'model':'transfer__log1p__a10','training':'all 02','evaluation':'03 descriptive only'})
    th_rows=[{'target_rule':'V = 0','threshold':0.0,'positive_n':int(np.sum(val_y==0)),
              'hits_top10':int(np.sum(val_y[np.argsort(pred,kind='stable')[:10]]==0)),
              'hits_top50':int(np.sum(val_y[np.argsort(pred,kind='stable')[:50]]==0)),
              'recall_top10':np.nan,'recall_top50':np.nan,
              'status':'not estimable: no V=0 labels in 03'}]
    for tau in [0.01,0.1,1.0,5.0]:
        pos=val_y<tau; order=np.lexsort((val_ids,pred)); npos=int(pos.sum())
        h10=int(pos[order[:10]].sum()); h50=int(pos[order[:50]].sum())
        th_rows.append({'target_rule':f'V < {tau:g}','threshold':tau,'positive_n':npos,
                        'hits_top10':h10,'hits_top50':h50,
                        'recall_top10':h10/npos if npos else np.nan,
                        'recall_top50':h50/npos if npos else np.nan,
                        'status':'descriptive proxy on 03; not 04 hit recall'})
    pd.DataFrame(th_rows).to_csv(TABLES/'M7_2_标签阈值敏感性.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([base]).to_csv(TABLES/'M7_2_固定模型_03描述性指标.csv',index=False,encoding='utf-8-sig')
    return cv_df,pd.DataFrame(seed_summary),sample_summary


def make_figures(penalty: pd.DataFrame, quant: pd.DataFrame, sample: pd.DataFrame) -> None:
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                         'figure.dpi':150,'savefig.dpi':220})
    colors={'Q2':'#2E6F9E','Q3':'#D27C2C'}
    fig,ax=plt.subplots(figsize=(7.6,4.5))
    for mode in ['Q2','Q3']:
        d=penalty[penalty.problem==mode].sort_values('penalty_ratio_to_exact_threshold')
        y=d.feasibility_rate.to_numpy()
        low=np.maximum(0.0,y-d.feasibility_Wilson95_low.to_numpy())
        high=np.maximum(0.0,d.feasibility_Wilson95_high.to_numpy()-y)
        ax.errorbar(d.penalty_ratio_to_exact_threshold,y,yerr=[low,high],marker='o',capsize=3,
                    lw=1.8,label=mode,color=colors[mode])
    ax.axvline(1,color='#555555',ls='--',lw=1,label='Exact threshold')
    ax.axvline(1.05,color='#777777',ls=':',lw=1,label='M4 safety margin')
    ax.set(xlabel='Penalty / exact threshold',ylabel='Feasible SA reads',ylim=(-.03,1.05),
           title='Penalty strength and feasibility across 100 random seeds')
    ax.legend(frameon=False,ncol=2); fig.tight_layout()
    fig.savefig(FIGURES/'M7_罚系数与可行率.png'); plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(9.0,4.2))
    for mode,color in colors.items():
        d=quant[quant.problem==mode].sort_values('signed_precision_bits')
        axs[0].plot(d.signed_precision_bits,d.spearman_vs_full_precision_log1p,marker='o',lw=1.8,label=mode,color=color)
        axs[1].plot(d.signed_precision_bits,d.top10_overlap_vs_full_precision,marker='o',lw=1.8,label=f'{mode} Top-10',color=color)
        axs[1].plot(d.signed_precision_bits,d.top50_overlap_vs_full_precision,marker='s',lw=1.4,ls='--',label=f'{mode} Top-50',color=color,alpha=.8)
    axs[0].set(xlabel='Signed coefficient precision (bits)',ylabel='Spearman ρ',ylim=(0,1.03),title='Pool ranking correlation')
    axs[1].set(xlabel='Signed coefficient precision (bits)',ylabel='Overlap count',title='Top-K overlap with full precision')
    axs[0].set_xticks([4,6,8]); axs[1].set_xticks([4,6,8])
    axs[0].annotate('All pool scores tie at 4 bits',xy=(4,.03),xytext=(4.25,.28),
                    arrowprops={'arrowstyle':'->','color':'#555555'},fontsize=8,color='#444444')
    axs[1].legend(frameon=False,ncol=2,fontsize=8); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES/'M7_量化位宽与排序.png'); plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(9.2,4.2))
    for frac,color in zip([.25,.5,.75,1.0],['#9ECAE1','#6BAED6','#3182BD','#08519C']):
        d=sample[sample.training_fraction_of_AB_groups==frac]
        x=frac*100
        axs[0].errorbar(x,d.Spearman_mean.iloc[0],yerr=d.Spearman_std.iloc[0],marker='o',capsize=3,color=color,label=f'{int(frac*100)}%')
        axs[1].errorbar(x,d.Top50_mean_true_V_mean.iloc[0],yerr=d.Top50_mean_true_V_std.iloc[0],marker='o',capsize=3,color=color)
    axs[0].set(xlabel='Training (A,B) groups used (%)',ylabel='Spearman ρ on 03',title='Ranking stability')
    axs[1].set(xlabel='Training (A,B) groups used (%)',ylabel='Mean true V in predicted Top-50 (lower is better)',title='Top-50 mean true V on 03',ylim=(0,None))
    axs[0].set_xticks([25,50,75,100]); axs[1].set_xticks([25,50,75,100]); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES/'M7_训练样本量敏感性.png'); plt.close(fig)

    th=pd.read_csv(TABLES/'M7_2_标签阈值敏感性.csv')
    proxy=th[th.threshold>0]
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    ax.plot(proxy.threshold,proxy.recall_top50,marker='o',lw=1.8,color='#6A51A3')
    for r in proxy.itertuples(index=False):
        ax.annotate(f'n={int(r.positive_n)}',(r.threshold,r.recall_top50),xytext=(5,6),textcoords='offset points',fontsize=8)
    ax.set_xscale('log'); ax.set_ylim(-.03,1.03)
    ax.set(xlabel='Proxy threshold τ (V < τ)',ylabel='Top-50 proxy recall on 03',title='Threshold definition changes apparent retrieval')
    fig.tight_layout(); fig.savefig(FIGURES/'M7_标签阈值与Top50召回.png'); plt.close(fig)


def main() -> None:
    penalty_reads,penalty_summary=penalty_sweep()
    quant=quantization_sweep()
    cv,seed_summary,sample_summary=model_sensitivity()
    make_figures(penalty_summary,quant,sample_summary)
    files=[DATA/'02_castelli_train.csv',DATA/'03_castelli_val.csv',
           TASK4/'tables/M4_Q2_QUBO_coefficients.json',TASK4/'tables/M4_Q3_QUBO_coefficients.json',
           TASK4/'tables/M4_Q2_Ising_8bit_integer.csv',TASK4/'tables/M4_Q3_Ising_8bit_integer.csv',
           TASK3/'M3_最终模型系数与特征.json']
    config={
        'analysis':'M7.1 penalty/quantization/solver-seed sensitivity; M7.2 group-split/model/sample-size/label-threshold sensitivity',
        'penalty_sweep':{'ratios_to_exact_threshold':[.90,.99,1.00,1.01,1.05,1.25,2.00],
                         'reads_per_setting':100,'seeds':'2026112800 through 2026112899, paired across penalty settings',
                         'annealer':'M4 local single-bit Metropolis SA, 48 geometric temperatures, 2 sweeps per temperature'},
        'quantization_sweep':{'bits':[4,6,8],
                              'method':'saved penalty-preserving int8 matrix; 4/6-bit matrices obtained by uniform rescaling and nearest-integer rounding of that archived matrix',
                              'evaluation':'all labeled/unlabeled supplied rows in the Q2 and Q3 pools; compare feasible-state rankings only'},
        'model_seed_sweep':{'model':'frozen M3 transfer__log1p__a10 Ridge, deterministic conditional on training rows',
                            'grouping':'(A,B), 5 folds, 10 group-shuffle seeds 20261128-20261137',
                            'sample_sizes':'nested 25%, 50%, 75%, 100% of 1608 training (A,B) groups, 10 seeds, evaluate on fixed 03'},
        'thresholds':'strict V=0 plus proxy thresholds V<0.01, V<0.1, V<1, V<5; 03 and 02 contain no V=0 examples',
        'holdout_policy':'04 labels were not read; public CMR reconstruction not used as independent truth',
        'input_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in files},
        'software':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
                    'scipy':__import__('scipy').__version__,'scikit_learn':__import__('sklearn').__version__}
    }
    (TASK7/'M7_稳健性实验配置.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PENALTY_SUMMARY')
    print(penalty_summary.to_string(index=False))
    print('\nQUANTIZATION')
    print(quant.to_string(index=False))
    print('\nCV SEED SUMMARY (selected metrics)')
    print(pd.DataFrame(seed_summary).query("metric in ['Spearman','MAE_V','RMSE_V','Top10_mean_true_V','Top50_mean_true_V','Vlt1_recall_top50','Vlt5_recall_top50']").to_string(index=False))
    print('\nSAMPLE SIZE')
    print(sample_summary[['training_fraction_of_AB_groups','Spearman_mean','Spearman_std','MAE_V_mean','MAE_V_std','Top10_mean_true_V_mean','Top50_mean_true_V_mean','Vlt1_recall_top50_mean','Vlt5_recall_top50_mean']].to_string(index=False))
    print('\nTHRESHOLD')
    print(pd.read_csv(TABLES/'M7_2_标签阈值敏感性.csv').to_string(index=False))


if __name__=='__main__':
    main()
