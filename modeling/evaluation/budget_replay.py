#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M6 budget replay with shared M3-family surrogate and (A,B)-group holdout.

Only NumPy/Pandas are required. Candidate labels are revealed to a policy only
after its query. The benchmark uses proxy targets because no visible V=0 label
exists; it does not estimate true rare-target recall.
"""
from __future__ import annotations
import hashlib, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/"data"/"raw"; OUT=ROOT/"modeling"/"results"/"cost"
TABLES=OUT/"tables"; SEEDS=list(range(2026,2046)); BUDGETS=[10,20,50,100,200,400,800]
BATCH=5; ALPHA=10.0; X_KEEP={"O3","NO2","FO2"}
STRATEGIES=["随机","非金属规则+随机","代理排序","贝叶斯优化EI","QUBO精确枚举"]
X_ORDER=["O3","NO2","FO2","N2O","N3","O2S","FNO"]
P=840
def transfer_indices(df,elements):
    em={e:i for i,e in enumerate(elements)}; xm={x:i for i,x in enumerate(X_ORDER)}
    a=df.A.map(em).to_numpy(int); b=df.B.map(em).to_numpy(int); x=df.X.map(xm).to_numpy(int)
    # M3 selected family: main A/B/X and A×X/B×X one-hot terms, plus intercept.
    return np.column_stack([a,52+b,104+x,111+a*7+x,475+b*7+x,np.full(len(df),839)]).astype(np.int32)
def fit_transfer(active,yv,nonmetal,alpha=ALPHA):
    n,k=active.shape
    ii=np.broadcast_to(active[:,:,None],(n,k,k)).reshape(-1)
    jj=np.broadcast_to(active[:,None,:],(n,k,k)).reshape(-1)
    gram=np.zeros((P,P),float); np.add.at(gram,(ii,jj),1.0)
    gram[np.diag_indices(P)]+=alpha; gram[-1,-1]-=alpha
    rhs=np.zeros((P,2),float)
    np.add.at(rhs[:,0],active.ravel(),np.repeat(np.asarray(yv,float),k))
    np.add.at(rhs[:,1],active.ravel(),np.repeat(np.asarray(nonmetal,float),k))
    beta=np.linalg.solve(gram,rhs); inv=np.linalg.inv(gram)
    return beta,inv
def predict(active,beta):
    return beta[active].sum(axis=1)
def predict_sd(active,inv,noise):
    block=inv[active[:,:,None],active[:,None,:]]
    lev=block.sum(axis=(1,2))
    return np.sqrt(np.maximum(noise*(1.0+lev),1e-12))
def update_model(active,yv,nonmetal,beta,inv):
    # Rank-one Bayesian/ridge updates; each selected query reveals V and gap status.
    for row,rv,rg in zip(active,yv,nonmetal):
        px=inv[:,row].sum(axis=1)
        lev=max(float(px[row].sum()),0.0); den=1.0+lev
        err=np.asarray([rv,rg])-beta[row].sum(axis=0)
        beta+=px[:,None]*(err/den)[None,:]
        inv-=np.outer(px,px)/den
    return beta,inv
def normal_cdf_vec(z):
    flat=np.asarray(z,float).ravel()
    return np.fromiter((0.5*(1+math.erf(float(v)/math.sqrt(2))) for v in flat),float,count=len(flat)).reshape(np.shape(z))
def expected_improvement(mu,sd,best):
    d=best-mu; z=d/sd
    return d*normal_cdf_vec(z)+sd*np.exp(-0.5*z*z)/math.sqrt(2*math.pi)
def wilson(k,n,z=1.959963984540054):
    if n<=0:return (float("nan"),float("nan"))
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def make_order(policy,pool_active,pool_y,pool_nonmetal,train_y,beta0,inv0,noise,rule_mask,seed):
    n=len(pool_y); rng=np.random.default_rng(seed)
    if policy=="随机": return rng.permutation(n).tolist(),0
    if policy=="非金属规则+随机":
        a=np.flatnonzero(rule_mask); b=np.flatnonzero(~rule_mask); rng.shuffle(a); rng.shuffle(b)
        # after the screened set is exhausted, continue randomly over the remaining pool
        return np.r_[a,b].astype(int).tolist(),0
    if policy=="代理排序":
        return np.argsort(predict(pool_active,beta0[:,0]),kind="mergesort").tolist(),0
    beta=beta0.copy(); inv=inv0.copy(); best=float(np.min(train_y))
    chosen=[]; seen=np.zeros(n,bool); rounds=0
    while len(chosen)<min(max(BUDGETS),n):
        remain=np.flatnonzero(~seen); k=min(BATCH,min(max(BUDGETS),n)-len(chosen),len(remain))
        if policy=="贝叶斯优化EI":
            mu=predict(pool_active[remain],beta[:,0]); sd=predict_sd(pool_active[remain],inv,noise)
            acq=expected_improvement(mu,sd,best)
            take=remain[np.argsort(-acq,kind="mergesort")[:k]]
        else:
            # Exact minimization of the same fitted one-hot quadratic energy on allowed states.
            energy=predict(pool_active[remain],beta[:,0])
            take=remain[np.argsort(energy,kind="mergesort")[:k]]; rounds+=1
        chosen.extend(take.tolist()); seen[take]=True
        reveal=pool_y[take]
        best=min(best,float(np.min(np.log1p(reveal))))
        beta,inv=update_model(pool_active[take],np.log1p(reveal),pool_nonmetal[take],beta,inv)
    return chosen,rounds
def main():
    t_start=time.perf_counter(); TABLES.mkdir(parents=True,exist_ok=True)
    expected=json.loads((DATA/"sha256_public.json").read_text(encoding="utf-8"))["02_castelli_train.csv"]
    input_sha=hashlib.sha256((DATA/"02_castelli_train.csv").read_bytes()).hexdigest()
    if input_sha!=expected: raise RuntimeError("02 input SHA-256 mismatch")
    df=pd.read_csv(DATA/"02_castelli_train.csv",dtype={"id":str,"A":str,"B":str,"X":str})
    q3=df[df.X.isin(X_KEEP)].reset_index(drop=True)
    groups=(q3.A.astype(str)+"|"+q3.B.astype(str)).to_numpy(); unique=np.array(sorted(set(groups)))
    all_groups=(df.A.astype(str)+"|"+df.B.astype(str))
    elements=sorted(set(df.A.astype(str))|set(df.B.astype(str)))
    rows=[]; profiles=[]; querylog=[]; timing={s:{"fit_seconds":0.0,"search_seconds":0.0,"pool_scores":0,"solver_calls":0} for s in STRATEGIES}
    for rep,seed in enumerate(SEEDS,1):
        rng=np.random.default_rng(seed); shuffled=unique.copy(); rng.shuffle(shuffled)
        n_hold=int(round(0.20*len(unique))); held=set(shuffled[:n_hold])
        pool=q3.loc[np.fromiter((g in held for g in groups),bool,len(groups))].reset_index(drop=True)
        train=df.loc[~all_groups.isin(held)].reset_index(drop=True)
        train_y=np.log1p(train.V.to_numpy(float)); train_nm=(train.gap.to_numpy(float)>0).astype(float)
        pool_y=pool.V.to_numpy(float); pool_nm=(pool.gap.to_numpy(float)>0).astype(float)
        t0=time.perf_counter(); atr=transfer_indices(train,elements); ap=transfer_indices(pool,elements)
        beta,inv=fit_transfer(atr,train_y,train_nm); fit_s=time.perf_counter()-t0
        resid=train_y-predict(atr,beta[:,0]); noise=max(float(np.mean(resid**2)),1e-8)
        train_nm_pred=predict(atr,beta[:,1]); pool_nm_pred=predict(ap,beta[:,1])
        threshold=float(np.quantile(train_nm_pred,.95)); rule_mask=pool_nm_pred>=threshold
        profiles.append({"seed":seed,"train_AB_groups":len(unique)-n_hold,"pool_AB_groups":n_hold,
          "initial_labeled_rows_all_X":len(train),"oracle_pool_rows_Q3":len(pool),
          "oracle_pool_proxy_V_lt1":int(np.sum(pool_y<1)),"oracle_pool_proxy_V_lt5":int(np.sum(pool_y<5)),
          "oracle_pool_true_V_eq0":int(np.sum(pool_y==0)),"rule_pool_rows":int(rule_mask.sum()),
          "rule_pool_fraction":float(rule_mask.mean()),"rule_threshold_train_95pct":threshold,
          "shared_transfer_model_fit_seconds":fit_s})
        for policy in STRATEGIES:
            t0=time.perf_counter()
            order,solver_calls=make_order(policy,ap,pool_y,pool_nm,train_y,beta,inv,noise,rule_mask,seed+10000*rep)
            elapsed=time.perf_counter()-t0
            timing[policy]["fit_seconds"]+=fit_s if policy in ("非金属规则+随机","代理排序","贝叶斯优化EI","QUBO精确枚举") else 0
            timing[policy]["search_seconds"]+=elapsed
            timing[policy]["solver_calls"]+=solver_calls
            timing[policy]["pool_scores"]+=(len(pool) if policy in ("非金属规则+随机","代理排序") else
                  sum(max(len(pool)-j,0) for j in range(0,max(BUDGETS),BATCH)) if policy in ("贝叶斯优化EI","QUBO精确枚举") else 0)
            order=np.asarray(order[:max(BUDGETS)],int)
            for qrank,ix in enumerate(order,1):
                r=pool.iloc[int(ix)]
                strict=bool((float(r.e_form)<0.21-1e-9) and (float(r.gap)>1.4+1e-9) and (float(r.gap)<3.1-1e-9) and (float(r.vbm)>5.73+1e-9) and (float(r.cbm)<4.50-1e-9))
                querylog.append({"seed":seed,"strategy":policy,"query_rank":qrank,"id":r.id,"formula":r.formula,
                  "A":r.A,"B":r.B,"X":r.X,"V_revealed_after_query":float(pool_y[int(ix)]),
                  "gap_revealed_after_query":float(r.gap),"strict_hit_eps1e9":strict})
            for budget in BUDGETS:
                ix=order[:budget]; vals=pool_y[ix]
                h1=int(np.sum(vals<1)); h5=int(np.sum(vals<5)); den1=int(np.sum(pool_y<1)); den5=int(np.sum(pool_y<5))
                rows.append({"seed":seed,"strategy":policy,"budget_simulated_oracle_queries":budget,
                  "hits_proxy_V_lt1":h1,"recall_proxy_V_lt1":h1/den1 if den1 else np.nan,
                  "hits_proxy_V_lt5":h5,"recall_proxy_V_lt5":h5/den5 if den5 else np.nan,
                  "lift_proxy_V_lt1_vs_random":np.nan,"unit_cost_calls_per_proxy_lt1_hit":budget/h1 if h1 else np.nan,
                  "pool_rows":len(pool),"pool_proxy_lt1":den1,"pool_proxy_lt5":den5,
                  "pool_true_V_eq0":int(np.sum(pool_y==0)),
                  "qubo_solver_calls":int(math.ceil(budget/BATCH)) if policy=="QUBO精确枚举" else 0})
        if rep%5==0:print(f"replay {rep}/{len(SEEDS)} complete; pool={len(pool)}",flush=True)
    raw=pd.DataFrame(rows); random_mean=raw[raw.strategy=="随机"].groupby("budget_simulated_oracle_queries").hits_proxy_V_lt1.mean().to_dict()
    raw["lift_proxy_V_lt1_vs_random"]=raw.apply(lambda r:r.hits_proxy_V_lt1/random_mean[r.budget_simulated_oracle_queries] if random_mean[r.budget_simulated_oracle_queries]>0 else np.nan,axis=1)
    raw.to_csv(TABLES/"M6_逐种子预算回放.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(querylog).to_csv(TABLES/"M6_逐次查询记录.csv",index=False,encoding="utf-8-sig")
    profile_df=pd.DataFrame(profiles); profile_df.to_csv(TABLES/"M6_分组留出与候选池.csv",index=False,encoding="utf-8-sig")
    agg=[]
    for (strategy,budget),g in raw.groupby(["strategy","budget_simulated_oracle_queries"],sort=False):
        l1,h1=wilson(int(g.hits_proxy_V_lt1.sum()),int(g.pool_proxy_lt1.sum()))
        l5,h5=wilson(int(g.hits_proxy_V_lt5.sum()),int(g.pool_proxy_lt5.sum()))
        agg.append({"strategy":strategy,"budget_simulated_oracle_queries":int(budget),
          "mean_hits_proxy_V_lt1":float(g.hits_proxy_V_lt1.mean()),"sd_hits_proxy_V_lt1":float(g.hits_proxy_V_lt1.std(ddof=1)),
          "mean_recall_proxy_V_lt1":float(g.recall_proxy_V_lt1.mean()),
          "mean_hits_proxy_V_lt5":float(g.hits_proxy_V_lt5.mean()),"sd_hits_proxy_V_lt5":float(g.hits_proxy_V_lt5.std(ddof=1)),
          "mean_recall_proxy_V_lt5":float(g.recall_proxy_V_lt5.mean()),
          "mean_lift_proxy_V_lt1_vs_random":float(g.lift_proxy_V_lt1_vs_random.mean()),
          "mean_calls_per_proxy_lt1_hit":float(g.unit_cost_calls_per_proxy_lt1_hit.mean()),
          "pooled_wilson_proxy_recall_lt1_low":l1,"pooled_wilson_proxy_recall_lt1_high":h1,
          "pooled_wilson_proxy_recall_lt5_low":l5,"pooled_wilson_proxy_recall_lt5_high":h5,
          "true_V_eq0_hits":0,"true_V_eq0_recall":"NA: no positives in visible pool"})
    summary=pd.DataFrame(agg); summary.loc[summary.strategy=="随机","mean_lift_proxy_V_lt1_vs_random"]=1.0
    summary.to_csv(TABLES/"M6_预算策略汇总.csv",index=False,encoding="utf-8-sig")
    ledger=[]
    for strategy in STRATEGIES:
        t=timing[strategy]
        ledger.extend([
          {"strategy":strategy,"cost_category":"C1 simulated oracle queries","unit":"queries/trajectory","amount":800,"basis":"labels revealed from existing 02 replay; no new DFT calculations were executed; initial labeled split is sunk cost"},
          {"strategy":strategy,"cost_category":"C2 surrogate training","unit":"seconds/split (measured)","amount":float(profile_df.shared_transfer_model_fit_seconds.mean() if strategy not in ("随机",) else 0),"basis":"same fold-local transfer Ridge model; rule also fits a gap-status response"},
          {"strategy":strategy,"cost_category":"C3 proxy prediction/acquisition","unit":"candidate scores/trajectory","amount":float(t["pool_scores"]/len(SEEDS)),"basis":"candidate rescoring count implied by the implemented policy"},
          {"strategy":strategy,"cost_category":"C4 annealer/SPQC","unit":"shots or hardware tasks","amount":0,"basis":"not run; exact one-hot enumeration is used to isolate the QUBO objective"},
          {"strategy":strategy,"cost_category":"C4 software QUBO calls","unit":"exact enumeration calls/trajectory","amount":float(t["solver_calls"]/len(SEEDS)),"basis":"one exact allowed-state minimization per five-query batch; QUBO strategy only"},
          {"strategy":strategy,"cost_category":"C5 encoding/postprocess","unit":"search seconds/trajectory (measured)","amount":float(t["search_seconds"]/len(SEEDS)),"basis":"acquisition wall time; machine-dependent"},
          {"strategy":strategy,"cost_category":"C6 human/process","unit":"person-days","amount":None,"basis":"not measured; excluded from simulated-query comparison"}
        ])
    pd.DataFrame(ledger).to_csv(TABLES/"M6_六类成本账本.csv",index=False,encoding="utf-8-sig")
    cfg={"protocol":"20 repeated 80/20 (A,B)-group splits of 02; Q3 candidates X∈{O3,NO2,FO2}; budgets "+str(BUDGETS),
      "input_file":"02_castelli_train.csv","input_sha256":input_sha,"input_hash_verified":True,
      "shared_initial_data":"Each split uses the same labeled training rows for all methods; held-out (A,B) groups form the hidden oracle pool. Existing 02 labels are revealed only after a simulated oracle query; no new DFT calculations were executed.",
      "oracle_scope":"All budgets count simulated reads of pre-existing 02 labels, not completed first-principles calculations.",
      "shared_surrogate":"Fold-local Ridge matching M3 transfer__log1p__a10 feature family: A/B/X main effects plus A×X/B×X one-hot interactions; alpha=10; fitted on log1p(V).",
      "strategies":STRATEGIES,"batch_size":BATCH,"rule":"Fold-trained ridge response for nonmetal status; candidates above training-score 95th percentile form rule pool; random fallback after exhaustion.",
      "BO":"Expected improvement for minimization using the shared Bayesian linear Ridge posterior; update after each batch of five.",
      "QUBO":"The one-hot transfer Ridge energy is a quadratic function over valid categorical states; exact enumeration on the held-out allowed states; update and re-solve every five queries.",
      "proxy_metrics":["V<1","V<5"],"true_target":"No V=0 labels in 02/03; 04 labels are hidden; true rare-target hit count and Recall are not estimable from supplied labels.",
      "QUBO_caveat":"Exact enumeration is a solver upper bound for the QUBO baseline, not simulated annealing or SPQC performance. Prior M5 used offline SA and did not submit SPQC.",
      "validation_caveat":"Rows are grouped by (A,B), but 02 has been used in prior model development; these repeated held-out splits are retrospective evidence, not an untouched external test.",
      "interval_caveat":"Pooled Wilson proxy-recall intervals are descriptive because repeated splits overlap; they are not independent-sample confidence intervals.",
      "elapsed_seconds":time.perf_counter()-t_start}
    (OUT/"M6_运行配置与限制.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY_ROWS",len(summary),"TOTAL_SECONDS",round(cfg["elapsed_seconds"],2),flush=True)
    print(summary[summary.budget_simulated_oracle_queries.isin([100,400,800])][["strategy","budget_simulated_oracle_queries","mean_hits_proxy_V_lt1","mean_recall_proxy_V_lt1","mean_hits_proxy_V_lt5","mean_lift_proxy_V_lt1_vs_random"]].to_string(index=False),flush=True)
if __name__=="__main__":main()
