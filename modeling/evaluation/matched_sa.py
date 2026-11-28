"""Repeat M6's 20 grouped splits with a Metropolis annealer on allowed Q3 states."""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TEMPERATURES = np.repeat(np.geomspace(0.5, 0.01, 48), 2)
METHOD = "本地可行态SA"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path):
    spec = importlib.util.spec_from_file_location("contest_m6", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def anneal(remaining, eligible, neighbours, energy, rng):
    """Symmetric proposals: global candidate or X within the same ordered pair."""
    nsteps = len(TEMPERATURES)
    current = int(rng.choice(remaining))
    best = current
    cur_e = best_e = energy(current)
    global_moves = rng.choice(remaining, size=nsteps)
    x_moves = rng.integers(3, size=nsteps)
    use_global, accepts = rng.random((2, nsteps))
    accepted_moves = invalid = self_loops = 0
    for t, candidate, x, u, v in zip(TEMPERATURES, global_moves, x_moves, use_global, accepts):
        trial = int(candidate if u < 0.5 else neighbours[current, x])
        if not eligible[trial]:
            invalid += 1
            continue
        if trial == current:
            self_loops += 1
            continue
        value = energy(trial)
        if value < best_e:
            best, best_e = trial, value
        if value <= cur_e or v < np.exp((cur_e - value) / t):
            current, cur_e = trial, value
            accepted_moves += 1
    return best, best_e, current, accepted_moves, invalid, self_loops


def run(root, out):
    tstart = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    m6file = root/'modeling/evaluation/budget_replay.py'
    m = load_module(m6file)
    src = root/'data/raw/02_castelli_train.csv'
    assert sha(src) == json.loads((src.parent/'sha256_public.json').read_text())[src.name]
    df = pd.read_csv(src, dtype={'id':str})
    q3 = df[df.X.isin(m.X_KEEP)].reset_index(drop=True)
    groups = (df.A+'|'+df.B)
    qgroups = (q3.A+'|'+q3.B)
    pairs = np.array(sorted(set(qgroups)))
    elements = sorted(set(df.A)|set(df.B))
    hist = root/'modeling/results/cost/tables'
    reference_order = pd.read_csv(hist/'M6_逐次查询记录.csv',dtype={'id':str}).query("strategy=='随机'")
    baseline = pd.read_csv(hist/'M6_逐种子预算回放.csv')
    profiles = pd.read_csv(hist/'M6_分组留出与候选池.csv').set_index('seed')
    trace, reads, budgets, folds = [], [], [], []
    for rep, seed in enumerate(m.SEEDS, 1):
        permutation = pairs.copy()
        np.random.default_rng(seed).shuffle(permutation)
        held = set(permutation[:round(0.20*len(pairs))])
        train = df.loc[~groups.isin(held)]
        pool = q3.loc[qgroups.isin(held)].reset_index(drop=True)
        ap = m.transfer_indices(pool,elements)
        start=time.perf_counter()
        beta, inv = m.fit_transfer(m.transfer_indices(train,elements),np.log1p(train.V),train.gap.gt(0))
        fit_s=time.perf_counter()-start
        pool_ids = pool.id.to_numpy()
        expected_order = np.random.default_rng(seed+10000*rep).permutation(len(pool))[:max(m.BUDGETS)]
        assert pool_ids[expected_order].tolist() == reference_order.loc[reference_order.seed.eq(seed)].sort_values('query_rank').id.tolist()
        assert len(pool)==profiles.loc[seed,'oracle_pool_rows_Q3'] and len(train)==profiles.loc[seed,'initial_labeled_rows_all_X']
        neighbours=pool.groupby(['A','B'],sort=False).indices
        lookup=np.empty((len(pool),3),dtype=int)
        for labels in neighbours.values():
            assert len(labels)==3
            lookup[labels]=labels
        aval=pool.A.to_numpy(); bval=pool.B.to_numpy(); xval=pool.X.to_numpy()
        element_index={e:i for i,e in enumerate(elements)}
        eligible=np.ones(len(pool),dtype=bool)
        fold_trace=[]; fit_update=sa_secs=audit_secs=0.; total_scores=0
        for start_ix in range(0,max(m.BUDGETS),m.BATCH):
            batch=[]; cache={}
            def energy(ix):
                if ix not in cache:
                    cache[ix]=float(beta[ap[ix],0].sum())
                return cache[ix]
            def local_rng(query):
                return np.random.default_rng(np.random.SeedSequence([seed,query,107]))
            for j in range(m.BATCH):
                rank=start_ix+j+1
                t0=time.perf_counter()
                rem=np.flatnonzero(eligible)
                n_before=len(cache)
                selected,best,terminal,accept,bad,self_loops=anneal(rem,eligible,lookup,energy,local_rng(rank))
                eligible[selected]=False
                run_s=time.perf_counter()-t0;sa_secs+=run_s
                batch.append(selected)
                # Separate, read-only exact oracle on the predicted score. The policy never sees it.
                t0=time.perf_counter()
                exact_scores=m.predict(ap[rem],beta[:,0])
                gap=best-float(exact_scores.min())
                assert gap>=-1e-10 and abs(best-exact_scores[np.searchsorted(rem,selected)])<1e-10
                audit_secs+=time.perf_counter()-t0
                bits=['0']*107
                for i in (element_index[aval[selected]],52+element_index[bval[selected]],104+m.X_ORDER.index(xval[selected])): bits[i]='1'
                reads.append(dict(seed=seed,query_rank=rank,batch=start_ix//m.BATCH+1,id=pool_ids[selected],bitstring=''.join(bits),terminal_id=pool_ids[terminal],best_log1p=best,feasible_exact_log1p=float(exact_scores.min()),objective_gap=max(0.,gap),eligible_count=len(rem),proposals=len(TEMPERATURES),accepted_moves=accept,ineligible_rejections=bad,self_proposals=self_loops,new_score_evaluations=len(cache)-n_before,sa_wall_seconds=run_s))
            total_scores+=len(cache)
            # Only after all five decisions are frozen does the simulated oracle reveal labels.
            revealed=pool.iloc[batch]
            for j,r in enumerate(revealed.itertuples(index=False),1):
                fold_trace.append(dict(seed=seed,strategy=METHOD,query_rank=start_ix+j,id=r.id,formula=r.formula,A=r.A,B=r.B,X=r.X,V_revealed_after_query=r.V,gap_revealed_after_query=r.gap))
            t0=time.perf_counter(); beta,inv=m.update_model(ap[batch],np.log1p(revealed.V),revealed.gap.gt(0),beta,inv);fit_update+=time.perf_counter()-t0
            k=start_ix+m.BATCH
            if k in m.BUDGETS:
                v=np.array([row['V_revealed_after_query'] for row in fold_trace])
                one,five=int((v<1).sum()),int((v<5).sum())
                d1,d5=int(profiles.loc[seed,'oracle_pool_proxy_V_lt1']),int(profiles.loc[seed,'oracle_pool_proxy_V_lt5'])
                budgets.append(dict(seed=seed,strategy=METHOD,budget_simulated_oracle_queries=k,hits_proxy_V_lt1=one,hits_proxy_V_lt5=five,recall_proxy_V_lt1=one/d1 if d1 else None,recall_proxy_V_lt5=five/d5 if d5 else None,simulated_label_reads=k,sa_chains=k,proposals=k*len(TEMPERATURES),surrogate_score_evaluations=total_scores,fit_seconds=fit_s,update_seconds=fit_update,sa_wall_seconds=sa_secs,exact_audit_seconds=audit_secs))
        assert len({row['id'] for row in fold_trace})==max(m.BUDGETS)
        assert len(set(train.A+'|'+train.B)&held)==0
        trace.extend(fold_trace)
        folds.append(dict(seed=seed,train_groups=len(pairs)-len(held),pool_groups=len(held),pool_rows=len(pool),train_rows=len(train),pool_ids_order_sha256=hashlib.sha256(('\n'.join(pool_ids)+'\n').encode()).hexdigest(),m6_random_query_ids_matched=len(expected_order)))
        print(f'Fold {rep}/{len(m.SEEDS)} done',flush=True)
    budget_col='budget_simulated_oracle_queries'
    s=pd.DataFrame(budgets); exact=baseline[baseline.strategy=='QUBO精确枚举']; random=baseline[baseline.strategy=='随机']
    key=['seed',budget_col]; cols=['hits_proxy_V_lt1','hits_proxy_V_lt5']
    paired=s.merge(exact[key+cols].rename(columns={c:'exact_'+c for c in cols}),on=key,validate='one_to_one').merge(random[key+cols].rename(columns={c:'random_'+c for c in cols}),on=key,validate='one_to_one')
    for c in cols: paired['sa_minus_exact_'+c]=paired[c]-paired['exact_'+c]
    summary=paired.groupby(budget_col)[cols+['exact_'+c for c in cols]+['random_'+c for c in cols]+['sa_minus_exact_'+c for c in cols]+['recall_proxy_V_lt1','recall_proxy_V_lt5','sa_wall_seconds','proposals','surrogate_score_evaluations']].mean().reset_index()
    for filename,data in [('SA_逐次标签查询.csv',pd.DataFrame(trace)),('SA_逐链原始结果.csv',pd.DataFrame(reads)),('SA_逐种子配对结果.csv',paired),('SA_预算对照汇总.csv',summary),('SA_候选池校验.csv',pd.DataFrame(folds))]:
        data.to_csv(out/filename,index=False,encoding='utf-8-sig')
    conf=dict(method=METHOD,energy='Fold-local M6 transfer Ridge one-hot quadratic log1p score on admissible states. Each chain has one random start. Best visited state is returned. No projection/repair or full-pool ranking in selection.',proposal='50% uniform remaining admissible candidate, 50% uniform X of current (A,B). Ineligible X/self proposals are self-loops.',temperatures='48 log-spaced temperatures 0.5 to 0.01 (log1p score units), two Metropolis proposals each. Fixed before running.',scope='Eligible-state local SA. Feasibility is enforced by construction; not indicative of unconstrained bit-flip or hardware feasibility. Cost budget is unique simulated 02-label queries. Timing measures just this machine.',rng='numpy default_rng(SeedSequence([M6 split seed, one-based query rank, 107]))',queries=len(trace),folds=len(folds),paired_rows=len(paired),proposals=len(trace)*len(TEMPERATURES),new_dft_calls=0,spqc_tasks_in_this_replay=0,wall_seconds=time.perf_counter()-tstart,input_sha256={str(p.relative_to(root)):sha(p) for p in [src,m6file,hist/'M6_逐次查询记录.csv',hist/'M6_逐种子预算回放.csv',hist/'M6_分组留出与候选池.csv']})
    (out/'SA_运行配置.json').write_text(json.dumps(conf,ensure_ascii=False,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    run(args.project,args.output)
