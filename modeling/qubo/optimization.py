"""Build and exhaustively check the pairwise one-hot QUBOs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from kaiwu.core import Binary, QuboModel, ndarray, quicksum
from scipy.stats import spearmanr

from modeling.surrogate.models import ROOT, fit_predict, violation


def build(pool, teacher, elements, families):
    n = len(elements)
    size = 2*n + (len(families) if len(families) > 1 else 0)
    groups = [np.arange(n), np.arange(n, 2*n)]
    a = pool.A.map(elements.index).to_numpy()
    b = pool.B.map(elements.index).to_numpy()
    k = pool.X.map(families.index).to_numpy()
    grid = np.full((n, n, len(families)), np.nan)
    grid[a,b,k] = teacher
    assert np.isfinite(grid).all() and grid.size == len(pool)
    mean = grid.mean()
    ma = grid.mean(axis=(1,2))-mean
    mb = grid.mean(axis=(0,2))-mean
    mx = grid.mean(axis=(0,1))-mean
    ab = grid.mean(axis=2)-mean-ma[:,None]-mb[None,:]
    ax = grid.mean(axis=1)-mean-ma[:,None]-mx[None,:]
    bx = grid.mean(axis=0)-mean-mb[:,None]-mx[None,:]
    projection = (mean + ma[:,None,None] + mb[None,:,None] + mx[None,None,:]
                  + ab[:,:,None] + ax[:,None,:] + bx[None,:,:])
    proxy = projection[a,b,k]
    q = np.zeros((size,size))
    q[groups[0],groups[0]], q[groups[1],groups[1]] = ma, mb
    q[:n,n:2*n] = ab
    active = [a, b+n]
    names = ['A_'+e for e in elements] + ['B_'+e for e in elements]
    if len(families) > 1:
        groups.append(np.arange(2*n, size))
        q[groups[2],groups[2]] = mx
        q[:n,2*n:], q[n:2*n,2*n:] = ax, bx
        active.append(k+2*n)
        names.extend('X_'+f for f in families)
    active = np.column_stack(active)
    absolute = abs(q)
    flip_bound = (absolute+absolute.T-np.diag(absolute.diagonal())).sum(axis=1)
    penalty = 1.05*max(flip_bound) + 1e-8
    for g in groups:
        q[g,g] -= penalty
        i, j = np.triu_indices(len(g), k=1)
        q[g[i],g[j]] += 2*penalty
    offset = mean+len(groups)*penalty
    energy = q[active[:,:,None], active[:,None,:]].sum(axis=(1,2))+offset
    err = float(max(abs(energy-proxy)))
    assert err < 1e-9

    variables = ndarray(size, 'u', Binary)
    terms = [float(q[i,i])*variables[i] if i == j else
             float(q[i,j])*variables[i]*variables[j]
             for i,j in zip(*np.nonzero(q))]
    sdk = QuboModel()
    sdk.set_objective(quicksum(terms))
    order_map = sdk.get_variables()
    width = len(str(size-1))
    order = [order_map[f'u[{i:0{width}d}]'] for i in range(size)]
    assert np.allclose(sdk.get_matrix()[np.ix_(order,order)], q)
    return pd.DataFrame(q, index=names, columns=names), proxy, dict(
        penalty=penalty, offset=offset, max_encoding_error=err,
        rmse=np.sqrt(np.mean((teacher-proxy)**2)),
        max_error=max(abs(teacher-proxy)), rho=spearmanr(teacher,proxy).statistic,
        overlap50=len(set(np.argsort(teacher, kind='stable')[:50]) &
                      set(np.argsort(proxy, kind='stable')[:50])),
        teacher_regret=teacher[np.argmin(proxy)]-teacher.min())


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    def read(prefix):
        return pd.read_csv(next(data.glob(prefix+'_*')))
    train = pd.concat([read('02'), read('03')], ignore_index=True)
    elements = sorted(set(train.A) | set(train.B))
    pools = [read('07'), read('08')]
    predictions = fit_predict(train, pools, 'LightGBM', True)
    metadata = {}
    shortlists = []
    for q, pool, z, families, blind in zip(
            ['Q2','Q3'], pools, predictions, [['NO2'],['O3','NO2','FO2']],
            [read('11'), read('12')]):
        matrix, proxy, report = build(pool, z, elements, families)
        matrix.to_csv(out/f'{q}_matrix.csv')
        scores = pool[['id','formula','A','B','X']].copy()
        scores['teacher_z'], scores['proxy_z'] = z, proxy
        scores['teacher_V'], scores['proxy_V'] = violation(z), violation(proxy)
        scores['blind'] = scores.id.isin(blind.id)
        assert scores.blind.sum() == len(blind)
        scores.to_csv(out/f'{q}_scores.csv', index=False)
        shortlist = scores.nsmallest(5, 'teacher_z').copy()
        shortlist['public_V'] = shortlist.id.map(train.set_index('id').V)
        assert shortlist.public_V.isna().equals(shortlist.blind)
        shortlist['problem'] = q
        shortlists.append(shortlist)
        metadata[q] = report
    pd.concat(shortlists).to_csv(out/'shortlist_check.csv', index=False)
    (out/'projection.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'modeling/results')
    args = parser.parse_args()
    main(args.data, args.out)
