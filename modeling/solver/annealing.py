"""Check integer resolution on legal states and run local full-precision SA."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.core import qubo_matrix_to_ising_matrix

ROOT = Path(__file__).resolve().parents[2]


def run_sa(h, groups, q, offset, optimum, seed):
    opt = SimulatedAnnealingOptimizer(initial_temperature=max(100., 2*abs(h).max()),
            alpha=.99, cutoff_temperature=.001, iterations_per_t=100,
            size_limit=128, rand_seed=seed, process_num=1)
    start = perf_counter()
    spins = np.atleast_2d(opt.solve(h))
    seconds = perf_counter()-start
    bits = np.rint((spins[:,:-1]*spins[:,[-1]]+1)/2).astype(int)
    feasible = np.logical_and.reduce([bits[:,g].sum(axis=1)==1 for g in groups])
    energies = []
    for row in bits[feasible]:
        ix = np.flatnonzero(row)
        energies.append(q[np.ix_(ix,ix)].sum()+offset)
    gap = min(energies)-optimum if energies else np.nan
    return spins, dict(returned=len(spins), feasible=int(sum(feasible)),
                       rate=feasible.mean(), gap=gap, seconds=seconds)


def main(results):
    meta = json.loads((results/'projection.json').read_text())
    records, sweeps = [], []
    for name in ['Q2','Q3']:
        table = pd.read_csv(results/f'{name}_matrix.csv', index_col=0)
        scores = pd.read_csv(results/f'{name}_scores.csv')
        groups = [np.arange(52), np.arange(52,104)]
        names = list(table.columns)
        sides = ['A','B']
        if name == 'Q3':
            groups.append(np.arange(104,107))
            sides.append('X')
        indices = np.column_stack([scores[s].map(lambda e: names.index(s+'_'+e))
                                   for s in sides])
        bits = np.zeros((len(scores), len(names)))
        bits[np.arange(len(scores))[:,None], indices] = 1
        spins = np.column_stack((2*bits-1, np.ones(len(scores))))
        original = table.to_numpy()
        original_penalty = meta[name]['penalty']
        offset = meta[name]['offset']
        legal = original[indices[:,:,None], indices[:,None,:]].sum(axis=(1,2))+offset
        assert np.max(abs(legal-scores.proxy_z)) < 1e-9
        for factor in [1., .3, .1, .03, .01]:
            delta = original_penalty*(factor-1)
            q = original.copy()
            for g in groups:
                q[g,g] -= delta
                i,j = np.triu_indices(len(g), k=1)
                q[g[i],g[j]] += 2*delta
            h, _ = qubo_matrix_to_ising_matrix(q)
            raw = -np.einsum('bi,ij,bj->b', spins, h, spins, optimize=True)
            assert np.ptp(raw-legal) < 1e-8
            rounded = np.rint(h*(127/abs(h).max()))
            energies = -np.einsum('bi,ij,bj->b', spins, rounded, spins, optimize=True)
            tied = energies == energies.min()
            rates, gaps = [], []
            trials = 5 if factor == 1 else 3
            for i in range(trials):
                seed = 20261129+i
                raw_spins, stats = run_sa(h, groups, original, offset, min(legal), seed)
                if factor == 1:
                    records.append(dict(problem=name, seed=seed, **stats))
                    np.save(results/f'{name}_seed_{seed}.npy', raw_spins)
                if i < 3:
                    rates.append(stats['rate'])
                    gaps.append(stats['gap'])
            sweeps.append(dict(problem=name, factor=factor, ties=int(tied.sum()),
                       legal=len(scores), retains_optimum=bool(tied[np.argmin(legal)]),
                       mean_feasible=np.mean(rates),
                       best_gap=np.nanmin(gaps) if np.isfinite(gaps).any() else np.nan))
    pd.DataFrame(records).to_csv(results/'sa_runs.csv', index=False)
    pd.DataFrame(sweeps).to_csv(results/'precision.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'modeling/results')
    main(parser.parse_args().out)
