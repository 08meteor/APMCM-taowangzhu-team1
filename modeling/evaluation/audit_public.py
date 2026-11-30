"""Audit saved Q1 predictions against versioned public snapshots; no fitting.

python -m modeling.evaluation.audit_public OFFICIAL_CSV_DIR MATMINER_JSON_GZ CMR_DB
External source URLs, SHA-256 hashes and matching counts are recorded in JSON.
"""
import argparse
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['A', 'B', 'X']
MAT_SHA = 'fc8b44d7213515f9bc2ef3a5a5d3e4b946b321c1311f14c8be31f857b61b10d7'
CMR_SHA = 'ac0bd6d38797c955d1cc999bcb387ae4940d06038f79175b9b2be48d490713f9'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_violation(df):
    deviations = np.column_stack([df.e_form-.21, 1.4-df.gap,
                                 df.gap-3.1, 5.73-df.vbm, df.cbm-4.5])
    df['V'] = np.square(np.maximum(deviations, 0)/.5).sum(axis=1)
    assert np.isfinite(df[['e_form', 'gap', 'vbm', 'cbm', 'V']]).all().all()
    assert len(df) == 18928 and not df.duplicated(KEY).any()
    return df


def read_matminer(path):
    with gzip.open(path, 'rt') as stream:
        raw = json.load(stream)
    families = {'OOO': 'O3', 'NOO': 'NO2', 'FOO': 'FO2', 'NNO': 'N2O',
                'NNN': 'N3', 'OOS': 'O2S', 'FNO': 'FNO'}
    rows = []
    for values in raw['data']:
        row = dict(zip(raw['columns'], values))
        sites = row['structure']['sites']
        rows.append(dict(A=sites[0]['label'], B=sites[1]['label'],
                         X=families[''.join(sorted(s['label'] for s in sites[2:]))],
                         e_form=row['e_form'], gap=row['gap gllbsc'],
                         vbm=row['vbm'], cbm=row['cbm']))
    return add_violation(pd.DataFrame(rows))


def read_cmr(path):
    families = {'O3': 'O3', 'O2N': 'NO2', 'O2F': 'FO2', 'ON2': 'N2O',
                'N3': 'N3', 'O2S': 'O2S', 'OFN': 'FNO'}
    rows = []
    with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True) as db:
        for (text,) in db.execute('SELECT key_value_pairs FROM systems'):
            row = json.loads(text)
            if 'A_ion' not in row:
                continue  # 441 reference structures are not candidate compositions.
            which = 'dir' if row['gllbsc_dir_gap'] <= row['gllbsc_ind_gap'] else 'ind'
            rows.append(dict(A=row['A_ion'], B=row['B_ion'], X=families[row['anion']],
                             e_form=row['heat_of_formation_all'],
                             gap=row['gllbsc_'+which+'_gap'],
                             vbm=row['VB_'+which], cbm=row['CB_'+which]))
    return add_violation(pd.DataFrame(rows))


def draw_audit(ranked, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#284767', 'pdf.fonttype': 42,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25),
                             gridspec_kw={'width_ratios': [1.1, 1]})
    rank = np.arange(1, len(ranked)+1)
    cum = (ranked.V_public == 0).cumsum().to_numpy()
    axes[0].step(np.r_[0, rank[:500]], np.r_[0, cum[:500]], where='post',
                 color='#087F80', lw=1.7, label='Saved LightGBM ranking')
    axes[0].plot([0, 500], [0, 19*500/len(ranked)], '--', color='#284767',
                 label='Uniform random expectation')
    axes[0].axhline(19, color='#aab7bc', ls=':', lw=.9)
    for k, offset in [(50, (10, -17)), (100, (9, -15)), (385, (-75, 9))]:
        axes[0].scatter(k, cum[k-1], color='#087F80', s=22, zorder=3)
        axes[0].annotate(f'{cum[k-1]}/19 at {k}', (k, cum[k-1]),
                         textcoords='offset points', xytext=offset, fontsize=8)
    axes[0].set(xlim=(0, 500), ylim=(0, 21), yticks=[0, 5, 10, 15, 19],
                xlabel='Candidates inspected in file 04', ylabel='Cumulative public V = 0 hits',
                title='(a) Retrospective coverage')
    axes[0].legend(loc='lower right', bbox_to_anchor=(1, .13), frameon=False, fontsize=7.2)
    axes[0].grid(axis='y', color='#dbe4e7', lw=.6)
    zero = ranked.loc[ranked.V_public == 0]
    y = np.arange(len(zero))
    axes[1].hlines(y, 0, zero['rank'], color='#dbe4e7', lw=1)
    axes[1].scatter(zero['rank'], y, color='#284767', s=17)
    axes[1].set(yticks=y, yticklabels=zero.formula, xlim=(0, 420),
                xlabel='Rank in saved Q1 predictions', title='(b) All 19 public zero-violation rows')
    axes[1].invert_yaxis()
    axes[1].tick_params(axis='y', length=0, labelsize=7.5)
    fig.tight_layout(w_pad=2.4)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('official', type=Path)
    parser.add_argument('matminer', type=Path)
    parser.add_argument('cmr', type=Path)
    parser.add_argument('--predictions', type=Path, default=ROOT/'modeling/results/04_predictions.csv')
    parser.add_argument('--out', type=Path, default=ROOT/'modeling/results/public_audit')
    parser.add_argument('--figure', type=Path, default=ROOT/'charts/outputs/public_audit.pdf')
    args = parser.parse_args()
    assert sha(args.matminer) == MAT_SHA and sha(args.cmr) == CMR_SHA
    manifest = json.loads((args.official/'sha256_public.json').read_text())
    files = ['02_castelli_train.csv', '03_castelli_val.csv', '04_castelli_test_holdout.csv']
    hashes = {name: sha(args.official/name) for name in files}
    assert all(hashes[name] == manifest[name] for name in files)
    mat, cmr = read_matminer(args.matminer), read_cmr(args.cmr)
    checks = []
    for name in files[:2]:
        official = pd.read_csv(args.official/name)
        for source, table in [('Matminer', mat), ('CMR raw', cmr)]:
            joined = official.merge(table, on=KEY, suffixes=('_official', '_source'),
                                    validate='one_to_one', how='left')
            assert len(joined) == len(official) and joined.V_source.notna().all()
            checks.append(dict(split=name[:2], source=source, n=len(joined),
                               official_near=int((official.V < 1).sum()),
                               source_near=int((joined.V_source < 1).sum()),
                               **{k+'_mismatches_6dp': int((joined[k+'_official'].round(6)
                                  != joined[k+'_source'].round(6)).sum())
                                  for k in ['e_form', 'gap', 'vbm', 'cbm', 'V']}))
    assert all(item[k+'_mismatches_6dp'] == 0 for item in checks
               if item['source'] == 'Matminer'
               for k in ['e_form', 'gap', 'vbm', 'cbm', 'V'])
    pred_hash = sha(args.predictions)
    pred = pd.read_csv(args.predictions)
    official04 = pd.read_csv(args.official/files[2])
    pd.testing.assert_frame_equal(pred[['id', 'formula']+KEY],
                                  official04[['id', 'formula']+KEY])
    assert len(pred) == 3703 and pred.id.is_unique and np.isfinite(pred.V_hat).all()
    ranked = pred.merge(mat.rename(columns={'V': 'V_public'}), on=KEY,
                        validate='one_to_one').sort_values(['V_hat', 'id']).reset_index(drop=True)
    assert len(ranked) == 3703
    ranked.insert(0, 'rank', np.arange(1, len(ranked)+1))
    ranked['zero_public'] = ranked.V_public == 0
    assert ranked.zero_public.sum() == 19 and (ranked.V_public < 1).sum() == 42
    errors = ranked.V_hat-ranked.V_public
    metrics = dict(n=len(ranked), zero=19, near=42, MAE=float(abs(errors).mean()),
                   RMSE=float(np.sqrt(np.mean(errors**2))),
                   Spearman=float(ranked.V_hat.corr(ranked.V_public, method='spearman')),
                   all_zero_rank=int(ranked.loc[ranked.zero_public, 'rank'].max()),
                   minimum_prediction=float(ranked.V_hat.min()))
    budget = []
    for k in [10, 20, 50, 100, 200, 385, 500]:
        h = int(ranked.head(k).zero_public.sum())
        budget.append(dict(k=k, zero_hits=h, precision=h/k, recall=h/19,
                           near_hits=int((ranked.head(k).V_public < 1).sum()),
                           random_expected_zero=19*k/3703, enrichment=h/(19*k/3703)))
    difference = mat.merge(cmr, on=KEY, suffixes=('_matminer', '_cmr'), validate='one_to_one')
    difference = difference.loc[(difference.V_matminer == 0) != (difference.V_cmr == 0)]
    metadata = dict(audit_date='2026-11-29', public_archive_date='2026-11-28',
                    protocol='Retrospective audit of saved predictions; public archive predates model revision; no fitting or tuning.',
                    sort='V_hat ascending, then official id ascending',
                    matminer_url='https://ndownloader.figshare.com/files/13284197',
                    cmr_url='https://wiki.fysik.dtu.dk/cmr-files/cubic_perovskites.db',
                    matminer_sha256=MAT_SHA, cmr_sha256=CMR_SHA,
                    official_sha256=hashes, predictions_sha256=pred_hash,
                    metrics=metrics, checks=checks)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'audit_manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    ranked.to_csv(args.out/'04_public_audit.csv', index=False, float_format='%.12g')
    ranked.loc[ranked.zero_public].to_csv(args.out/'19_zero_candidates.csv', index=False, float_format='%.12g')
    pd.DataFrame(budget).to_csv(args.out/'topk.csv', index=False, float_format='%.12g')
    pd.DataFrame(checks).to_csv(args.out/'source_checks.csv', index=False)
    difference.to_csv(args.out/'zero_label_source_differences.csv', index=False, float_format='%.12g')
    draw_audit(ranked, args.figure)
    assert sha(args.predictions) == pred_hash
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
