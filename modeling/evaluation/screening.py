"""Train/validate the surrogate and predict the supplied holdout rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from modeling.surrogate.models import ROOT, fit_predict, metrics, violation


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    train, valid, hold = [pd.read_csv(next(data.glob(p+'_*')))
                          for p in ['02', '03', '04']]
    grouped = train.A+'|'+train.B
    assert set(grouped).isdisjoint(set(valid.A+'|'+valid.B))
    assert len(set(hold.id)) == len(hold) == 3703 and 'V' not in hold
    for frame in (train, valid):
        d = np.stack([frame.e_form-.21, 1.4-frame.gap, frame.gap-3.1,
                      5.73-frame.vbm, frame.cbm-4.50])
        recomputed = (np.maximum(d, 0)**2).sum(axis=0)/.25
        assert np.max(abs(recomputed-frame.V)) < 1.1e-5
    folds = [(train.iloc[a], train.iloc[b]) for a,b in
             GroupKFold(3).split(train, groups=grouped)]
    records, budgets = [], []
    for kind in ['Ridge', 'Ridge-AB', 'LightGBM', 'XGBoost']:
        flags = [False, True] if kind in ('LightGBM', 'XGBoost') else [False]
        for physical in flags:
            for i, (fit, test) in enumerate([*folds, (train, valid)]):
                predictions = fit_predict(fit, [test], kind, physical)[0]
                records.append(dict(model=kind, physical=physical, fold=i+1,
                                    split='03' if i == 3 else '02',
                                    **metrics(test.V, predictions)))
                if i == 3 and kind == 'LightGBM' and physical:
                    comparison = test[['id', 'V']].copy()
                    comparison['V_hat'] = violation(predictions)
                    comparison.to_csv(out/'03_validation_predictions.csv', index=False)
                    ranking = test.iloc[np.argsort(predictions, kind='stable')]
                    for b in [10, 25, 50, 100, 250]:
                        n = int((ranking.V.iloc[:b] < 1).sum())
                        budgets.append(dict(budget=b, hits=n,
                                       expected_random=b*(test.V < 1).mean()))
    pd.DataFrame(records).to_csv(out/'validation.csv', index=False)
    pd.DataFrame(budgets).to_csv(out/'screening_budget.csv', index=False)
    pred = fit_predict(train, [hold], 'LightGBM', True)[0]
    holdout = hold[['id', 'formula', 'A', 'B', 'X']].copy()
    holdout['V_hat'] = violation(pred)
    holdout.to_csv(out/'04_predictions.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'modeling/results')
    args = parser.parse_args()
    main(args.data, args.out)
