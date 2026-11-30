"""Composition-only design matrices, regressors and screening metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
ELEMENTS_PATH = ROOT / 'modeling/features/pubchem_elements.csv'
FAMILIES = ['O3', 'NO2', 'FO2', 'N2O', 'N3', 'O2S', 'FNO']
PROPERTIES = ['AtomicNumber', 'Electronegativity', 'AtomicRadius',
              'IonizationEnergy', 'ElectronAffinity']
ELEMENTS = pd.read_csv(ELEMENTS_PATH).set_index('Symbol')
ELEMENTS = ELEMENTS[PROPERTIES].apply(pd.to_numeric, errors='coerce')


def categories(df, elements, include_ab=False):
    lookup = {e: i for i, e in enumerate(elements)}
    a = df.A.map(lookup).to_numpy(dtype=int)
    b = df.B.map(lookup).to_numpy(dtype=int)
    x = df.X.map(FAMILIES.index).to_numpy(dtype=int)
    if include_ab:
        indices = [a, 52+b, 104+x, 111+52*a+b, 2815+7*a+x, 3179+7*b+x]
        width = 3543
    else:
        indices = [a, 52+b, 104+x, 111+7*a+x, 475+7*b+x]
        width = 839
    values = np.column_stack(indices)
    n, k = values.shape
    return csr_matrix((np.ones(n*k, dtype=np.float32), values.ravel(),
                       np.arange(0, n*k+1, k)), shape=(n, width))


def descriptors(df):
    columns = {}
    for side in ['A', 'B']:
        for prop in PROPERTIES:
            columns[side+prop] = df[side].map(ELEMENTS[prop]).to_numpy()
    for prop in PROPERTIES:
        a, b = columns['A'+prop], columns['B'+prop]
        columns['diff'+prop] = np.abs(a-b)
        columns['mean'+prop] = (a+b)/2
    return pd.DataFrame(columns, index=df.index)


def fit_predict(training, targets, kind, physical=False):
    elements = sorted(set(training.A) | set(training.B))
    assert len(elements) == 52
    include_ab = kind == 'Ridge-AB'
    parts = [training, *targets]
    matrices = [categories(d, elements, include_ab) for d in parts]
    if kind.startswith('Ridge'):
        estimator = Ridge(alpha=10, solver='lsqr', tol=1e-5, max_iter=2000)
    else:
        common = dict(n_estimators=350, learning_rate=.035, reg_lambda=3,
                      colsample_bytree=.9, subsample=.85, n_jobs=2,
                      random_state=20261129)
        if kind == 'LightGBM':
            estimator = LGBMRegressor(**common, num_leaves=15,
                                      min_child_samples=40, verbosity=-1)
        else:
            estimator = XGBRegressor(**common, max_depth=4, min_child_weight=10,
                                     tree_method='hist')
        matrices = [np.column_stack((m.toarray(), (d.A == d.B).astype(int)))
                    for m, d in zip(matrices, parts)]
        if physical:
            imp = SimpleImputer(strategy='median', add_indicator=True,
                                keep_empty_features=True)
            imp.fit(descriptors(training))
            matrices = [np.hstack((m, imp.transform(descriptors(d))))
                        for m, d in zip(matrices, parts)]
    estimator.fit(matrices[0], np.log1p(training.V))
    return [estimator.predict(m) for m in matrices[1:]]


def violation(z):
    return np.expm1(np.clip(z, 0, 30))


def metrics(labels, z):
    actual = np.asarray(labels)
    predicted = violation(z)
    order = np.argsort(predicted, kind='stable')
    return dict(mae=np.mean(abs(actual-predicted)),
                rmse=np.sqrt(np.mean((actual-predicted)**2)),
                spearman=spearmanr(actual, predicted).statistic,
                hits50=int((actual[order[:50]] < 1).sum()))
