from pathlib import Path
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.metrics import log_loss
from xgboost import DMatrix

from feature_sets import NESTED, RAW_CSF, PRIMARY_PAIRS, MRI_PAIRS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/binary_csf'
import binary_model as binary
from binary_metrics import auc_pairs, boot_pair, boot_weights, cal


ALGORITHMS = ['XGB', 'Ridge', 'Elastic']
MODELS = ['Cdem', 'Cdem-P', 'Cdem-PC', 'M3', 'M3-CSF', 'M5', 'M5-CSF',
          'M5G', 'M5G-CSF', 'M6', 'M6-CSF']
PAIRS = PRIMARY_PAIRS + [(a, b) for a, b in MRI_PAIRS if a in MODELS and b in MODELS]


class IntracranialRatios(binary.Ratios):
    def transform(self, X):
        result = X.copy()
        assert result.IntracranialVolume.gt(0).all()
        for region in ['Hippocampus', 'Entorhinal', 'Fusiform']:
            result[region + '_icv'] = result[region + 'Volume'] / result.IntracranialVolume
        return result


def load_data():
    model = pd.read_excel(ROOT / 'input/model222.xlsx').rename(columns=RAW_CSF)
    mapping = pd.read_csv(ROOT / 'results/mri_replacement_linkage.csv').set_index('RID')
    assert mapping.index.is_unique and mapping.OVERALLQC.eq('Pass').all()
    X = model[model.ID.isin(mapping.index)].reset_index(drop=True)
    for name in ['HippocampusVolume', 'EntorhinalVolume', 'FusiformVolume',
                 'VentricularVolume', 'GrayMatterVolume', 'IntracranialVolume']:
        X[name] = X.ID.map(mapping[name])
    assert X.ID.is_unique and len(X) == len(mapping)
    y = X.TotalProgression.eq('AD').astype(int).to_numpy()
    for col in ['CVDHis', 'HPHis', 'DMHis', 'HLHis', 'Alcohol', 'Smoking']:
        X[col] = X[col].map({'YES': 1, 'NO': 0})
    X['Gender'] = X.Gender.map({'MAN': 1, 'WOMAN': 0})
    return X, y


def shap_block(pipeline, X, p, name, row_keys):
    matrix = DMatrix(pipeline[:-1].transform(X), nthread=1)
    booster = pipeline.named_steps['model'].get_booster()
    values = booster.predict(matrix, pred_contribs=True)
    margin = booster.predict(matrix, output_margin=True)
    np.testing.assert_allclose(values.sum(axis=1), margin, atol=2e-5, rtol=0)
    np.testing.assert_allclose(expit(margin), p, atol=1e-6, rtol=0)
    columns = pipeline.named_steps['prep'].get_feature_names_out()
    grouped = {}
    for column, value in zip(columns, values[:, :-1].T):
        kind, feature = column.split('__', 1)
        key = feature.split('_', 1)[0] if kind == 'cat' else feature
        grouped[key] = grouped.get(key, 0) + value
    assert set(grouped) == set(NESTED[name])
    data = pd.DataFrame(row_keys).assign(model=name, bias=values[:, -1], margin=margin)
    return data.assign(**grouped)


def run_fold(rep, fold, train, test, X, y):
    binary.Ratios = IntracranialRatios
    binary.SETS.update(NESTED)
    inner = list(binary.StratifiedKFold(binary.INNER, shuffle=True,
        random_state=binary.SEED + 1000 + rep * binary.FOLDS + fold).split(X.iloc[train], y[train]))
    keys = dict(repeat=rep, fold=fold, row_id=test+1, RID=X.ID.iloc[test].to_numpy(), y=y[test])
    predictions, contributions, fits = [], [], []
    for name in MODELS:
        for algorithm in ALGORITHMS:
            search = binary.tune(X.iloc[train], y[train], name, algorithm, inner)
            p = search.predict_proba(X.iloc[test])[:, 1]
            predictions.append(pd.DataFrame(keys).assign(feature_set=name, algorithm=algorithm, prob=p))
            fits.append(dict(repeat=rep, fold=fold, model=name, algorithm=algorithm,
                             inner_auc=search.best_score_, params=str(search.best_params_)))
            if name in ['M6', 'M6-CSF'] and algorithm == 'XGB':
                contributions.append(shap_block(search.best_estimator_, X.iloc[test], p, name, keys))
    return predictions, contributions, fits


def summarize(pred, y):
    weights = boot_weights(y, B=1000)
    summary, contrasts, calibration = [], [], []
    for alg in ALGORITHMS:
        pairs = {}
        for name in MODELS:
            subset = pred[(pred.feature_set == name) & (pred.algorithm == alg)]
            p = subset.pivot(index='repeat', columns='row_id', values='prob').to_numpy()
            pairs[name] = auc_pairs(y, p)
            lo, hi = np.quantile(boot_pair(pairs[name], weights), [.025, .975])
            cal_stats = np.array([cal(y, probabilities)[:2] for probabilities in p]).mean(axis=0)
            summary.append(dict(algorithm=alg, feature_set=name, inputs=len(NESTED[name]),
                auc=pairs[name].mean(), auc_lo=lo, auc_hi=hi, brier=np.mean((p-y)**2),
                log_loss=np.mean([log_loss(y, probabilities) for probabilities in p]),
                calibration_intercept=cal_stats[0], calibration_slope=cal_stats[1]))
            if name == 'M6-CSF':
                for repeat, estimates in subset.groupby('repeat'):
                    bins = pd.qcut(estimates.prob, 4, labels=False, duplicates='drop')
                    for group, scores in estimates.groupby(bins):
                        calibration.append(dict(algorithm=alg, group=group, repeat=repeat,
                                                p=scores.prob.mean(), y=scores.y.mean()))
        for target, reference in PAIRS:
            diff = pairs[target] - pairs[reference]
            lo, hi = np.quantile(boot_pair(diff, weights), [.025, .975])
            contrasts.append(dict(algorithm=alg, model_added=target, model_reference=reference,
                                  delta_auc=diff.mean(), lo=lo, hi=hi))
    result = pd.DataFrame(summary)
    result.to_csv(OUT / 'performance_summary.csv', index=False)
    pd.DataFrame(contrasts).to_csv(OUT / 'paired_increment.csv', index=False)
    cal_bins = pd.DataFrame(calibration)
    assert cal_bins.groupby('algorithm').size().eq(40).all()
    cal_bins.groupby(['algorithm', 'group'], as_index=False)[['p', 'y']].mean().to_csv(
        OUT / 'calibration.csv', index=False)
    print(result.round(4).to_string(index=False), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    jobs = (delayed(run_fold)(rep, fold, train, test, X, y)
            for rep in range(binary.REPEATS)
            for fold, (train, test) in enumerate(binary.StratifiedKFold(binary.FOLDS, shuffle=True,
                random_state=binary.SEED+rep).split(X, y)))
    blocks = Parallel(n_jobs=int(os.environ.get('BINARY_JOBS', '8')), verbose=10, backend='multiprocessing')(jobs)
    pred = pd.concat([block for blocks_in_fold, _, _ in blocks for block in blocks_in_fold], ignore_index=True)
    assert len(pred) == len(y) * len(MODELS) * len(ALGORITHMS) * binary.REPEATS
    assert pred.groupby(['repeat', 'row_id']).fold.nunique().eq(1).all()
    assert not pred.duplicated(['repeat', 'row_id', 'feature_set', 'algorithm']).any()
    pred.to_csv(OUT / 'oof_predictions.csv', index=False)
    pd.DataFrame([row for _, _, fits in blocks for row in fits]).to_csv(OUT / 'fold_fits.csv', index=False)
    shap = pd.concat([block for _, blocks_in_fold, _ in blocks for block in blocks_in_fold], ignore_index=True)
    shap.to_csv(OUT / 'shap_oof.csv', index=False)
    importance = []
    for name, group in shap.groupby('model'):
        avg = group[NESTED[name]].abs().mean()
        importance.extend(dict(model=name, feature=feature, mean_abs_shap=value)
                          for feature, value in avg.items())
    pd.DataFrame(importance).to_csv(OUT / 'shap_importance.csv', index=False)
    summarize(pred, y)


if __name__ == '__main__':
    main()
