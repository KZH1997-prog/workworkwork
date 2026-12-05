"""Fit the primary clinical reference and the CDR-based reference in each prepared cohort.

Every model goes through the shared nested cross-validation function with the same seeds, so models
within a cohort share participants and folds and their paired differences are directly comparable.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import landmark_models as lm
import scale_csf
from feature_sets import DEMO, COG, RAW_CSF
from longitudinal import OUT, evaluate

DRAWS = int(os.environ.get('BOOT_DRAWS', '1000'))
PRIMARY = 'Primary reference'
PRIMARY_CDR = 'Primary reference with CDR-SB'
CDR = 'CDR reference'
MMSE_ONLY = 'Demographics/history with MMSE'
FAQ_RAVLT = 'FAQ and RAVLT with MMSE'
STATE = {}


def encode(df, specs, always_categorical=()):
    fields = list(dict.fromkeys(sum(specs.values(), [])))
    assert df[fields].notna().all().all()
    categorical = [c for c in fields if c in always_categorical or not pd.api.types.is_numeric_dtype(df[c])]
    encoded = pd.get_dummies(df[fields], columns=categorical, dtype=float, drop_first=True)
    design = {name: encoded[[col for col in encoded if col in inputs or any(
        col.startswith(c + '_') and c in inputs for c in categorical)]].to_numpy(float) for name, inputs in specs.items()}
    assert all(np.isfinite(v).all() for v in design.values())
    return design, categorical


def bootstrap(draw):
    df, design, models = STATE['df'], STATE['design'], STATE['models']
    rng = np.random.default_rng(831021 + draw)
    mult = rng.multinomial(len(df), np.full(len(df), 1 / len(df)))
    out, _ = evaluate(df, design, models, 10, mult, 99121 + 100 * draw)
    return out.groupby('model').mean(numeric_only=True).drop(columns='repeat').assign(draw=draw).reset_index()


def run(label, df, design, models, pairs, note):
    STATE.update(df=df, design=design, models=models)
    estimates, _ = evaluate(df, design, models, 10, np.ones(len(df), dtype=int), 261112, calibrate=True)
    point = estimates.groupby('model').mean(numeric_only=True).drop(columns='repeat').reindex(models)
    path = OUT / f'crossfit_{label}_bootstrap.csv'
    rows = [pd.read_csv(path)] if path.exists() else []
    todo = [d for d in range(DRAWS) if not rows or d not in set(rows[0].draw)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('BOOT_JOBS', '8'))) as pool:
        for count, row in enumerate(pool.map(bootstrap, todo, chunksize=2), 1):
            rows.append(row)
            if count % 200 == 0:
                pd.concat(rows, ignore_index=True).to_csv(path, index=False)
                print(f'{label}: {count} of {len(todo)} draws', flush=True)
    boot = pd.concat(rows, ignore_index=True)
    boot.to_csv(path, index=False)
    intervals, contrasts = [], []
    for metric in ('AUC', 'Brier', 'Log loss'):
        pivot = boot.pivot(index='draw', columns='model', values=metric).loc[:, list(models)]
        assert len(pivot) == DRAWS and pivot.notna().all().all()
        for model in models:
            lo, hi = pivot[model].quantile([.025, .975])
            intervals.append(dict(cohort=label, model=model, metric=metric,
                                  estimate=point.at[model, metric], lo=lo, hi=hi))
        for target, reference in pairs:
            lo, hi = (pivot[target] - pivot[reference]).quantile([.025, .975])
            contrasts.append(dict(cohort=label, target=target, reference=reference, metric=metric,
                                  estimate=point.at[target, metric] - point.at[reference, metric], lo=lo, hi=hi))
    point = point.assign(cohort=label, n=len(df), inputs=[len(STATE['specs'][m]) for m in models],
                         columns=[design[m].shape[1] for m in models])
    return point.reset_index(), pd.DataFrame(intervals), pd.DataFrame(contrasts)


def main():
    summary = {}
    points, intervals, contrasts = [], [], []

    data, _, _ = lm.analysis_data()
    specs_a = {PRIMARY: DEMO + lm.SCORES, PRIMARY_CDR: DEMO + lm.SCORES + ['CDRSB'],
               CDR: DEMO + COG, MMSE_ONLY: DEMO + ['MMSE']}
    design_a, categorical_a = encode(data, specs_a, ('Race', 'Marriage'))
    STATE['specs'] = specs_a
    p, i, c = run('primary', data, design_a, list(specs_a), [(PRIMARY, CDR), (PRIMARY_CDR, CDR),
                                                             (PRIMARY_CDR, PRIMARY), (PRIMARY, MMSE_ONLY)], '')
    points.append(p), intervals.append(i), contrasts.append(c)
    summary['primary'] = {'n': int(len(data)), 'categorical': categorical_a}

    linked = pd.read_csv(OUT / 'cohort_linked.csv').rename(columns=RAW_CSF)
    scales = pd.read_csv(OUT / 'landmark_cohort.csv', usecols=['ID', 'FAQTOTAL', 'AVDEL30MIN'])
    linked = linked.merge(scales, on='ID', how='left', validate='one_to_one')
    summary['linked'] = {'n': int(len(linked)), 'with_faq_ravlt': int(linked.FAQTOTAL.notna().sum()),
                         'without_faq_ravlt': sorted(int(v) for v in linked.loc[linked.FAQTOTAL.isna(), 'ID'])}
    specs_b = {CDR: DEMO + COG}
    STATE['specs'] = specs_b
    design_b, categorical_b = encode(linked, specs_b)
    p, i, c = run('linked_120', linked, design_b, [CDR], [], '')
    points.append(p), intervals.append(i), contrasts.append(c)
    summary['linked']['categorical'] = categorical_b

    both = linked.loc[linked.FAQTOTAL.notna()].reset_index(drop=True)
    specs_c = {CDR: DEMO + COG, PRIMARY: DEMO + ['FAQTOTAL', 'AVDEL30MIN']}
    STATE['specs'] = specs_c
    design_c, _ = encode(both, specs_c)
    p, i, c = run('linked_119', both, design_c, list(specs_c), [(PRIMARY, CDR)], '')
    points.append(p), intervals.append(i), contrasts.append(c)

    cohort, design_scales, cohort_summary = scale_csf.load_data()
    specs_d = {CDR: scale_csf.MODELS['CDR'], FAQ_RAVLT: scale_csf.MODELS['FAQ-RAVLT'],
               PRIMARY: DEMO + ['FAQTOTAL', 'AVDEL30MIN']}
    STATE['specs'] = specs_d
    design_d, categorical_d = encode(cohort, specs_d)
    p, i, c = run('scale_replacement', cohort, design_d, list(specs_d),
                  [(PRIMARY, CDR), (FAQ_RAVLT, CDR), (PRIMARY, FAQ_RAVLT)], '')
    points.append(p), intervals.append(i), contrasts.append(c)
    summary['scale_replacement'] = {'n': int(len(cohort)), 'categorical': categorical_d, **cohort_summary}

    point = pd.concat(points, ignore_index=True)
    point.to_csv(OUT / 'crossfit_performance.csv', index=False)
    pd.concat(intervals, ignore_index=True).to_csv(OUT / 'crossfit_intervals.csv', index=False)
    pd.concat(contrasts, ignore_index=True).to_csv(OUT / 'crossfit_contrasts.csv', index=False)

    previous = pd.read_csv(OUT / 'previous_complementary' / 'longitudinal_summary.csv')
    previous_scale = pd.read_csv(OUT / 'previous_complementary' / 'scale_csf_performance.csv', index_col='model')
    reproduced = {
        'linked_120_cdr_reference': {'now': float(point.loc[point.cohort.eq('linked_120'), 'AUC'].iloc[0]),
                                     'reported': float(previous.loc[previous.scenario.eq('linked') & previous.model.eq('Cdem'), 'AUC'].iloc[0])},
        'scale_cdr_reference': {'now': float(point.loc[point.cohort.eq('scale_replacement') & point.model.eq(CDR), 'AUC'].iloc[0]),
                                'reported': float(previous_scale.at['CDR', 'AUC'])},
        'scale_faq_ravlt': {'now': float(point.loc[point.cohort.eq('scale_replacement') & point.model.eq(FAQ_RAVLT), 'AUC'].iloc[0]),
                            'reported': float(previous_scale.at['FAQ-RAVLT', 'AUC'])},
        'primary_reference': {'now': float(point.loc[point.cohort.eq('primary') & point.model.eq(PRIMARY), 'AUC'].iloc[0]),
                              'reported': float(pd.read_csv(OUT / 'landmark_performance.csv', index_col='model').at['Clinical | No CDR-SB', 'AUC'])},
    }
    summary['reproduction_of_reported_values'] = reproduced
    (OUT / 'crossfit_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(point[['cohort', 'model', 'n', 'inputs', 'AUC', 'Brier']].round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
