"""Estimate three-year discrimination and calibration at the MRI landmark."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import numpy as np
import pandas as pd

from feature_sets import DEMO
from longitudinal import OUT, evaluate
from scale_csf import extract

ROOT = OUT.parent
LEVELS = ('Clinical', 'Plasma', 'MRI', 'PHS')
SCORES = ['AVDEL30MIN', 'FAQTOTAL']
PANELS = ((), ('PlasmaPTAU181', 'PlasmaNFL'), ('Hippocampus_icv',), ('PHS',))
MODELS = {}
for label, cdr in [('No CDR-SB', []), ('With CDR-SB', ['CDRSB'])]:
    fields = DEMO + SCORES + cdr
    for level, panel in zip(LEVELS, PANELS):
        fields = fields + list(panel)
        MODELS[f'{level} | {label}'] = fields

CONTRASTS = [
    (f'{target} | {label}', f'{reference} | {label}')
    for label in ('No CDR-SB', 'With CDR-SB')
    for target, reference in zip(LEVELS[1:], LEVELS)
] + [
    (f'{level} | With CDR-SB', f'{level} | No CDR-SB') for level in LEVELS
]


def analysis_data():
    plasma = pd.read_csv(OUT/'cohort_nfl.csv', parse_dates=['index_date', 'base', 'end', 'cdr', 'nfl', 'ptau'])
    scans = pd.read_csv(ROOT/'input/mri_scan_inputs.csv', parse_dates=['scan_date'])
    assert plasma.ID.is_unique and scans.RID.is_unique
    assert scans.OVERALLQC.eq('Pass').all()
    mri_fields = ['RID', 'scan_date', 'HippocampusVolume', 'IntracranialVolume']
    data = plasma.drop(columns=['HippocampusVolume', 'IntracranialVolume'], errors='ignore')
    data = data.merge(scans[mri_fields], left_on='ID', right_on='RID', validate='one_to_one')
    assert (data.scan_date-data.base).dt.days.abs().le(180).all()
    assert data[['HippocampusVolume', 'IntracranialVolume']].gt(0).all().all()
    data['Hippocampus_icv'] = data.HippocampusVolume / data.IntracranialVolume
    timed = data[['base', 'nfl', 'ptau']].max(axis=1)
    assert timed.eq(data.index_date).all()
    data['index_date'] = data[['base', 'nfl', 'ptau', 'scan_date']].max(axis=1)
    assert data.cdr.le(data.index_date).all()
    with ZipFile(ROOT/'input/cognitive_assessments.zip') as archive:
        faq, _ = extract(archive, 'FAQ_', 'FAQTOTAL', 30, data)
        memory, _ = extract(archive, 'NEUROBAT_', 'AVDEL30MIN', 15, data)
    has_followup = data.end.gt(data.index_date)
    data = data.join(faq, on='ID', validate='one_to_one').join(memory, on='ID', validate='one_to_one')
    fields = list(dict.fromkeys(field for model in MODELS.values() for field in model))
    complete = data[fields].notna().all(axis=1)
    counts = {
        'timed_plasma': len(plasma), 'eligible_mri': len(data),
        'followup_after_landmark': int(has_followup.sum()),
        'missing_predictors_after_landmark': int((has_followup & ~complete).sum()),
    }
    data = data.loc[has_followup & complete].reset_index(drop=True)
    data['time'] = (data.end-data.index_date).dt.days / 365.25
    counts.update(
        n=len(data), events=int(data.event.sum()),
        events_3y=int((data.event.eq(1) & data.time.le(3)).sum()),
        early_censored=int((data.event.eq(0) & data.time.le(3)).sum()),
        landmark_delay_days=[int(v) for v in (data.index_date-data.base).dt.days.agg(['min','max'])],
        faq_gap_days=[int(v) for v in data.FAQTOTAL_gap.agg(['min','max'])],
        ravlt_gap_days=[int(v) for v in data.AVDEL30MIN_gap.agg(['min','max'])],
    )
    categories = [field for field in fields if field in ('Race','Marriage') or
                  not pd.api.types.is_numeric_dtype(data[field])]
    encoded = pd.get_dummies(data[fields], columns=categories, dtype=float, drop_first=True)
    design = {
        name: encoded[[col for col in encoded if col in inputs or any(
            col.startswith(cat + '_') and cat in inputs for cat in categories)]].to_numpy(float)
        for name, inputs in MODELS.items()
    }
    assert len(MODELS) == 8 and data.ID.is_unique and data.time.gt(0).all()
    assert all(np.isfinite(values).all() for values in design.values())
    return data, design, counts


def initialize(data, matrices):
    global cohort, design
    cohort, design = data, matrices


def bootstrap(draw):
    rng = np.random.default_rng(831021 + draw)
    weights = rng.multinomial(len(cohort), np.full(len(cohort), 1 / len(cohort)))
    estimates, _ = evaluate(cohort, design, MODELS, 10, weights, 99121 + 100 * draw)
    return estimates.groupby('model').mean(numeric_only=True).drop(columns='repeat').assign(draw=draw).reset_index()


def estimate(data, design, counts):
    estimates, predictions = evaluate(data, design, MODELS, 10, np.ones(len(data), dtype=int),
                                      261112, calibrate=True)
    oof = pd.concat(predictions, ignore_index=True)
    assert len(oof) == len(data) * len(MODELS) * 10
    assert not oof.duplicated(['ID','model','repeat']).any()
    assert oof.groupby(['ID','repeat'])[['fold','y','ipcw']].nunique().eq(1).all().all()
    estimates.to_csv(OUT/'landmark_repeats.csv', index=False)
    oof.to_csv(OUT/'landmark_oof.csv', index=False)
    data.to_csv(OUT/'landmark_cohort.csv', index=False)
    (OUT/'landmark_counts.json').write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts), flush=True)


def sensitivity(data, design):
    scenarios = [
        ('AD dementia only', data.cause.ne(2).to_numpy(), 3, False),
        ('Conditional censoring weights', np.ones(len(data), dtype=bool), 3, True),
        ('Two-year horizon', np.ones(len(data), dtype=bool), 2, False),
    ]
    tables = []
    for scenario, keep, horizon, conditional in scenarios:
        sample = data.loc[keep].reset_index(drop=True)
        matrices = {model: values[keep] for model, values in design.items()}
        estimates, _ = evaluate(sample, matrices, MODELS, 10, np.ones(len(sample), dtype=int),
                                261112, horizon, conditional, True)
        means = estimates.groupby('model').mean(numeric_only=True).drop(columns='repeat').reset_index()
        tables.append(means.assign(scenario=scenario, n=len(sample), horizon=horizon,
                                   events=int((sample.event.eq(1)&sample.time.le(horizon)).sum())))
    pd.concat(tables, ignore_index=True).to_csv(OUT/'landmark_sensitivity.csv', index=False)


def summarize():
    estimates = pd.read_csv(OUT/'landmark_repeats.csv')
    draws = pd.read_csv(OUT/'landmark_bootstrap.csv')
    metrics = ['AUC', 'Brier', 'Log loss']
    means = estimates.groupby('model').mean(numeric_only=True).drop(columns='repeat').reindex(MODELS)
    rows = []
    deltas = []
    for metric in metrics:
        pivot = draws.pivot(index='draw', columns='model', values=metric).loc[:, list(MODELS)]
        assert len(pivot) == 200 and pivot.notna().all().all()
        for model in MODELS:
            lo, hi = pivot[model].quantile([.025,.975])
            rows.append(dict(model=model, metric=metric, estimate=means.loc[model,metric], lo=lo, hi=hi))
        for target, reference in CONTRASTS:
            lo, hi = (pivot[target]-pivot[reference]).quantile([.025,.975])
            deltas.append(dict(target=target, reference=reference, metric=metric,
                               estimate=means.loc[target,metric]-means.loc[reference,metric], lo=lo, hi=hi))
    means.to_csv(OUT/'landmark_performance.csv')
    pd.DataFrame(rows).to_csv(OUT/'landmark_intervals.csv', index=False)
    pd.DataFrame(deltas).to_csv(OUT/'landmark_contrasts.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['estimate','bootstrap','sensitivity','summarize'])
    args = parser.parse_args()
    if args.operation == 'summarize':
        summarize()
        return
    data, matrices, counts = analysis_data()
    if args.operation == 'estimate':
        estimate(data, matrices, counts)
    elif args.operation == 'sensitivity':
        sensitivity(data, matrices)
    else:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('BOOT_JOBS', '8')),
                                 initializer=initialize, initargs=(data, matrices)) as pool:
            draws = []
            for result in pool.map(bootstrap, range(200)):
                draws.append(result)
                if len(draws) % 10 == 0:
                    pd.concat(draws, ignore_index=True).to_csv(OUT/'landmark_bootstrap.csv', index=False)
                    print(f'Completed bootstrap draws: {len(draws)}', flush=True)


if __name__ == '__main__':
    main()
