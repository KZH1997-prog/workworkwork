"""Run sensitivity and complementary comparisons using fixed held-out prediction resampling.

One set of participant counts is shared by all models in each comparison.
The primary results and final full-cohort coefficients use separate refitting bootstraps.
"""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis_design import CDR, FAQ_RAVLT, MMSE_ONLY, PRIMARY, PRIMARY_CDR, encode
from feature_sets import COG, DEMO, RAW_CSF
from landmark_models import CONTRASTS, MODELS, SCENARIOS, analysis_data, scenario
from longitudinal import OUT, PLAN, evaluate
from adni_eligibility import HISTORY, dates, model_inputs, read_exports, tab, threshold_eligible
from scale_csf import MODELS as SCALE_MODELS, PAIRS as SCALE_PAIRS, load_data
from feature_sets import PRIMARY_PAIRS, MRI_PAIRS

refs = {
    'linked': MRI_PAIRS,
    'csf': PRIMARY_PAIRS,
    'timed': [('Timed-full', 'Cdem'), ('Timed-full', 'Timed-bio'), ('P5', 'P3')],
}

INPUT = OUT.parent / 'input'
DRAWS = 1000
METRICS = ('AUC', 'Brier', 'Log loss')


def fixed_resample(oof):
    """Evaluate every repeat after giving resampled participants their multiplicities."""
    ids = np.sort(oof.ID.unique())
    data = oof.sort_values(['model', 'repeat', 'ID']).copy()
    assert data.groupby(['model', 'repeat']).ID.nunique().eq(len(ids)).all()
    assert data.groupby(['ID', 'repeat'])[['fold', 'y', 'ipcw']].nunique().eq(1).all().all()
    counts = np.random.default_rng(831021).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS)
    out = []
    for model, forecasts in data.groupby('model', sort=False):
        mean = np.zeros((DRAWS, len(METRICS)))
        for _, block in forecasts.groupby('repeat', sort=False):
            y, p, w = (block[col].to_numpy(float) for col in ('y', 'prediction', 'ipcw'))
            positive, negative = y == 1, y == 0
            compare = np.sign(p[positive, None] - p[negative]) / 2 + 0.5
            cases, controls = counts[:, positive] * w[positive], counts[:, negative] * w[negative]
            mean[:, 0] += ((cases @ compare) * controls).sum(axis=1) / (cases.sum(axis=1) * controls.sum(axis=1))
            mean[:, 1] += counts @ (w * (p - y)**2) / len(ids)
            mean[:, 2] += counts @ (-w * (y * np.log(p) + (1 - y) * np.log1p(-p))) / len(ids)
        mean /= forecasts['repeat'].nunique()
        assert np.isfinite(mean).all()
        out.append(pd.DataFrame(mean, columns=METRICS).assign(draw=np.arange(DRAWS), model=model))
    return pd.concat(out, ignore_index=True)


def report(label, sample, design, specs, pairs, horizon=3, conditional=False, competing=None, fit=True):
    if fit:
        point, oof = evaluate(sample, design, specs, 10, np.ones(len(sample), dtype=int),
                              261112, horizon, conditional, True, competing)
        oof = pd.concat(oof, ignore_index=True)
    else:
        point = pd.read_csv(OUT / f'repeat_{label}.csv')
        oof = pd.read_csv(OUT / f'oof_{label}.csv')
    means = point.groupby('model').mean(numeric_only=True).drop(columns='repeat').reindex(specs)
    counts = {
        'n': len(sample), 'events': int(sample.event.sum()),
        'events_3y': int((sample.event.eq(1) & sample.time.le(3)).sum()),
        'events_horizon': int((sample.event.eq(1) & sample.time.le(horizon)).sum()),
        'early_censored': int((sample.event.eq(0) & sample.time.le(horizon)).sum()),
        'horizon': horizon,
    }
    boot = fixed_resample(oof)
    intervals, contrasts = [], []
    for metric in METRICS:
        b = boot.pivot(index='draw', columns='model', values=metric)
        for model in specs:
            lo, hi = b[model].quantile([.025, .975])
            intervals.append(dict(model=model, metric=metric, estimate=means.at[model, metric], lo=lo, hi=hi))
        for target, reference in pairs:
            q = b[target] - b[reference]
            lo, hi = q.quantile([.025, .975])
            contrasts.append(dict(target=target, reference=reference, metric=metric,
                                  estimate=means.at[target, metric] - means.at[reference, metric], lo=lo, hi=hi))
    means = means.assign(**counts)
    print(label, len(sample), counts['events_horizon'],
          [round(x, 4) for x in means.AUC], flush=True)
    means.to_csv(OUT / f'secondary_{label}_performance.csv')
    pd.DataFrame(intervals).to_csv(OUT / f'secondary_{label}_intervals.csv', index=False)
    pd.DataFrame(contrasts).to_csv(OUT / f'secondary_{label}_contrasts.csv', index=False)
    boot.to_csv(OUT / f'secondary_{label}_bootstrap.csv', index=False)
    return counts


def expanded_cohorts(primary):
    """Compare the same predictors in the primary and expanded sample, with an early-PET analysis."""
    supplemental = tab(INPUT / 'model222.xlsx', '扩大队列')
    histories = pd.read_excel(INPUT / 'expanded_histories.xlsx').set_index('RID').sort_index()
    history_cols = HISTORY + ['Alcohol', 'Smoking']
    assert histories.index.is_unique and supplemental.index.equals(histories.index)
    assert histories[history_cols].isin(['YES', 'NO']).all().all()
    assert histories[history_cols].eq(supplemental[history_cols]).where(
        supplemental[history_cols].notna(), True).all().all()
    supplemental[history_cols] = histories[history_cols]
    sources = read_exports()
    candidates = model_inputs(supplemental, sources)
    fields = list(dict.fromkeys(sum(MODELS.values(), [])))
    no_phs = [col for col in fields if col != 'PHS']
    eligible = candidates.loc[threshold_eligible(candidates) & candidates[no_phs].notna().all(axis=1)]
    assert set(eligible.index).isdisjoint(primary.ID)
    primary_pet = primary.loc[dates(primary['PET_扫描日期']).le(primary.index_date)].copy()
    combined = pd.concat([primary.set_index('ID'), eligible], axis=0).sort_index().reset_index()
    strict = pd.concat([primary_pet.set_index('ID'), eligible.loc[eligible.pet_before_landmark]], axis=0).sort_index().reset_index()
    six = {model: predictors for model, predictors in MODELS.items() if not model.startswith('PHS | ')}
    six_pairs = [(a,b) for a,b in CONTRASTS if a in six and b in six]
    plans = {
        'reference': (primary, six, six_pairs), 'expanded': (combined, six, six_pairs),
        'pet_known': (strict, six, six_pairs),
        'expanded_phs': (combined.dropna(subset=['PHS']).reset_index(drop=True), MODELS, CONTRASTS),
    }
    counts = {}
    for label,(data,specs,pairs) in plans.items():
        design, _ = encode(data, specs, ('Race', 'Marriage'))
        counts[label] = report(label, data, design, specs, pairs)
    counts['eligibility'] = {
        'additional_records': len(candidates),
        'eligible': len(eligible),
        'pet_known_additional': int(eligible.pet_before_landmark.sum()),
        'pet_known_primary': len(primary_pet),
        'PHS_additional': int(eligible.PHS.notna().sum()),
        'CSF_additional': int(eligible.csf_verified.notna().sum()),
        'with_histories': int(eligible[history_cols].notna().all(axis=1).sum()),
    }
    return counts


def main():
    primary, primary_design, _ = analysis_data()
    counts = {}
    for label, (handling, h, conditional) in SCENARIOS.items():
        sample, _, competing, _, _ = scenario(primary, primary_design, handling, h, conditional)
        stem = label.lower().replace(' ', '_').replace('-', '_')
        counts[stem] = report(stem, sample, primary_design, MODELS, CONTRASTS, h, conditional, competing)

    for label, (src, models, h, conditional) in PLAN.items():
        if label not in ('main', 'csf', 'linked'):
            continue
        from longitudinal import data
        sample, design = data(src)
        counts[label] = report(label, sample, design, models, refs.get(label, refs['timed']), h, conditional, fit=False)

    scale, scale_design, scale_counts = load_data()
    scale.to_csv(OUT / 'cohort_scales_csf.csv', index=False)
    counts['scale'] = report('scale', scale, scale_design, SCALE_MODELS, SCALE_PAIRS)
    counts['scale'].update(scale_counts)

    full = {PRIMARY:DEMO + ['FAQTOTAL','AVDEL30MIN'], PRIMARY_CDR:DEMO + ['FAQTOTAL','AVDEL30MIN','CDRSB'],
            CDR:DEMO + COG, MMSE_ONLY:DEMO + ['MMSE']}
    linked = pd.read_csv(OUT / 'cohort_linked.csv', parse_dates=['index_date', 'end']).rename(columns=RAW_CSF)
    with ZipFile(INPUT / 'supplement.zip') as archive:
        from scale_csf import extract
        for prefix, score, maximum in [('FAQ_', 'FAQTOTAL', 30), ('NEUROBAT_', 'AVDEL30MIN', 15)]:
            scores, _ = extract(archive, prefix, score, maximum, linked)
            linked = linked.join(scores, on='ID', validate='one_to_one')
    limited = {name:full[name] for name in (PRIMARY, PRIMARY_CDR, CDR)}
    scale_specs = {**limited, FAQ_RAVLT:SCALE_MODELS['FAQ-RAVLT']}
    for label,sample,specs in [
        ('reference_primary',primary,full), ('reference_mri_matched',linked.dropna(subset=['FAQTOTAL','AVDEL30MIN']),limited),
        ('reference_mri_all',linked,{CDR:full[CDR]}), ('reference_scale',scale,scale_specs),
    ]:
        design, _ = encode(sample, specs, ('Race','Marriage'))
        pairs = [(target, CDR) for target in specs if target != CDR]
        counts[label] = report(label, sample, design, specs, pairs)
    counts['expanded_cohorts'] = expanded_cohorts(primary)
    (OUT / 'secondary_counts.json').write_text(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
