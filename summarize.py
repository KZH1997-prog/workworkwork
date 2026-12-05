from pathlib import Path
import numpy as np
import pandas as pd
from longitudinal import PLAN, SPECS, data
from feature_sets import PRIMARY_PAIRS, MRI_PAIRS

root = Path(__file__).resolve().parents[1]
out = root / 'results'
refs = {
    'linked': MRI_PAIRS,
    'csf': PRIMARY_PAIRS,
    'timed': [('Timed-full', 'Cdem'), ('Timed-full', 'Timed-bio'), ('P5', 'P3')],
}
columns = ['AUC', 'Brier', 'Log loss']


def main():
    rows, deltas = [], []
    for scenario, (source, models, h, conditional) in PLAN.items():
        d, design = data(source)
        repeats = pd.read_csv(out / f'repeat_{scenario}.csv')
        oof = pd.read_csv(out / f'oof_{scenario}.csv')
        assert len(repeats) == len(models)*10
        assert len(oof) == len(d)*len(models)*10
        assert not oof.duplicated(['ID', 'model', 'repeat']).any()
        assert oof.groupby(['ID', 'repeat']).fold.nunique().eq(1).all()
        assert oof.groupby(['ID', 'repeat']).ipcw.nunique().eq(1).all()
        assert oof.prediction.between(0,1,inclusive='neither').all()
        assert oof.ipcw.between(0, 20).all()
        calibration = repeats.groupby('model').mean(numeric_only=True)
        for model, v in calibration.iterrows():
            rows.append(dict(scenario=scenario, model=model, n=len(d), events=d.event.sum(),
                             events_horizon=(d.event.eq(1) & d.time.le(h)).sum(),
                             inputs=len(SPECS[model]), columns=design[model].shape[1], **v.drop('repeat')))
        path = out / ('pipeline_bootstrap.csv' if scenario == 'main' else f'pipeline_{scenario}.csv')
        pairs = refs.get(scenario, refs['timed'])
        boot = pd.read_csv(path) if path.exists() else None
        for j, (target, ref) in enumerate(pairs):
            for metric in columns:
                result = dict(scenario=scenario, target=target, reference=ref, metric=metric,
                              delta=calibration.loc[target, metric]-calibration.loc[ref, metric])
                if boot is not None:
                    draws = boot.pivot(index='draw', columns='model', values=metric)
                    if len(draws) < 200:
                        raise ValueError(f'{scenario}: {len(draws)} bootstrap draws')
                    diffs = draws[target]-draws[ref]
                    lo, hi = diffs.quantile([.025, .975])
                    result.update(lo=lo, hi=hi, draws=len(draws), interval='Full pipeline percentile')
                deltas.append(result)
        assert not oof.groupby(['model','repeat']).fold.nunique().ne(5).any()

    res = pd.DataFrame(rows)
    delta = pd.DataFrame(deltas)
    res.to_csv(out / 'longitudinal_summary.csv', index=False)
    delta.to_csv(out / 'longitudinal_deltas.csv', index=False)
    print(res[['scenario','model','n','events','events_horizon','AUC','Brier','Log loss','Calibration intercept','Calibration slope']].round(4).to_string(index=False))
    print(delta[(delta.metric=='AUC') | delta.scenario.eq('main')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
