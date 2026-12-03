"""Final primary models fitted on the whole analysis cohort.

Each model is reported as TRIPOD+AI item 22 asks: the coefficient per SD of every encoded predictor,
the mean and SD that define the standardisation, the selected penalty and baseline survival at three
years. Intervals are percentile intervals from participant bootstrap samples in which the penalty is
selected again. Participants with weight zero in a bootstrap sample take no part in that fit.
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
from longitudinal import OUT, PENALTIES, censor_weights, fit_cox, predict, splits

HORIZON = 3
DRAWS = int(os.environ.get('BOOT_DRAWS', '1000'))
SEED = 261112
STATE = {}


def fit_final(x, t, e, mult, strata, seed):
    """Penalty by four-fold cross-validation among the participants with positive weight, then the fit."""
    keep = np.flatnonzero(mult)
    x, t, e, mult, strata = x[keep], t[keep], e[keep], mult[keep], strata[keep]
    losses = []
    for penalty in PENALTIES:
        total = 0
        for a, b in splits(np.arange(len(keep)), strata, 4, seed):
            y, w = censor_weights(t, e, mult, a, b, HORIZON)
            total += np.dot(w * mult[b], (predict(x, t, e, mult, a, b, HORIZON, penalty) - y) ** 2)
        losses.append(total)
    penalty = PENALTIES[int(np.argmin(losses))]
    mean = np.average(x, axis=0, weights=mult)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=mult))
    sd[sd < 1e-12] = 1
    beta, times, jumps = fit_cox((x - mean) / sd, t, e, mult, penalty)
    assert np.isfinite(beta).all() and np.abs(beta).max() > 0
    return penalty, beta, float(np.exp(-jumps[times <= HORIZON].sum()))


def bootstrap(task):
    draw, name = task
    t, e = STATE['t'], STATE['e']
    rng = np.random.default_rng(831021 + draw)
    weights = rng.multinomial(len(t), np.full(len(t), 1 / len(t)))
    penalty, beta, survival = fit_final(STATE['design'][name], t, e, weights, STATE['strata'], SEED + 31 + draw)
    return dict(draw=draw, model=name, penalty=penalty, baseline_survival=survival,
                **{f'b_{i}': float(value) for i, value in enumerate(beta)})


def main():
    data, design, _ = lm.analysis_data()
    fields = list(dict.fromkeys(field for model in lm.MODELS.values() for field in model))
    categories = [field for field in fields if field in ('Race', 'Marriage') or
                  not pd.api.types.is_numeric_dtype(data[field])]
    encoded = pd.get_dummies(data[fields], columns=categories, dtype=float, drop_first=True)
    columns = {name: [col for col in encoded if col in inputs or any(
        col.startswith(cat + '_') and cat in inputs for cat in categories)] for name, inputs in lm.MODELS.items()}
    for name in lm.MODELS:
        assert np.array_equal(encoded[columns[name]].to_numpy(float), design[name])
    t, e = data.time.to_numpy(), data.event.to_numpy()
    STATE.update(t=t, e=e, design=design, strata=np.where(t > HORIZON, 2, e))
    rows, baselines = [], []
    for name in lm.MODELS:
        penalty, beta, survival = fit_final(design[name], t, e, np.ones(len(t), dtype=int), STATE['strata'], SEED)
        with ProcessPoolExecutor(max_workers=int(os.environ.get('BOOT_JOBS', '8'))) as pool:
            draws = pd.DataFrame(pool.map(bootstrap, [(d, name) for d in range(DRAWS)], chunksize=25))
        assert len(draws) == DRAWS and draws.baseline_survival.between(0, 1).all()
        stem = name.replace(' | ', '_').replace(' ', '_')
        draws.to_csv(OUT / f'final_model_bootstrap_{stem}.csv', index=False)
        lo, hi = draws.baseline_survival.quantile([.025, .975])
        baselines.append(dict(model=name, inputs=len(lm.MODELS[name]), columns=design[name].shape[1], penalty=penalty,
                              baseline_cumulative_hazard=-np.log(survival), baseline_survival=survival, lo=lo, hi=hi))
        for i, term in enumerate(columns[name]):
            lo, hi = draws[f'b_{i}'].quantile([.025, .975])
            rows.append(dict(model=name, term=term, source=term if term in data else term.rsplit('_', 1)[0],
                             mean=float(encoded[term].mean()), sd=float(encoded[term].std(ddof=0)),
                             beta_per_sd=float(beta[i]), lo=float(lo), hi=float(hi),
                             hazard_ratio_per_sd=float(np.exp(beta[i])),
                             hazard_ratio_lo=float(np.exp(lo)), hazard_ratio_hi=float(np.exp(hi))))
        print(name, 'penalty', penalty, 'baseline survival', round(survival, 4),
              'penalties in bootstraps', draws.penalty.value_counts().to_dict(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'final_model_coefficients.csv', index=False)
    pd.DataFrame(baselines).to_csv(OUT / 'final_model_baseline_survival.csv', index=False)
    (OUT / 'final_model_notes.json').write_text(json.dumps({
        'horizon_years': HORIZON, 'bootstrap_draws': DRAWS, 'categorical': categories,
        'risk_formula': 'risk(h) = 1 - S0(h) ^ exp(sum_i beta_i * (x_i - mean_i) / sd_i); S0 is baseline survival',
    }, indent=2))


if __name__ == '__main__':
    main()
