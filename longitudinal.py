from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import os
import numpy as np
import pandas as pd
from feature_sets import NESTED, RAW_CSF
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

OUT = Path(__file__).resolve().parents[1] / 'results'
PENALTIES = [0.003, 0.03, 0.3, 3.0, 30.0, 300.0]
DEMO = ['Age', 'Gender', 'Education', 'APOE4', 'CVDHis', 'HPHis', 'DMHis', 'HLHis',
        'Alcohol', 'Smoking', 'Race', 'Marriage']
COG = ['MMSE', 'CDRSB', 'CDGLOBAL']
TIMED = ['PHS', 'PlasmaNFL', 'PlasmaPTAU181', 'NFLratioPTAU181']
MRI = ['Hippocampus_icv', 'Entorhinal_icv', 'Fusiform_icv', 'IntracranialVolume',
       'GrayMatterVolume', 'VentricularVolume']
COMPACT = ['Age', 'APOE4', 'CDRSB']
SPECS = {'Cdem': DEMO + COG, 'Timed-bio': DEMO + TIMED, 'Timed-full': DEMO + TIMED + COG,
         'P3': COMPACT, 'P5': COMPACT + ['PHS', 'PlasmaPTAU181'],
         'P6': COMPACT + ['PHS', 'PlasmaPTAU181', 'Hippocampus_icv'],
         **NESTED}

def data(name):
    source = name if name in ('linked','csf') else 'nfl'
    df = pd.read_csv(OUT / f'cohort_{source}.csv').rename(columns=RAW_CSF)
    if name == 'ad':
        df = df.loc[~df.cause.eq(2)].reset_index(drop=True)
    names = set(PLAN[name][1]) if name in PLAN else set(PLAN['main'][1])
    if source == 'linked':
        for region in ['Hippocampus', 'Entorhinal', 'Fusiform']:
            df[region + '_icv'] = df[region + 'Volume'] / df.IntracranialVolume
    specs = {key: features for key, features in SPECS.items() if key in names}
    cols = list(dict.fromkeys(sum(specs.values(), [])))
    assert df[cols].notna().all().all()
    cat = [c for c in cols if c in ('Race', 'Marriage') or not pd.api.types.is_numeric_dtype(df[c])]
    x = pd.get_dummies(df[cols], columns=cat, dtype=float, drop_first=True)
    design = {name: x[[col for col in x if col in cols or any(
        col.startswith(c + '_') and c in cols for c in cat)]].to_numpy(float)
        for name, cols in specs.items()}
    assert df.ID.is_unique and all(np.isfinite(m).all() for m in design.values())
    return df, design

def fit_cox(x, t, event, weights, penalty):
    order = np.argsort(-t, kind='stable')
    x, t, event, weights = x[order], t[order], event[order], weights[order]
    n_events = np.dot(event, weights)
    assert n_events > 0
    tied_end = np.searchsorted(-t, -t, side='right') - 1
    failures = np.flatnonzero(event)
    failure_w = weights[failures]
    x_events = failure_w @ x[failures]
    log_weights = np.log(weights)

    def objective(beta):
        lp = x @ beta
        weighted_lp = lp + log_weights
        shift = weighted_lp.max()
        if shift - weighted_lp.min() < 500:
            risk = np.exp(weighted_lp - shift)
            total_risk = risk.cumsum()[tied_end[failures]]
            sum_x = (risk[:, None] * x).cumsum(axis=0)[tied_end[failures]]
            log_total = np.log(total_risk) + shift
            mean_x = sum_x / total_risk[:, None]
        else:
            mask = np.arange(len(t))[None, :] <= tied_end[failures, None]
            log_risk = np.where(mask, weighted_lp, -np.inf)
            log_total = logsumexp(log_risk, axis=1)
            mean_x = np.exp(log_risk - log_total[:, None]) @ x
        loss = (failure_w @ log_total - x_events @ beta) / n_events
        grad = (failure_w @ mean_x - x_events) / n_events
        return loss + penalty / 2 * np.dot(beta, beta), grad + penalty * beta

    opt = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 400, 'maxls': 50, 'ftol': 1e-9})
    if not opt.success and np.linalg.norm(opt.jac, ord=np.inf) > 1e-5:
        opt = minimize(objective, opt.x, jac=True, method='BFGS',
                       options={'maxiter': 400, 'gtol': 1e-6})
    if not opt.success and not (np.isfinite(opt.jac).all() and np.linalg.norm(opt.jac, ord=np.inf) <= 1e-5):
        raise RuntimeError(opt.message)
    log_total = np.logaddexp.accumulate(x @ opt.x + log_weights)[tied_end[failures]]
    return opt.x, t[failures], np.exp(np.log(failure_w) - log_total)

def predict(x, t, e, mult, train, test, h, penalty, competing=None):
    mean = np.average(x[train], axis=0, weights=mult[train])
    sd = np.sqrt(np.average((x[train] - mean)**2, axis=0, weights=mult[train]))
    sd[sd < 1e-12] = 1
    beta, times, jumps = fit_cox((x[train] - mean) / sd, t[train], e[train], mult[train], penalty)
    lp = ((x[test] - mean) / sd) @ beta
    relative_hazard = np.exp(np.clip(lp, -500, 500))
    if competing is None:
        risk = -np.expm1(-jumps[times <= h].sum() * relative_hazard)
    else:
        # With two non-AD events, estimate a marginal competing hazard from the training sample.
        tc = t[train][(competing[train] == 1) & (t[train] <= h)]
        grid = np.unique(np.r_[times[times <= h], tc])
        main_jumps = (grid[:, None] == times) @ jumps
        competing_jumps = ((grid[:, None] == t[train]) @ (mult[train] * competing[train])) / (
            (grid[:, None] <= t[train]) @ mult[train])
        cause_hazard = relative_hazard[:, None] * main_jumps
        total = cause_hazard + competing_jumps
        previous = np.c_[np.zeros(len(test)), np.cumsum(total, axis=1)][:, :-1]
        fraction = np.divide(cause_hazard, total, out=np.zeros_like(total), where=total > 0)
        risk = (np.exp(-previous) * -np.expm1(-total) * fraction).sum(axis=1)
    return np.clip(risk, 1e-7, 1 - 1e-7)

def censor_weights(t, e, mult, train, test, h, conditional_x=None, competing=None):
    y = ((e[test] == 1) & (t[test] <= h)).astype(int)
    known = (y == 1) | (t[test] > h)
    if competing is not None:
        known = known | ((competing[test] == 1) & (t[test] <= h))
    ts = np.minimum(t[test], h)
    if conditional_x is None:
        train_t = t[train]
        censored_train = e[train] == 0
        if competing is not None:
            censored_train = censored_train & (competing[train] == 0)
        times = np.unique(train_t[censored_train & (train_t <= h)])
        at_risk = (times[:, None] <= train_t) @ mult[train]
        censored = ((times[:, None] == train_t) & censored_train) @ mult[train]
        include = (times[None, :] < ts[:, None]) | ((times[None, :] == ts[:, None]) & (y[:, None] == 0))
        prob = np.prod(np.where(include, 1 - censored / at_risk, 1), axis=1)
    else:
        x = conditional_x
        m, sd = x[train].mean(axis=0), x[train].std(axis=0)
        sd[sd == 0] = 1
        dropout = 1 - e[train]
        if competing is not None:
            dropout = dropout - competing[train]
        beta, times, jumps = fit_cox((x[train] - m) / sd, t[train], dropout, mult[train], 0.1)
        include = (times[None, :] < ts[:, None]) | ((times[None, :] == ts[:, None]) & (y[:, None] == 0))
        prob = np.exp(-(include @ jumps) * np.exp(((x[test]-m)/sd) @ beta))
    return y, np.where(known, 1 / np.maximum(prob, 0.05), 0)

def metrics(y, p, w, mult, calibrate=False):
    wt = w * mult
    row = {
        'AUC': roc_auc_score(y, p, sample_weight=wt),
        'Brier': np.dot(wt, (p-y)**2) / mult.sum(),
        'Log loss': -np.dot(wt, y*np.log(p)+(1-y)*np.log1p(-p)) / mult.sum(),
    }
    if calibrate:
        z = logit(p)
        for label, zz, offset in [
            ('Calibration intercept', np.ones((len(y), 1)), z),
            ('Calibration slope', np.c_[np.ones(len(y)), z], np.zeros(len(y)),
             )]:
            def loss(beta):
                eta = zz @ beta + offset
                return np.dot(wt, np.logaddexp(0, eta) - y*eta)/wt.sum(), (wt*(expit(eta)-y))@zz/wt.sum()
            fit = minimize(loss, np.zeros(zz.shape[1]), jac=True, method='BFGS')
            row[label] = float(fit.x[-1])
        row['Observed risk'] = np.dot(wt, y) / wt.sum()
        row['Predicted risk'] = np.dot(wt, p) / wt.sum()
    return row

def splits(ix, strata, k, seed):
    return ((ix[tr], ix[te]) for tr, te in
            StratifiedKFold(k, shuffle=True, random_state=seed).split(ix, strata[ix]))

def evaluate(df, design, names, repeats, mult, seed, h=3, conditional=False, calibrate=False,
             competing=None):
    """Nested cross-validation of horizon-h risk; `competing` marks events that end
    follow-up without counting as the outcome and stay in the censoring risk set."""
    t, e = df.time.to_numpy(), df.event.to_numpy()
    strata = np.where(t > h, 2, e)
    ix = np.flatnonzero(mult)
    xc = df[['Age', 'CDRSB']].to_numpy() if conditional else None
    all_results = []
    prediction_rows = []
    for rep in range(repeats):
        prediction = {name: np.full(len(df), np.nan) for name in names}
        y, w = np.zeros(len(df), int), np.zeros(len(df))
        fold_ids = np.full(len(df), -1)
        chosen = {name: np.full(len(df), np.nan) for name in names}
        for fold, (train, test) in enumerate(splits(ix, strata, 5, seed+rep)):
            assert not np.intersect1d(train, test).size
            y[test], w[test] = censor_weights(t, e, mult, train, test, h, xc, competing)
            fold_ids[test] = fold
            inner = [(a, b, *censor_weights(t, e, mult, a, b, h, xc, competing))
                     for a, b in splits(train, strata, 4, seed+rep*31+fold)]
            for name in names:
                x = design[name]
                losses = []
                for penalty in PENALTIES:
                    total = 0
                    for a, b, yi, wi in inner:
                        ip = predict(x, t, e, mult, a, b, h, penalty, competing)
                        total += np.dot(wi*mult[b], (ip-yi)**2)
                    losses.append(total)
                penalty = PENALTIES[int(np.argmin(losses))]
                prediction[name][test] = predict(x, t, e, mult, train, test, h, penalty, competing)
                chosen[name][test] = penalty
        assert (fold_ids[ix] >= 0).all()
        for name in names:
            p = prediction[name][ix]
            assert np.isfinite(p).all()
            row = metrics(y[ix], p, w[ix], mult[ix], calibrate)
            all_results.append(dict(repeat=rep+1, model=name, **row))
            if calibrate:
                prediction_rows.append(pd.DataFrame({
                    'ID': df.ID.iloc[ix], 'repeat': rep+1, 'fold': fold_ids[ix]+1,
                    'model': name, 'prediction': p, 'y': y[ix], 'ipcw': w[ix], 'penalty': chosen[name][ix]}))
    return pd.DataFrame(all_results), prediction_rows

PLAN = {
    'main': ('nfl', ['Cdem', 'Timed-bio', 'Timed-full', 'P3', 'P5'], 3, False),
    'ad': ('ad', ['Cdem', 'Timed-bio', 'Timed-full', 'P3', 'P5'], 3, False),
    'csf': ('csf', ['Cdem','Cdem-P','Cdem-PC'], 3, False),
    'linked': ('linked', ['Cdem','M3','M3-CSF','M5','M5-CSF','M5G','M5G-CSF','M6','M6-CSF','P3','P5','P6'], 3, False),
    'conditional': ('nfl', ['Cdem', 'Timed-bio', 'Timed-full', 'P3', 'P5'], 3, True),
    'two_year': ('nfl', ['Cdem', 'Timed-bio', 'Timed-full', 'P3', 'P5'], 2, False),
}

def run_scenario(name):
    src, names, h, conditional = PLAN[name]
    df, design = data(src)
    out, pred = evaluate(df, design, names, 10, np.ones(len(df), dtype=int), 261112, h, conditional, True)
    out.to_csv(OUT / f'repeat_{name}.csv', index=False)
    pd.concat(pred).to_csv(OUT / f'oof_{name}.csv', index=False)
    return name, len(df), out.groupby('model').AUC.mean().to_dict()

def bootstrap(args):
    k, scenario = args
    src, names, h, conditional = PLAN[scenario]
    df, design = data(src)
    rng = np.random.default_rng(831021+k)
    mult = rng.multinomial(len(df), np.full(len(df), 1/len(df)))
    out, _ = evaluate(df, design, names, 10, mult, 99121+100*k, h, conditional)
    return out.groupby('model').mean(numeric_only=True).drop(columns='repeat').assign(draw=k).reset_index()

if __name__ == '__main__':
    if sys.argv[1] == 'estimate':
        scenarios = sys.argv[2:] or list(PLAN)
        with ProcessPoolExecutor(max_workers=len(scenarios)) as pool:
            for result in pool.map(run_scenario, scenarios):
                print(result, flush=True)
        (OUT / 'model_features.json').write_text(json.dumps(SPECS, ensure_ascii=False, indent=2))
    elif sys.argv[1] == 'bootstrap':
        total = int(sys.argv[2])
        scenario = sys.argv[3] if len(sys.argv) > 3 else 'main'
        filename = 'pipeline_bootstrap.csv' if scenario == 'main' else f'pipeline_{scenario}.csv'
        with ProcessPoolExecutor(max_workers=int(os.environ.get('BOOT_JOBS', '4'))) as pool:
            rows = []
            for row in pool.map(bootstrap, [(k, scenario) for k in range(total)]):
                rows.append(row)
                if len(rows) % 10 == 0 or len(rows) == total:
                    pd.concat(rows).to_csv(OUT / filename, index=False)
                    print('Completed bootstrap draws:', len(rows), flush=True)
