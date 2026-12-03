"""Summarise bootstrap distributions and Monte Carlo precision of percentile limits."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from landmark_models import CONTRASTS
from binary_csf import ALGORITHMS, MODELS, PAIRS, load_data
from binary_metrics import auc_pairs, boot_pair, boot_weights

OUT = Path('results')
METRICS = ('AUC','Brier','Log loss')
DRAWS = 1000
NAMES = {
    'reference': 'Primary sample', 'expanded': 'Expanded MCI sample',
    'pet_known': 'Positive PET by landmark', 'expanded_phs': 'Expanded sample with PHS',
    'reference_primary': 'Primary reference comparison',
    'reference_mri_matched': 'MRI reference, common participants',
    'reference_mri_all': 'MRI reference, all participants', 'reference_scale': 'Scale reference comparison',
    'main': 'Clinical–plasma', 'csf': 'Clinical–plasma–CSF', 'linked': 'Complementary MRI',
    'scale': 'FAQ/RAVLT replacement', 'non_ad_dementia_censored': 'Non-AD dementia censored',
    'non_ad_dementia_as_competing_event': 'Non-AD dementia competing',
    'conditional_censoring_weights': 'Conditional censoring weights',
    'two_year_horizon': 'Two-year horizon', 'four_year_horizon': 'Four-year horizon',
}
COLS = ['Analysis','Model','Reference','Metric','Estimate','Bootstrap mean','Bootstrap median',
        'CI lower','CI upper','MC SE lower','MC SE upper','Draws']

def description(label,model,reference,metric,estimate,values):
    assert len(values) == DRAWS and np.isfinite(values).all()
    lo,hi = np.quantile(values,[.025,.975])
    if np.ptp(values) == 0:
        errors=[0.0,0.0]
    else:
        errors=np.sqrt(.025*.975/DRAWS)/gaussian_kde(values)([lo,hi])
    return (label,model,reference,metric,estimate,values.mean(),np.median(values),lo,hi,*errors,DRAWS)

def longitudinal(label, samples, estimates, pairs):
    for metric in METRICS:
        wide=samples.pivot(index='draw',columns='model',values=metric)
        for model,reference in [(m,None) for m in estimates.index]+list(pairs):
            x=wide[model] if reference is None else wide[model]-wide[reference]
            estimate=estimates.at[model,metric]-(0 if reference is None else estimates.at[reference,metric])
            yield description(label,model,reference,metric,estimate,x.to_numpy())

def binary():
    y=load_data()[1]
    weights=boot_weights(y,B=DRAWS)
    pred=pd.read_csv(OUT/'binary_csf'/'oof_predictions.csv')
    for algorithm in ALGORITHMS:
        scores={}
        for model in MODELS:
            part=pred.loc[pred.feature_set.eq(model)&pred.algorithm.eq(algorithm)]
            scores[model]=auc_pairs(y,part.pivot(index='repeat',columns='row_id',values='prob').to_numpy())
        for model,reference in [(m,None) for m in MODELS]+list(PAIRS):
            dense=scores[model] if reference is None else scores[model]-scores[reference]
            yield description('Binary label: '+algorithm,model,reference,'AUC',dense.mean(),boot_pair(dense,weights))

def main():
    def load(stem,**kw): return pd.read_csv(OUT/f'{stem}.csv',**kw)
    samples=load('landmark_bootstrap')
    points=load('landmark_performance',index_col='model')
    rows=list(longitudinal('Primary MRI landmark',samples,points,CONTRASTS))
    for stem,label in NAMES.items():
        name=f'secondary_{stem}'
        path=OUT/f'{name}_contrasts.csv'
        paired=load(name+'_contrasts').query('metric=="AUC"') if path.stat().st_size>1 else None
        contrasts=list(zip(paired.target,paired.reference)) if paired is not None else []
        rows.extend(longitudinal(label,load(name+'_bootstrap'),load(name+'_performance',index_col='model'),contrasts))
    rows.extend(binary())
    pd.DataFrame(rows,columns=COLS).to_csv(OUT/'bootstrap_distributions.csv',index=False)

if __name__=='__main__':
    main()

