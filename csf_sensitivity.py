import numpy as np
import pandas as pd

from feature_sets import PRIMARY_PAIRS
from longitudinal import OUT, data, evaluate

d, design = data('csf')
rows = []
for name, keep, horizon, conditional in [
    ('AD dementia only', np.ones(len(d), dtype=bool), 3, False),
    ('Conditional censoring weights', np.ones(len(d), dtype=bool), 3, True),
    ('Two-year horizon', np.ones(len(d), dtype=bool), 2, False),
]:
    sample = d.loc[keep].reset_index(drop=True)
    if name == 'AD dementia only':
        sample = sample.assign(event=sample.event.where(sample.cause.ne(2), 0))
    matrices = {model: values[keep] for model, values in design.items()}
    result, _ = evaluate(sample, matrices, list(matrices), 10, np.ones(len(sample), dtype=int),
                         261112, horizon, conditional, True)
    means = result.groupby('model').mean(numeric_only=True)
    for target, reference in PRIMARY_PAIRS:
        differences = means.loc[target] - means.loc[reference]
        rows.append(dict(scenario=name, n=len(sample), events=int((sample.event.eq(1)&sample.time.le(horizon)).sum()),
                         target=target, reference=reference, delta_auc=differences.AUC,
                         delta_brier=differences.Brier, delta_log_loss=differences['Log loss']))
pd.DataFrame(rows).to_csv(OUT/'csf_sensitivity.csv', index=False)
