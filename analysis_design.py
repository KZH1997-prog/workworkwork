"""Shared predictor definitions and categorical encoding."""

import numpy as np
import pandas as pd

PRIMARY = 'Primary reference'
PRIMARY_CDR = 'Primary reference with CDR-SB'
CDR = 'CDR reference'
MMSE_ONLY = 'Demographics/history with MMSE'
FAQ_RAVLT = 'FAQ and RAVLT with MMSE'
def encode(df, specs, always_categorical=()):
    fields = list(dict.fromkeys(sum(specs.values(), [])))
    assert df[fields].notna().all().all()
    categorical = [c for c in fields if c in always_categorical or not pd.api.types.is_numeric_dtype(df[c])]
    encoded = pd.get_dummies(df[fields], columns=categorical, dtype=float, drop_first=True)
    design = {name: encoded[[col for col in encoded if col in inputs or any(
        col.startswith(c + '_') and c in inputs for c in categorical)]].to_numpy(float) for name, inputs in specs.items()}
    assert all(np.isfinite(v).all() for v in design.values())
    return design, categorical

