from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from feature_sets import BASE, PLASMA, CSF, DEMO, RAW_CSF
from longitudinal import OUT

ROOT = OUT.parent
ALTERNATIVE = ['MMSE', 'FAQTOTAL', 'AVDEL30MIN']
MODELS = {
    'CDR': BASE,
    'CDR-P': BASE + PLASMA,
    'CDR-PC': BASE + PLASMA + CSF,
    'FAQ-RAVLT': DEMO + ALTERNATIVE,
    'FAQ-RAVLT-P': DEMO + ALTERNATIVE + PLASMA,
    'FAQ-RAVLT-PC': DEMO + ALTERNATIVE + PLASMA + CSF,
}
PAIRS = [
    ('CDR-P', 'CDR'),
    ('CDR-PC', 'CDR-P'),
    ('FAQ-RAVLT-P', 'FAQ-RAVLT'),
    ('FAQ-RAVLT-PC', 'FAQ-RAVLT-P'),
    ('FAQ-RAVLT', 'CDR'),
    ('FAQ-RAVLT-PC', 'CDR-PC'),
]


def extract(archive, prefix, score, maximum, cohort):
    member, = [name for name in archive.namelist() if Path(name).name.startswith(prefix)]
    fields = ['RID', 'VISCODE2', 'VISDATE', 'HAS_QC_ERROR', score]
    raw = pd.read_csv(archive.open(member), usecols=fields, low_memory=False)
    raw[score] = pd.to_numeric(raw[score], errors='coerce')
    raw['VISDATE'] = pd.to_datetime(raw.VISDATE, format='mixed', errors='coerce')
    valid = raw[score].between(0, maximum) & raw[score].mod(1).eq(0)
    x = raw.loc[valid & raw.HAS_QC_ERROR.fillna(0).eq(0)].dropna(subset=['VISDATE', 'VISCODE2'])
    x = x.merge(cohort[['ID', 'index_date']], left_on='RID', right_on='ID', validate='many_to_one')
    x['gap'] = (x.index_date - x.VISDATE).dt.days
    eligible = x[x.gap.between(0, 180)]
    assert eligible.groupby(['ID', 'VISDATE'])[score].nunique().le(1).all(), member
    selected = eligible.sort_values(['ID', 'gap', 'VISCODE2']).drop_duplicates('ID')
    fields = [score, 'VISDATE', 'VISCODE2', 'gap']
    return selected.set_index('ID')[fields].rename(columns={f: f'{score}_{f}' for f in fields[1:]}), len(raw)


def load_data():
    cohort = pd.read_csv(OUT / 'cohort_csf.csv', parse_dates=['index_date', 'end']).rename(columns=RAW_CSF)
    with ZipFile(ROOT / 'input/cognitive_assessments.zip') as archive:
        faq, faq_rows = extract(archive, 'FAQ_', 'FAQTOTAL', 30, cohort)
        memory, memory_rows = extract(archive, 'NEUROBAT_', 'AVDEL30MIN', 15, cohort)
    d = cohort.join(faq, on='ID', validate='one_to_one').join(memory, on='ID', validate='one_to_one')
    d = d.dropna(subset=['FAQTOTAL', 'AVDEL30MIN']).reset_index(drop=True)
    assert d.ID.is_unique and d.end.gt(d.index_date).all()
    for score in ['FAQTOTAL', 'AVDEL30MIN']:
        assert d[f'{score}_VISDATE'].le(d.index_date).all()
    cols = list(dict.fromkeys(sum(MODELS.values(), [])))
    cats = [c for c in cols if c in ('Race', 'Marriage') or not pd.api.types.is_numeric_dtype(d[c])]
    x = pd.get_dummies(d[cols], columns=cats, dtype=float, drop_first=True)
    design = {name: x[[col for col in x if col in inputs or any(
        col.startswith(cat + '_') and cat in inputs for cat in cats)]].to_numpy(float)
        for name, inputs in MODELS.items()}
    assert all(np.isfinite(values).all() for values in design.values())
    cohort_summary = {
        'source_n': len(cohort), 'faq_export_rows': faq_rows, 'ravlt_export_rows': memory_rows,
        'faq_n': len(faq), 'ravlt_n': len(memory), 'n': len(d), 'events': int(d.event.sum()),
        'events_3y': int((d.event.eq(1) & d.time.le(3)).sum()),
        'early_censored': int((d.event.eq(0) & d.time.le(3)).sum()),
        'faq_max_gap': int(d.FAQTOTAL_gap.max()), 'ravlt_max_gap': int(d.AVDEL30MIN_gap.max()),
        'faq_gap_median': float(d.FAQTOTAL_gap.median()), 'ravlt_gap_median': float(d.AVDEL30MIN_gap.median()),
    }
    return d, design, cohort_summary

