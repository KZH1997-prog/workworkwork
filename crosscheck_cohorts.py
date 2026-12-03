"""Compare outcome and follow-up records of participants present in more than one prepared cohort file."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
FILES = {
    'Clinical-plasma': 'cohort_nfl.csv',
    'MRI': 'cohort_linked.csv',
    'Clinical-plasma-CSF': 'cohort_csf.csv',
    'Scale replacement': 'cohort_scales_csf.csv',
    'Primary MRI landmark': 'landmark_cohort.csv',
}
DATES = ['base', 'index_date', 'end', 'event_date', 'last']
frames = {}
for label, filename in FILES.items():
    df = pd.read_csv(out / filename, low_memory=False)
    for col in DATES:
        if col in df:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    frames[label] = df.set_index('ID').sort_index()

summary = {'files': {}, 'pairs': []}
for label, df in frames.items():
    summary['files'][label] = {
        'n': int(len(df)), 'events': int(df['event'].sum()),
        'events_by_3y': int((df['event'].eq(1) & df['time'].le(3)).sum()),
        'non_ad_events': int(df['cause'].eq(2).sum()),
        'has_index_date': 'index_date' in df, 'has_end': 'end' in df,
    }


def outcome_or_censoring_date(df):
    return df['event_date'].where(df['event'].eq(1), df['last'])


def implied_landmark(df):
    """Landmark implied by the stored time: outcome or censoring date minus observed years."""
    return outcome_or_censoring_date(df) - pd.to_timedelta(df['time'] * 365.25, unit='D')


def landmark(df):
    return df['index_date'] if 'index_date' in df else implied_landmark(df)


identities = {}
for label, df in frames.items():
    last = outcome_or_censoring_date(df)
    start = landmark(df)
    row = {'max_abs_days_error_time_scale': float(((last - start).dt.days - df['time'] * 365.25).abs().max())}
    if 'index_date' in df:
        parts = {'Clinical-plasma': ['base', 'nfl', 'ptau'],
                 'Clinical-plasma-CSF': ['base', 'nfl', 'ptau', 'CSF_date'],
                 'Scale replacement': ['base', 'nfl', 'ptau', 'CSF_date'],
                 'Primary MRI landmark': ['base', 'nfl', 'ptau', 'scan_date']}
        if label in parts:
            latest = df[parts[label]].apply(pd.to_datetime, errors='coerce').max(axis=1)
            row['landmark_is_latest_of'] = {'parts': parts[label],
                                            'max_abs_days_error': float((latest - df['index_date']).dt.days.abs().max()),
                                            'participants_differing': int((latest != df['index_date']).sum())}
        if 'end' in df:
            row['end_equals_outcome_or_censoring_date'] = float((last - df['end']).dt.days.abs().max())
        row['events_without_event_date'] = int((df['event'].eq(1) & df['event_date'].isna()).sum())
        row['censored_with_event_date'] = int((df['event'].eq(0) & df['event_date'].notna()).sum())
    identities[label] = row
summary['within_file'] = identities

names = list(FILES)
rows, detail = [], []
for i, a in enumerate(names):
    for b in names[i + 1:]:
        shared = frames[a].index.intersection(frames[b].index)
        x, y = frames[a].loc[shared], frames[b].loc[shared]
        rec = {'file_a': a, 'file_b': b, 'shared': int(len(shared))}
        rec['event_status_mismatches'] = int(x['event'].ne(y['event']).sum())
        rec['cause_mismatches'] = int(x['cause'].fillna(0).ne(y['cause'].fillna(0)).sum())
        differs = (x['event_date'] != y['event_date']) & ~(x['event_date'].isna() & y['event_date'].isna())
        rec['events_compared'] = int(x['event'].eq(1).sum())
        rec['event_date_mismatches'] = int(differs.sum())
        rec['last_assessment_date_mismatches'] = int((x['last'] != y['last']).sum())
        rec['baseline_date_mismatches'] = int((x['base'] != y['base']).sum())
        rec['death_year_mismatches'] = int(x['death_year'].fillna(-1).ne(y['death_year'].fillna(-1)).sum())
        la, lb = landmark(x), landmark(y)
        shift = (la - lb).dt.days
        rec['landmark_shift_days'] = {'min': int(shift.min()), 'median': float(shift.median()), 'max': int(shift.max()),
                                      'n_identical_landmark': int(shift.eq(0).sum())}
        rec['time_difference_matches_landmark_shift'] = bool(
            np.allclose(y['time'] - x['time'], shift / 365.25, atol=0.01))
        rec['events_by_3y_a'] = int((x['event'].eq(1) & x['time'].le(3)).sum())
        rec['events_by_3y_b'] = int((y['event'].eq(1) & y['time'].le(3)).sum())
        rows.append(rec)
        for rid in shared:
            detail.append({
                'ID': int(rid), 'file_a': a, 'file_b': b,
                'event_a': int(x.at[rid, 'event']), 'event_b': int(y.at[rid, 'event']),
                'event_date_a': str(x.at[rid, 'event_date'].date()) if pd.notna(x.at[rid, 'event_date']) else '',
                'event_date_b': str(y.at[rid, 'event_date'].date()) if pd.notna(y.at[rid, 'event_date']) else '',
                'last_a': str(x.at[rid, 'last'].date()) if pd.notna(x.at[rid, 'last']) else '',
                'last_b': str(y.at[rid, 'last'].date()) if pd.notna(y.at[rid, 'last']) else '',
                'landmark_a': str(la.at[rid].date()) if pd.notna(la.at[rid]) else '',
                'landmark_b': str(lb.at[rid].date()) if pd.notna(lb.at[rid]) else '',
                'time_a': round(float(x.at[rid, 'time']), 4), 'time_b': round(float(y.at[rid, 'time']), 4),
            })
summary['pairs'] = rows

primary = frames['Primary MRI landmark']
cdr_date = pd.to_datetime(primary['cdr'])
cb = (primary['base'] - cdr_date).dt.days
cd = (primary['index_date'] - cdr_date).dt.days
ld = (primary['index_date'] - primary['base']).dt.days
summary['cdr_sb_timing_days'] = {
    'before_first_baseline': {'min': int(cb.min()), 'median': float(cb.median()), 'max': int(cb.max())},
    'before_landmark': {'min': int(cd.min()), 'median': float(cd.median()), 'max': int(cd.max())},
    'landmark_after_first_baseline': {'min': int(ld.min()), 'max': int(ld.max())},
}
summary['non_ad_dementia_in_primary'] = [
    {'ID': int(rid), 'time_years': round(float(primary.at[rid, 'time']), 3),
     'within_3y': bool(primary.at[rid, 'time'] <= 3), 'date': str(primary.at[rid, 'event_date'].date())}
    for rid in primary.index[primary['cause'].eq(2)]]
summary['events_by_horizon_primary'] = {
    str(h): int((primary['event'].eq(1) & primary['time'].le(h)).sum()) for h in (1, 2, 3, 4, 5)}
summary['censored_before_horizon_primary'] = {
    str(h): int((primary['event'].eq(0) & primary['time'].le(h)).sum()) for h in (2, 3, 4)}
summary['entry_diagnosis_primary'] = {str(k): int(v) for k, v in primary['entry'].value_counts().items()}
summary['phase_primary'] = {str(k): int(v) for k, v in primary['入组PHASE'].value_counts().items()}

(out / 'cohort_file_consistency.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
pd.DataFrame(rows).to_csv(out / 'cohort_file_consistency.csv', index=False)
pd.DataFrame(detail).to_csv(out / 'cohort_file_consistency_by_participant.csv', index=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
