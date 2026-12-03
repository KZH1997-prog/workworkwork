"""Build the prepared cohort files from the investigator workbook and the ADNI exports.

Run from the directory that contains `input/` and `results/`:

    python code/prepare/prepare_cohorts.py

`input/` holds the investigator's workbook of the source cohort (`model222.xlsx`, one row per
participant) and a directory `exports/` with the ADNI CSV downloads whose file names start with
the table names listed in EXPORTS. The recorded screening totals are supplied separately. The workbook is the final source roster.

Steps: link the NfL, p-tau181 and CSF Aβ records to each participant by measured value; derive the
date and recorded cause of the first dementia diagnosis and the date of the last valid diagnostic
assessment from DXSUM, using concordant REGISTRY and CDR dates when the DXSUM examination date is
missing; select the eligible UCSFFSX51 scan; define the landmarks, follow-up time and event status of
each cohort.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT, RESULTS = ROOT / 'input', ROOT / 'results'
EXPORTS = ('ADNI_BLENNOWPLASMANFLLONG', 'UGOTPTAU181', 'UPENNMSMSABETA2', 'UCSFFSX51', 'DXSUM', 'REGISTRY', 'CDR')
REGIONS = {
    'HippocampusVolume': ['ST29SV', 'ST88SV'],
    'EntorhinalVolume': ['ST24CV', 'ST83CV'],
    'FusiformVolume': ['ST26CV', 'ST85CV'],
    'VentricularVolume': ['ST37SV', 'ST96SV', 'ST30SV', 'ST89SV'],
    'GrayMatterVolume': ['ST154SV'],
    'IntracranialVolume': ['ST10CV'],
}


def dates(values):
    return pd.to_datetime(values, format='mixed', errors='coerce')


def table(prefix):
    path, = [path for path in sorted((INPUT / 'exports').glob('*.csv')) if path.name.startswith(prefix)]
    return pd.read_csv(path, low_memory=False)


def unique_date_by_value(source, reference, column, date_column):
    """Measurement date of the record whose value equals the workbook value, when the date is unique."""
    source = source.loc[source.RID.isin(reference.index)].copy()
    source['measure_date'] = dates(source[date_column])
    matched = source.loc[np.isclose(pd.to_numeric(source[column], errors='coerce'), source.RID.map(reference),
                                    atol=.005, rtol=1e-6)]
    unique = matched.groupby('RID').measure_date.nunique().reindex(reference.index, fill_value=0)
    return matched.groupby('RID').measure_date.min().reindex(reference.index).where(unique.eq(1)), unique


def main():
    RESULTS.mkdir(exist_ok=True)
    d = pd.read_excel(INPUT / 'model222.xlsx').set_index('ID').sort_index()
    assert d.index.is_unique

    # Measurement dates.
    nfl = table('ADNI_BLENNOWPLASMANFLLONG')
    baseline = nfl.loc[nfl.RID.isin(d.index) & nfl.VISCODE2.eq('bl') &
                       np.isclose(nfl.PLASMA_NFL, nfl.RID.map(d.PlasmaNFL), atol=.005, rtol=1e-6)].copy()
    baseline['sample_date'] = dates(baseline.DRAW_DATE)
    assert baseline.sample_date.notna().all() and baseline.groupby('RID').sample_date.nunique().eq(1).all()
    draw = baseline.groupby('RID').sample_date.first().reindex(d.index)
    assert draw.notna().all()

    ptau = table('UGOTPTAU181')
    ptau_date, unique = unique_date_by_value(ptau, d.PlasmaPTAU181, 'PLASMAPTAU181', 'EXAMDATE')
    unresolved = ptau.loc[ptau.RID.isin(d.index) & ptau.RID.map(ptau_date.isna())].copy()
    unresolved['measure_date'] = dates(unresolved.EXAMDATE)
    resolved = unresolved.loc[
        np.isclose(pd.to_numeric(unresolved.PLASMAPTAU181, errors='coerce'), unresolved.RID.map(d.PlasmaPTAU181), atol=1e-9, rtol=0)
        & unresolved.VISCODE2.eq(unresolved.RID.map(d['PlasmaPTAU181访视_UGOT']))
        & unresolved.measure_date.eq(dates(unresolved.RID.map(d['PlasmaPTAU181采样日期_UGOT'])))
    ].groupby('RID').measure_date.first()
    ptau_date = ptau_date.fillna(resolved)
    assert ptau_date.notna().all()

    csf = table('UPENNMSMSABETA2')
    csf = csf.loc[csf.RID.isin(d.index) &
                  np.isclose(pd.to_numeric(csf.ABETA42, errors='coerce'), csf.RID.map(d['PlasmaAβ42']), atol=.005, rtol=0) &
                  np.isclose(pd.to_numeric(csf.ABETA40, errors='coerce'), csf.RID.map(d['PlasmaAβ40']), atol=.005, rtol=0)].copy()
    csf['CSF_date'] = dates(csf.EXAMDATE)
    assert csf.CSF_date.notna().all() and csf.groupby('RID')[['CSF_date', 'ABETA42', 'ABETA40']].nunique().eq(1).all().all()
    csf = csf.drop_duplicates('RID').set_index('RID').reindex(d.index)
    assert csf.CSF_date.notna().all()

    # Outcome and follow-up from DXSUM.
    dx = table('DXSUM')
    dx = dx.loc[dx.RID.isin(d.index) & dx.DIAGNOSIS.isin([1, 2, 3])].copy()
    dx['date'] = dates(dx.EXAMDATE)
    dx['date_source'] = np.where(dx.date.notna(), 'DXSUM EXAMDATE', 'Unconfirmed')
    registry, cdr = table('REGISTRY'), table('CDR')
    keys = ['RID', 'PHASE', 'VISCODE', 'VISCODE2']
    missing = dx.loc[dx.date.isna()].copy()
    for index, row in missing.iterrows():
        if pd.isna(row.VISCODE2):
            continue
        same_visit = lambda frame: frame[keys].eq(row[keys]).all(axis=1)
        registry_dates = dates(registry.loc[same_visit(registry) & registry.VISTYPE.isin([1, 2]), 'EXAMDATE']).dropna().unique()
        cdr_dates = dates(cdr.loc[same_visit(cdr), 'VISDATE']).dropna().unique()
        if len(registry_dates) == len(cdr_dates) == 1 and registry_dates[0] == cdr_dates[0]:
            dx.loc[index, ['date', 'date_source']] = [registry_dates[0], 'REGISTRY EXAMDATE, concordant CDR VISDATE']
    restored = dx.loc[missing.index, keys + ['DIAGNOSIS', 'date', 'date_source']]
    restored.to_csv(RESULTS / 'restored_followup.csv', index=False)
    dated = dx.dropna(subset=['date']).sort_values('date', kind='stable')
    first = dated.loc[dated.DIAGNOSIS.eq(3)].drop_duplicates('RID').set_index('RID')

    f = pd.DataFrame(index=d.index)
    f['entry'] = d['入组当次诊断']
    qualifying_visits = {'m06', 'm12', 'm18', 'm24', 'm30', 'm36'}
    dementia = dx.loc[dx.DIAGNOSIS.eq(3) & dx.VISCODE2.isin(qualifying_visits), keys].drop_duplicates()
    clinical_dementia = cdr.loc[cdr.CDGLOBAL.ge(1), keys].drop_duplicates()
    ad_label = dementia.merge(clinical_dementia, on=keys).RID.unique()
    f['label'] = np.where(f.index.isin(ad_label), 'AD', 'MCI')
    if not f.label.eq(d.TotalProgression).all():
        raise ValueError('The reconstructed DXSUM/CDR labels do not match the source workbook.')
    f['base'] = dates(d.baseline_date)
    f['event_date'] = first.date
    f['cause'] = first.DXDDUE
    f['last'] = dated.groupby('RID').date.max()
    f['undated'] = f.index.isin(dx.loc[dx.date.isna(), 'RID'])
    f['death_year'] = dates(d['死亡日期（源表原值）']).dt.year
    f['mmse'] = dates(d['MMSE_检查日期'])
    f['cdr'] = dates(d['CDR_检查日期'])
    f['mri_linked'] = dates(d['MRI_扫描日期'])
    f['nfl'] = draw
    f['ptau'] = ptau_date
    f['ptau_linked'] = dates(d['PlasmaPTAU181采样日期_UGOT'])
    f['CSF_date'] = csf.CSF_date

    # Eligible MRI scan.
    fs = table('UCSFFSX51')
    fs = fs.loc[fs.RID.isin(d.index)].copy()
    fs['scan_date'] = dates(fs.EXAMDATE)
    fs['days_from_base'] = (fs.scan_date - fs.RID.map(f.base)).dt.days
    fs['documented_date'] = fs.scan_date.eq(fs.RID.map(f.mri_linked))
    fs['screening'] = fs.VISCODE2.isin(['bl', 'sc', 'scmri'])
    fs['complete_run'] = fs.STATUS.eq('complete')
    columns = sum(REGIONS.values(), [])
    fs['all_fields'] = fs[columns].gt(0).all(axis=1)
    for feature, parts in REGIONS.items():
        fs[feature] = fs[parts].sum(axis=1, min_count=len(parts))
    fs['regional_matches'] = sum(np.isclose(fs[feature], fs.RID.map(d[feature]), atol=.5, rtol=0).astype(int)
                                 for feature in REGIONS if feature in d and feature != 'GrayMatterVolume')
    eligible = fs.loc[fs.OVERALLQC.eq('Pass') & fs.all_fields & fs.scan_date.notna() & fs.IMAGEUID.notna() &
                      fs.days_from_base.abs().le(180) & (fs.documented_date | fs.screening)].copy()
    eligible['gap'] = eligible.days_from_base.abs()
    priority = ['documented_date', 'gap', 'regional_matches', 'complete_run']
    selected = []
    for rid, rows in eligible.groupby('RID'):
        ranked = rows.sort_values(priority, ascending=[False, True, False, False])
        top = ranked.loc[ranked[priority].eq(ranked.iloc[0][priority]).all(axis=1)]
        assert len(top.drop_duplicates(['IMAGEUID', 'scan_date', *REGIONS])) == 1, rid
        selected.append(top.iloc[0])
    mri = pd.DataFrame(selected).set_index('RID').sort_index()
    assert mri.index.is_unique and mri.OVERALLQC.eq('Pass').all()
    mri[['scan_date', 'VISCODE2', 'COLPROT', 'IMAGEUID', 'OVERALLQC', 'days_from_base', 'documented_date', 'regional_matches',
         *REGIONS]].to_csv(RESULTS / 'mri_replacement_linkage.csv')

    # Original label and its timing.
    years = (f.event_date - f.base).dt.days
    f['event_timing'] = np.select([years.le(0), years.le(3 * 365.25), years.gt(3 * 365.25)],
                                  ['At or before entry', 'After entry through year 3', 'After year 3'],
                                  default='No dated dementia')
    cross = f.groupby(['entry', 'label', 'event_timing']).size().unstack(fill_value=0)
    cross['Total'] = cross.sum(axis=1)
    cross.to_csv(RESULTS / 'label_crosstab.csv')
    f.to_csv(RESULTS / 'source_linkage_verified.csv')
    f['MRI_FS51_date'] = mri.scan_date

    # Cohorts.
    clinical = ['base', 'mmse', 'cdr', 'nfl', 'ptau']
    end = f.event_date.fillna(f['last'])
    eligible = f.entry.eq('MCI') & ~f.undated & (f.event_date.isna() | f.event_date.gt(f.base)) & f['last'].gt(f.base)
    assert f.loc[eligible, clinical + ['CSF_date']].notna().all().all()

    def cohort(x, name):
        x['time'] = (x.end - x.index_date).dt.days / 365.25
        x['event'] = x.event_date.notna().astype(int)
        assert x.time.gt(0).all() and x.index.is_unique
        x.sort_index().to_csv(RESULTS / f'cohort_{name}.csv')
        print(name, len(x), 'participants,', int(x.event.sum()), 'events')
        return x

    def landmark(fields, images=False):
        index = f[fields].max(axis=1)
        rows = eligible & f[fields].notna().all(axis=1) & end.gt(index)
        x = f.loc[rows].join(d.drop(columns=['TotalProgression']))
        if images:
            for field in REGIONS:
                x[field] = mri[field].reindex(x.index)
        x['index_date'] = index[rows]
        x['end'] = end[rows]
        return x

    plasma = cohort(landmark(clinical), 'nfl')
    cohort(landmark(clinical + ['CSF_date', 'MRI_FS51_date'], images=True), 'linked')
    # The clinical-plasma-CSF cohort starts follow-up at the later of the clinical-plasma landmark and the CSF date.
    later = plasma.copy()
    later['index_date'] = later[['index_date', 'CSF_date']].max(axis=1)
    cohort(later.loc[later.end.gt(later.index_date)].copy(), 'csf')


if __name__ == '__main__':
    main()
