"""Verify source-cohort membership and prepare the MRI-landmark sensitivity cohorts."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd

from scale_csf import extract
from landmark_models import MODELS

ROOT = Path(__file__).resolve().parents[1]
INPUT, OUT = ROOT / 'input', ROOT / 'results'
VOLUMES = {
    'HippocampusVolume': ['ST29SV', 'ST88SV'], 'EntorhinalVolume': ['ST24CV', 'ST83CV'],
    'FusiformVolume': ['ST26CV', 'ST85CV'], 'VentricularVolume': ['ST37SV','ST96SV','ST30SV','ST89SV'],
    'GrayMatterVolume': ['ST154SV'], 'IntracranialVolume': ['ST10CV']
}
HISTORY = ['CVDHis', 'HPHis', 'DMHis', 'HLHis']
PHASES = ('ADNI1', 'ADNIGO', 'ADNI2', 'ADNI3', 'ADNI4')
DIAGNOSES = {'CN': 1, 'MCI': 2, 'Dementia': 3}


def dates(s):
    return pd.to_datetime(s, format='mixed', errors='coerce')


def raw(bundle, prefix, cols=None):
    with ZipFile(INPUT / (bundle + '.zip')) as z:
        member, = [n for n in z.namelist() if Path(n).name.startswith(prefix)]
        return pd.read_csv(z.open(member), usecols=cols, low_memory=False)


def tab(workbook, sheet):
    s = pd.read_excel(workbook, sheet_name=sheet).set_index('ID').sort_index()
    assert s.index.is_unique
    return s


def source_inputs():
    rebuilt = tab(INPUT / 'model222.xlsx', 0)
    previous = tab(INPUT / 'model222.xlsx', 1)
    with ZipFile(INPUT / 'expanded.zip') as z:
        subset, = [n for n in z.namelist() if n.endswith('.xlsx')]
        candidates = tab(BytesIO(z.read(subset)), 1)
    assert set(candidates.index).isdisjoint(previous.index)
    return rebuilt, previous, candidates


def read_exports():
    reg = raw('baseline', 'REGISTRY_', ['RID','PHASE','VISCODE2','EXAMDATE','HAS_QC_ERROR'])
    reg['base'] = dates(reg.EXAMDATE)
    roster = reg.loc[reg.PHASE.isin(['ADNIGO','ADNI2']), 'RID'].unique()
    first = reg.loc[reg.PHASE.isin(PHASES) & reg.VISCODE2.eq('bl') &
                    reg.base.notna() & reg.HAS_QC_ERROR.fillna(0).eq(0)].copy()
    first['phase_rank'] = first.PHASE.map({name: index for index, name in enumerate(PHASES)})
    first = first.sort_values(['phase_rank','base']).drop_duplicates('RID').set_index('RID')

    dx = pd.read_csv(INPUT / 'DXSUM.csv', low_memory=False)
    dx = dx.loc[dx.DIAGNOSIS.isin(DIAGNOSES.values()) & dx.HAS_QC_ERROR.fillna(0).eq(0)].copy()
    dx['date'] = dates(dx.EXAMDATE)
    dated = dx.dropna(subset='date').sort_values('date', kind='stable')
    events = dated.loc[dated.DIAGNOSIS.eq(3)].drop_duplicates('RID').set_index('RID')
    last = dated.groupby('RID').date.max()
    undated = dx.loc[dx.date.isna(), 'RID'].unique()

    nfl = raw('supplement', 'ADNI_BLENNOW', ['RID','VISCODE2','DRAW_DATE','PLASMA_NFL'])
    nfl['date'] = dates(nfl.DRAW_DATE)
    ptau = raw('revision', 'UGOTPTAU181_', ['RID','VISCODE2','EXAMDATE','PLASMAPTAU181'])
    ptau['date'] = dates(ptau.EXAMDATE)
    csf = raw('supplement', 'UPENNMSMSABETA2_', ['RID','VISCODE2','EXAMDATE','ABETA42','ABETA40'])
    csf['date'] = dates(csf.EXAMDATE)
    pet = raw('revision', 'UCBERKELEY_AMY_6MM_', ['RID','VISCODE2','SCANDATE','qc_flag','AMYLOID_STATUS','CENTILOIDS','SUMMARY_SUVR'])
    pet['date'] = dates(pet.SCANDATE)
    pet = pet.loc[pet.qc_flag.isin([1,2])]
    cdr = raw('revision', 'CDR_', ['RID','VISCODE2','VISDATE','CDRSB','CDGLOBAL','HAS_QC_ERROR'])
    cdr['date'] = dates(cdr.VISDATE)
    cdr = cdr.loc[cdr.HAS_QC_ERROR.fillna(0).eq(0)]
    mmse = raw('revision','MMSE_', ['RID','VISCODE2','VISDATE','MMSCORE','HAS_QC_ERROR'])
    mmse['date'] = dates(mmse.VISDATE)
    mmse = mmse.loc[mmse.HAS_QC_ERROR.fillna(0).eq(0)]

    parts = sum(VOLUMES.values(), [])
    fs = raw('supplement', 'UCSFFSX51_',
             ['RID','VISCODE2','EXAMDATE','IMAGEUID','OVERALLQC',*parts])
    fs['date'] = dates(fs.EXAMDATE)
    fs = fs.loc[fs.OVERALLQC.eq('Pass') & fs.IMAGEUID.notna() & fs[parts].gt(0).all(axis=1)].copy()
    for col, pieces in VOLUMES.items():
        fs[col] = fs[pieces].sum(axis=1)

    # A baseline record establishes phase membership even when its examination date is absent.
    phase_rows = reg.loc[reg.PHASE.isin(PHASES) & reg.VISCODE2.eq('bl') &
                         reg.HAS_QC_ERROR.fillna(0).eq(0)].copy()
    phase_rows['phase_rank'] = phase_rows.PHASE.map({name: i for i, name in enumerate(PHASES)})
    first_phase = phase_rows.sort_values(['phase_rank','base']).drop_duplicates('RID')
    entrants = int(first_phase.PHASE.isin(['ADNIGO','ADNI2']).sum())
    return first, roster, dated, events, last, undated, nfl, ptau, csf, pet, cdr, mmse, fs, entrants


def match_value(source, base, fields, *, date=None, baseline=False):
    x = source.loc[source.RID.isin(base.index) & source.date.notna()].copy()
    if baseline:
        x = x.loc[x.VISCODE2.eq('bl')]
    valid = pd.Series(True, index=x.index)
    for field, reference in fields.items():
        valid &= np.isclose(pd.to_numeric(x[field], errors='coerce'), x.RID.map(reference), atol=.005, rtol=0)
    if date is not None:
        valid &= x.date.eq(x.RID.map(date))
    x = x.loc[valid]
    x['gap'] = (x.date - x.RID.map(base)).dt.days.abs()
    x = x.loc[x.gap.le(180)].sort_values(['RID', 'gap', 'date'])
    x = x.loc[x.gap.eq(x.groupby('RID').gap.transform('min'))]
    x = x.loc[x.groupby('RID').date.transform('nunique').eq(1)]
    return x.drop_duplicates('RID').set_index('RID').date


def selected_scans(fs, d):
    s = fs.loc[fs.RID.isin(d.index)].copy()
    s['matches_visit'] = s.date.eq(s.RID.map(d.scan_reported))
    s['gap'] = (s.date - s.RID.map(d.base)).dt.days.abs()
    s = s.loc[s.gap.le(180) & (s.matches_visit | s.VISCODE2.isin(['bl','sc','scmri']))].copy()
    s['matches_volumes'] = sum(np.isclose(s[x], s.RID.map(d[x]), atol=.5, rtol=0).astype(int)
                              for x in ['HippocampusVolume','EntorhinalVolume','FusiformVolume','VentricularVolume'])
    rank = ['matches_visit','gap','matches_volumes']
    selected = []
    for _, x in s.groupby('RID'):
        x = x.sort_values(rank, ascending=[False,True,False])
        tied = x.loc[x[rank].eq(x.iloc[0][rank]).all(axis=1)]
        if len(tied.drop_duplicates(['date','IMAGEUID',*VOLUMES])) == 1:
            selected.append(x.iloc[0])
    return pd.DataFrame(selected).set_index('RID')[['date',*VOLUMES]].rename(columns={'date':'scan_date'})


def model_inputs(workbook, sources):
    first, _, dx, events, last, undated, nfl, ptau, csf, pet, cdr, mmse, fs, _ = sources
    d = workbook.copy()
    d['base'] = dates(d.baseline_date)
    d['scan_reported'] = dates(d['MRI_扫描日期'])
    d['cdr'] = dates(d['CDR_检查日期'])
    d['mmse'] = dates(d['MMSE_检查日期'])
    d['nfl'] = match_value(nfl, d.base, {'PLASMA_NFL':d.PlasmaNFL}, baseline=True)
    d['ptau'] = match_value(ptau, d.base, {'PLASMAPTAU181':d.PlasmaPTAU181},
                           date=dates(d['PlasmaPTAU181采样日期_UGOT']))
    d['csf_verified'] = match_value(csf, d.base, {'ABETA42':d['PlasmaAβ42'], 'ABETA40':d['PlasmaAβ40']})
    d['entry_registry_match'] = d.base.eq(first.base) & d['入组PHASE'].eq(first.PHASE)
    base_dx = dx.loc[dx.VISCODE2.eq('bl') & dx.RID.isin(d.index)].copy()
    base_dx = base_dx.loc[base_dx.PHASE.eq(base_dx.RID.map(d['入组PHASE']))]
    base_dx = base_dx.loc[(base_dx.date-base_dx.RID.map(d.base)).dt.days.abs().le(180)]
    entry = base_dx.groupby('RID').DIAGNOSIS.agg(['min','max'])
    d['entry_diagnosis_match'] = d['入组当次诊断'].map(DIAGNOSES).eq(entry['min']) & entry['min'].eq(entry['max']).reindex(d.index,fill_value=False)
    d['event_date'] = events.date
    d['cause'] = events.DXDDUE
    d['last'] = last
    d['end'] = d.event_date.fillna(d['last'])
    d['event'] = d.event_date.notna().astype(int)
    d['undated'] = d.index.isin(undated)
    d['nfl_record_match'] = d.nfl.eq(dates(d['血浆采样日期']))
    d['last_record_match'] = d['last'].eq(dates(d['末次有效诊断记录日期']))
    reported_event = dates(d['首次AD或痴呆记录日期'])
    d['event_record_match'] = d.event_date.eq(reported_event) | (d.event_date.isna() & reported_event.isna())
    d['death_year'] = dates(d['死亡日期（源表原值）']).dt.year
    d['cdr_verified'] = match_value(cdr, d.base, {'CDRSB':d.CDRSB,'CDGLOBAL':d.CDGLOBAL}, date=d.cdr)
    d['mmse_verified'] = match_value(mmse, d.base, {'MMSCORE':d.MMSE}, date=d.mmse)
    selected = selected_scans(fs, d)
    d = d.drop(columns=[v for v in VOLUMES if v in d]).join(selected)
    d['Hippocampus_icv'] = d.HippocampusVolume / d.IntracranialVolume
    d['index_date'] = d[['base','nfl','ptau','scan_date']].max(axis=1)
    d['time'] = (d.end-d.index_date).dt.days / 365.25
    d['pet_date'] = dates(d['PET_扫描日期'])
    records = pet.loc[pet.RID.isin(d.index)].copy()
    records = records.loc[records.AMYLOID_STATUS.eq(1) &
                          records.date.eq(records.RID.map(d.pet_date))]
    d['pet_positive_verified'] = d.index.isin(records.RID)
    d['pet_before_landmark'] = d.pet_positive_verified & d.pet_date.le(d.index_date)
    with ZipFile(INPUT / 'supplement.zip') as z:
        for prefix, score, maximum in [('FAQ_', 'FAQTOTAL', 30), ('NEUROBAT_', 'AVDEL30MIN', 15)]:
            selected, _ = extract(z, prefix, score, maximum, d.reset_index())
            d = d.join(selected)
    return d


def threshold_eligible(d):
    complete = d[['base','nfl','ptau','scan_date','cdr_verified','FAQTOTAL','AVDEL30MIN']].notna().all(axis=1)
    return (d['入组当次诊断'].eq('MCI') & d.entry_registry_match & d.entry_diagnosis_match &
            d.nfl_record_match & d.last_record_match & d.event_record_match &
            d.pet_positive_verified & (d.pet_date-d.base).dt.days.abs().le(185) &
            ~d.undated & complete & d.cdr_verified.le(d.index_date) & d.time.gt(0))


def write_cohort(d, name):
    d = d.sort_index()
    assert d.index.is_unique and d.time.gt(0).all()
    d.to_csv(OUT / f'review_{name}.csv')


def main():
    OUT.mkdir(exist_ok=True)
    rebuilt, previous, candidates = source_inputs()
    sources = read_exports()
    original = pd.read_csv(INPUT / 'original_landmark.csv', index_col='ID')
    full = model_inputs(rebuilt, sources)
    added = full.loc[~full.index.isin(previous.index)]
    candidate_data = model_inputs(candidates, sources)
    # Retain the established linkage for participants in the submitted primary analysis.
    # All regression inputs in shared rows are unchanged, except the grey matter field
    # which is not used in these models and is independently selected from the MRI export.
    shared = original.loc[original.index.isin(rebuilt.index)]
    new = added.loc[threshold_eligible(added)]
    reconstructed = pd.concat([shared, new], axis=0)
    candidate_eligible = candidate_data.loc[threshold_eligible(candidate_data)]
    reduced = [x for x in dict.fromkeys(sum(MODELS.values(), [])) if x not in HISTORY+['PHS']]
    candidate_eligible = candidate_eligible.loc[candidate_eligible[reduced].notna().all(axis=1)]
    all_broader = pd.concat([original, candidate_eligible])
    original_anchored = original.assign(
        pet_date=dates(original['PET_扫描日期']), index_date=dates(original.index_date))
    pet = sources[9]
    valid_original = pet.loc[pet.RID.isin(original_anchored.index) & pet.AMYLOID_STATUS.eq(1) &
                             pet.date.eq(pet.RID.map(original_anchored.pet_date)), 'RID']
    confirmed = pd.concat([original_anchored.loc[original_anchored.index.isin(valid_original) &
                                                original_anchored.pet_date.le(original_anchored.index_date)],
                           candidate_eligible.loc[candidate_eligible.pet_before_landmark]])
    for name, data in [('submitted',original), ('reconstructed',reconstructed), ('wider',all_broader),
                       ('pet_confirmed',confirmed)]:
        write_cohort(data, name)

    def brief(d):
        return {'n':len(d),'events':int(d.event.sum()),'events_3y':int((d.event.eq(1)&d.time.le(3)).sum()),
                'early_censored':int((d.event.eq(0)&d.time.le(3)).sum())}

    def checks(d):
        cols = ['entry_registry_match','entry_diagnosis_match','nfl_record_match','last_record_match',
                'event_record_match','pet_positive_verified','pet_before_landmark','undated']
        return {**{x:int(d[x].sum()) for x in cols},
                **{x:int(d[x].notna().sum()) for x in ['nfl','ptau','csf_verified','cdr_verified','mmse_verified','scan_date','FAQTOTAL','AVDEL30MIN']},
                'eligible_for_primary_inputs_excluding_unavailable_history_phs':int(threshold_eligible(d).sum())}

    m = full['入组当次诊断'].eq('MCI')
    overlap = rebuilt.index.intersection(previous.index)
    exclusions = previous.loc[~previous.index.isin(rebuilt.index)]
    x = {'source_sizes':[len(rebuilt),len(previous),len(candidates)], 'overlap':len(overlap),
         'added_diagnoses':added['入组当次诊断'].value_counts().to_dict(),
         'removed_diagnoses':exclusions['入组当次诊断'].value_counts().to_dict(),
         'rebuilt_diagnoses':rebuilt['入组当次诊断'].value_counts().to_dict(),
         'candidate_overlap_rebuilt':int(candidates.index.isin(rebuilt.index).sum()),
         'rebuilt_with_study_screen_pet_positive_in_180d':int((rebuilt['PET_Aβ阳性状态'].eq(1)&rebuilt['PET_距基线天数'].abs().le(180)).sum()),
         'reported_positive_by_landmark_original':int(original_anchored.pet_date.le(original_anchored.index_date).sum()),
         'rebuilt_verification':checks(full),'rebuilt_mci_verification':checks(full.loc[m]),
         'new_mci_verification':checks(added.loc[added['入组当次诊断'].eq('MCI')]),
         'candidate_verification':checks(candidate_data),
         'history_nonmissing_candidates':{f:int(candidates[f].notna().sum()) for f in HISTORY+['Alcohol','Smoking','PHS']},
         'original':brief(original), 'reconstructed':brief(reconstructed), 'wider':brief(all_broader),
         'pet_confirmed':brief(confirmed), 'candidate_included':brief(candidate_eligible),
         'candidate_positive_pet_by_landmark_included':int(candidate_eligible.pet_before_landmark.sum()),
         'candidate_exclusion_combinations': candidate_data.loc[~candidate_data.index.isin(candidate_eligible.index)]
             [['entry_registry_match','entry_diagnosis_match','nfl_record_match','last_record_match','event_record_match','pet_positive_verified','undated']]
             .astype(int).value_counts().rename('n').reset_index().to_dict('records'),
         'export_phase_roster':len(sources[1]),
         'export_new_entrants':sources[-1],
         'export_new_entrants_dated':int(sources[0].PHASE.isin(['ADNIGO','ADNI2']).sum())}
    (OUT / 'cohort_review.json').write_text(json.dumps(x,indent=2))
    print(json.dumps(x,indent=2))


if __name__ == '__main__':
    main()
