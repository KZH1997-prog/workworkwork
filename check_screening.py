"""Reproduce the source screening and verify PET linkage to the MRI cohort."""
import json
from pathlib import Path

import pandas as pd

from prepare_cohort_review import dates, raw, read_exports


def check_source_screen(first, dx, source, nfl, ptau, csf, cdr, mmse, pet, exceptions):
    entrants = first.index[first.PHASE.isin(['ADNIGO', 'ADNI2'])]

    def window(frame):
        timed = frame.loc[frame.RID.isin(entrants)].copy()
        timed['gap'] = (timed.date - timed.RID.map(first.base)).dt.days.abs()
        return timed.loc[timed.gap.le(180)].sort_values(['gap', 'date'], kind='stable')

    cdr = window(cdr).drop_duplicates('RID')
    mmse = window(mmse).drop_duplicates('RID')
    scans = raw('supplement', 'UCSFFSX51_', ['RID', 'EXAMDATE'])
    scans['date'] = dates(scans.EXAMDATE)
    clinical = (set(cdr.loc[cdr.CDGLOBAL.isin([0, .5]) & cdr.CDRSB.le(2.5), 'RID'])
                & set(mmse.loc[mmse.MMSCORE.between(26, 30), 'RID'])
                & set(window(scans).RID))

    nearest_pet = window(pet).drop_duplicates('RID')
    strict_pet = clinical & set(nearest_pet.loc[nearest_pet.AMYLOID_STATUS.eq(1), 'RID'])
    assert exceptions <= clinical and not exceptions & strict_pet
    after_pet = strict_pet | exceptions

    def positive(values):
        return pd.to_numeric(values, errors='coerce').gt(0)

    phs = raw('revision', 'DESIKANLAB_', ['RID', 'PHS'])
    apoe = raw('revision', 'APOERES_', ['RID', 'GENOTYPE'])
    expected_genotypes = ['2/2', '2/3', '2/4', '3/3', '3/4', '4/4']
    markers = [
        set(window(nfl.loc[nfl.VISCODE2.eq('bl') & positive(nfl.PLASMA_NFL)]).RID),
        set(window(ptau.loc[positive(ptau.PLASMAPTAU181)]).RID),
        set(window(csf.loc[positive(csf.ABETA42) & positive(csf.ABETA40)]).RID),
        set(phs.loc[phs.PHS.notna(), 'RID']),
        set(apoe.loc[apoe.GENOTYPE.isin(expected_genotypes), 'RID']),
    ]
    separate = [len(after_pet - eligible) for eligible in markers]
    kept = after_pet.copy()
    sequential = []
    for eligible in markers:
        sequential.append(len(kept - eligible))
        kept &= eligible

    visits = dx.loc[dx.date.gt(dx.RID.map(first.base)) & ~dx.VISCODE2.isin(['bl', 'sc', 'scmri'])]
    followup = kept & set(visits.RID)
    assert followup == set(source.index), 'Reconstructed roster differs from the investigator workbook'
    return [len(clinical), len(after_pet), len(kept), len(followup)], len(strict_pet), separate, sequential


def main():
    inp, out = Path('input'), Path('results')
    first, roster, dx, _, _, _, nfl, ptau, csf, _, cdr, mmse, _, entrants = read_exports()
    source = pd.read_excel(inp/'model222.xlsx').set_index('ID').sort_index()
    primary = pd.read_csv(out/'landmark_cohort.csv').sort_values('ID').set_index('ID')
    pet = raw('revision', 'UCBERKELEY_AMY_6MM_', ['RID','VISCODE2','SCANDATE','qc_flag','AMYLOID_STATUS'])
    pet = pet.loc[pet.qc_flag.isin([-1, 1, 2])].copy()
    pet['date'] = dates(pet.SCANDATE)
    source_pet = pet.loc[pet.RID.isin(source.index)].copy()
    linked = source_pet.loc[source_pet.date.eq(source_pet.RID.map(dates(source['PET_扫描日期'])))
                            & source_pet.AMYLOID_STATUS.eq(source_pet.RID.map(source['PET_Aβ阳性状态']))]
    positive = linked.loc[linked.AMYLOID_STATUS.eq(1)].copy()
    positive['gap'] = (positive.date - positive.RID.map(dates(source.baseline_date))).dt.days
    known = positive.loc[positive.RID.isin(primary.index)].copy()
    known['prior'] = known.date.le(known.RID.map(dates(primary.index_date)))
    assert source.index.is_unique and (dates(source.baseline_date) == first.base.reindex(source.index)).all()
    assert linked.RID.nunique() == len(source)
    assert known.RID.nunique() == len(primary) and known.gap.abs().le(180).all()

    # The two PET waivers are documented in the investigator cohort and confirmed in the PET export.
    late = positive.loc[positive.gap.abs().gt(180)]
    assert late.RID.nunique() == 1 and late.gap.eq(185).all()
    negative = linked.loc[linked.AMYLOID_STATUS.eq(0), 'RID'].unique()
    assert len(negative) == 1
    assert source_pet.loc[source_pet.RID.isin(negative) & source_pet.VISCODE2.eq('m24')
                          & source_pet.AMYLOID_STATUS.eq(1), 'RID'].nunique() == 1
    exceptions = set(late.RID) | set(negative)
    assert source.loc[list(exceptions), '入组当次诊断'].eq('CN').all()

    counts, strict_pet, separate, sequential = check_source_screen(
        first, dx, source, nfl, ptau, csf, cdr, mmse, pet, exceptions
    )
    entry = [len(roster), entrants]
    counts = entry + counts
    recorded = json.loads((inp/'source_screening_counts.json').read_text())['counts']
    assert counts == recorded
    result = {
        'registry_counts': entry,
        'reconstructed_source_screen_counts': counts,
        'strict_positive_within_180_days': strict_pet,
        'biofluid_genetic_unavailable_separately': separate,
        'biofluid_genetic_excluded_sequentially': sequential,
        'linked_source_PET': int(linked.RID.nunique()),
        'linked_primary_PET_positive': int(known.RID.nunique()),
        'linked_primary_PET_positive_by_landmark': int(known.loc[known.prior, 'RID'].nunique()),
        'linked_primary_PET_without_visual_QC': int(known.loc[known.qc_flag.eq(-1), 'RID'].nunique()),
        'linked_primary_PET_by_landmark_visually_reviewed': int(known.loc[known.prior & known.qc_flag.isin([1, 2]), 'RID'].nunique()),
    }
    (out/'screening_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
