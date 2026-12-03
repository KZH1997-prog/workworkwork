# -*- coding: utf-8 -*-
"""ADNI enrollment screening and dated cohort preparation / ADNI 入组筛选与日期重建。

Purpose / 用途
--------------
Construct source and analysis cohorts from ADNI exports. Export numerical RID
order, eligibility audit, measurement linkage, first dementia / last diagnostic
dates, cause of dementia, recorded death year, and classification labels.
从 ADNI 原始导出表开始，重建筛选及结局；不把最终名单当作筛选条件。

Requirements / 依赖: Python >=3.10; pandas >=2.0, numpy >=1.24, openpyxl >=3.1.
    python -m pip install pandas numpy openpyxl

Example / 示例 (Windows PowerShell, replace paths as needed):
    python Enrollment_Screening_Workflow.py `
      --exports "./data/adni_exports" `
      --exports "./data/additional_exports" `
      --workbook "./data/cohort_linkage.xlsx" `
      --output "./screening_results" --verify-counts

For expanded-cohort screening, add / 如需筛选扩大队列，增加:
    --expanded-histories "./data/expanded_histories.csv"
This file needs RID,CVDHis,HPHis,DMHis,HLHis,Alcohol,Smoking (YES/NO).
The additional candidates come from workbook sheet 扩大队列; their raw assay,
MRI, diagnostic and PET records are revalidated, with CSF/PHS not required.

Required ADNI CSV prefixes / 所需原始表（可带下载日期后缀）:
REGISTRY_, DXSUM_, CDR_, MMSE_, UCBERKELEY_AMY_6MM_, UCSFFSX51_,
ADNI_BLENNOWPLASMANFLLONG_, UGOTPTAU181_, UPENNMSMSABETA2_,
DESIKANLAB_, APOERES_, FAQ_, NEUROBAT_.
Folders and ZIPs are supported; identical duplicate files are collapsed;
different releases of the same table are rejected (use --table-map).

Linkage metadata / 测量链接信息
-----------------------------------
The workbook supplies documented scan/assay linkage, two individual PET
exceptions, clinical covariates and recorded death-year values. It is NOT used
to restrict the raw source screen. The derived source RID set must equal its
first sheet; otherwise execution stops with discrepancy files. Documented
linkage decisions are required to identify the selected measurement records.
先独立筛选，再逐 RID 核对。工作簿保存选定的测量日期/值、病史编码与死亡年；
这些链接信息用于确定对应的原始测量记录。

Source screen uses nearest MMSE/CDR, ANY dated MRI, and nearest PET within
inclusive +/-180 days. The source PET screen retains qc_flag -1,1,2;
-1 means no visual QC. A visually reviewed PET-by-landmark subset is also
exported using qc_flag 1,2.
The two PET-only exceptions are verified against raw records and logged;
the 180-day window is never globally changed to 185 days.

The longitudinal event is DXSUM DIAGNOSIS=3; it does NOT require CDGLOBAL>=1.
TotalProgression is a separate nominal-visit label, NOT a 3-year endpoint.
Death year is retained as a YEAR: January 1 in the workbook is not an observed
death date. This script does not impute a death date or fit prediction models.
死亡年仅保留年份；不将工作簿的 1 月 1 日占位值视为真实死亡日。
No predictor imputation, standardisation or feature fitting occurs here;
training-only standardisation remains in the separate modelling pipeline.
不填补预测变量，不在全队列预先标准化；标准化应在建模的训练折内完成。

All participant CSVs use ascending numeric RID, with 1-based row_order.
Keep participant-level exports in the authorised ADNI research environment;
review the applicable data-use terms before public distribution.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "1.0.0"
WINDOW = 180
PHASES = ["ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4"]
KEYS = ["RID", "PHASE", "VISCODE", "VISCODE2"]
REGIONS = {
    "HippocampusVolume": ["ST29SV", "ST88SV"],
    "EntorhinalVolume": ["ST24CV", "ST83CV"],
    "FusiformVolume": ["ST26CV", "ST85CV"],
    "VentricularVolume": ["ST37SV", "ST96SV", "ST30SV", "ST89SV"],
    "GrayMatterVolume": ["ST154SV"],
    "IntracranialVolume": ["ST10CV"],
}
DEMO = ["Age", "Gender", "Education", "APOE4", "CVDHis", "HPHis", "DMHis",
        "HLHis", "Alcohol", "Smoking", "Race", "Marriage"]
PRIMARY = DEMO + ["FAQTOTAL", "AVDEL30MIN", "CDRSB", "PlasmaNFL",
                  "PlasmaPTAU181", "Hippocampus_icv", "PHS"]
EXPECTED = {"go_adni2_roster": 1998, "new_entrants": 940,
            "clinical_mri": 689, "amyloid_pet": 284,
            "biofluid_genetics": 228, "source": 222,
            "entry_mci": 146, "cohort_nfl": 145,
            "primary_mri_before_complete_case": 119,
            "primary": 118, "primary_events": 53, "primary_events_3y": 34}


def require(condition, message):
    """Explicit checks remain active under python -O / 不使用可被关闭的 assert。"""
    if not bool(condition):
        raise ValueError(message)


def dates(s):
    return pd.to_datetime(s, format="mixed", errors="coerce")


def numeric(s):
    return pd.to_numeric(s, errors="coerce")


def qc(frame):
    require("HAS_QC_ERROR" in frame, "Missing HAS_QC_ERROR in a clinical table")
    return numeric(frame.HAS_QC_ERROR).fillna(0).eq(0)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Exports:
    """Resolve one release per table and record provenance / 记录输入版本与哈希。"""
    def __init__(self, locations, mapping=None):
        self.files = []
        self.manifest = []
        self.cache = {}
        self.mapping = mapping or {}
        for location in locations:
            p = Path(location)
            require(p.exists(), f"Input does not exist: {p}")
            if p.is_dir():
                self.files.extend((str(f), None) for f in sorted(p.rglob("*.csv")))
                for f in sorted(p.rglob("*.zip")):
                    self._zip(f)
            elif p.suffix.lower() == ".zip":
                self._zip(p)
            elif p.suffix.lower() == ".csv":
                self.files.append((str(p), None))
            else:
                raise ValueError(f"Use an export folder, CSV or ZIP: {p}")
        self.files = sorted(set(self.files), key=str)

    def _zip(self, path):
        with zipfile.ZipFile(path) as z:
            self.files.extend((str(path), n) for n in z.namelist()
                              if n.lower().endswith(".csv") and not n.startswith("__MACOSX/"))

    @staticmethod
    def read_bytes(item):
        path, member = item
        if member is None:
            return Path(path).read_bytes()
        with zipfile.ZipFile(path) as z:
            return z.read(member)

    def get(self, prefix, columns):
        if prefix not in self.cache:
            if prefix in self.mapping:
                # Mapping values: absolute CSV path, or "archive.zip::member.csv".
                parts = self.mapping[prefix].split("::", 1)
                matches = [(parts[0], parts[1] if len(parts) == 2 else None)]
            else:
                matches = [f for f in self.files
                           if Path(f[1] or f[0]).name.startswith(prefix + "_")]
            require(matches, f"Missing ADNI table: {prefix}_*.csv")
            versions = {}
            for item in matches:
                blob = self.read_bytes(item)
                versions.setdefault(digest(blob), (item, blob))
            require(len(versions) == 1,
                    f"Multiple different releases of {prefix}; use --table-map: {matches}")
            sha, ((path, member), blob) = next(iter(versions.items()))
            frame = pd.read_csv(io.BytesIO(blob), low_memory=False)
            require("RID" in frame, f"No RID column: {prefix}")
            rid = numeric(frame.RID)
            require(rid.notna().all() and rid.mod(1).eq(0).all(),
                    f"Non-integral/missing RID in {prefix}")
            frame["RID"] = rid.astype("int64")
            # CSV row includes the header as line 1 / 可追溯到原表行号。
            frame = frame.copy()
            frame["source_row"] = np.arange(2, len(frame) + 2)
            self.manifest.append(dict(table=prefix, path=path, zip_member=member,
                                      sha256=sha, rows=len(frame)))
            self.cache[prefix] = frame
        frame = self.cache[prefix]
        require(set(columns) <= set(frame),
                f"Missing columns in {prefix}: {sorted(set(columns) - set(frame))}")
        return frame[list(dict.fromkeys(["RID", *columns, "source_row"]))].copy()


def write_csv(frame, path, *, participant_index=True):
    x = frame.copy()
    if participant_index:
        if "RID" not in x:
            x = x.rename_axis("RID").reset_index()
        require(x.RID.is_unique, f"Duplicate RID in {path}")
        x = x.sort_values("RID", kind="stable").reset_index(drop=True)
        x = x.drop(columns="row_order", errors="ignore")
        x.insert(0, "row_order", np.arange(1, len(x) + 1))
    x.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def nearest(frame, base, value_fields=()):
    """Nearest dated record, inclusive +/-180d; conflicts at equal rank stop.
    最近记录，等距先选较早日期；同 RID 同日期存在不同关键值时停止。
    """
    x = frame.loc[frame.RID.isin(base.index) & frame.date.notna()].copy()
    x["gap"] = (x.date - x.RID.map(base)).dt.days.abs()
    x = x.loc[x.gap.le(WINDOW)].sort_values(["RID", "gap", "date", "source_row"])
    for field in value_fields:
        require(x.groupby(["RID", "date"])[field].nunique().le(1).all(),
                f"Conflicting {field} at the same RID/date")
    return x.drop_duplicates("RID").set_index("RID")


def read_workbook(path):
    d = pd.read_excel(path, sheet_name=0).rename(columns={"ID": "RID"})
    require("RID" in d and d.RID.is_unique, "Workbook needs unique ID or RID")
    r = numeric(d.RID)
    require(r.notna().all() and r.mod(1).eq(0).all(), "Invalid workbook RID")
    d["RID"] = r.astype(int)
    return d.set_index("RID").sort_index()


def recover_diagnostic_dates(dx, reg, cdr):
    """Recover only concordant REGISTRY/CDR dates at ALL four visit keys.
    仅当同 RID/PHASE/VISCODE/VISCODE2 的两表日期唯一且一致时回填。
    """
    x = dx.loc[dx.DIAGNOSIS.isin([1, 2, 3]) & qc(dx)].copy()
    x["date"] = dates(x.EXAMDATE)
    x["date_source"] = np.where(x.date.notna(), "DXSUM.EXAMDATE", "unconfirmed")
    for idx, row in x.loc[x.date.isna()].iterrows():
        if row[KEYS].isna().any():
            continue
        rd = dates(reg.loc[reg[KEYS].eq(row[KEYS]).all(axis=1)
                           & reg.VISTYPE.isin([1, 2]), "EXAMDATE"]).dropna().unique()
        cd = dates(cdr.loc[cdr[KEYS].eq(row[KEYS]).all(axis=1), "VISDATE"]).dropna().unique()
        if len(rd) == len(cd) == 1 and rd[0] == cd[0]:
            x.loc[idx, ["date", "date_source"]] = [rd[0], "REGISTRY+CDR concordant"]
    dated = x.loc[x.date.notna()]
    require(dated.groupby(["RID", "date"]).DIAGNOSIS.nunique().le(1).all(),
            "Conflicting DXSUM diagnoses on the same RID/date")
    return x


def pet_exceptions(workbook, pet, baseline):
    """Verify the two historical PET waivers, never infer waivers for all CN.
    从已记录 PET 链接确认两例例外；不得对其他 CN 自动放宽。
    """
    rows = []
    for rid, row in workbook.iterrows():
        day = dates(pd.Series([row["PET_扫描日期"]])).iloc[0]
        status = row["PET_Aβ阳性状态"]
        matches = pet.loc[pet.RID.eq(rid) & pet.date.eq(day)
                          & pet.AMYLOID_STATUS.eq(status)]
        require(len(matches) > 0, f"Workbook PET linkage not verified for RID {rid}")
        gap = (day - baseline.get(rid, pd.NaT)).days
        reason = None
        if status == 1 and abs(gap) > WINDOW:
            require(gap == 185, f"Unexpected out-of-window PET: RID {rid}")
            positive = matches.iloc[0]
            reason = "documented positive PET at baseline +185 days"
        elif status == 0:
            later = pet.loc[pet.RID.eq(rid) & pet.VISCODE2.eq("m24")
                            & pet.AMYLOID_STATUS.eq(1) & pet.date.notna()]
            require(len(later) > 0, f"No month-24 positive PET: RID {rid}")
            positive = later.sort_values(["date", "source_row"]).iloc[0]
            reason = "documented negative baseline PET, positive month-24 PET"
        if reason:
            require(row["入组当次诊断"] == "CN", f"PET exception is not CN: {rid}")
            rows.append(dict(RID=rid, reason=reason, linked_pet_date=day,
                             verified_positive_date=positive.date,
                             positive_source_row=int(positive.source_row)))
    return pd.DataFrame(rows, columns=["RID", "reason", "linked_pet_date",
                                      "verified_positive_date", "positive_source_row"])


def source_screen(ex, d, out):
    reg = ex.get("REGISTRY", KEYS[1:] + ["EXAMDATE", "VISTYPE", "HAS_QC_ERROR"])
    dx = ex.get("DXSUM", KEYS[1:] + ["EXAMDATE", "DIAGNOSIS", "DXDDUE", "HAS_QC_ERROR"])
    cdr = ex.get("CDR", KEYS[1:] + ["VISDATE", "CDRSB", "CDGLOBAL", "HAS_QC_ERROR"])
    mmse = ex.get("MMSE", ["VISCODE2", "VISDATE", "MMSCORE", "HAS_QC_ERROR"])
    pet = ex.get("UCBERKELEY_AMY_6MM", ["VISCODE2", "SCANDATE", "AMYLOID_STATUS", "qc_flag"])
    fs = ex.get("UCSFFSX51", ["VISCODE2", "EXAMDATE", "IMAGEUID", "OVERALLQC", "STATUS",
                             *sum(REGIONS.values(), [])])
    nfl = ex.get("ADNI_BLENNOWPLASMANFLLONG", ["VISCODE2", "DRAW_DATE", "PLASMA_NFL"])
    ptau = ex.get("UGOTPTAU181", ["VISCODE2", "EXAMDATE", "PLASMAPTAU181"])
    csf = ex.get("UPENNMSMSABETA2", ["VISCODE2", "EXAMDATE", "ABETA42", "ABETA40"])
    phs = ex.get("DESIKANLAB", ["PHS"])
    apoe = ex.get("APOERES", ["GENOTYPE"])
    for frame, col in [(reg, "EXAMDATE"), (cdr, "VISDATE"), (mmse, "VISDATE"),
                       (pet, "SCANDATE"), (fs, "EXAMDATE"), (nfl, "DRAW_DATE"),
                       (ptau, "EXAMDATE"), (csf, "EXAMDATE")]:
        frame["date"] = dates(frame[col])
    # First PHASE is assigned even if its baseline date is missing. A missing
    # earlier baseline must not make an ADNI1 rollover look like a new entrant.
    # 无日期的早期 bl 也用于识别阶段，避免把 ADNI1 延续者误当新入组者。
    roster = set(reg.loc[reg.PHASE.isin(["ADNIGO", "ADNI2"]), "RID"])
    bl = reg.loc[reg.PHASE.isin(PHASES) & reg.VISCODE2.eq("bl") & qc(reg)].copy()
    bl["phase_rank"] = bl.PHASE.map({p: i for i, p in enumerate(PHASES)})
    first_phase = bl.sort_values(["phase_rank", "date", "source_row"]).drop_duplicates("RID").set_index("RID")
    first = bl.loc[bl.date.notna()].sort_values(["phase_rank", "date", "source_row"]).drop_duplicates("RID").set_index("RID")
    base = first.date
    entrants = roster & set(first_phase.index[first_phase.PHASE.isin(["ADNIGO", "ADNI2"])])
    # Date-verifiable baseline needed for timed matching / 时间筛选必须有基线日期。
    base = base.reindex(sorted(entrants)).dropna()
    cdr_good, mmse_good = cdr.loc[qc(cdr)], mmse.loc[qc(mmse)]
    c = nearest(cdr_good, base, ["CDGLOBAL", "CDRSB"])
    m = nearest(mmse_good, base, ["MMSCORE"])
    any_mri = nearest(fs, base)
    pet_good = pet.loc[pet.qc_flag.isin([-1, 1, 2])].copy()
    p = nearest(pet_good, base, ["AMYLOID_STATUS"])
    clinical = set(c.index[c.CDGLOBAL.isin([0, .5]) & c.CDRSB.le(2.5)]) & set(m.index[m.MMSCORE.between(26, 30)]) & set(any_mri.index)
    strict_pet = clinical & set(p.index[p.AMYLOID_STATUS.eq(1)])
    exceptions = pet_exceptions(d, pet_good, first.date)
    exception_ids = set(exceptions.RID)
    require(exception_ids <= clinical and not exception_ids & strict_pet,
            "PET waiver must pass all clinical rules and be outside strict PET set")
    after_pet = strict_pet | exception_ids
    write_csv(exceptions, out / "pet_exceptions_verified.csv")
    marker_sets = {
        "nfl": set(nearest(nfl.loc[nfl.VISCODE2.eq("bl") & numeric(nfl.PLASMA_NFL).gt(0)], base).index),
        "ptau181": set(nearest(ptau.loc[numeric(ptau.PLASMAPTAU181).gt(0)], base).index),
        "csf_abeta": set(nearest(csf.loc[numeric(csf.ABETA42).gt(0) & numeric(csf.ABETA40).gt(0)], base).index),
        "phs": set(phs.loc[numeric(phs.PHS).notna(), "RID"]),
        "apoe": set(apoe.loc[apoe.GENOTYPE.isin(["2/2", "2/3", "2/4", "3/3", "3/4", "4/4"]), "RID"]),
    }
    # Source screen follows the original dated DXSUM export; restored dates
    # are used later for outcomes / 回填日期只用于后续结局重建。
    dx_original_date = dates(dx.EXAMDATE)
    visits = dx.loc[qc(dx) & dx.DIAGNOSIS.isin([1, 2, 3])
                    & dx_original_date.gt(dx.RID.map(first.date))
                    & ~dx.VISCODE2.isin(["bl", "sc", "scmri"])]
    kept = after_pet.copy()
    marker_counts = []
    for name, ids in marker_sets.items():
        marker_counts.append(dict(criterion=name, unavailable_before_joint_screen=len(after_pet - ids),
                                  excluded_sequentially=len(kept - ids)))
        kept &= ids
    source = kept & set(visits.RID)
    stages = [("go_adni2_roster", roster), ("new_entrants", entrants),
              ("clinical_mri", clinical), ("amyloid_pet", after_pet),
              ("biofluid_genetics", kept), ("source", source)]
    audit = pd.DataFrame(index=pd.Index(sorted(roster), name="RID"))
    audit["first_exclusion"] = "retained_source"
    audit["baseline_date"] = first.date
    audit["entry_phase"] = first_phase.PHASE
    audit["nearest_mmse"] = m.MMSCORE
    audit["nearest_mmse_date"] = m.date
    audit["nearest_cdr_global"] = c.CDGLOBAL
    audit["nearest_cdr_sb"] = c.CDRSB
    audit["nearest_cdr_date"] = c.date
    audit["has_mri_within_180_days"] = audit.index.isin(any_mri.index)
    audit["nearest_pet_date"] = p.date
    audit["nearest_pet_amyloid_status"] = p.AMYLOID_STATUS
    audit["nearest_pet_qc_flag"] = p.qc_flag
    audit["pet_exception"] = audit.index.isin(exception_ids)
    clinical_criteria = {
        "MMSE_26_to_30": set(m.index[m.MMSCORE.between(26, 30)]),
        "CDR_global_0_or_0_5": set(c.index[c.CDGLOBAL.isin([0, .5])]),
        "CDR_SB_at_most_2_5": set(c.index[c.CDRSB.le(2.5)]),
        "dated_MRI_within_180_days": set(any_mri.index),
    }
    clinical_remaining, clinical_counts = entrants.copy(), []
    for name, ids in clinical_criteria.items():
        audit["passes_" + name] = audit.index.isin(ids)
        clinical_counts.append(dict(criterion=name, unavailable_or_ineligible_before_joint_screen=len(entrants - ids),
                                    excluded_sequentially=len(clinical_remaining - ids)))
        clinical_remaining &= ids
    require(clinical_remaining == clinical, "Clinical criterion accounting mismatch")
    write_csv(pd.DataFrame(clinical_counts), out / "clinical_mri_exclusions.csv", participant_index=False)
    counts, previous = [], roster
    for name, ids in stages:
        require(ids <= previous, f"Non-nested screening stage: {name}")
        audit[name] = audit.index.isin(ids)
        if name != "go_adni2_roster":
            audit.loc[sorted(previous - ids), "first_exclusion"] = name
        write_csv(pd.DataFrame({"RID": sorted(ids)}), out / f"RID_{name}.csv")
        counts.append(dict(stage=name, retained=len(ids), excluded=len(previous - ids)))
        previous = ids
    for name, ids in marker_sets.items():
        audit["has_" + name] = audit.index.isin(ids)
    write_csv(audit, out / "source_screening_audit.csv")
    write_csv(pd.DataFrame(counts), out / "screening_counts.csv", participant_index=False)
    write_csv(pd.DataFrame(marker_counts), out / "biofluid_genetic_exclusions.csv", participant_index=False)
    discrepancy = pd.DataFrame({"RID": sorted(source ^ set(d.index))})
    discrepancy["in_reconstructed_source"] = discrepancy.RID.isin(source)
    discrepancy["in_workbook"] = discrepancy.RID.isin(d.index)
    write_csv(discrepancy, out / "source_roster_discrepancies.csv")
    require(source == set(d.index), "Source RID mismatch; inspect source_roster_discrepancies.csv")
    require(dates(d.baseline_date).eq(first.date.reindex(d.index)).all(), "Workbook baseline mismatch")
    return dict(reg=reg, dx=dx, cdr=cdr, mmse=mmse, pet=pet_good, fs=fs,
                nfl=nfl, ptau=ptau, csf=csf, first=first), {x["stage"]: x["retained"] for x in counts}


def linked_measurement(frame, d, fields, *, date_field=None, visit_field=None, baseline_only=False,
                       allow_missing=False):
    """Link measured values and a unique date, not nearest arbitrary values.
    使用工作簿记录的值/日期/访视链接原始测量，确定对应样本。
    """
    x = frame.loc[frame.RID.isin(d.index) & frame.date.notna()].copy()
    if baseline_only:
        x = x.loc[x.VISCODE2.eq("bl")]
    valid = pd.Series(True, index=x.index)
    for raw_col, ref_col in fields.items():
        valid &= np.isclose(numeric(x[raw_col]), numeric(x.RID.map(d[ref_col])), atol=.005, rtol=0)
    x = x.loc[valid]
    # A rounded value may appear at multiple dates; documented date/visit then
    # resolves it / 相同四舍五入值对应多日期时，用工作簿日期与访视消歧。
    if date_field:
        x = x.loc[x.date.eq(dates(x.RID.map(d[date_field])))]
    if visit_field:
        x = x.loc[x.VISCODE2.eq(x.RID.map(d[visit_field]))]
    require(x.groupby("RID").date.nunique().le(1).all(), "Ambiguous assay linkage")
    y = x.sort_values(["date", "source_row"]).drop_duplicates("RID").set_index("RID").reindex(d.index)
    require(allow_missing or y.date.notna().all(), f"Unresolved assay linkage: {list(d.index[y.date.isna()])}")
    require(((y.date - dates(d.baseline_date)).dt.days.abs().le(WINDOW) | y.date.isna()).all(),
            "Linked assay outside +/-180 days")
    return y


def select_mri(fs, d, out):
    x = fs.loc[fs.RID.isin(d.index)].copy()
    x["documented_date"] = x.date.eq(dates(x.RID.map(d["MRI_扫描日期"])))
    x["gap"] = (x.date - dates(x.RID.map(d.baseline_date))).dt.days.abs()
    parts = sum(REGIONS.values(), [])
    valid = (x.OVERALLQC.eq("Pass") & x.IMAGEUID.notna() & x.date.notna()
             & x[parts].apply(numeric).gt(0).all(axis=1) & x.gap.le(WINDOW)
             & (x.documented_date | x.VISCODE2.isin(["bl", "sc", "scmri"])))
    x = x.loc[valid].copy()
    for field, pieces in REGIONS.items():
        x[field] = x[pieces].sum(axis=1, min_count=len(pieces))
    x["regional_matches"] = sum(np.isclose(x[f], x.RID.map(d[f]), atol=.5, rtol=0).astype(int)
                                  for f in REGIONS if f in d and f != "GrayMatterVolume")
    x["complete_run"] = x.STATUS.eq("complete")
    rank = ["documented_date", "gap", "regional_matches", "complete_run"]
    selected = []
    for rid, rows in x.groupby("RID"):
        ranked = rows.sort_values(rank, ascending=[False, True, False, False], kind="stable")
        top = ranked.loc[ranked[rank].eq(ranked.iloc[0][rank]).all(axis=1)]
        require(len(top.drop_duplicates(["IMAGEUID", "date", *REGIONS])) == 1,
                f"MRI tie requires adjudication for RID {rid}")
        selected.append(top.iloc[0])
    cols = ["RID", "date", "IMAGEUID", "VISCODE2", "OVERALLQC", "gap", "source_row", *rank, *REGIONS]
    m = pd.DataFrame(selected).reindex(columns=list(dict.fromkeys(cols))).set_index("RID")
    m = m.rename(columns={"date": "scan_date"})
    write_csv(m, out / "mri_replacement_linkage.csv")
    return m


def score_at_landmark(ex, prefix, field, maximum, f):
    x = ex.get(prefix, ["VISCODE2", "VISDATE", "HAS_QC_ERROR", field])
    x[field] = numeric(x[field])
    x["date"] = dates(x.VISDATE)
    x["gap"] = (x.RID.map(f.index_date) - x.date).dt.days
    x = x.loc[qc(x) & x[field].between(0, maximum) & x[field].mod(1).eq(0)
              & x.VISCODE2.notna() & x.date.notna() & x.gap.between(0, WINDOW)]
    require(x.groupby(["RID", "date"])[field].nunique().le(1).all(), f"Conflicting {field}")
    x = x.sort_values(["RID", "gap", "VISCODE2", "source_row"]).drop_duplicates("RID").set_index("RID")
    return x[[field, "date", "gap", "VISCODE2", "source_row"]].rename(
        columns={c: f"{field}_{c}" for c in ["date", "gap", "VISCODE2", "source_row"]})


def add_survival(f, fields):
    x = f.copy()
    x["index_date"] = x[fields].max(axis=1)
    x["end"] = x.event_date.fillna(x["last"])
    x["time"] = (x.end - x.index_date).dt.days / 365.25
    x["event"] = x.event_date.notna().astype(int)
    # Three-year binary status is unknown for early censoring / 提前删失不记作阴性。
    x["event_by_3y"] = pd.Series(pd.NA, index=x.index, dtype="Int64")
    x.loc[x.time.gt(3), "event_by_3y"] = 0
    x.loc[x.event.eq(1) & x.time.between(0, 3, inclusive="right"), "event_by_3y"] = 1
    x.loc[x.event.eq(0) & x.time.ge(3), "event_by_3y"] = 0
    return x


def build_cohorts(ex, d, raw, out, counts, *, relaxed=False):
    nfl = linked_measurement(raw["nfl"], d, {"PLASMA_NFL": "PlasmaNFL"}, baseline_only=True)
    ptau = linked_measurement(raw["ptau"], d, {"PLASMAPTAU181": "PlasmaPTAU181"},
                              date_field="PlasmaPTAU181采样日期_UGOT", visit_field="PlasmaPTAU181访视_UGOT")
    csf = linked_measurement(raw["csf"], d, {"ABETA42": "PlasmaAβ42", "ABETA40": "PlasmaAβ40"},
                             allow_missing=relaxed)
    dx = recover_diagnostic_dates(raw["dx"].loc[raw["dx"].RID.isin(d.index)], raw["reg"], raw["cdr"])
    write_csv(dx, out / "diagnostic_visit_audit.csv", participant_index=False)
    write_csv(dx.loc[dates(dx.EXAMDATE).isna()], out / "restored_followup.csv", participant_index=False)
    dated = dx.loc[dx.date.notna()].sort_values(["date", "source_row"], kind="stable")
    first = dated.loc[dated.DIAGNOSIS.eq(3)].drop_duplicates("RID").set_index("RID")
    require(dated.loc[dated.DIAGNOSIS.eq(3)].groupby(["RID", "date"]).DXDDUE.nunique().le(1).all(),
            "Conflicting dementia causes at first diagnosis")
    f = d.copy()
    f["ID"] = f.index  # RID alias for downstream analysis / 下游分析使用的 RID 别名。
    f["base"] = dates(d.baseline_date)
    f["entry"] = d["入组当次诊断"]
    # Verify baseline diagnosis from DXSUM, independent of workbook description.
    # Entry diagnosis uses the nominal phase/baseline visit. Two source CN
    # records have discrepant DXSUM baseline dates; log, never rewrite them.
    # 入组诊断按阶段+bl 匹配；两例 CN 的诊断日期与 REGISTRY 不符，保留并记录。
    bdx = dx.loc[dx.VISCODE2.eq("bl") & dx.PHASE.eq(dx.RID.map(d["入组PHASE"]))].copy()
    bdx["days_from_registry_baseline"] = (bdx.date - bdx.RID.map(f.base)).dt.days
    write_csv(bdx, out / "baseline_diagnosis_linkage.csv", participant_index=False)
    b = bdx.groupby("RID").DIAGNOSIS.agg(["min", "max"]).reindex(d.index)
    require(b["min"].eq(b["max"]).all() and b["min"].eq(f.entry.map({"CN": 1, "MCI": 2, "Dementia": 3})).all(),
            "Baseline DXSUM diagnosis mismatch")
    f["event_date"] = first.date
    f["cause"] = first.DXDDUE
    f["event_date_source"] = first.date_source
    f["last"] = dated.groupby("RID").date.max()
    f["undated"] = f.index.isin(dx.loc[dx.date.isna(), "RID"])
    f["undated_dementia"] = f.index.isin(dx.loc[dx.date.isna() & dx.DIAGNOSIS.eq(3), "RID"])
    # Any valid diagnosis with an unconfirmed date prevents survival inclusion.
    # 任何无法确认日期的有效诊断记录都阻止进入生存队列。
    qualifying = dx.loc[dx.DIAGNOSIS.eq(3) & dx.VISCODE2.isin(["m06", "m12", "m18", "m24", "m30", "m36"]), KEYS].dropna().drop_duplicates()
    cdr_dem = raw["cdr"].loc[raw["cdr"].CDGLOBAL.ge(1), KEYS].dropna().drop_duplicates()
    labelled = set(qualifying.merge(cdr_dem, on=KEYS).RID)
    f["TotalProgression_reconstructed"] = np.where(f.index.isin(labelled), "AD", "MCI")
    f["label"] = f.TotalProgression_reconstructed
    require(f.label.eq(d.TotalProgression).all(), "Reconstructed nominal label differs from workbook")
    f["death_year"] = dates(d["死亡日期（源表原值）"]).dt.year.astype("Int64")
    f["death_year_source"] = np.where(f.death_year.notna(), "investigator workbook: ADNI recorded year", "not recorded")
    f["nfl"], f["ptau"], f["CSF_date"] = nfl.date, ptau.date, csf.date
    f["PlasmaNFL"], f["PlasmaPTAU181"] = nfl.PLASMA_NFL, ptau.PLASMAPTAU181
    f["CSFAbeta42"], f["CSFAbeta40"] = csf.ABETA42, csf.ABETA40
    f["CSFAbeta42ratio40"] = f.CSFAbeta42 / f.CSFAbeta40
    # Keep historical CSF aliases for compatibility; never describe them as plasma.
    f["PlasmaAβ42"], f["PlasmaAβ40"] = f.CSFAbeta42, f.CSFAbeta40
    for name, frame in [("nfl", nfl), ("ptau", ptau), ("csf", csf)]:
        f[name + "_source_row"] = frame.source_row
    f["mmse"] = dates(d["MMSE_检查日期"])
    f["cdr"] = dates(d["CDR_检查日期"])
    # Check selected clinical values against the original records.
    for name, frame, date_col, values in [
        ("mmse", raw["mmse"], "MMSE_检查日期", {"MMSCORE": "MMSE"}),
        ("cdr", raw["cdr"], "CDR_检查日期", {"CDRSB": "CDRSB", "CDGLOBAL": "CDGLOBAL"})]:
        linked_measurement(frame.loc[qc(frame)], d, values, date_field=date_col)
    phs = ex.get("DESIKANLAB", ["PHS"])
    apoe = ex.get("APOERES", ["GENOTYPE"])
    apoe["APOE4"] = apoe.GENOTYPE.astype(str).str.split("/").apply(lambda v: v.count("4"))
    for raw_values, raw_field, target in [(phs, "PHS", "PHS"), (apoe, "APOE4", "APOE4")]:
        match = np.isclose(numeric(raw_values[raw_field]), numeric(raw_values.RID.map(d[target])), atol=.000001, rtol=0)
        needed = set(d.index[d[target].notna()]) if relaxed and target == "PHS" else set(d.index)
        require(needed <= set(raw_values.loc[match, "RID"]), f"Unverified {target}")
    mri = select_mri(raw["fs"], d, out)
    f["scan_date"] = mri.scan_date
    for field in REGIONS:
        f[field] = mri[field]
    f["Hippocampus_icv"] = f.HippocampusVolume / f.IntracranialVolume
    for field in ["Entorhinal", "Fusiform"]:
        f[field + "_icv"] = f[field + "Volume"] / f.IntracranialVolume
    f["pet_date"] = dates(d["PET_扫描日期"])
    f["pet_positive"] = d["PET_Aβ阳性状态"].eq(1)
    linked_pet = raw["pet"].loc[raw["pet"].date.eq(raw["pet"].RID.map(f.pet_date))
                               & raw["pet"].AMYLOID_STATUS.eq(1)]
    f["pet_visually_reviewed"] = f.index.isin(linked_pet.loc[linked_pet.qc_flag.isin([1, 2]), "RID"])
    # Plasma-only and CSF/MRI complementary landmarks / 分别重算各队列起始时间。
    clinical = ["base", "mmse", "cdr", "nfl", "ptau"]
    eligible = (f.entry.eq("MCI") & ~f.undated & f["last"].gt(f.base)
                & (f.event_date.isna() | f.event_date.gt(f.base)))
    plasma = add_survival(f, clinical)
    plasma_ok = eligible & f[clinical].notna().all(axis=1) & plasma.time.gt(0)
    plasma = plasma.loc[plasma_ok].copy()
    csf_cohort = add_survival(f, clinical + ["CSF_date"])
    csf_ok = plasma_ok & f.CSF_date.notna() & csf_cohort.time.gt(0)
    linked = add_survival(f, clinical + ["CSF_date", "scan_date"])
    linked_ok = eligible & f[clinical + ["CSF_date", "scan_date"]].notna().all(axis=1) & linked.time.gt(0)
    # Primary MRI landmark excludes CSF, MMSE and CDR dates from its definition.
    # 主分析起点仅为基线/NfL/p-tau181/MRI 中的最晚日期。
    primary = add_survival(f, ["base", "nfl", "ptau", "scan_date"])
    primary_mri = plasma_ok & f.scan_date.notna() & primary.time.gt(0)
    require(primary.loc[primary_mri, "cdr"].le(primary.loc[primary_mri, "index_date"]).all(),
            "CDR assessment after primary landmark")
    for prefix, field, maximum in [("FAQ", "FAQTOTAL", 30), ("NEUROBAT", "AVDEL30MIN", 15)]:
        primary = primary.join(score_at_landmark(ex, prefix, field, maximum, primary))
    required_primary = [c for c in PRIMARY if not (relaxed and c == "PHS")]
    primary_complete = primary[required_primary].notna().all(axis=1)
    primary_complete &= primary[required_primary].select_dtypes(include=np.number).apply(np.isfinite).all(axis=1)
    if relaxed:
        # Expanded candidates must also reproduce their recorded enrolment,
        # blood, outcome and positive-PET linkage / 扩大队列须通过独立记录核对。
        entry_match = (dates(d.baseline_date).eq(raw["first"].date.reindex(d.index))
                       & d["入组PHASE"].eq(raw["first"].PHASE.reindex(d.index)))
        event_reported = dates(d["首次AD或痴呆记录日期"])
        event_match = f.event_date.eq(event_reported) | (f.event_date.isna() & event_reported.isna())
        extra = (entry_match & f.nfl.eq(dates(d["血浆采样日期"]))
                 & f["last"].eq(dates(d["末次有效诊断记录日期"])) & event_match
                 & f.index.isin(linked_pet.RID) & (f.pet_date - f.base).dt.days.abs().le(WINDOW)
                 & f.cdr.le(primary.index_date))
        primary_complete &= extra
    primary_ok = primary_mri & primary_complete
    primary["pet_by_landmark"] = primary.pet_positive & primary.pet_date.le(primary.index_date)
    primary["cause_nonad"] = primary.event.eq(1) & primary.cause.eq(2)
    primary["event_ad_only"] = primary.event.where(~primary.cause_nonad, 0)
    audit = primary[["entry", "base", "nfl", "ptau", "scan_date", "index_date",
                     "event_date", "last", "time", "undated", "undated_dementia"]].copy()
    audit["clinical_plasma_eligible"] = plasma_ok
    audit["primary_mri_eligible"] = primary_mri
    audit["complete_primary_predictors"] = primary_complete
    audit["retained_primary"] = primary_ok
    audit["missing_primary_fields"] = primary[PRIMARY].isna().apply(lambda row: ";".join(row.index[row]), axis=1)
    audit["first_exclusion"] = np.select(
        [~f.entry.eq("MCI"), f.undated, ~plasma_ok, ~primary_mri, ~primary_complete],
        ["not_entry_MCI", "unconfirmed_diagnostic_date", "clinical_plasma_timing_or_followup",
         "MRI_or_post_MRI_followup", "incomplete_primary_predictors"], default="retained_primary")
    write_csv(audit, out / "primary_screening_audit.csv")
    write_csv(f, out / "source_linkage_verified.csv")
    cohorts = {"cohort_nfl": plasma, "cohort_csf": csf_cohort.loc[csf_ok],
               "cohort_linked": linked.loc[linked_ok], "landmark_cohort": primary.loc[primary_ok]}
    for name, data in cohorts.items():
        require(data.index.is_unique and data.time.gt(0).all(), f"Invalid {name}")
        require((data.event_date.isna() | data.event_date.gt(data.index_date)).all(), f"Prevalent event in {name}")
        write_csv(data, out / f"{name}.csv")
        write_csv(pd.DataFrame({"RID": sorted(data.index)}), out / f"RID_{name}.csv")
    primary = cohorts["landmark_cohort"]
    for name, mask in [("pet_by_landmark", primary.pet_by_landmark),
                       ("pet_by_landmark_visually_reviewed", primary.pet_by_landmark & primary.pet_visually_reviewed)]:
        write_csv(primary.loc[mask], out / f"cohort_{name}.csv")
    # Rows shared across cohorts must have identical endpoint dates / 跨队列结局核对。
    checks = []
    names = list(cohorts)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = cohorts[left].index.intersection(cohorts[right].index)
            for field in ["event_date", "last", "cause", "death_year", "label"]:
                a, b = cohorts[left].loc[common, field], cohorts[right].loc[common, field]
                equal = a.eq(b) | (a.isna() & b.isna())
                checks.append(dict(cohort_a=left, cohort_b=right, field=field,
                                   shared_n=len(common), mismatches=int((~equal.fillna(False)).sum())))
    write_csv(pd.DataFrame(checks), out / "cross_cohort_endpoint_checks.csv", participant_index=False)
    counts.update(entry_mci=int(f.entry.eq("MCI").sum()), cohort_nfl=len(plasma),
                  primary_mri_before_complete_case=int(primary_mri.sum()), primary=len(primary),
                  primary_events=int(primary.event.sum()),
                  primary_events_3y=int((primary.event.eq(1) & primary.time.le(3)).sum()),
                  cohort_csf=int(csf_ok.sum()), cohort_linked=int(linked_ok.sum()),
                  selected_mri_source=len(mri), primary_pet_by_landmark=int(primary.pet_by_landmark.sum()),
                  primary_pet_by_landmark_reviewed=int((primary.pet_by_landmark & primary.pet_visually_reviewed).sum()),
                  unresolved_diagnostic_records=int(dx.date.isna().sum()),
                  recovered_diagnostic_records=int(dx.date_source.eq("REGISTRY+CDR concordant").sum()))
    return counts, cohorts


def expanded_analysis(ex, args, raw, primary, out):
    """Validate additional candidates for expanded-cohort screening.
    可选扩大队列：以工作簿的额外候选人为输入，不声称已穷尽全部 ADNI 人员。
    """
    d = pd.read_excel(args.workbook, sheet_name="扩大队列").rename(columns={"ID": "RID"})
    require(d.RID.is_unique, "Expanded candidate sheet has duplicate RID")
    d = d.set_index("RID").sort_index()
    require(set(d.index).isdisjoint(primary.index), "Expanded candidates overlap primary cohort")
    histories = pd.read_csv(args.expanded_histories) if args.expanded_histories.suffix.lower() == ".csv" else pd.read_excel(args.expanded_histories)
    histories = histories.rename(columns={"ID": "RID"}).set_index("RID").sort_index()
    fields = ["CVDHis", "HPHis", "DMHis", "HLHis", "Alcohol", "Smoking"]
    require(histories.index.is_unique and histories.index.equals(d.index), "Expanded history RID mismatch")
    require(histories[fields].isin(["YES", "NO"]).all().all(), "Expanded histories must be YES/NO")
    require((d[fields].isna() | d[fields].eq(histories[fields])).all().all(), "Expanded history coding conflict")
    d[fields] = histories[fields]
    sub = out / "additional_candidates"
    sub.mkdir()
    _, candidates = build_cohorts(ex, d, raw, sub, {}, relaxed=True)
    additional = candidates["landmark_cohort"]
    combined = pd.concat([primary, additional]).sort_index()
    known = combined.loc[combined.pet_by_landmark]
    write_csv(combined, out / "cohort_expanded.csv")
    write_csv(known, out / "cohort_expanded_pet_by_landmark.csv")
    write_csv(combined.loc[combined.PHS.notna()], out / "cohort_expanded_with_phs.csv")
    for name, data in [("expanded", combined), ("expanded_pet_by_landmark", known)]:
        write_csv(pd.DataFrame({"RID": sorted(data.index)}), out / f"RID_{name}.csv")
    return dict(expanded_additional=len(additional), expanded=len(combined),
                expanded_pet_by_landmark=len(known),
                expanded_pet_events_3y=int((known.event.eq(1) & known.time.le(3)).sum()))


def main(argv=None):
    parser = argparse.ArgumentParser(description="ADNI enrollment screening / 入组筛选与结局重建")
    parser.add_argument("--exports", required=True, action="append", help="CSV folder, CSV or ZIP; repeatable")
    parser.add_argument("--workbook", required=True, type=Path, help="Study linkage/covariate workbook, first sheet")
    parser.add_argument("--output", required=True, type=Path, help="A new/empty output directory")
    parser.add_argument("--table-map", type=Path, help="JSON: table prefix -> CSV path or ZIP::member")
    parser.add_argument("--expanded-histories", type=Path, help="Optional YES/NO history CSV/XLSX for the additional candidate sheet")
    parser.add_argument("--verify-counts", action="store_true", help="Fail if derived counts differ from the reference counts")
    args = parser.parse_args(argv)
    require(args.workbook.is_file(), f"Workbook not found: {args.workbook}")
    out = args.output
    require(not out.exists() or not any(out.iterdir()), "Use a new/empty output folder to avoid mixing runs")
    out.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(args.table_map.read_text(encoding="utf-8-sig")) if args.table_map else None
    ex = Exports(args.exports, mapping)
    manifest = dict(script_version=VERSION, script_sha256=digest(Path(__file__).read_bytes()),
                    python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                    workbook=str(args.workbook.resolve()), workbook_sha256=digest(args.workbook.read_bytes()),
                    command_arguments=vars(args).copy(), order="ascending numerical RID; row_order is 1-based",
                    window_days=WINDOW, death_year_source="investigator workbook; no exact death date inferred",
                    status="started")
    manifest["command_arguments"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    try:
        d = read_workbook(args.workbook)
        raw, counts = source_screen(ex, d, out)
        counts, cohorts = build_cohorts(ex, d, raw, out, counts)
        if args.expanded_histories:
            counts.update(expanded_analysis(ex, args, raw, cohorts["landmark_cohort"], out))
            manifest["expanded_histories_sha256"] = digest(args.expanded_histories.read_bytes())
        expected = dict(EXPECTED)
        if args.expanded_histories:
            expected.update(expanded_additional=21, expanded=139, expanded_pet_by_landmark=62,
                            expanded_pet_events_3y=17)
        checks = pd.DataFrame([dict(item=k, expected=v, observed=counts.get(k),
                                    matches=counts.get(k) == v) for k, v in expected.items()])
        write_csv(checks, out / "reference_count_checks.csv", participant_index=False)
        (out / "summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        if args.verify_counts:
            require(checks.matches.all(), "Count mismatch; inspect reference_count_checks.csv")
        manifest["status"] = "completed"
        print(json.dumps(counts, indent=2))
        print(f"RID lists and preparation audit written to: {out.resolve()}")
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        manifest["ADNI_exports"] = ex.manifest
        (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        print(f"ERROR / 错误: {error}", file=sys.stderr)
        sys.exit(2)
