# -*- coding: utf-8 -*-
"""ADNI enrollment screening directly from original exports.
ADNI 原始数据入组筛选、变量提取与日期结局构建。

Run / 运行:
    python Enrollment_Screening_Workflow_Raw_ADNI.py \
        --exports ./data/adni_exports --exports ./data/additional_exports \
        --output ./screening_results

Python >=3.10, pandas >=2.0, numpy >=1.24. Excel is not an input dependency.
Optional --compare-workbook is read only after the analysis tables are written;
it cannot change eligibility, selected records, covariates or outcomes.
无需既有 Excel 名单；可选工作簿仅用于结果核对，不参与数据生成。

Rules / 规则:
* Baseline source screen: ADNI-GO/ADNI2 new entrants, +/-180 days.
* Two explicit PET exceptions are verified against raw records and logged.
* MRI: screening/baseline scans plus the explicitly recorded acquisition-date
  exceptions listed below; each exception is verified against the raw table.
  --mri-visits all uses the nearest qualifying scan regardless of visit code.
* FAQ/RAVLT: latest valid score on or within 180 days before the landmark.
* CDR: source-screen record, no later than the prediction landmark.
* CVDHis/Alcohol/Smoking: MEDHIST.MH4CARD/MH14ALCH/MH16SMOK.
* HPHis/DMHis/HLHis: documented conditions in RECMHIST.MHDESC, using the
  explicit dictionaries below, baseline assessment dates and negation checks.
  NO means not documented in the available baseline history inventory.
  原始病史中的明确诊断用于编码；不依据单独的用药记录推断疾病。
* Death year: RECADV/ADVERSE.AEHDTHDT; CSVs or ADNIMERGE2.tar.gz are supported.
  January 1 is never treated as an observed exact day of death.
* No outcome-based record selection, predictor imputation or model fitting.
  All preprocessing and exclusion decisions are exported for auditing.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import platform
import sys
import zipfile
import tarfile
import re
import struct
import bz2
import gzip
import lzma
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = "2.0.0"
WINDOW = 180
PHASES = ["ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4"]
KEYS = ["RID", "PHASE", "VISCODE", "VISCODE2"]
REGIONS = {
    "HippocampusVolume": ["ST29SV", "ST88SV"],
    "EntorhinalVolume": ["ST24CV", "ST83CV"],
    "FusiformVolume": ["ST26CV", "ST85CV"],
    "VentricularVolume": ["ST37SV", "ST96SV", "ST30SV", "ST89SV"],
    "GrayMatterVolume": ["ST154SV"], "IntracranialVolume": ["ST10CV"],
}
DEMO = ["Age", "Gender", "Education", "APOE4", "CVDHis", "HPHis", "DMHis",
        "HLHis", "Alcohol", "Smoking", "Race", "Marriage"]
PRIMARY = DEMO + ["FAQTOTAL", "AVDEL30MIN", "CDRSB", "PlasmaNFL",
                  "PlasmaPTAU181", "Hippocampus_icv", "PHS"]
REFERENCE_SOURCE_COUNTS = [1998, 940, 689, 284, 228, 222]
# Documented nonstandard-visit acquisition links / 已明确记录的非标准访视影像链接。
# Dates identify source records only; volumes are always read from UCSFFSX51.
MRI_DATE_EXCEPTIONS = {
    2045:"2010-11-30",2068:"2010-12-01",2190:"2011-03-04",2225:"2011-05-06",
    2373:"2011-08-01",4241:"2012-05-01",4243:"2012-05-09",4291:"2012-02-29",
    4803:"2012-09-29",4852:"2012-10-23",5123:"2013-08-14",
}
# Explicit same-day acquisition identifier; all required QC/volume rules apply.
MRI_IMAGE_EXCEPTIONS = {2164:223280}
HISTORY_PATTERNS = {
    "HPHis": r"\bhypertens\w*|\bhypertent\w*|\bhtn\b|(?:high|elevated) blood pressure|hypertensiion",
    "DMHis": r"\bdiabet\w*|\bdisbetes\b|\bdm\b",
    "HLHis": r"\bhyperlip\w*|\bhyperchol\w*|\bdyslip\w*|(?:high|elevated|increased) cholesterol|(?:high|elevated) lipids?|hypertriglycerid\w*",
}
NEGATION = re.compile(r"(?:\bno\b|\bdenies\b|\bwithout\b|family history|\bfhx\b|\bborderline\b)[^.;]{0,40}$", re.I)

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
        self.locations = [Path(v) for v in locations]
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
                           if (Path(f[1] or f[0]).name.startswith(prefix + "_") or Path(f[1] or f[0]).name == prefix + ".csv")]
            require(matches, f"Missing ADNI table: {prefix}_*.csv")
            versions = {}
            for item in matches:
                blob = self.read_bytes(item)
                versions.setdefault(digest(blob), (item, blob))
            require(len(versions) == 1,
                    f"Multiple different releases of {prefix}; use --table-map: {matches}")
            sha, ((path, member), blob) = next(iter(versions.items()))
            frame = pd.read_csv(io.BytesIO(blob), low_memory=False)
            if "RID" not in frame and prefix == "ADSL" and "SUBJID" in frame:
                frame = frame.rename(columns={"SUBJID": "RID"})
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
    conflict=dated.groupby(["RID","date"]).DIAGNOSIS.nunique().gt(1)
    keys=set(conflict.index[conflict])
    x["diagnosis_date_conflict"]=[(rid,day) in keys for rid,day in zip(x.RID,x.date)]
    return x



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



@dataclass
class RObject:
    kind: int
    value: object = None
    attrs: object = None

class Reader:

    def __init__(self, data):
        if data.startswith(b'BZh'):
            data = bz2.decompress(data)
        elif data.startswith(b'\x1f\x8b'):
            data = gzip.decompress(data)
        elif data.startswith(b'\xfd7zXZ\x00'):
            data = lzma.decompress(data)
        self.f = BytesIO(data)
        header = self.f.readline()
        require(header in [b'RDX2\n', b'RDX3\n'], 'Unsupported or malformed R data')
        require(self.f.readline() == b'X\n', 'Unsupported or malformed R data')
        self.version = self.i()
        self.writer = self.i()
        self.minimum = self.i()
        self.encoding = self.f.read(self.i()).decode('ascii') if self.version >= 3 else 'utf-8'
        self.refs = []

    def i(self):
        b = self.f.read(4)
        if len(b) != 4:
            raise EOFError(self.f.tell())
        return struct.unpack('>i', b)[0]

    def length(self):
        n = self.i()
        if n == -1:
            high = self.i()
            low = self.i() & 4294967295
            n = high << 32 | low
        require(0 <= n < 100000000, 'Unsupported or malformed R data')
        return n

    def obj(self):
        start = self.f.tell()
        flags = self.i()
        kind = flags & 255
        hasattr = bool(flags & 512)
        hastag = bool(flags & 1024)
        if kind in [0, 254]:
            return None
        if kind in [241, 242, 250, 251, 252, 253]:
            return RObject(kind)
        if kind == 255:
            index = (flags & 4294967295) >> 8
            if not index:
                index = self.i()
            require(0 < index <= len(self.refs), 'Unsupported or malformed R data')
            return self.refs[index - 1]
        if kind == 1:
            symbol = RObject(kind)
            self.refs.append(symbol)
            symbol.value = self.obj().value
            return symbol
        if kind == 4:
            env = RObject(kind)
            self.refs.append(env)
            locked = self.i()
            env.value = (locked, self.obj(), self.obj(), self.obj())
            env.attrs = self.obj()
            return env
        if kind == 22:
            ptr = RObject(kind)
            self.refs.append(ptr)
            ptr.value = (self.obj(), self.obj())
            ptr.attrs = self.obj() if hasattr else None
            return ptr
        if kind in [2, 6, 17]:
            attrs = self.obj() if hasattr else None
            tag = self.obj() if hastag else None
            car = self.obj()
            cdr = self.obj()
            return RObject(kind, (tag, car, cdr), attrs)
        if kind == 9:
            n = self.i()
            if n == -1:
                return RObject(kind, None)
            require(0 <= n < 10000000, 'Unsupported or malformed R data')
            value = self.f.read(n).decode(self.encoding, errors='strict')
        elif kind in [10, 13]:
            n = self.length()
            value = np.frombuffer(self.f.read(n * 4), dtype='>i4').astype('int64')
        elif kind == 14:
            n = self.length()
            value = np.frombuffer(self.f.read(n * 8), dtype='>f8').astype('float64')
        elif kind in [16, 19, 20]:
            n = self.length()
            value = [self.obj() for _ in range(n)]
        elif kind == 24:
            value = self.f.read(self.length())
        elif kind == 238:
            info = self.obj()
            state = self.obj()
            attrs = self.obj()
            return RObject(kind, (info, state), attrs)
        else:
            raise ValueError(f'Unsupported R type {kind} flags {flags:x} at {start}')
        attrs = self.obj() if hasattr else None
        return RObject(kind, value, attrs)

def attr_dict(node):
    out = {}
    while node is not None:
        tag, car, node = node.value
        out[tag.value if tag is not None else None] = car
    return out

def values(node):
    if node is None:
        return None
    if node.kind in [1, 9]:
        return node.value
    if node.kind == 16:
        return [values(v) for v in node.value]
    if node.kind in [10, 13, 14]:
        v = node.value.copy()
        attrs = attr_dict(node.attrs)
        classes = values(attrs.get('class')) or []
        if 'factor' in classes:
            levels = values(attrs['levels'])
            return [levels[i - 1] if i > 0 and i <= len(levels) else None for i in v]
        if node.kind in [10, 13]:
            return [None if x == -2147483648 else int(x) for x in v]
        return v
    if node.kind == 19:
        return [values(v) for v in node.value]
    if node.kind == 238:
        info, state = node.value
        raise ValueError(f'ALTREP conversion needed: {info}, {state}')
    return node.value

def dataframe(data):
    reader = Reader(data)
    root_flags = reader.i()
    require(root_flags & 255 == 2 and root_flags & 1024 and (not root_flags & 512), 'Unsupported or malformed R data')
    name = reader.obj()
    frame_flags = reader.i()
    require(frame_flags & 255 == 19 and frame_flags & 512, 'Unsupported or malformed R data')
    columns_raw = [reader.obj() for _ in range(reader.length())]
    names = None
    while names is None:
        flags = reader.i()
        require(flags & 255 == 2 and flags & 1024 and (not flags & 512), 'Unsupported or malformed R data')
        tag = reader.obj()
        attr = reader.obj()
        if tag.value == 'names':
            names = values(attr)
    require(len(names) == len(columns_raw) and len(set(names)) == len(names), 'Unsupported or malformed R data')
    columns = {name: values(col) for name, col in zip(names, columns_raw)}
    result = pd.DataFrame(columns)
    require(all((len(v) == len(result) for v in columns.values())), 'Unsupported or malformed R data')
    return (result, {name: values(attr_dict(col.attrs).get('class')) for name, col in zip(names, columns_raw)})


def has_csv(ex, prefix):
    return prefix in ex.mapping or any(
        Path(m or p).name == prefix + ".csv" or Path(m or p).name.startswith(prefix + "_")
        for p, m in ex.files)


class SupplementarySources:
    """Read mortality and optional ADSL from CSV or the original R archive.
    仅解析原始数据向量，不执行 R 对象中可能存在的函数或元数据。
    """
    def __init__(self, ex, archive=None):
        self.ex, self.cache = ex, {}
        candidates = []
        for location in ex.locations:
            if location.is_dir(): candidates += list(location.rglob("ADNIMERGE2*.tar.gz"))
        if archive is not None:
            self.archive = Path(archive)
            require(self.archive.is_file(), "ADNIMERGE2 archive not found")
        else:
            versions = {}
            for p in sorted(set(candidates)):
                versions.setdefault(digest(p.read_bytes()), p)
            require(len(versions) <= 1, "Multiple ADNIMERGE2 archives; select one with --adnimerge")
            self.archive = next(iter(versions.values()), None)
        self.archive_hash = None

    def get(self, name, optional=False):
        if name in self.cache: return self.cache[name].copy()
        if has_csv(self.ex, name):
            # The export resolver validates release identity before any selection.
            d = self.ex.get(name, [])
            d = self.ex.cache[name].copy()
        elif self.archive is not None:
            with tarfile.open(self.archive, "r:gz") as archive:
                matches = [m for m in archive.getmembers() if m.name.endswith("/data/" + name + ".rda")]
                if not matches and optional: return None
                require(len(matches) == 1, f"No unique {name}.rda in ADNIMERGE2")
                member = matches[0]
                blob = archive.extractfile(member).read()
            d, classes = dataframe(blob)
            if name == "ADSL": d = d.rename(columns={"SUBJID": "RID"})
            for col, kind in classes.items():
                if col in d and kind and "Date" in kind:
                    d[col] = pd.to_datetime(numeric(d[col]), unit="D", origin="1970-01-01", errors="coerce")
            d["source_row"] = np.arange(2, len(d) + 2)
            self.ex.manifest.append(dict(table=name, path=str(self.archive),
                                         archive_member=member.name, sha256=digest(blob), rows=len(d)))
        elif optional:
            return None
        else:
            raise ValueError(f"Missing {name}; supply its ADNI CSV or --adnimerge ADNIMERGE2.tar.gz")
        require("RID" in d, f"No subject identifier in {name}")
        d["RID"] = numeric(d.RID).astype("Int64")
        self.cache[name] = d
        return d.copy()


def verify_pet_exceptions(pet, first, dx, clinical):
    """Two explicitly defined waivers; no final participant roster is embedded.
    两个固定例外分别核对；不对其他受试者自动放宽 PET 时间规则。
    """
    rows = []
    for rid in [4348, 4835]:
        if rid not in clinical: continue
        phase = first.at[rid, "PHASE"]
        baseline = first.at[rid, "date"]
        diagnoses = dx.loc[dx.RID.eq(rid) & dx.PHASE.eq(phase) & dx.VISCODE2.eq("bl"), "DIAGNOSIS"].dropna().unique()
        require(len(diagnoses) == 1 and diagnoses[0] == 1, f"PET exception requires CN entry diagnosis: {rid}")
        if rid == 4348:
            records = pet.loc[pet.RID.eq(rid) & pet.AMYLOID_STATUS.eq(1)
                              & pet.date.eq(baseline + pd.Timedelta(days=185))]
            reason = "positive PET at baseline +185 days"
        else:
            initial = nearest(pet.loc[pet.RID.eq(rid)], pd.Series({rid: baseline}), ["AMYLOID_STATUS"])
            require(rid in initial.index and initial.at[rid, "AMYLOID_STATUS"] == 0,
                    "Month-24 PET exception requires a negative nearest baseline PET")
            records = pet.loc[pet.RID.eq(rid) & pet.VISCODE2.eq("m24") & pet.AMYLOID_STATUS.eq(1)]
            reason = "negative baseline PET followed by positive month-24 PET"
        require(len(records) > 0, f"PET exception cannot be verified: {rid}")
        row = records.sort_values(["date", "source_row"]).iloc[0]
        rows.append(dict(RID=rid, reason=reason, date=row.date, source_row=int(row.source_row),
                         qc_flag=row.qc_flag, VISCODE2=row.VISCODE2))
    return pd.DataFrame(rows, columns=["RID", "reason", "date", "source_row", "qc_flag", "VISCODE2"])


def source_screen(ex, out, ptau_replicates="first"):
    reg = ex.get("REGISTRY", KEYS[1:] + ["EXAMDATE", "VISTYPE", "HAS_QC_ERROR"])
    dx = ex.get("DXSUM", KEYS[1:] + ["EXAMDATE", "DIAGNOSIS", "DXDDUE", "HAS_QC_ERROR"])
    cdr = ex.get("CDR", KEYS[1:] + ["VISDATE", "CDRSB", "CDGLOBAL", "HAS_QC_ERROR"])
    mmse = ex.get("MMSE", ["VISCODE2", "VISDATE", "MMSCORE", "HAS_QC_ERROR"])
    pet = ex.get("UCBERKELEY_AMY_6MM", ["VISCODE2", "SCANDATE", "AMYLOID_STATUS", "qc_flag"])
    fs = ex.get("UCSFFSX51", ["VISCODE2", "EXAMDATE", "IMAGEUID", "OVERALLQC", "STATUS", "RUNDATE", *sum(REGIONS.values(), [])])
    nfl = ex.get("ADNI_BLENNOWPLASMANFLLONG", ["VISCODE2", "DRAW_DATE", "DRAW_TIME", "RECNO", "PLASMA_NFL"])
    ptau = ex.get("UGOTPTAU181", ["VISCODE2", "EXAMDATE", "VID", "PLASMAPTAU181"])
    csf = ex.get("UPENNMSMSABETA2", ["VISCODE2", "EXAMDATE", "ABETA42", "ABETA40"])
    phs = ex.get("DESIKANLAB", ["PHS"])
    apoe = ex.get("APOERES", ["GENOTYPE"])
    for frame, col in [(reg,"EXAMDATE"),(cdr,"VISDATE"),(mmse,"VISDATE"),(pet,"SCANDATE"),
                       (fs,"EXAMDATE"),(nfl,"DRAW_DATE"),(ptau,"EXAMDATE"),(csf,"EXAMDATE")]:
        frame["date"] = dates(frame[col])
    roster = set(reg.loc[reg.PHASE.isin(["ADNIGO", "ADNI2"]), "RID"])
    bl = reg.loc[reg.PHASE.isin(PHASES) & reg.VISCODE2.eq("bl") & qc(reg)].copy()
    bl["phase_rank"] = bl.PHASE.map({p:i for i,p in enumerate(PHASES)})
    first_phase = bl.sort_values(["phase_rank","date","source_row"]).drop_duplicates("RID").set_index("RID")
    first = bl.loc[bl.date.notna()].sort_values(["phase_rank","date","source_row"]).drop_duplicates("RID").set_index("RID")
    entrants = roster & set(first_phase.index[first_phase.PHASE.isin(["ADNIGO","ADNI2"])])
    base = first.date.reindex(sorted(entrants)).dropna()
    c = nearest(cdr.loc[qc(cdr)], base, ["CDGLOBAL","CDRSB"])
    m = nearest(mmse.loc[qc(mmse)], base, ["MMSCORE"])
    any_mri = nearest(fs, base)
    pet = pet.loc[pet.qc_flag.isin([-1,1,2])].copy()
    selected_pet = nearest(pet, base, ["AMYLOID_STATUS"])
    clinical = (set(c.index[c.CDGLOBAL.isin([0,.5]) & c.CDRSB.le(2.5)])
                & set(m.index[m.MMSCORE.between(26,30)]) & set(any_mri.index))
    strict = clinical & set(selected_pet.index[selected_pet.AMYLOID_STATUS.eq(1)])
    exceptions = verify_pet_exceptions(pet, first, dx, clinical)
    require(set(exceptions.RID).isdisjoint(strict), "PET exceptions overlap the strict PET screen")
    after_pet = strict | set(exceptions.RID)
    write_csv(exceptions, out/"pet_exceptions_verified.csv")
    for row in exceptions.itertuples():
        record = pet.loc[pet.RID.eq(row.RID) & pet.source_row.eq(row.source_row)].iloc[0]
        selected_pet.loc[row.RID] = record.drop(labels="RID").reindex(selected_pet.columns)
    # Same-draw NfL repeats are identified by RECNO. Select the first numbered
    # assay, without consulting its concentration or any outcome.
    nfl_baseline=nfl.loc[nfl.VISCODE2.eq("bl") & numeric(nfl.PLASMA_NFL).gt(0)].copy()
    nfl_baseline["recno_rank"]=numeric(nfl_baseline.RECNO).fillna(np.inf)
    require(nfl_baseline.groupby(["RID","date","RECNO"],dropna=False).PLASMA_NFL.nunique().le(1).all(),
            "Conflicting NfL concentrations within the same RECNO")
    nfl_baseline=nfl_baseline.sort_values(["RID","date","recno_rank","source_row"])
    nfl_selected=nfl_baseline.drop_duplicates(["RID","date"])
    nfl_baseline["selected_same_draw"]=nfl_baseline.source_row.isin(nfl_selected.source_row)
    write_csv(nfl_baseline,out/"nfl_replicate_selection_audit.csv",participant_index=False)
    # Same-visit/date values use the first valid source record by default.
    # An explicit mean policy is available; all values and both summaries
    # are logged. Neither policy consults outcomes.
    ptau_values=ptau.loc[numeric(ptau.PLASMAPTAU181).gt(0)].copy()
    same_day=ptau_values.groupby(["RID","date"],dropna=False)
    require(same_day.VISCODE2.nunique().le(1).all() and same_day.VID.nunique().le(1).all(),
            "Different p-tau visits share a date; explicit resolution is needed")
    ptau_values["same_day_n"]=same_day.PLASMAPTAU181.transform("size")
    ptau_values["selected_day_mean"]=same_day.PLASMAPTAU181.transform("mean")
    write_csv(ptau_values,out/"ptau_same_day_aggregation_audit.csv",participant_index=False)
    ptau_selected=ptau_values.sort_values("source_row").drop_duplicates(["RID","date"]).copy()
    if ptau_replicates=="mean":ptau_selected["PLASMAPTAU181"]=ptau_selected.selected_day_mean
    selected = {
        "nfl":nearest(nfl_selected,base,["PLASMA_NFL"]),
        "ptau":nearest(ptau_selected,base,["PLASMAPTAU181"]),
        "csf":nearest(csf.loc[numeric(csf.ABETA42).gt(0) & numeric(csf.ABETA40).gt(0)],base,["ABETA42","ABETA40"]),
        "cdr":c,"mmse":m,"pet":selected_pet,
    }
    sets = {"nfl":set(selected["nfl"].index),"ptau181":set(selected["ptau"].index),
            "csf_abeta":set(selected["csf"].index),
            "phs":set(phs.loc[numeric(phs.PHS).notna(),"RID"]),
            "apoe":set(apoe.loc[apoe.GENOTYPE.isin(["2/2","2/3","2/4","3/3","3/4","4/4"]),"RID"])}
    visits = dx.loc[qc(dx) & dx.DIAGNOSIS.isin([1,2,3])
                    & dates(dx.EXAMDATE).gt(dx.RID.map(first.date))
                    & ~dx.VISCODE2.isin(["bl","sc","scmri"])]
    retained = set(after_pet)
    marker_counts = []
    for name, ids in sets.items():
        marker_counts.append(dict(criterion=name, excluded_sequentially=len(retained-ids)))
        retained &= ids
    source = retained & set(visits.RID)
    pool = after_pet & sets["nfl"] & sets["ptau181"] & sets["apoe"] & set(visits.RID)
    stages=[("go_adni2_roster",roster),("new_entrants",entrants),("clinical_mri",clinical),
            ("amyloid_pet",after_pet),("biofluid_genetics",retained),("source",source)]
    audit=pd.DataFrame(index=pd.Index(sorted(roster),name="RID"))
    audit["baseline_date"],audit["entry_phase"]=first.date,first_phase.PHASE
    audit["first_exclusion"]="retained_source"
    counts=[]
    previous=roster
    for i,(name,ids) in enumerate(stages):
        audit["passes_"+name]=audit.index.isin(ids)
        if i: audit.loc[audit.index.isin(previous-ids),"first_exclusion"]=name
        counts.append(dict(stage=name,retained=len(ids),excluded_sequentially=0 if not i else len(previous-ids)))
        write_csv(pd.DataFrame({"RID":sorted(ids)}),out/("RID_"+name+".csv"))
        previous=ids
    for key, frame in selected.items():
        audit[key+"_date"]=frame.date
        audit[key+"_source_row"]=frame.source_row
    audit["pet_exception"]=audit.index.isin(exceptions.RID)
    write_csv(audit,out/"source_screening_audit.csv")
    write_csv(pd.DataFrame(counts),out/"screening_counts.csv",participant_index=False)
    write_csv(pd.DataFrame(marker_counts),out/"biofluid_genetic_exclusions.csv",participant_index=False)
    raw=dict(reg=reg,dx=dx,cdr=cdr,mmse=mmse,pet=pet,fs=fs,nfl=nfl,ptau=ptau,csf=csf,
             phs=phs,apoe=apoe,first=first,base=base,selected=selected,source=source,pool=pool)
    return raw,{row["stage"]:row["retained"] for row in counts}


def select_mri(fs, base, profile, out):
    x=fs.loc[fs.RID.isin(base.index)].copy()
    parts=sum(REGIONS.values(),[])
    x[parts]=x[parts].apply(numeric)
    x["gap"]=(x.date-x.RID.map(base)).dt.days.abs()
    valid=x.OVERALLQC.eq("Pass") & x.IMAGEUID.notna() & x.date.notna() & x.gap.le(WINDOW) & x[parts].gt(0).all(axis=1)
    x["documented_date_exception"]=x.date.eq(dates(x.RID.map(MRI_DATE_EXCEPTIONS)))
    x["documented_image_exception"]=numeric(x.IMAGEUID).eq(x.RID.map(MRI_IMAGE_EXCEPTIONS))
    if profile=="specified":
        for rid,day in MRI_DATE_EXCEPTIONS.items():
            if rid in base.index:
                require((valid & x.RID.eq(rid) & x.date.eq(pd.Timestamp(day))).any(),
                        f"Documented MRI date is absent or fails quality/window criteria: {rid}")
        for rid,uid in MRI_IMAGE_EXCEPTIONS.items():
            if rid in base.index:
                require((valid & x.RID.eq(rid) & numeric(x.IMAGEUID).eq(uid)).any(),
                        f"Documented MRI acquisition is absent or fails quality/window criteria: {rid}")
        valid &= x.VISCODE2.isin(["sc","scmri","bl"])|x.documented_date_exception
    if profile=="screening-baseline":valid &= x.VISCODE2.isin(["sc","scmri","bl"])
    x["eligible"]=valid
    for name,pieces in REGIONS.items():x[name]=x[pieces].sum(axis=1,min_count=len(pieces))
    x["complete_run"]=x.STATUS.eq("complete")
    x["processing_date"]=dates(x.RUNDATE)
    x["image_rank"]=numeric(x.IMAGEUID)
    for col in ["image_rank"]:x[col]=x[col].fillna(np.inf)
    rank=["RID","gap","date","complete_run","processing_date","image_rank","source_row"]
    ascending=[True,True,True,False,False,True,True]
    if profile=="specified":
        rank.insert(1,"documented_date_exception");ascending.insert(1,False)
        rank.insert(1,"documented_image_exception");ascending.insert(1,False)
    candidates=x.loc[valid].sort_values(rank,ascending=ascending,kind="stable")
    # Same image and processing date must not contain conflicting volumes.
    groups=["RID","date","IMAGEUID","processing_date"]
    for field in REGIONS:
        require(candidates.groupby(groups,dropna=False)[field].nunique().le(1).all(),f"Conflicting MRI data for {field}")
    selected=candidates.drop_duplicates("RID").set_index("RID")
    x["selected"]=x.source_row.isin(selected.source_row)
    columns=["RID","date","VISCODE2","IMAGEUID","OVERALLQC","STATUS","gap","RUNDATE","documented_date_exception","documented_image_exception","eligible","selected","source_row",*REGIONS]
    write_csv(x[columns],out/"mri_candidate_audit.csv",participant_index=False)
    m=selected[["date","IMAGEUID","VISCODE2","source_row",*REGIONS]].rename(columns={"date":"scan_date"})
    write_csv(m,out/"mri_measurement_linkage.csv")
    return m


def nearest_past(frame,base):
    x=frame.loc[frame.RID.isin(base.index)].copy()
    x["date"]=dates(x.VISDATE)
    x["gap"]=(x.RID.map(base)-x.date).dt.days
    return x.loc[x.gap.between(0,WINDOW)].sort_values(["RID","gap","date","source_row"]).drop_duplicates("RID").set_index("RID")


def extract_histories(ex,base,out):
    mh=ex.get("MEDHIST",["VISDATE","MH4CARD","MH14ALCH","MH16SMOK"])
    form=nearest_past(mh,base)
    f=pd.DataFrame(index=base.index)
    evidence=[]
    for variable,field in [("CVDHis","MH4CARD"),("Alcohol","MH14ALCH"),("Smoking","MH16SMOK")]:
        v=numeric(form[field]).reindex(base.index)
        f[variable]=v.map({1:"YES",0:"NO"})
        for rid in base.index:
            evidence.append(dict(RID=rid,variable=variable,source_table="MEDHIST",source_field=field,
                                 value=f.at[rid,variable],raw_value=v.get(rid),
                                 source_row=form.source_row.get(rid),assessment_date=form.date.get(rid)))
    rec=ex.get("RECMHIST",["VISDATE","MHDESC","MHDTONSET","MHCUR"])
    rec["date"]=dates(rec.VISDATE)
    rec["gap"]=(rec.RID.map(base)-rec.date).dt.days
    rec=rec.loc[rec.gap.between(0,WINDOW)].copy()
    rec["text"]=rec.MHDESC.fillna("").astype(str)
    # A complete history inventory may contain no listed diagnoses. The structured
    # MEDHIST form establishes inventory availability, not disease absence.
    inventory=base.index.isin(form.index)|base.index.isin(rec.RID)
    for variable,pattern in HISTORY_PATTERNS.items():
        positives=set()
        for row in rec.itertuples():
            matched=list(re.finditer(pattern,row.text,re.I))
            if not matched:continue
            accepted=[]
            for match in matched:
                prefix=row.text[max(0,match.start()-60):match.start()]
                attached_negative=re.search(r"\b(?:pre|non)[- ]?$",prefix,re.I)
                if not NEGATION.search(prefix) and not attached_negative:accepted.append(match.group())
            year=re.search(r"(?:19|20)\d{2}",str(row.MHDTONSET))
            future_onset=bool(year and int(year.group())>base.at[row.RID].year)
            positive=bool(accepted) and not future_onset
            if positive:positives.add(row.RID)
            evidence.append(dict(RID=row.RID,variable=variable,source_table="RECMHIST",source_field="MHDESC",
                                 value="YES" if positive else "not_counted",raw_value=row.text,
                                 source_row=row.source_row,assessment_date=row.date,
                                 matched_terms=";".join(accepted),future_onset=future_onset))
        f[variable]=pd.Series(np.where(base.index.isin(positives),"YES",np.where(inventory,"NO",None)),index=base.index)
        no_match=base.index[~base.index.isin(positives)]
        for rid in no_match:
            evidence.append(dict(RID=rid,variable=variable,source_table="RECMHIST",source_field="MHDESC",
                                 value=f.at[rid,variable],raw_value="No qualifying documented term in baseline history inventory",
                                 source_row=None,assessment_date=None))
    write_csv(pd.DataFrame(evidence),out/"history_coding_audit.csv",participant_index=False)
    return f


def extract_demographics(ex,additional,base,out):
    fields=["VISDATE","PTGENDER","PTEDUCAT","PTRACCAT","PTMARRY","PTDOB"]
    d=ex.get("PTDEMOG",fields)
    d["date"]=dates(d.VISDATE)
    d=nearest(d,base,["PTGENDER","PTEDUCAT","PTRACCAT","PTMARRY","PTDOB"])
    f=pd.DataFrame(index=base.index)
    f["Gender"]=numeric(d.PTGENDER).map({1:"MAN",2:"WOMAN"})
    f["Education"]=numeric(d.PTEDUCAT).where(numeric(d.PTEDUCAT).between(0,30))
    # Preserve the explicitly defined analysis coding / 明确人口学类别转换。
    f["Race"]=numeric(d.PTRACCAT).map({1:2,2:3,3:4,4:5,5:1,6:6,7:7})
    f["Marriage"]=numeric(d.PTMARRY).map({1:1,2:3,3:2,4:4,5:5})
    dob=pd.to_datetime(d.PTDOB,format="%m/%Y",errors="coerce")+pd.Timedelta(days=14)
    f["Age"]=((base-dob).dt.days/365.25).round(1)
    f["Age_source"]="PTDEMOG.PTDOB; month midpoint; age at REGISTRY baseline"
    adsl=additional.get("ADSL",optional=True)
    if adsl is not None and "AGE" in adsl:
        require(adsl.RID.is_unique,"ADSL has duplicate RID")
        a=adsl.set_index("RID").reindex(base.index)
        if "ENRLDT" in a:
            same_date=dates(a.ENRLDT).eq(base)
        else:same_date=pd.Series(False,index=base.index)
        good=same_date & numeric(a.AGE).between(18,120)
        f.loc[good,"Age"]=numeric(a.loc[good,"AGE"])
        f.loc[good,"Age_source"]="ADNIMERGE2 ADSL.AGE; ENRLDT matches REGISTRY baseline"
    f["PTDEMOG_source_row"]=d.source_row
    f["PTDEMOG_date"]=d.date
    write_csv(f,out/"demographic_derivation_audit.csv")
    return f


def extract_genetics(raw,index):
    f=pd.DataFrame(index=index)
    for name,frame,field in [("PHS",raw["phs"],"PHS"),("APOE4",raw["apoe"],"GENOTYPE")]:
        x=frame.loc[frame.RID.isin(index)].copy()
        if name=="APOE4":
            x=x.loc[x.GENOTYPE.isin(["2/2","2/3","2/4","3/3","3/4","4/4"])].copy()
            x["value"]=x.GENOTYPE.str.split("/").apply(lambda a:a.count("4"))
        else:x["value"]=numeric(x[field])
        x=x.loc[x.value.notna()]
        require(x.groupby("RID").value.nunique().le(1).all(),f"Conflicting {name} records")
        f[name]=x.sort_values("source_row").drop_duplicates("RID").set_index("RID").value
    return f


def extract_death_years(additional,index,out):
    records=[]
    available=[]
    for table,flag in [("RECADV","AEHDEATH"),("ADVERSE","SAEDEATH")]:
        d=additional.get(table,optional=True)
        if d is None:continue
        available.append(table)
        require("AEHDTHDT" in d,f"Missing {table}.AEHDTHDT")
        d=d.loc[d.RID.isin(index)].copy()
        raw=d.AEHDTHDT
        numeric_year=numeric(raw).between(1900,2100)
        day=dates(raw)
        year=day.dt.year.where(day.dt.year.between(1900,2100))
        year=year.where(~numeric_year,numeric(raw))
        for i,row in d.loc[year.notna()].iterrows():
            records.append(dict(RID=int(row.RID),source_table=table,source_field="AEHDTHDT",
                                death_year=int(year.at[i]),source_value=str(raw.at[i]),
                                source_row=int(row.source_row),death_flag=row.get(flag)))
    require(available,"Mortality source unavailable: supply RECADV/ADVERSE CSVs or ADNIMERGE2.tar.gz")
    # Both tables are needed to establish completeness across ADNI phases.
    require(len(available)==2,"Supply both RECADV and ADVERSE to cover death records across phases")
    evidence=pd.DataFrame(records,columns=["RID","source_table","source_field","death_year","source_value","source_row","death_flag"])
    require(evidence.groupby("RID").death_year.nunique().le(1).all(),"Conflicting recorded death years")
    f=pd.DataFrame(index=index)
    unique=evidence.drop_duplicates("RID").set_index("RID")
    f["death_year"]=unique.death_year.reindex(index).astype("Int64")
    f["death_year_source"]=unique.source_table.reindex(index).fillna("not recorded")
    write_csv(evidence,out/"death_year_source_audit.csv",participant_index=False)
    return f


def build_features(ex,additional,raw,args,out):
    index=pd.Index(sorted(raw["pool"]),name="RID")
    base=raw["first"].date.reindex(index)
    f=pd.DataFrame(index=index)
    f["ID"]=index
    f["base"],f["baseline_date"]=base,base
    f["entry_phase"]=raw["first"].PHASE
    dx=recover_diagnostic_dates(raw["dx"].loc[raw["dx"].RID.isin(index)],raw["reg"],raw["cdr"])
    write_csv(dx,out/"diagnostic_visit_audit.csv",participant_index=False)
    b=dx.loc[dx.VISCODE2.eq("bl") & dx.PHASE.eq(dx.RID.map(f.entry_phase))]
    entry_conflict=set(b.groupby("RID").DIAGNOSIS.nunique().loc[lambda s:s.gt(1)].index)
    entry=b.drop_duplicates("RID").set_index("RID").DIAGNOSIS
    f["entry"]=entry.map({1:"CN",2:"MCI",3:"Dementia"})
    dated=dx.loc[dx.date.notna()].sort_values(["date","source_row"])
    dementia=dated.loc[dated.DIAGNOSIS.eq(3)]
    cause_conflict=dementia.groupby(["RID","date"]).DXDDUE.nunique().gt(1)
    cause_conflict_ids=set(cause_conflict.index.get_level_values("RID")[cause_conflict])
    first=dementia.drop_duplicates("RID").set_index("RID")
    f["event_date"],f["cause"],f["event_date_source"]=first.date,first.DXDDUE,first.date_source
    f["last"]=dated.groupby("RID").date.max()
    f["undated"]=f.index.isin(dx.loc[dx.date.isna(),"RID"])
    f["undated_dementia"]=f.index.isin(dx.loc[dx.date.isna() & dx.DIAGNOSIS.eq(3),"RID"])
    conflict_ids=set(dx.loc[dx.diagnosis_date_conflict,"RID"])|entry_conflict|cause_conflict_ids
    f["ambiguous_diagnosis"]=f.index.isin(conflict_ids)
    f.loc[f.index.isin(cause_conflict_ids),"cause"]=np.nan
    qualifying=dx.loc[dx.DIAGNOSIS.eq(3)&dx.VISCODE2.isin(["m06","m12","m18","m24","m30","m36"]),KEYS].dropna().drop_duplicates()
    cds=raw["cdr"].loc[qc(raw["cdr"]) & raw["cdr"].CDGLOBAL.ge(1),KEYS].dropna().drop_duplicates()
    labels=set(qualifying.merge(cds,on=KEYS).RID)
    f["label"]=np.where(f.index.isin(labels),"AD","MCI")
    f["TotalProgression"]=f.label
    for name,target,field in [("nfl","PlasmaNFL","PLASMA_NFL"),("ptau","PlasmaPTAU181","PLASMAPTAU181"),
                              ("csf","CSFAbeta42","ABETA42"),("cdr","CDRSB","CDRSB"),("mmse","MMSE","MMSCORE")]:
        selected=raw["selected"][name]
        f[name if name!="csf" else "CSF_date"]=selected.date
        f[target]=numeric(selected[field])
        f[name+"_source_row"]=selected.source_row
    f["CDGLOBAL"]=raw["selected"]["cdr"].CDGLOBAL
    f["CSFAbeta40"]=numeric(raw["selected"]["csf"].ABETA40)
    f["CSFAbeta42ratio40"]=f.CSFAbeta42/f.CSFAbeta40
    f=f.join(extract_demographics(ex,additional,base,out))
    f=f.join(extract_histories(ex,base,out)).join(extract_genetics(raw,index)).join(extract_death_years(additional,index,out))
    mri=select_mri(raw["fs"],base,args.mri_visits,out)
    f=f.join(mri.drop(columns=["VISCODE2"]).rename(columns={"source_row":"mri_source_row"}))
    f["Hippocampus_icv"]=f.HippocampusVolume/f.IntracranialVolume
    f["Entorhinal_icv"]=f.EntorhinalVolume/f.IntracranialVolume
    f["Fusiform_icv"]=f.FusiformVolume/f.IntracranialVolume
    p=raw["selected"]["pet"]
    f["pet_date"],f["pet_positive"]=p.date,p.AMYLOID_STATUS.eq(1)
    f["pet_visually_reviewed"]=p.qc_flag.isin([1,2])
    f["pet_source_row"]=p.source_row
    f["in_source_cohort"]=f.index.isin(raw["source"])
    write_csv(f.loc[f.in_source_cohort],out/"source_cohort.csv")
    write_csv(f,out/"expanded_source_pool.csv")
    return f,dx


def analysis_cohort(ex,f,fields,required,out,name):
    x=add_survival(f,fields)
    valid=(x.entry.eq("MCI") & ~x.undated & ~x.ambiguous_diagnosis & x[fields].notna().all(axis=1)
           & x["last"].gt(x.index_date) & (x.event_date.isna()|x.event_date.gt(x.index_date))
           & x.cdr.le(x.index_date) & x.time.gt(0))
    for prefix,field,maximum in [("FAQ","FAQTOTAL",30),("NEUROBAT","AVDEL30MIN",15)]:
        x=x.join(score_at_landmark(ex,prefix,field,maximum,x))
    complete=x[required].notna().all(axis=1)
    for col in required:
        if pd.api.types.is_numeric_dtype(x[col]):complete &= np.isfinite(x[col])
    audit=x[["entry","base","nfl","ptau","scan_date","index_date","event_date","last","undated","ambiguous_diagnosis"]].copy()
    audit["timing_and_outcome_eligible"]=valid
    audit["complete_predictors"]=complete
    audit["retained"]=valid&complete
    audit["missing_fields"]=x[required].isna().apply(lambda r:";".join(r.index[r]),axis=1) if required else ""
    write_csv(audit,out/(name+"_screening_audit.csv"))
    x["pet_by_landmark"]=x.pet_positive & x.pet_date.le(x.index_date)
    result=x.loc[valid&complete].copy()
    write_csv(result,out/(name+".csv"))
    write_csv(pd.DataFrame({"RID":result.index}),out/("RID_"+name+".csv"))
    return result,int(valid.sum())


def compare_only(path,source,analysis,out):
    """A comparison can report differences but cannot feed the preparation pipeline.
    此函数仅在全部分析表写出后调用，核对结果不返回给筛选或变量提取流程。
    """
    reference=pd.read_excel(path,sheet_name=0).rename(columns={"ID":"RID"})
    require(reference.RID.is_unique,"Comparison workbook has duplicate RID")
    reference=reference.set_index("RID")
    common=source.index.intersection(reference.index)
    fields=[x for x in DEMO+["PlasmaNFL","PlasmaPTAU181","CDRSB","MMSE","PHS"] if x in reference]
    counts=[];details=[]
    for col in fields:
        a,b=source.loc[common,col],reference.loc[common,col]
        if pd.api.types.is_numeric_dtype(a):equal=pd.Series(np.isclose(numeric(a),numeric(b),equal_nan=True,atol=1e-6),index=common)
        else:equal=a.eq(b)|(a.isna()&b.isna())
        counts.append(dict(variable=col,shared_n=len(common),matching=int(equal.sum()),different=int((~equal).sum())))
        for rid in common[~equal]:details.append(dict(RID=rid,variable=col,raw_derived=a.at[rid],reference=b.at[rid]))
    write_csv(pd.DataFrame(counts),out/"comparison_variable_counts.csv",participant_index=False)
    write_csv(pd.DataFrame(details,columns=["RID","variable","raw_derived","reference"]),out/"comparison_variable_differences.csv",participant_index=False)
    write_csv(pd.DataFrame({"RID":sorted(set(source.index)^set(reference.index))}),out/"comparison_source_roster_differences.csv")


def main(argv=None):
    parser=argparse.ArgumentParser(description="Build ADNI cohorts and analysis tables directly from raw exports")
    parser.add_argument("--exports",action="append",required=True,help="ADNI CSV directory, CSV or ZIP; repeatable")
    parser.add_argument("--output",type=Path,required=True,help="New or empty output directory")
    parser.add_argument("--adnimerge",type=Path,help="Optional explicit ADNIMERGE2.tar.gz location; otherwise auto-discovered")
    parser.add_argument("--table-map",type=Path,help="Optional JSON table-prefix -> CSV or ZIP::member mapping")
    parser.add_argument("--mri-visits",choices=["specified","all","screening-baseline"],default="specified",help="Default screening/baseline plus verified acquisition-date exceptions; all selects nearest eligible MRI regardless of visit")
    parser.add_argument("--compare-workbook",type=Path,help="Optional read-only comparison, performed AFTER all cohort tables are written")
    parser.add_argument("--ptau-replicates",choices=["first","mean"],default="first",help="Same-visit/date p-tau records: first source row (default) or arithmetic mean")
    parser.add_argument("--check-source-counts",action="store_true",help="Check the six reference source-screen counts; never force membership")
    args=parser.parse_args(argv)
    out=args.output
    require(not out.exists() or not any(out.iterdir()),"Use a new or empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    mapping=json.loads(args.table_map.read_text(encoding="utf-8-sig")) if args.table_map else None
    ex=Exports(args.exports,mapping)
    additional=SupplementarySources(ex,args.adnimerge)
    manifest=dict(script_version=VERSION,script_sha256=digest(Path(__file__).read_bytes()),
                  python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
                  inputs={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  workbook_used_for_construction=False,status="started",
                  history_patterns=HISTORY_PATTERNS,
                  age_rule="ADSL.AGE with matching baseline; otherwise PTDOB month midpoint age",
                  measurement_rule="nearest valid baseline record; deterministic date/source tie rules",
                  mri_rule=args.mri_visits,death_precision="year only")
    manifest["MRI_date_exceptions"]=MRI_DATE_EXCEPTIONS if args.mri_visits=="specified" else {}
    manifest["MRI_image_exceptions"]=MRI_IMAGE_EXCEPTIONS if args.mri_visits=="specified" else {}
    manifest["ptau_same_day_policy"]=args.ptau_replicates
    try:
        raw,counts=source_screen(ex,out,args.ptau_replicates)
        features,dx=build_features(ex,additional,raw,args,out)
        source=features.loc[features.in_source_cohort].copy()
        plasma,_=analysis_cohort(ex,source,["base","mmse","cdr","nfl","ptau"],[],out,"cohort_nfl")
        csf,_=analysis_cohort(ex,source,["base","mmse","cdr","nfl","ptau","CSF_date"],[],out,"cohort_csf")
        primary,before_complete=analysis_cohort(ex,source,["base","nfl","ptau","scan_date"],PRIMARY,out,"analysis_cohort")
        write_csv(primary,out/"landmark_cohort.csv")
        write_csv(pd.DataFrame({"RID":primary.index}),out/"RID_landmark_cohort.csv")
        expanded,_=analysis_cohort(ex,features,["base","nfl","ptau","scan_date"],[c for c in PRIMARY if c!="PHS"],out,"cohort_expanded")
        write_csv(expanded.loc[expanded.PHS.notna()],out/"cohort_expanded_with_phs.csv")
        for label,data in [("primary",primary),("expanded",expanded)]:
            known=data.loc[data.pet_by_landmark]
            write_csv(known,out/("cohort_"+label+"_pet_by_landmark.csv"))
            write_csv(known.loc[known.pet_visually_reviewed],out/("cohort_"+label+"_pet_by_landmark_visually_reviewed.csv"))
        counts.update(entry_mci=int(source.entry.eq("MCI").sum()),cohort_nfl=len(plasma),cohort_csf=len(csf),
                      source_selected_mri=int(source.scan_date.notna().sum()),primary_mri_before_complete_case=before_complete,
                      primary=len(primary),primary_events=int(primary.event.sum()),
                      primary_events_3y=int((primary.event.eq(1)&primary.time.le(3)).sum()),
                      primary_pet_by_landmark=int(primary.pet_by_landmark.sum()),expanded=len(expanded),
                      expanded_with_phs=int(expanded.PHS.notna().sum()),
                      expanded_pet_by_landmark=int(expanded.pet_by_landmark.sum()),
                      recorded_death_years_source=int(source.death_year.notna().sum()),
                      recovered_diagnostic_records=int(dx.date_source.eq("REGISTRY+CDR concordant").sum()),
                      unresolved_diagnostic_records=int(dx.date.isna().sum()))
        checks=[]
        for stage,expected in zip(["go_adni2_roster","new_entrants","clinical_mri","amyloid_pet","biofluid_genetics","source"],REFERENCE_SOURCE_COUNTS):
            checks.append(dict(stage=stage,expected=expected,observed=counts[stage],matches=counts[stage]==expected))
        write_csv(pd.DataFrame(checks),out/"reference_source_count_checks.csv",participant_index=False)
        (out/"summary.json").write_text(json.dumps(counts,indent=2),encoding="utf-8")
        # Compare-only processing begins here, after construction and export.
        if args.compare_workbook:compare_only(args.compare_workbook,source,primary,out)
        if args.check_source_counts:require(all(v["matches"] for v in checks),"Source count mismatch; inspect audit files")
        for name,data in [("primary",primary),("plasma",plasma),("csf",csf),("expanded",expanded)]:
            require(data.index.is_unique and data.time.gt(0).all(),f"Invalid {name} follow-up")
            require(data.event_date.isna().eq(data.event.eq(0)).all(),f"Invalid {name} event coding")
            require((data.event_date.isna()|data.event_date.gt(data.index_date)).all(),f"Prevalent event in {name}")
            require(data["last"].gt(data.index_date).all(),f"No post-landmark follow-up in {name}")
        manifest["status"]="completed"
        print(json.dumps(counts,indent=2))
        print(f"Analysis tables and audits: {out.resolve()}")
    except Exception as error:
        manifest["status"]="failed";manifest["error"]=str(error)
        raise
    finally:
        manifest["ADNI_exports"]=ex.manifest
        (out/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    try:main()
    except (ValueError,FileNotFoundError) as error:
        print(f"ERROR / 错误: {error}",file=sys.stderr)
        sys.exit(2)

