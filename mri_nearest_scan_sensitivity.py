"""Sensitivity analysis using the nearest qualifying UCSFFSX51 scan.

The primary analysis keeps the documented-date/screening-baseline MRI linkage.
This script evaluates the reviewer's alternative rule among participants omitted
at the MRI step: select the nearest scan within 180 days that passed overall QC
and had complete positive values for all required UCSFFSX51 volumes, regardless
of visit code. All remaining landmark, predictor and validation rules are
unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from landmark_models import MODELS, analysis_data
from longitudinal import evaluate
from scale_csf import extract


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
RESULTS = ROOT / "results"
HORIZON = 3
SEED = 261112
BOOTSTRAP_SEED = 831021

REGIONS = [
    "ST29SV", "ST88SV", "ST10CV", "ST24CV", "ST83CV", "ST26CV",
    "ST85CV", "ST37SV", "ST96SV", "ST30SV", "ST89SV", "ST154SV",
]
BOOTSTRAP_MODELS = [
    "Plasma | No CDR-SB",
    "MRI | No CDR-SB",
    "Plasma | With CDR-SB",
    "MRI | With CDR-SB",
]
METRICS = ["AUC", "Brier", "Log loss"]


def design_matrix(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    fields = list(dict.fromkeys(field for values in MODELS.values() for field in values))
    categories = [
        field for field in fields
        if field in ("Race", "Marriage") or not pd.api.types.is_numeric_dtype(frame[field])
    ]
    encoded = pd.get_dummies(
        frame[fields], columns=categories, drop_first=True, dtype=float
    )
    matrices = {
        name: encoded[[
            column for column in encoded
            if column in inputs or any(
                column.startswith(category + "_") and category in inputs
                for category in categories
            )
        ]].to_numpy(float)
        for name, inputs in MODELS.items()
    }
    assert all(np.isfinite(matrix).all() for matrix in matrices.values())
    return matrices


def nearest_qualifying_scans(excluded: pd.DataFrame) -> pd.DataFrame:
    path = INPUT / "exports" / "UCSFFSX51_11_08_19_19Oct2026.csv"
    fields = ["RID", "EXAMDATE", "VISCODE2", "IMAGEUID", "STATUS", "OVERALLQC", *REGIONS]
    scans = pd.read_csv(path, usecols=fields, low_memory=False)
    scans[REGIONS] = scans[REGIONS].apply(pd.to_numeric, errors="coerce")
    scans["scan_date"] = pd.to_datetime(scans.EXAMDATE, format="mixed", errors="coerce")
    scans = scans.loc[
        scans.OVERALLQC.eq("Pass")
        & scans.IMAGEUID.notna()
        & scans.scan_date.notna()
        & scans.VISCODE2.notna()
        & scans[REGIONS].gt(0).all(axis=1)
    ].copy()
    scans = scans.merge(
        excluded[["ID", "base"]], left_on="RID", right_on="ID", validate="many_to_one"
    )
    scans["absolute_gap_days"] = (scans.scan_date - scans.base).dt.days.abs()
    scans = scans.loc[scans.absolute_gap_days.le(180)].copy()
    scans["complete_status"] = scans.STATUS.eq("complete")

    selected = []
    ambiguous = []
    for rid, group in scans.groupby("ID", sort=True):
        ranked = group.sort_values(
            ["absolute_gap_days", "complete_status", "scan_date", "IMAGEUID"],
            ascending=[True, False, True, True],
        )
        best = ranked.iloc[0]
        tied = ranked.loc[
            ranked.absolute_gap_days.eq(best.absolute_gap_days)
            & ranked.complete_status.eq(best.complete_status)
        ]
        distinct = tied.drop_duplicates(["scan_date", "IMAGEUID", *REGIONS])
        if len(distinct) != 1:
            ambiguous.append(int(rid))
            continue
        selected.append(distinct.iloc[0])
    if ambiguous:
        raise ValueError(f"Ambiguous nearest qualifying scans for RIDs: {ambiguous}")

    result = pd.DataFrame(selected).copy()
    result["HippocampusVolume"] = result.ST29SV + result.ST88SV
    result["EntorhinalVolume"] = result.ST24CV + result.ST83CV
    result["FusiformVolume"] = result.ST26CV + result.ST85CV
    result["VentricularVolume"] = result.ST37SV + result.ST96SV + result.ST30SV + result.ST89SV
    result["GrayMatterVolume"] = result.ST154SV
    result["IntracranialVolume"] = result.ST10CV
    result["Hippocampus_icv"] = result.HippocampusVolume / result.IntracranialVolume
    result["signed_gap_days"] = (result.scan_date - result.base).dt.days
    return result


def analysis_cohort() -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    primary, _, primary_counts = analysis_data()
    timed = pd.read_csv(
        RESULTS / "cohort_nfl.csv",
        parse_dates=["base", "nfl", "ptau", "index_date", "end", "cdr"],
    )
    linked_ids = pd.read_csv(INPUT / "mri_scan_inputs.csv", usecols=["RID"]).RID
    excluded = timed.loc[~timed.ID.isin(linked_ids)].copy()
    scans = nearest_qualifying_scans(excluded)

    fields = [
        "ID", "scan_date", "VISCODE2", "IMAGEUID", "STATUS", "OVERALLQC",
        "signed_gap_days", "absolute_gap_days", "HippocampusVolume",
        "EntorhinalVolume", "FusiformVolume", "VentricularVolume",
        "GrayMatterVolume", "IntracranialVolume", "Hippocampus_icv",
    ]
    variant = excluded.merge(scans[fields], on="ID", validate="one_to_one")
    variant["index_date"] = variant[["base", "nfl", "ptau", "scan_date"]].max(axis=1)
    has_followup = variant.end.gt(variant.index_date)
    cdr_available = variant.cdr.le(variant.index_date)

    with ZipFile(INPUT / "cognitive_assessments.zip") as archive:
        faq, _ = extract(archive, "FAQ_", "FAQTOTAL", 30, variant)
        ravlt, _ = extract(archive, "NEUROBAT_", "AVDEL30MIN", 15, variant)
    variant = variant.join(faq, on="ID", validate="one_to_one")
    variant = variant.join(ravlt, on="ID", validate="one_to_one")

    model_fields = list(dict.fromkeys(field for values in MODELS.values() for field in values))
    complete = variant[model_fields].notna().all(axis=1)
    eligible = has_followup & cdr_available & complete
    additional = variant.loc[eligible].copy()
    additional["time"] = (additional.end - additional.index_date).dt.days / 365.25

    augmented = pd.concat([primary, additional], ignore_index=True, sort=False)
    assert augmented.ID.is_unique
    assert not additional.ID.isin(primary.ID).any()
    assert augmented[model_fields].notna().all().all()
    assert augmented.time.gt(0).all()

    selected_export = scans[fields].sort_values("ID").copy()
    selected_export.to_csv(RESULTS / "mri_nearest_scan_selected.csv", index=False)
    additional.to_csv(RESULTS / "mri_nearest_scan_additional_cohort.csv", index=False)
    augmented.to_csv(RESULTS / "mri_nearest_scan_cohort.csv", index=False)

    counts = {
        "primary_n": int(len(primary)),
        "primary_events": int(primary.event.sum()),
        "primary_events_3y": int((primary.event.eq(1) & primary.time.le(HORIZON)).sum()),
        "timed_plasma_n": int(len(timed)),
        "excluded_at_primary_mri_linkage_n": int(len(excluded)),
        "nearest_qualifying_scan_n": int(len(scans)),
        "nearest_qualifying_scan_by_visit": {
            str(key): int(value) for key, value in scans.VISCODE2.value_counts().sort_index().items()
        },
        "nearest_scan_signed_gap_days": [
            int(scans.signed_gap_days.min()), int(scans.signed_gap_days.max())
        ],
        "nearest_scan_absolute_gap_days": [
            int(scans.absolute_gap_days.min()), int(scans.absolute_gap_days.max())
        ],
        "nearest_scan_followup_after_landmark_n": int(has_followup.sum()),
        "nearest_scan_cdr_available_by_landmark_n": int(cdr_available.sum()),
        "nearest_scan_complete_predictors_n": int(complete.sum()),
        "additional_analysis_n": int(len(additional)),
        "additional_events": int(additional.event.sum()),
        "additional_events_3y": int((additional.event.eq(1) & additional.time.le(HORIZON)).sum()),
        "additional_censored_before_3y": int((additional.event.eq(0) & additional.time.lt(HORIZON)).sum()),
        "sensitivity_n": int(len(augmented)),
        "sensitivity_events": int(augmented.event.sum()),
        "sensitivity_events_3y": int((augmented.event.eq(1) & augmented.time.le(HORIZON)).sum()),
        "sensitivity_censored_before_3y": int((augmented.event.eq(0) & augmented.time.lt(HORIZON)).sum()),
        "primary_counts_reference": primary_counts,
    }
    (RESULTS / "mri_nearest_scan_counts.json").write_text(
        json.dumps(counts, indent=2, ensure_ascii=False) + "\n"
    )
    return augmented, design_matrix(augmented), counts


def estimate() -> None:
    cohort, matrices, counts = analysis_cohort()
    repeats, predictions = evaluate(
        cohort, matrices, MODELS, 10, np.ones(len(cohort), dtype=int), SEED,
        h=HORIZON, calibrate=True,
    )
    oof = pd.concat(predictions, ignore_index=True)
    assert len(oof) == len(cohort) * len(MODELS) * 10
    assert not oof.duplicated(["ID", "model", "repeat"]).any()
    assert oof.groupby(["ID", "repeat"])[["fold", "y", "ipcw"]].nunique().eq(1).all().all()
    means = repeats.groupby("model").mean(numeric_only=True).drop(columns="repeat").reindex(MODELS)
    repeats.to_csv(RESULTS / "mri_nearest_scan_repeats.csv", index=False)
    oof.to_csv(RESULTS / "mri_nearest_scan_oof.csv", index=False)
    means.reset_index().to_csv(RESULTS / "mri_nearest_scan_performance.csv", index=False)
    print(json.dumps(counts, indent=2, ensure_ascii=False), flush=True)
    print(means.round(6).to_string(), flush=True)


def initialize(data: pd.DataFrame, matrices: dict[str, np.ndarray]) -> None:
    global cohort, design
    cohort, design = data, matrices


def one_bootstrap(draw: int) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED + draw)
    weights = rng.multinomial(len(cohort), np.full(len(cohort), 1 / len(cohort)))
    repeats, _ = evaluate(
        cohort, design, BOOTSTRAP_MODELS, 10, weights,
        99121 + 100 * draw, h=HORIZON, calibrate=False,
    )
    return (
        repeats.groupby("model").mean(numeric_only=True)
        .drop(columns="repeat").assign(draw=draw).reset_index()
    )


def bootstrap(draws: int, jobs: int) -> None:
    data, matrices, _ = analysis_cohort()
    path = RESULTS / "mri_nearest_scan_bootstrap.csv"
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    completed = set(existing.draw.astype(int)) if not existing.empty else set()
    todo = [draw for draw in range(draws) if draw not in completed]
    rows = [existing] if not existing.empty else []
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=initialize, initargs=(data, matrices)
    ) as pool:
        for number, result in enumerate(pool.map(one_bootstrap, todo, chunksize=1), 1):
            rows.append(result)
            if number % 25 == 0 or number == len(todo):
                combined = pd.concat(rows, ignore_index=True)
                combined.to_csv(path, index=False)
                print(
                    f"Completed bootstrap draws: {len(completed) + number} of {draws}",
                    flush=True,
                )
    if not todo:
        print(f"Bootstrap already contains {len(completed)} draws", flush=True)


def summarize(draws: int) -> None:
    point = pd.read_csv(RESULTS / "mri_nearest_scan_performance.csv").set_index("model")
    boot = pd.read_csv(RESULTS / "mri_nearest_scan_bootstrap.csv")
    boot = boot.loc[boot.draw.lt(draws) & boot.model.isin(BOOTSTRAP_MODELS)].copy()
    assert boot.draw.nunique() == draws
    assert boot.groupby("draw").size().eq(len(BOOTSTRAP_MODELS)).all()
    rows = []
    for series in ("No CDR-SB", "With CDR-SB"):
        plasma = f"Plasma | {series}"
        mri = f"MRI | {series}"
        pivot = boot.pivot(index="draw", columns="model", values=METRICS)
        for metric in METRICS:
            for target in (plasma, mri):
                values = pivot[(metric, target)]
                lower, upper = values.quantile([0.025, 0.975])
                rows.append({
                    "series": series,
                    "row_type": "model",
                    "target": target,
                    "reference": "",
                    "metric": metric,
                    "estimate": float(point.at[target, metric]),
                    "lower_95": float(lower),
                    "upper_95": float(upper),
                    "draws": draws,
                })
            delta = pivot[(metric, mri)] - pivot[(metric, plasma)]
            lower, upper = delta.quantile([0.025, 0.975])
            rows.append({
                "series": series,
                "row_type": "contrast",
                "target": mri,
                "reference": plasma,
                "metric": metric,
                "estimate": float(point.at[mri, metric] - point.at[plasma, metric]),
                "lower_95": float(lower),
                "upper_95": float(upper),
                "draws": draws,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "mri_nearest_scan_intervals.csv", index=False)
    print(summary.round(6).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("estimate", "bootstrap", "summarize", "all"))
    parser.add_argument("--draws", type=int, default=int(os.environ.get("BOOT_DRAWS", "1000")))
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", "14")))
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command in ("estimate", "all"):
        estimate()
    if args.command in ("bootstrap", "all"):
        bootstrap(args.draws, args.jobs)
    if args.command in ("summarize", "all"):
        summarize(args.draws)


if __name__ == "__main__":
    main()
