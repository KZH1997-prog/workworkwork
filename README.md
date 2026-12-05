# Three-year dementia prediction in ADNI

This repository contains the data-preparation, modelling and figure code for the longitudinal ADNI study. The primary analysis compares eight ridge-penalised Cox models at a common MRI measurement landmark: clinical, clinical plus plasma, clinical plus plasma and MRI, and clinical plus plasma, MRI and polygenic hazard score (PHS), each fitted without and with CDR-SB.

## Data access

Participant-level ADNI data must be obtained through the [ADNI data-access process](https://adni.loni.usc.edu/). Restricted ADNI exports, investigator workbooks and participant-level outputs are not included in the public repository.

The preparation workflow uses the following ADNI tables and fields:

| Table | Fields used |
| --- | --- |
| REGISTRY | RID, PHASE, VISCODE, VISCODE2, EXAMDATE |
| DXSUM | RID, DIAGNOSIS, EXAMDATE, visit codes and dementia-aetiology fields |
| CDR | RID, CDRSB, CDGLOBAL, visit code and examination date |
| FAQ | RID, FAQTOTAL, visit code and examination date |
| NEUROBAT | RID, AVDEL30MIN, visit code and examination date |
| UCBERKELEY_AMY_6MM | RID, AMYLOID_STATUS, SCANDATE, SUMMARY_SUVR, CENTILOIDS, qc_flag |
| UCSFFSX51 | RID, IMAGEUID, EXAMDATE, VISCODE2, OVERALLQC, ST154SV, ST10CV and the required regional volumes |
| ADNI_BLENNOWPLASMANFLLONG | RID, PLASMA_NFL and sampling date |
| UGOTPTAU181 | RID, PLASMAPTAU181 and sampling date |
| UPENNMSMSABETA2 | RID, ABETA42, ABETA40 and sampling date |
| DESIKANLAB | RID, PHS |
| APOERES | RID, GENOTYPE |

The investigator workbook supplies the source roster, documented measurement links, two PET exceptions, death years and six YES/NO history or lifestyle fields: CVDHis, HPHis, DMHis, HLHis, Alcohol and Smoking. The original ADNI table and finer categories for those six fields were not retained. Consequently, the source screen, diagnoses, follow-up, FAQ/RAVLT, biofluid links, PET records, MRI fields, PHS and APOE can be regenerated or verified from the named exports, but the workbook cannot be regenerated in full from the available exports alone.

Historical workbook columns named PlasmaAβ42 and PlasmaAβ40 contain CSF Aβ42 and CSF Aβ40. CSF Aβ is not used in the eight primary models.

## Cohort and measurement rules

The source screen reconstructs six sequential stages and verifies the retained RID set against the investigator workbook. Two PET exceptions recorded in the workbook are checked against the PET export. A diagnostic follow-up requires a dated record after baseline and excludes screening and baseline visit codes.

The primary prediction landmark is the latest of first baseline, NfL sampling, p-tau181 sampling and the selected MRI scan. FAQ total and RAVLT 30-minute delayed recall are the most recent valid scores on or within 180 days before that landmark. CDR-SB uses the linked record without an additional timing window.

MRI measurements come from a single QC-pass UCSFFSX51 scan per participant. The workbook-documented scan date is matched first. If no documented match is available, the nearest qualifying screening or baseline scan is selected; a scan at another visit is used only when it matches the documented date. Hippocampal volume, other regional volumes and intracranial volume are taken from the same selected scan.

The reviewer-requested MRI sensitivity analysis applies a different rule only to participants excluded at this linkage step. It selects the nearest UCSFFSX51 scan within 180 days of baseline regardless of visit code, provided that overall QC is Pass, an image identifier is present and every required volume is positive and complete. All regional volumes and intracranial volume remain linked to the same scan; the landmark and validation procedures are otherwise unchanged.

## Software

The analysis was run with Python 3.12.3. Install the pinned Python packages with:

    python -m pip install -r requirements.txt

The R analyses require survival, ggplot2, dplyr, readr, tidyr, patchwork, ragg and svglite. Times New Roman must be available for figure rendering.

## Execution

Run commands from the repository root after placing the restricted inputs under input/ as described in Enrollment_Screening_Workflow_README.md.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export BOOT_DRAWS=1000

    python Enrollment_Screening_Workflow.py --help
    python code/prepare/prepare_cohorts.py
    python code/check_screening.py

    python code/landmark_models.py estimate
    python code/landmark_models.py bootstrap
    python code/landmark_models.py summarize
    python code/final_models.py
    python code/bias_corrected_intervals.py

    python code/mri_nearest_scan_sensitivity.py estimate
    python code/mri_nearest_scan_sensitivity.py bootstrap --draws 1000 --jobs 14
    python code/mri_nearest_scan_sensitivity.py summarize --draws 1000

    python code/secondary_analyses.py
    python code/crosscheck_cohorts.py results
    Rscript code/competing_csf.R . landmark_cohort.csv finegray_landmark

    python code/bootstrap_diagnostics.py
    python code/plot_cohort_flow.py results figures
    python code/plot_main.py results figures
    Rscript code/plot_primary_calibration.R . results/landmark_oof.csv results/landmark_cohort.csv Figure_S1_primary_calibration
    Rscript code/plot_primary_validation_distributions.R . results/landmark_oof.csv Figure_S2_validation_auc

The inner penalty grid is 0.003, 0.03, 0.3, 3.0, 30.0 and 300.0. Model standardisation, tuning, coefficients, baseline cumulative hazard and censoring weights are estimated within the corresponding training folds. The participant bootstrap repeats model tuning, fitting and nested validation in 1,000 resamples. bias_corrected_intervals.py adds median-bias-corrected percentile limits as a sensitivity summary while retaining the prespecified percentile intervals.

The calibration script forms risk quartiles within each validation repeat and plots IPCW-observed three-year risk against mean held-out predicted risk. It also calculates the fold-specific marginal-risk null Brier score using the same endpoint, folds and censoring weights as the primary models. Figure scripts export editable SVG, PDF, 1200 dpi LZW TIFF and web PNG files.

## Main outputs

Prepared cohorts and audit tables are written to results/. Primary outputs include held-out predictions, performance estimates, paired contrasts, participant-bootstrap distributions, final coefficients, baseline survival, calibration summaries, sensitivity analyses, Fine–Gray results and source-screening checks. The nearest-scan MRI analysis writes its selected-scan audit, cohort counts, held-out predictions, performance estimates and participant-refitting-bootstrap intervals with the `mri_nearest_scan_` prefix.

The final coefficients are estimates from a small internally validated cohort. External validation and recalibration are required before individual risk prediction.
