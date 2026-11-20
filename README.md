# Prognostic models for first recorded dementia in ADNI

The primary analysis compares four nested predictor sets, each with and without CDR-SB, at a shared MRI landmark. It uses repeated nested cross-validation, a participant bootstrap with refitting, and sensitivity analyses for censoring, outcome aetiology and prediction horizon. The code also runs complementary longitudinal analyses, Fine–Gray regression, and exploratory modelling of the binary AD label. It generates Figures 1–2 and S1–S4.

## Data access and input files

Obtain participant-level data through the Alzheimer’s Disease Neuroimaging Initiative (ADNI). Prepare the linked analysis datasets using the eligibility, visit matching, quality-control and landmark definitions in the Methods, Figure 1 and Statistical Supplement. The scripts begin with these linked datasets. For reproducibility, retain the participant row order used for cross-validation.

| File | Contents |
| --- | --- |
| `results/cohort_nfl.csv` | One row per participant in the timed plasma cohort prior to MRI restriction. The primary analysis joins these rows to the selected scan and cognitive exports. |
| `results/cohort_csf.csv` | One row per participant in the common-landmark cohort. |
| `results/cohort_linked.csv` | One row per participant in the MRI cohort, including hippocampal, entorhinal and fusiform volumes and intracranial volume. The program calculates regional volume-to-ICV ratios. |
| `input/cognitive_assessments.zip` | One FAQ CSV and one NEUROBAT CSV with filename prefixes `FAQ_` and `NEUROBAT_`. Each export requires `RID`, `VISCODE2`, `VISDATE` and `HAS_QC_ERROR`, along with `FAQTOTAL` for FAQ or `AVDEL30MIN` for NEUROBAT. |
| `input/binary_model_inputs.xlsx` | Participant identifier `ID`, `TotalProgression`, and the predictors for the exploratory binary models. This outcome uses the matched DXSUM and CDR assessments at 6, 12, 18, 24, 30 or 36 months. A visit qualifies for the AD label when `DIAGNOSIS=3` and `CDGLOBAL>=1`. |
| `input/mri_scan_inputs.csv` | One eligible UCSFFSX51 scan per `RID` with `OVERALLQC` equal to `Pass` and the six volume columns in `code/binary_csf.py`. |

The longitudinal files use `ID`, `time` (years from the respective landmark to the event or censoring), `event` (0 or 1), `cause` (2 for non-AD dementia), `death_year`, and ISO dates for `index_date`, `last` and `event_date`. Include `end` (first dementia date or last valid diagnostic date) and the ISO dates `base`, `nfl`, `ptau` and `cdr` in the timed plasma file. Include `end` in the clinical–plasma–CSF file for the scale replacement analysis. The model columns are specified in `code/feature_sets.py` and `code/longitudinal.py`. The loaders map the source fields `PlasmaAβ42`, `PlasmaAβ40` and `Plasma42ratio40` to the corresponding CSF measurements.

The primary landmark is the latest of the first ADNI baseline, the NfL draw, the p-tau181 draw and the qualifying MRI scan. Models share participants with post-landmark follow-up and complete predictors. The most recent valid FAQ and RAVLT scores on or up to 180 days before the landmark are used. The four predictor sets add plasma p-tau181 and NfL, hippocampal volume divided by intracranial volume, and PHS in sequence. Each set includes age, sex, education, APOE ε4 dose, race, marital status, medical history, FAQ and RAVLT, with CDR-SB in the second model series. Race and marital status are categorical.

## Software

The analyses used Python 3.12.3 and R 4.1.2. Install the Python dependencies from `requirements.txt` and the R packages `survival`, `ggplot2`, `svglite` and `ragg`. Figure generation requires Times New Roman and fontconfig.

## Running the analyses

Place the input files at the paths above and run these commands from the directory containing this README.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/landmark_models.py estimate
python code/landmark_models.py bootstrap
python code/landmark_models.py summarize
python code/landmark_models.py sensitivity
Rscript code/competing_csf.R . landmark_cohort.csv finegray_landmark
python code/longitudinal.py estimate
for cohort in main csf linked; do
  python code/longitudinal.py bootstrap 200 "$cohort"
done
python code/scale_csf.py 200
python code/csf_sensitivity.py
python code/binary_csf.py
python code/summarize.py
python code/plot_cohort_flow.py results figures
python code/plot_main.py results figures
Rscript code/calibration.R .
Rscript code/shap.R .
python code/validation_plots.py results figures
```

`BOOT_JOBS` and `BINARY_JOBS` set the worker counts for bootstrap processing and exploratory binary modelling, respectively. The scripts write analysis outputs to `results/` and graphics to `figures/`. Primary point estimates, intervals and paired differences are in `landmark_performance.csv`, `landmark_intervals.csv` and `landmark_contrasts.csv`, respectively. Figure S1 is `Figure_binary_calibration`, and Figure S2 is `Figure_binary_SHAP`. SVG files retain editable text. The `figures/TIFF/` directory contains 1200 dpi LZW-compressed TIFFs.

The code package contains no participant data. Keep linked data and participant-level predictions in the data-access environment under the ADNI Data Use Agreement.
