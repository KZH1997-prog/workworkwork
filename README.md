# Three-year dementia prediction in ADNI

This repository contains the data-preparation and analysis code for the longitudinal ADNI study. The eight primary models use a common MRI measurement landmark and compare clinical, clinical plus plasma, clinical plus plasma and MRI, and clinical plus plasma, MRI and PHS predictor sets, with and without CDR-SB.

## ADNI data and source cohort

Obtain participant-level data through the [ADNI data-access process](https://adni.loni.usc.edu/). The study source roster and additional eligibility workbook are restricted study inputs. The analysis sorts participants by ascending numerical RID.

| Input | Contents |
| --- | --- |
| `input/model222.xlsx` | Investigator workbook. The first sheet gives the 222-person source roster, enrollment and linked values and dates. The sheet named `扩大队列` contains additional eligibility records. |
| `input/expanded_histories.xlsx` | Clinical-history records for the additional candidates, keyed by RID. Required fields are CVDHis, HPHis, DMHis, HLHis, Alcohol and Smoking. |
| `input/exports/` | One CSV for each of REGISTRY, DXSUM, CDR, UCSFFSX51, ADNI_BLENNOWPLASMANFLLONG, UGOTPTAU181 and UPENNMSMSABETA2. Filenames start with the corresponding table name. |
| `input/DXSUM.csv` | Same DXSUM export, also supplied at this path for expanded eligibility. |
| `input/baseline.zip` | REGISTRY export. |
| `input/revision.zip` | UGOTPTAU181, UCBERKELEY_AMY_6MM, CDR, MMSE, DESIKANLAB and APOERES exports. The REGISTRY, DXSUM, CDR, UGOTPTAU181 and UCSFFSX51 files should use the same releases across locations. |
| `input/supplement.zip` | ADNI_BLENNOWPLASMANFLLONG, UPENNMSMSABETA2, UCSFFSX51, FAQ and NEUROBAT. Use FAQTOTAL and AVDEL30MIN. |

CSV files in archives may be at the top level or in subdirectories. The screening code reconstructs all six counts and verifies that the retained participants match the investigator workbook. Two PET exceptions documented in the workbook are verified against the PET export. A diagnostic follow-up requires a dated visit after the baseline date and excludes baseline and screening visit codes. The recorded counts are included as an aggregate reference. The preparation code starts from the final source roster and derives outcome and last diagnostic dates, qualifies MRI by UCSFFSX51 scan timing and quality, and creates the analytical datasets. Source workbook fields named PlasmaAβ42, PlasmaAβ40 and Plasma42ratio40 contain CSF measurements. Data files and participant-level outputs should be kept in the authorised ADNI environment.

## Software and execution

Use Python 3.12, the pinned Python dependencies, R with the `survival` package, fontconfig and Times New Roman. Run from the repository root.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BOOT_DRAWS=1000
python code/prepare/prepare_cohorts.py
python code/landmark_models.py estimate
python code/check_screening.py
python code/landmark_models.py bootstrap
python code/landmark_models.py summarize
python code/final_models.py
python code/longitudinal.py estimate main csf linked
python code/secondary_analyses.py
python code/csf_sensitivity.py
python code/crosscheck_cohorts.py results
Rscript code/competing_csf.R . landmark_cohort.csv finegray_landmark
python code/binary_csf.py
python code/bootstrap_diagnostics.py
python code/plot_cohort_flow.py results figures
python code/plot_main.py results figures
python code/binary_plots.py .
python code/validation_plots.py results figures
```

Set `BOOT_JOBS` and `BINARY_JOBS` for available parallel workers. The primary bootstrap repeats model tuning, fitting and nested validation in 1,000 participant samples. Final-model intervals repeat penalty selection and full-sample estimation. Complementary and sensitivity bootstrap intervals resample paired held-out predictions and censoring weights. The exploratory binary-label intervals use stratified resampling. The Fine–Gray analysis uses 100 feasible death-date imputations for each stochastic scenario. The screening, model-performance, bootstrap-diagnostic and model-parameter tables are written to `results/`. Figures are generated as editable SVG and 1200 dpi LZW TIFF.
