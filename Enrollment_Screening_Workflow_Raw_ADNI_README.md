# ADNI Enrollment Screening Workflow

从 ADNI 原始导出表生成筛选名单、测量链接、随访结局和分析输入表。默认运行不读取 Excel 工作簿。

Build source and analysis datasets directly from ADNI exports. An existing cohort workbook is not required.

## Installation and execution

```text
python -m pip install "pandas>=2.0" "numpy>=1.24"
python Enrollment_Screening_Workflow_Raw_ADNI.py --exports "./data/adni_exports" --exports "./data/additional_exports" --output "./screening_results"
```

Python 3.10 或更新版本。`--exports` 可以重复，用于多个原始文件夹、CSV 或 ZIP。输出目录必须不存在或为空。文件名可以保留 ADNI 下载日期后缀。

Use Python 3.10 or later. Repeat `--exports` for separate download directories. Existing populated output directories are rejected.

## Required source files

| Data | ADNI table |
|---|---|
| Enrollment and diagnostic follow-up | REGISTRY, DXSUM |
| Clinical and cognitive assessments | CDR, MMSE, FAQ, NEUROBAT |
| Amyloid PET | UCBERKELEY_AMY_6MM |
| Cross-sectional FreeSurfer 5.1 volumes | UCSFFSX51 |
| Plasma NfL and p-tau181 | ADNI_BLENNOWPLASMANFLLONG, UGOTPTAU181 |
| CSF Aβ42 and Aβ40 | UPENNMSMSABETA2 |
| PHS and APOE genotype | DESIKANLAB, APOERES |
| Demographics | PTDEMOG |
| Cardiovascular, alcohol-abuse and smoking history | MEDHIST |
| Hypertension, diabetes and hyperlipidaemia descriptions | RECMHIST |
| Recorded death years | RECADV, ADVERSE |

死亡资料可以是原始 CSV，也可以使用 `ADNIMERGE2.tar.gz` 中的 RECADV/ADVERSE。脚本自动搜索输入文件夹中的该压缩包；也可通过 `--adnimerge "./data/ADNIMERGE2.tar.gz"` 指定。无需安装 R。压缩包中的 ADSL 可提供基线年龄及死亡信息交叉核对。

Mortality data may be supplied as ADNI CSV exports or in the original ADNIMERGE2 R package archive. The included reader supports the XDR data-frame format used by the verified archive; unsupported encodings stop with an error. No stored R functions are evaluated. CSV exports are the alternative for unsupported archive formats.

同一张表有内容不同的多个版本时，脚本停止并要求使用 `--table-map` 指定版本。相同内容的重复文件按 SHA256 合并。

## Selection and extraction rules

1. 用 REGISTRY 确定 ADNI-GO/ADNI2 新入组者及首次有效基线。ADNI1 延续入组者按最早阶段识别，不作为新入组者。
2. 在基线前后 180 天选择最近的有效 CDR、MMSE、PET 和检测记录。源队列 MRI 仅检查该窗口内是否有带日期记录；分析 MRI 另行执行质量和体积完整性筛选。
3. 两个 PET 例外在函数 `verify_pet_exceptions` 中明确列出，并逐条核验原始记录。其他指标的时间窗口不随例外放宽。
4. 默认 MRI 模式为 `specified`：允许 screening/baseline 记录，以及 `MRI_DATE_EXCEPTIONS` 中列出的 11 条非标准访视采集日期。`MRI_IMAGE_EXCEPTIONS` 另外记录一个同日扫描的 IMAGEUID。例外记录仍必须通过质量、时间和所需体积完整性检查。体积一律从原始表提取。
5. 没有例外优先级时，MRI 按距基线天数、较早采集日期、完整处理状态、处理日期、IMAGEUID 和源表行号依次排序。所有区域及 ICV 来自同一采集记录。
6. NfL 同次采血存在多个 RECNO 时，取编号最小的有效记录。p-tau181 同 RID/访视/日期的多条有效记录默认取原始文件中最先出现的一条。每条重复记录和同日均值均输出审计；`--ptau-replicates mean` 可明确改用均值。
7. 主分析 landmark 为基线、NfL、p-tau181 和 MRI 日期的最晚者。FAQ/RAVLT 取 landmark 当天或此前 180 天内最近的有效评分。所链接 CDR 不得晚于 landmark。
8. 结局为 landmark 后首次有日期的 DXSUM 痴呆诊断，未发生者在末次有效诊断评估时删失。提前删失的三年状态保留为空，不编码为三年无事件。
9. 缺失诊断日期只在同受试者、阶段和访视的 REGISTRY/CDR 日期唯一且一致时补回。无法确认日期或诊断冲突的受试者不进入生存分析；原记录和冲突标记保留在审计中。

**例外的含义 / Meaning of the explicit exceptions:** 11 条 MRI 日期、一个 MRI 图像标识及两个 PET 例外是已记录的选择元信息，明确保存在脚本中，不是通过通用“最近记录”规则自动推导的。运行时无需 Excel 或重新人工挑选。它们属于流程的公开规则，不能描述成“完全没有预先记录的例外输入”。

## Covariate definitions

- `CVDHis`：MEDHIST.MH4CARD，1→YES、0→NO。
- `Alcohol`：MEDHIST.MH14ALCH，1→YES、0→NO；含义为酒精滥用史。
- `Smoking`：MEDHIST.MH16SMOK，1→YES、0→NO。
- `HPHis`、`DMHis`、`HLHis`：基线当天或此前 180 天内 RECMHIST.MHDESC 中符合脚本明确词典的病史描述；处理否定、家族史、糖尿病前期及明确晚于基线的起病年份。单独的用药记录不用于推断疾病。
- 病史 `NO` 表示在可用的基线病史清单中未记录符合规则的诊断，不等同于经独立检查证明没有该病。没有可用病史清单时保留缺失。
- 性别、教育、种族、婚姻状况来自 PTDEMOG，并执行脚本所列类别转换。
- 年龄优先使用基线日期与 REGISTRY 一致的 ADSL.AGE；缺少该来源时，按 PTDEMOG 出生年月的月中日期计算基线年龄。出生年月不足以恢复真实出生日期。
- 死亡年份从 RECADV/ADVERSE.AEHDTHDT 按 RID 提取。只使用年份；不将 1 月 1 日占位值当作真实死亡日，不在此脚本中填补死亡日期。

以上是本脚本可执行的原始表编码定义。它们不借用既有工作簿的值来调整结果。

## Main outputs

| File | Content |
|---|---|
| `source_cohort.csv` | Source cohort and raw-derived covariates |
| `analysis_cohort.csv`, `landmark_cohort.csv` | Common complete-case analysis inputs, one row per RID |
| `RID_source.csv`, `RID_analysis_cohort.csv` | Source and primary numeric RID lists |
| `cohort_nfl.csv`, `cohort_csf.csv` | Clinical/plasma and CSF-landmark cohorts |
| `cohort_expanded.csv` | Automatically derived expanded eligibility dataset |
| `cohort_expanded_with_phs.csv` | Expanded dataset with available PHS |
| `cohort_*_pet_by_landmark.csv` | PET available by the relevant landmark |
| `screening_counts.csv`, `summary.json` | Stage counts and event totals |
| `*_audit.csv`, `mri_measurement_linkage.csv` | Eligibility, measurement selection, history and mortality evidence |
| `run_manifest.json` | Input hashes, software versions, selection options and explicit exceptions |

所有逐人表按数字 RID 升序输出，`row_order` 从 1 开始。不得把数据表中用于标签审计的 `TotalProgression` 当作三年痴呆结局或预测变量。

The script prepares analysis inputs; it does not fit prediction models, impute predictors or standardise variables across the full cohort. Standardisation and tuning belong inside the training folds of the subsequent modelling pipeline.

## Optional modes

```text
python Enrollment_Screening_Workflow_Raw_ADNI.py --exports "./data/adni_exports" --exports "./data/additional_exports" --output "./nearest_scan_results" --mri-visits all
```

`--mri-visits all` 忽略已记录的 MRI 日期和图像优先级，选择任意访视中满足质量与时间要求的最近扫描。`--mri-visits screening-baseline` 仅允许 sc/scmri/bl。

可选 `--compare-workbook "./reference/cohort.xlsx"` 只在分析表已经写出之后执行对照，不能改变任何入组者、测量记录或变量值。只有使用此选项时才需要安装 `openpyxl`。源队列六级参考计数可用 `--check-source-counts` 核对；人数不一致时只报告差异，不补入或删除受试者凑数。

## Verification and limits

现有原始文件的默认模式实测结果：

- 六级源队列：1,998 → 940 → 689 → 284 → 228 → 222。
- 主分析：118 人，53 个总痴呆事件、34 个三年事件。
- 主分析 RID、landmark、事件日期、末次诊断日期和死亡年份与既有参考结果一致。
- 脚本在禁止任何 Excel 读取的环境下完成了全流程；增加可选工作簿对照后，40 个共同输出 CSV 的内容逐字节相同。
- 默认规则自动得到扩大队列 140 人；任意访视最近 MRI 模式得到主分析 130 人。这些队列不能按旧的人工候选名单强制修剪。

**模型输入值尚非逐值等同。** 118 人中，年龄有 44 人与既有分析输入不同，CVDHis、HPHis、DMHis、HLHis 分别有 14、25、8、16 人不同；合计 67 人至少一项不同。同一人可有多项差异。其余已核对的主分析生物标志物、MRI 体积、FAQ/RAVLT、PHS 和结局字段一致。

匹配 RID 和事件数不代表已复现相同的模型设计矩阵或性能。若将这些原始表定义用于替换原先输入，需要重新拟合并核对预测结果。不得仅据队列人数一致沿用原来的 AUC。

Full input and selection audits are retained. The supported raw coding rules and explicit record exceptions can be inspected and revised prospectively, with any resulting changes in eligibility or covariates reported.
