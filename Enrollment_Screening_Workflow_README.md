# ADNI 入组筛选脚本使用说明

`Enrollment_Screening_Workflow.py` 的英文名称意为“入组筛选流程”。脚本含中英双语说明，用于从 ADNI 原始导出表重建源队列、分析队列与随访结局，并输出 RID 及固定行顺序。

## 安装与运行

需要 Python 3.10 或以上版本。

```powershell
python -m pip install pandas numpy openpyxl
```

在脚本所在文件夹运行以下命令，将通用示例路径替换为实际输入位置。输入文件均只读；输出目录必须为新目录或空目录。

```powershell
python .\Enrollment_Screening_Workflow.py `
  --exports ".\data\adni_exports" `
  --exports ".\data\additional_exports" `
  --workbook ".\data\cohort_linkage.xlsx" `
  --output ".\screening_results" `
  --verify-counts
```

`--exports` 可重复指定多个原始表目录；若所有必需表位于同一目录，只需保留一个。内容相同的重复表自动去重。若同一表出现内容不同的多个发布版本，脚本会停止，要求通过 `--table-map` 显式指定版本，避免混用。

如需同时筛选扩大队列及 PET 时间敏感性队列，增加以下参数：

```powershell
  --expanded-histories ".\data\expanded_histories.csv"
```

可将这行放在 `--output` 之前，上一行末尾保留 PowerShell 续行符。额外病史表需要 `RID,CVDHis,HPHis,DMHis,HLHis,Alcohol,Smoking` 列，病史编码为 `YES/NO`。扩大候选名单来自工作簿“扩大队列”页，脚本会重新核验这些候选人的原始记录；这一部分不代表对 ADNI 全体人员进行了新的穷尽式扩大筛选。

## 工作簿的用途

脚本先从全体原始 REGISTRY 记录开始计算筛选名单，随后核对重建的 222 人 RID 集合与工作簿是否完全一致，**不通过“RID 是否在工作簿中”决定源队列入选**。

工作簿保存选定的 MRI/测量值及日期、两例 PET 个体例外、整理后的临床病史和死亡年记录。脚本用原始表确认测量链接，并直接读取工作簿中的人口学与病史编码。工作簿是运行所需输入；仅有原始 CSV，无法确定这些人工记录的测量链接与病史编码。

## 已核对的结果

已用 ADNI 原始表、链接工作簿及补充病史表完整运行。

| 步骤 | 人数 |
| --- | ---: |
| 有 ADNI-GO 或 ADNI2 记录 | 1,998 |
| 首次基线为 GO/ADNI2 新入组 | 940 |
| 临床、认知与 MRI 初筛 | 689 |
| PET 筛选，包含两例已核实的个体例外 | 284 |
| 体液与遗传资料要求 | 228 |
| 有有效日期的诊断随访，源队列 | 222 |
| 入组时为 MCI | 146 |
| 日期可确认的临床与血浆随访 | 145 |
| 主分析 MRI 及随访要求 | 119 |
| 主分析完整预测变量 | 118 |
| 扩大队列 | 139 |
| 扩大队列中预测起点前已有阳性 PET | 62 |

118 人主分析队列有 53 个痴呆事件，三年内 34 个；62 人 PET 时间敏感性队列三年内有 17 个事件。源队列 222 个 RID 与工作簿完全一致。跨主分析、血浆、CSF、MRI 补充队列的共享参与者，其首次痴呆日期、末次诊断日期、病因、死亡年及原二分类标签无不一致。

另完成了 6 项检查，覆盖 180 天边界、最近 PET 阴性记录、预测起点后的认知量表排除、同访视日期回填与冲突、提前删失标签，以及真实 RID 行顺序。

## 主要输出

所有参与者文件按**数值 RID 升序**排列，`row_order` 从 1 开始。分析文件同时保留与既有建模代码兼容的 `ID` 列。

| 文件 | 内容 |
| --- | --- |
| `RID_source.csv` | 222 人源队列 RID 与行顺序 |
| `RID_landmark_cohort.csv` | 118 人主分析 RID 与行顺序 |
| `RID_expanded.csv` | 可选 139 人扩大队列 RID 与行顺序 |
| `RID_expanded_pet_by_landmark.csv` | 可选 62 人 PET 时间敏感性队列 RID |
| `screening_counts.csv` | 从原始表实际计算的各阶段人数及排除数 |
| `source_screening_audit.csv` | 1,998 人逐人筛选、首个排除阶段及临床/PET 测量信息 |
| `clinical_mri_exclusions.csv` | MMSE、CDR、MRI 单项及顺序排除人数 |
| `biofluid_genetic_exclusions.csv` | NfL、p-tau181、CSF、PHS、APOE 单项及顺序排除人数 |
| `primary_screening_audit.csv` | 222 人进入主分析的逐人判定及缺失预测变量 |
| `pet_exceptions_verified.csv` | 两例 PET 例外及原始记录验证 |
| `diagnostic_visit_audit.csv` / `restored_followup.csv` | 诊断记录及缺失日期回填来源 |
| `baseline_diagnosis_linkage.csv` | 入组诊断按阶段和名义 bl 访视核对，保留日期差异 |
| `mri_replacement_linkage.csv` | 选定 MRI、原始记录号、质控及体积 |
| `source_linkage_verified.csv` | 源队列测量、首次痴呆、病因、末次诊断及死亡年 |
| `cohort_nfl.csv` / `cohort_csf.csv` / `cohort_linked.csv` | 血浆、CSF、MRI 补充分析准备数据 |
| `landmark_cohort.csv` | 118 人主分析完整准备数据 |
| `cohort_expanded.csv` / `cohort_expanded_pet_by_landmark.csv` | 可选扩大队列及 PET 时间敏感性准备数据 |
| `cross_cohort_endpoint_checks.csv` | 共享参与者的结局一致性检查 |
| `reference_count_checks.csv` / `summary.json` | 实际结果与参考人数核对 |
| `run_manifest.json` | 输入路径、文件 SHA-256、软件版本、参数及运行状态 |

`--verify-counts` 仅检查最终计算结果与脚本中参考人数是否一致，不参与筛选。换用新的 ADNI 发布版本后人数可能变化，脚本会如实报告差异。

## 日期与标签规则

- 源队列时间窗为相对于首次基线的 **±180 天，含边界**。185 天阳性 PET 和“基线阴性、24 月阳性”仅作为两例已记录的 PET 例外，不放宽其他检查或其他参与者。
- 源筛选 PET 与现有筛选代码一致，保留 `qc_flag=-1,1,2`；`-1` 表示无视觉质控。另输出仅保留已视觉质控 PET 的时间敏感性子集，避免把原筛选规则误写成全部 PET 均通过视觉质控。
- 初筛 MRI 只要求有窗内扫描记录；分析用 MRI 另要求 UCSFFSX51 质控 `Pass`、完整正体积、图像编号、时间及选访视规则。两步不混为一谈。
- 主分析预测起点为首次基线、NfL 采样、p-tau181 采样、合格 MRI 日期中的最晚日期。FAQ/RAVLT 取该起点当天或之前 180 天内最近有效整数得分。CDR-SB 使用经核实的原链接记录，不额外施加 FAQ/RAVLT 的时间窗。
- 首次痴呆为首次有确认日期的 `DXSUM.DIAGNOSIS=3`，不附加 CDR 阈值。预测起点当天或以前已发生痴呆者不进入风险集。无事件者删失于末次有效诊断；转归为正常认知不终止随访。
- DXSUM 缺失日期只在同 RID、PHASE、VISCODE、VISCODE2 的 REGISTRY 与 CDR 日期唯一且一致时回填；本次恢复 5 条，仍有 2 条未确认。未确认的有效诊断记录保守阻止进入生存队列。
- `cause` 保留首次痴呆记录的 `DXDDUE` 原始编码。AD 专病分析辅助字段 `event_ad_only` 将 `cause=2` 的非 AD 痴呆在原诊断日删失，保留参与者和日期。
- `label` / `TotalProgression_reconstructed` 是原来的名义 6–36 月访视 DXSUM 与 CDR 联合标签，**不是三年生存结局**。`event_by_3y` 单独构造；三年前无事件但已删失者留空，不能记作阴性。
- `death_year` 仅提取工作簿所存 ADNI 死亡年的年份，不把 1 月 1 日占位值当作真实死亡日期；不在此脚本中插补死亡日期。
- Aβ42/Aβ40 使用 UPENNMSMSABETA2 的 **CSF** 记录，输出明确的 `CSFAbeta42/CSFAbeta40` 字段；历史 `PlasmaAβ*` 列仅为兼容保留。主模型不用 CSF，源筛选仍保留原研究的 CSF 要求；扩大候选部分放宽 CSF/PHS 要求。
- 本脚本不填补预测变量，不做全队列标准化、不重新拟合模型；训练折内标准化和交叉验证留给建模脚本。

参与者级数据保存在本地供已获授权的研究使用；公开 RID/行顺序文件前，请依据实际适用的 ADNI 数据使用条款决定共享方式。
