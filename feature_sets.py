DEMO = ['Age','Gender','Education','APOE4','CVDHis','HPHis','DMHis','HLHis',
        'Alcohol','Smoking','Race','Marriage']
COG = ['MMSE','CDRSB','CDGLOBAL']
PLASMA = ['PlasmaNFL','PlasmaPTAU181','NFLratioPTAU181']
CSF = ['CSFAbeta42','CSFAbeta40','CSFAbeta42ratio40']
PHS = ['PHS']
MRI = ['Hippocampus_icv','Entorhinal_icv','Fusiform_icv','IntracranialVolume',
       'GrayMatterVolume','VentricularVolume']
RAW_CSF = {'PlasmaAβ42':'CSFAbeta42','PlasmaAβ40':'CSFAbeta40','Plasma42ratio40':'CSFAbeta42ratio40'}
BASE = DEMO + COG
NESTED = {
    'Cdem': BASE, 'Cdem-P': BASE + PLASMA, 'Cdem-PC': BASE + PLASMA + CSF,
    'M3': DEMO + PLASMA,
    'M5': DEMO + MRI + PLASMA,
    'M5G': DEMO + MRI + PLASMA + PHS,
    'M6': BASE + MRI + PLASMA + PHS,
}
for key in ['M3','M5','M5G','M6']:
    NESTED[key+'-CSF'] = NESTED[key] + CSF

PRIMARY_PAIRS = [('Cdem-P','Cdem'),('Cdem-PC','Cdem-P'),('Cdem-PC','Cdem')]
MRI_PAIRS = [
    ('M3-CSF','M3'),('M5-CSF','M5'),('M5G-CSF','M5G'),('M6-CSF','M6'),
    ('M5','M3'),('M5G','M5'),('M6','M5G'),('M6-CSF','M5G-CSF'),
    ('M6','Cdem'),('M6-CSF','Cdem'),('P6','M6'),
]
