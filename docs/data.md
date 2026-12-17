# Data: cohort, exclusions and preprocessing

Last updated 2026-12-16. Training runs and results are in [experiments.md](experiments.md).

## Label definition (standard 36-month window)

- **pMCI**: MCI at first visit, dementia diagnosed by month 36 (any follow-up length).
- **sMCI**: MCI at first visit, no dementia by month 36, and seen at month ≥ 35 (35 rather than 36 allows for visits that run slightly early).

Source: ADNIMERGE2 `DXSUM` table. Script: `experiments/preprocessing/make_labels.py`.

## Final cohort

**788 subjects: 233 pMCI (30%) / 555 sMCI**, one baseline T1 each.

| Step | Subjects | pMCI / sMCI |
| --- | --- | --- |
| MCI at first visit | 1,543 | — |
| Clear 36-month label | 846 | 265 / 581 |
| ADNI4 excluded | 828 | 250 / 578 |
| Baseline T1 within 90 days | **788** | **233 / 555** |

| Phase | n | pMCI | sMCI | pMCI rate |
| --- | --- | --- | --- | --- |
| ADNI1 | 281 | 132 | 149 | 47% |
| ADNI2 | 257 | 71 | 186 | 28% |
| ADNI3 | 148 | 22 | 126 | 15% |
| ADNIGO | 102 | 8 | 94 | 8% |

| Field strength | n | pMCI |
| --- | --- | --- |
| 1.5T | 244 | 112 (46%) |
| 3T (3.0T + 2.9T; 2.9 is how some Siemens 3T scanners report) | 544 | 121 (22%) |

## Exclusions, in pipeline order

**1. Diagnosis records** (`make_labels.py`)

- Visits with no diagnosis or `TEAM_NODX` (46 + 63 rows): no usable diagnosis.
- Visits with no `EXAMDATE`: months since baseline can't be computed.

**2. Building the cohort** (1,543 → 828)

- Not MCI at first visit (CN or dementia): the task is MCI conversion.
- No dementia by month 36 and last visit before month 35 (697): can't be called stable or converter; they left or haven't been followed long enough.
- ADNI4 (18): the phase began ~2023, so almost nobody can have 36 stable months yet; only fast converters qualify (83% pMCI). Biased.

**3. Scan selection** (`select_scans.py`)

- Non-structural series (B1 calibration, field maps, scouts, localizers): not T1 anatomical scans; the IDA "T1-weighted" filter pulled them in.
- Processed versions (name contains `;`, or Type ≠ Original): every subject gets the same preprocessing, starting from raw scans.
- Reformatted copies (`_MPR_Cor`, `_MPR_Tra`): duplicates of another scan.
- No T1 within 90 days of baseline (40: 13 no T1 at all, 27 only far away, mostly years): the scan must show the brain at the time of the baseline diagnosis.

## Kept, but de-prioritized or flagged

- **Repeat and `_ND` scans**: used only if no primary scan exists (`_ND` = no distortion correction).
- **`late_conv`** (148 in the final cohort): sMCI who convert after month 36; counted as sMCI (standard definition). Sensitivity check: re-score without them.
- **`reverted`** (65): back to CN within 36 months, or dementia → non-dementia after conversion. Flagged only; dropping is **not decided**. Reason to drop: the label is probably wrong (misdiagnosis or temporary impairment).

Both flags are carried into the fold JSONs and test predictions.

## Scanner / phase confound

pMCI rate differs strongly by phase (8–47%) and field strength (1.5T 46% vs 3T 22%), so a model can score above chance by recognizing the scanner. Folds are stratified on label × phase, and results are reported within each phase. The first training runs confirm this matters: see [experiments.md](experiments.md#findings).

## Preprocessing (per subject)

`experiments/preprocessing/preprocess_mri.py`, run on HPRC Grace by `experiments/jobs/preprocess_mri.slurm`:

1. DICOM → NIfTI (`dcm2niix`; largest output volume kept; handles Philips multi-frame DICOM)
2. N4 bias-field correction (ANTs)
3. Skull strip (SynthStrip, Singularity container)
4. **Affine-only** registration to MNI152NLin2009cAsym brain template at 1.5 mm (non-linear would remove atrophy signal)
5. Crop/pad to **128³** around the template brain centre → `<PTID>.npz`, key `image_mr`, float32

Intensity normalization is not stored: `MRIDataset` z-scores brain (nonzero) voxels at load time.

QC: `qc_slices.py` (all 788; brain-volume range −5% to +9% of median, no failed strips) and `compare_before_after.py` (outliers checked by eye). All 788 passed.

## HPRC layout

| What | Where |
| --- | --- |
| Code | `$HOME/alzheimers-pauc-classification` (git clone) |
| IDA download (zips, metadata) + `selected_scans.csv`, `downloaded_scans.csv` | `$SCRATCH/adni_download/` (unzipped `ADNI/` DICOM folder deleted after preprocessing to save file quota; re-create with `unzip -q 'mci36_baseline_T1*.zip'` there) |
| Preprocessed volumes | `$SCRATCH/adni_mci36/mri_128cube_1p5mm/` |
| Folds | `$SCRATCH/adni_mci36/splits/seed42/` |
| Results | `$SCRATCH/adni_mci36/results/<run>/fold<k>/` |
| Logs | `$SCRATCH/adni_mci36/logs/preprocess/` (`1_8GB_28_oom_failures`, `2_16GB_retry`, `3_16GB_remaining`), `logs/train/` (`2026-12-15_smoke_1ep_fold0`, `2026-12-16_ce_then_auc_10ep`, new jobs at top level) |
| QC images | `$SCRATCH/adni_mci36/qc/slices/`, `qc/before_after/` |
| Envs | `$SCRATCH/envs/prep` (preprocessing), `$SCRATCH/envs/train` (training) |
| SynthStrip, template | `$SCRATCH/preprocess_tools/synthstrip.sif`, `$SCRATCH/preprocess_tools/mni_brain.nii.gz` |

The `prep`/`train` venv names are kept: a venv breaks if moved. Scratch quota is 250k files; the raw DICOMs (~140k files) were the bulk of it.

## Problems hit during preprocessing (and fixes)

- **IDA search export lacked image ID and date** → re-exported with Image ID and Study Date columns shown.
- **`wget` of IDA download links returned "forbidden"** (links need a logged-in browser) → downloaded on laptop, `scp` to Grace.
- **Philips scans flagged as truncated** (1 file per scan) → they are multi-frame DICOMs; `check_download.py` now judges by size, not file count.
- **`QOSMaxSubmitJobPerUserLimit`** with 788 array tasks → each task now processes 10 subjects (79 tasks).
- **SynthStrip killed (SIGKILL, out of memory) on 28 scans at 8 GB** → `--mem=16G`.
- Speed: ~2 min/subject on 4 CPUs; full run ~100 SUs.
