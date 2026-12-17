# Alzheimer's Classification via Partial AUC

Thesis project: predict which people with mild cognitive impairment (MCI) convert to Alzheimer's dementia within 36 months (pMCI vs sMCI) from a baseline T1 MRI, comparing cross-entropy with LibAUC losses (AUROC, AUPRC, pAUC).

Builds on [alzheimers-contrastive-learning](https://github.com/LukeConran/alzheimers-contrastive-learning).

## Cohort

ADNI, 788 subjects (233 pMCI / 555 sMCI), one baseline T1 each. Exclusions, preprocessing and the phase confound: [docs/data.md](docs/data.md).

## Pipeline

Scripts in `experiments/preprocessing/`, run in order:

1. `make_labels.py`: pMCI/sMCI labels from ADNIMERGE2 DXSUM
2. `select_scans.py`: one baseline T1 per subject from IDA search exports
3. `check_download.py`: confirm every selected scan was downloaded
4. `preprocess_mri.py`: DICOM → N4 → SynthStrip → affine MNI → 128³ `.npz` (run with `jobs/preprocess_mri.slurm`)
5. `qc_slices.py`, `compare_before_after.py`: visual QC
6. `make_folds.py`: stratified 5-fold CV splits (label × phase)

Then `jobs/train_cv.slurm` trains one fold per array task (`training/train.py`) and scores its test split (`evaluation/evaluate.py`); `evaluation/summarize_cv.py` combines the folds.

## Setup

Install PyTorch + torchvision (pinned versions that work: torch 2.1.2, torchvision 0.16.2, numpy<2), scipy, scikit-learn and pandas, then LibAUC 2.0.1 **without its dependencies** (they are heavy and unused):

```bash
pip install --no-deps libauc && pip install tqdm
```

On HPRC, install on a login node (compute nodes have no internet).

## Running

```bash
cd $SCRATCH/adni_mci36
sbatch --export=ALL,LOSS=ce $HOME/alzheimers-pauc-classification/experiments/jobs/train_cv.slurm   # LOSS: ce | auroc | auprc | pauc
cd $HOME/alzheimers-pauc-classification/experiments && python -m evaluation.summarize_cv $SCRATCH/adni_mci36/results/ce_seed42
```

Runs, settings, results and caveats: [docs/experiments.md](docs/experiments.md). Copy run outputs to `experiments/results/` (gitignored).
