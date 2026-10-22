# Alzheimer's Classification via Partial AUC

Thesis project on Alzheimer's classification optimized for partial AUC.

Builds on prior work in [alzheimers-contrastive-learning](https://github.com/LukeConran/alzheimers-contrastive-learning).

## Structure

- `experiments/losses/` — loss function implementations
- `experiments/training/` — training scripts
- `experiments/models/` — model definitions
- `experiments/evaluation/` — evaluation / pAUC metrics
- `experiments/configs/` — run configs
- `experiments/jobs/` — job scripts (e.g. cluster/slurm)
- `experiments/data/` — dataset loading code (raw/processed data itself is gitignored)
- `figures/` — key result figures for the writeup

Thesis drafts, reading notes, meeting notes, and admin are kept separately (not in this repo).

## Setup

Create a venv and install PyTorch (plus numpy, scipy, scikit-learn) as usual. Then install LibAUC **without its dependencies**:

```bash
pip install --no-deps libauc
pip install tqdm   # add scipy/scikit-learn/pandas if the import check below complains
```

LibAUC's `setup.py` pulls in heavy packages we don't use (`transformers`, `torch_geometric`, `ogb`, `medmnist`, `opencv-python`, ...), so `--no-deps` skips them. pip will print a dependency-conflict `ERROR` about those on every later install. That's expected and harmless.

Check the install:

```bash
python -c "from libauc.losses import AUCMLoss, APLoss, pAUC_CVaR_Loss, pAUC_DRO_Loss; from libauc.optimizers import PESG, SOAP, SOPAs; print('ok')"
```

On HPRC, run the installs on a **login node** (compute nodes may not have internet).

## Running

Run training as a module from `experiments/` so the `models`, `datasets` and `losses` imports resolve:

```bash
cd experiments
python -m training.train --train_json ... --train_image_dir ... --valid_json ... --valid_image_dir ... --checkpoint_pretrain ...
```

`--loss` picks the training objective (`ce`, `auroc`, `auprc`, `pauc`); each loss and its optimizer are set up in `experiments/losses/build_loss.py`. `pauc` is two-way pAUC over TPR ≥ `--min_tpr` with FPR fully open.

### Notes to keep in mind

- mri_dataset.py will need to be changed once our dataset is created (such as things like the dimension of the volumes and how they are taken in, if i have seperate json and image directories, etc)

**Data**
- Split train/valid/test **by subject, not by scan**. ADNI subjects have multiple visits, and one subject in two splits inflates validation results.
- Fix the conversion window (e.g. converts to AD within 36 months = pMCI). Drop subjects whose follow-up is too short to call them sMCI.
- All volumes must be the same shape. `MRIDataset` doesn't resize, so mismatched shapes will fail at batching.
- Check the pMCI/sMCI ratio. It affects `--sampling_rate`, `--min_tpr`, and whether CE needs `pos_weight`.

**Losses and training**
- `auroc` has **no separate head learning rate**. LibAUC's `PESG` can't take param groups, so head and backbone share `--lr` (see `losses/build_loss.py`).
- Hyperparameters probably need **tuning per loss**: `--lr`, `--sampling_rate`, and each LibAUC loss's own knobs (margin, `theta_0`, `gammas`, ...). Don't assume CE's values carry over.
- `--min_tpr` default (0.8) is a placeholder. Pick the TPR floor the thesis is actually about.
- **Resume doesn't restore LibAUC loss state.** `APLoss` and `tpAUC_CVaR_loss` keep per-sample state (`u`, `s1`, `s2`, dual variables), and `AUCMLoss` keeps `a`, `b`, `alpha`. None of it is in the checkpoint, so resuming an AUC-loss run resets it. This still needs to be added.
- Resuming also duplicates rows in `metrics.json` for epochs past the last checkpoint. Trim to `epoch <= start_epoch` on resume.
- The AUC losses use `DualSampler` (needed, or batches with no pMCI give NaN/errors); CE uses plain shuffling. That means:
  - they see different class balances, so consider running CE with the sampler too as a control;
  - an "epoch" is a different number of steps with the sampler (pMCI is oversampled), so compare training budgets by steps, not epochs.
- CE pretraining before the AUC losses (`--init_from`, which loads model weights only) isn't built yet. Include a CE → CE control with the same extra epochs so gains can't be blamed on extra training.
- CE has no class weighting. Add `pos_weight` if it collapses to predicting sMCI.
- `tpAUC_CVaR_loss` must be imported from `libauc.losses.auc` (not exported from `libauc.losses`). Its `data_length` must be the full training-set length, despite the docstring saying "positives".
- `ExponentialLR(gamma=0.99)` is hardcoded and barely decays over a short run.
- bf16 autocast needs an A100/H100-class GPU.
- Checkpoint and metrics filenames don't include the loss name. Use a separate `--output_dir` per run or they overwrite each other.

**Evaluation**
- Best model is currently chosen by val AUROC. Consider switching to `val_pauc`, but it's noisy on a small validation set (only the hardest `1 - min_tpr` fraction of pMCI counts).
- `val_pauc` (TPR ≥ `min_tpr`, FPR open) has a chance level of about `(1 - min_tpr) / 2`, **not 0.5**. Say so when reporting it.
- `libauc.metrics.pauc_roc_score` crashes with `max_fpr=1.0`, which is why `train.py` has its own `tpr_pauc_score`.
- Every model gets the same selection metric and is evaluated once on a held-out test set. Run several seeds per configuration and report mean ± CI (or bootstrap the test AUCs).

Ok so we need to start building. For one, we are going to progress under the assumption that the MRI scans have all already been preprocessed, and only hold the brain portion (using something like FreeSurfer).

Next, we are going to be under the assumption that we have our dataset (until we actually create it), which will just be a bunch of .npz files (the MRI scans as zipped numpy arrays) and their associated string label ("pMCI" or "sMCI")

Once we know we have our data in the format we can work with, we are going to train using medicalnet pretrained resnets, using the different types of loss. So this will be 4 forward passes (CE, AUROC, AUPRC, and pAUC).