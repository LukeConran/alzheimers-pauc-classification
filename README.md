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

### Notes to keep in mind

- mri_dataset.py will need to be changed once our dataset is created (such as things like the dimension of the volumes and how they are taken in, if i have seperate json and image directories, etc)
- more...

Ok so we need to start building. For one, we are going to progress under the assumption that the MRI scans have all already been preprocessed, and only hold the brain portion (using something like FreeSurfer).

Next, we are going to be under the assumption that we have our dataset (until we actually create it), which will just be a bunch of .npz files (the MRI scans as zipped numpy arrays) and their associated string label ("pMCI" or "sMCI")

Once we know we have our data in the format we can work with, we are going to train using medicalnet pretrained resnets, using the different types of loss. So this will be 4 forward passes (CE, AUROC, AUPRC, and pAUC).