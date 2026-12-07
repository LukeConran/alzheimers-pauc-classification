#!/bin/bash
# One array task per subject. Code runs from the repo clone in $HOME; data, env and logs live on $SCRATCH.
# Submit from $SCRATCH/adni_proc (logs go to ./logs):
#   mkdir -p logs && sbatch --array=0-2 $HOME/alzheimers-pauc-classification/experiments/jobs/preprocess_mri.slurm   # test 3 first
#   sbatch $HOME/alzheimers-pauc-classification/experiments/jobs/preprocess_mri.slurm                                # then all 788
#SBATCH --job-name=prep_mri
#SBATCH --array=0-787%100
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/prep_%A_%a.out

set -euo pipefail
source $SCRATCH/envs/prep/bin/activate
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$SLURM_CPUS_PER_TASK
D=$SCRATCH/adni_raw
REPO=$HOME/alzheimers-pauc-classification

python $REPO/experiments/preprocessing/preprocess_mri.py --csv $D/downloaded_scans.csv --root $D --out $SCRATCH/adni_proc/npz \
  --template $SCRATCH/templates/mni_brain.nii.gz --sif $SCRATCH/synthstrip.sif
