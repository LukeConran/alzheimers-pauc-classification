#!/bin/bash
# Each array task preprocesses PER consecutive rows of downloaded_scans.csv (Grace caps jobs per user,
# and every array task counts as one job). Code runs from the repo clone in $HOME; data, env and logs on $SCRATCH.
# Submit from $SCRATCH/adni_mci36 (logs go to ./logs/preprocess):
#   mkdir -p logs/preprocess && sbatch $HOME/alzheimers-pauc-classification/experiments/jobs/preprocess_mri.slurm
# Finished subjects are skipped, so resubmitting only redoes failures. Failed rows: grep FAILED logs/*.out
#SBATCH --job-name=prep_mri
#SBATCH --array=0-78%40
#SBATCH --time=01:00:00                # ~2 min/subject x 10, with headroom
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G                 # 8G: SynthStrip got OOM-killed on larger scans
#SBATCH --output=logs/preprocess/prep_%A_%a.out

set -uo pipefail  # no -e: one bad scan must not stop the rest of this task's rows
source $SCRATCH/envs/prep/bin/activate
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$SLURM_CPUS_PER_TASK
D=$SCRATCH/adni_download
REPO=$HOME/alzheimers-pauc-classification
PER=10                                           # 79 tasks x 10 = 790 >= 788 rows
N=$(( $(wc -l < $D/downloaded_scans.csv) - 1 ))  # data rows (minus header)

for i in $(seq $(( SLURM_ARRAY_TASK_ID * PER )) $(( SLURM_ARRAY_TASK_ID * PER + PER - 1 ))); do
  [ $i -lt $N ] || break
  python $REPO/experiments/preprocessing/preprocess_mri.py --index $i --csv $D/downloaded_scans.csv --root $D \
    --out $SCRATCH/adni_mci36/mri_128cube_1p5mm --template $SCRATCH/preprocess_tools/mni_brain.nii.gz --sif $SCRATCH/preprocess_tools/synthstrip.sif \
    || echo "FAILED index $i"
done
