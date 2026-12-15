#!/bin/bash
# 5-fold CV for one loss: array task = fold. Trains with train.py, then scores the fold's test split.
# Submit from $SCRATCH/adni_proc (logs go to ./logs):
#   smoke (fold 0, 1 epoch): sbatch --array=0 --time=00:30:00 --export=ALL,LOSS=ce,EPOCHS=1,TAG=_smoke $HOME/alzheimers-pauc-classification/experiments/jobs/train_cv.slurm
#   full:                    sbatch --export=ALL,LOSS=ce $HOME/alzheimers-pauc-classification/experiments/jobs/train_cv.slurm
# Then: cd $HOME/alzheimers-pauc-classification/experiments && python -m evaluation.summarize_cv $SCRATCH/adni_proc/results/ce_seed42
#SBATCH --job-name=train_cv
#SBATCH --array=0-4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/train_%A_%a.out

set -euo pipefail
LOSS=${LOSS:-ce}; EPOCHS=${EPOCHS:-10}; SEED=${SEED:-42}; TAG=${TAG:-}

# EDIT ME: the env with torch + libauc, and the MedicalNet resnet10 weights
source $SCRATCH/envs/train/bin/activate
PRETRAIN=$HOME/alzheimers-pauc-classification/experiments/pretrain/resnet_10.pth

REPO=$HOME/alzheimers-pauc-classification
P=$SCRATCH/adni_proc
K=$SLURM_ARRAY_TASK_ID
SPLIT=$P/splits/seed$SEED/fold$K
RUN=$P/results/${LOSS}_seed${SEED}${TAG}/fold$K

cd $REPO/experiments  # train.py's imports resolve from here
# cache in the job's own local tmp: parallel folds sharing one cache dir could read each other's half-written files
python -m training.train --loss $LOSS --epochs $EPOCHS --seed $SEED \
  --train_json ${SPLIT}_train.json --train_image_dir $P/npz \
  --valid_json ${SPLIT}_val.json --valid_image_dir $P/npz \
  --checkpoint_pretrain $PRETRAIN --output_dir $RUN --cache_dir ${TMPDIR:-/tmp}/cache_$K
python -m evaluation.evaluate --test_json ${SPLIT}_test.json --image_dir $P/npz --run_dir $RUN
