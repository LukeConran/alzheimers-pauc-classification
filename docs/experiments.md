# Experiments: training runs and results

Last updated 2026-12-16. Cohort and preprocessing are in [data.md](data.md).

Local copies of run outputs go in `experiments/results/<run>/` (gitignored; mirrors `$SCRATCH/adni_mci36/results/`), job logs in `experiments/results/logs/` (same layout as `$SCRATCH/adni_mci36/logs/`: `train/2026-12-15_smoke_1ep_fold0/`, `train/2026-12-16_ce_then_auc_10ep/`, new jobs in `train/`).

## Training environment (HPRC Grace)

Venv `$SCRATCH/envs/train` (Python 3.11 from Anaconda 2024.02):

| Package | Version | Note |
| --- | --- | --- |
| torch | 2.1.2 (+cu121) | pinned to the version the code was developed on |
| torchvision | 0.16.2 | required by `libauc.sampler` |
| libauc | 2.0.1 | installed with `--no-deps` (its declared deps are heavy and unused; pip's "requires … not installed" warning is expected) |
| numpy | < 2 | torch 2.1 breaks with numpy 2 |
| scipy, scikit-learn, pandas, tqdm | latest | |

Pretrained weights: MedicalNet ResNet-10, `experiments/pretrain/resnet_10.pth` in the Grace clone (gitignored). 72/74 tensors load; `fc.weight`/`fc.bias` are new.

## Common settings (all runs so far)

| Setting | Value |
| --- | --- |
| Data | 788 subjects, 128³ at 1.5 mm, z-scored brain voxels |
| CV | 5 folds, split seed 42, stratified on label × phase; per fold ~535 train / 95 val / ~158 test |
| Model | MedicalNet ResNet-10, single-logit head (`fc`) |
| Batch size | 8 |
| LR | backbone 1e-4, head 1e-3 (`--head_lr_mult 10`); ExponentialLR γ = 0.99 |
| Weight decay | 1e-3 |
| Epochs | 10 |
| Precision | bf16 autocast (A100) |
| Model selection | best **val AUROC** epoch |
| Test metrics | AUROC; pAUC with TPR ≥ 0.8, FPR open (`tpr_pauc_score`; **chance ≈ 0.10**) |
| Seed | 42 (training and splits) |
| Job | `experiments/jobs/train_cv.slurm`: 1 × A100, 8 CPUs, 40 GB; array task = fold; trains, then `evaluation/evaluate.py` on the test fold |

Loss / optimizer per objective (`experiments/losses/build_loss.py`):

| `--loss` | Loss | Optimizer | Sampler |
| --- | --- | --- | --- |
| `ce` | BCEWithLogits | AdamW (2 LR groups) | shuffle (66 batches/epoch) |
| `auroc` | AUCMLoss | PESG, adam mode (**one LR group**, head = backbone LR) | DualSampler, 50% pMCI (94 batches/epoch) |
| `auprc` | APLoss | SOAP, adam mode | DualSampler, 50% pMCI |
| `pauc` | tpAUC_CVaR_loss (θ₀ = 0.2, θ₁ = 1.0) | AdamW | DualSampler, 50% pMCI |

## Smoke tests (2026-12-15)

Fold 0, 1 epoch, each loss: `sbatch --array=0 --time=00:30:00 --export=ALL,LOSS=<loss>,EPOCHS=1,TAG=_smoke train_cv.slurm` → `results/<loss>_seed42_smoke/fold0`.

| Attempt | Jobs | Outcome |
| --- | --- | --- |
| 1 | 20963094–097 | failed at import: `ModuleNotFoundError: torchvision` (needed by `libauc.sampler`) → installed torchvision 0.16.2 |
| 2 | 20963333–336 | failed after model load (cause to confirm from logs) |
| 3 | 20963360–363 | **all 4 passed** |

What was needed to get there: the `train` venv (above), MedicalNet weights on Grace, and torchvision.

Passing results (1 epoch, fold 0 only, not for comparison):

| Loss | Epoch time | Batches | Val AUC | Test AUC | Test pAUC |
| --- | --- | --- | --- | --- | --- |
| ce | 32 s | 66 | 0.635 | 0.748 | 0.377 |
| auroc | 32 s | 94 | 0.623 | 0.733 | 0.332 |
| auprc | 37 s | 94 | 0.636 | 0.744 | 0.376 |
| pauc | 37 s | 94 | 0.651 | 0.753 | 0.401 |

Notes: accuracy and val BCE are meaningless for the AUC losses (scores aren't calibrated); APLoss's training loss is a surrogate whose sign means nothing. After the smoke tests: job time limit lowered 3 h → 45 min; `kaiming_normal` → `kaiming_normal_` in `resnet.py` (warning only).

## Full runs (2026-12-16)

Two-stage design: CE first, then each AUC loss starts from that fold's best CE model (`--init_from`, weights only; optimizer and loss state fresh). CE → CE is the control for the extra training.

| Run (`results/…`) | Job | Stage 1 | Stage 2 |
| --- | --- | --- | --- |
| `ce_seed42` | 20973248 | MedicalNet → CE, 10 ep | — |
| `auroc_seed42_from_ce` | 20973250 | `ce_seed42` best, per fold | AUROC, 10 ep |
| `auprc_seed42_from_ce` | 20973251 | ″ | AUPRC, 10 ep |
| `pauc_seed42_from_ce` | 20973253 | ″ | pAUC, 10 ep |
| `ce_seed42_from_ce` (control) | 20973255 | ″ | CE, 10 more ep |

Job-to-run mapping confirmed from the logs (`logs/train/2026-12-16_ce_then_auc_10ep/`). Stage-2 jobs were submitted with `--dependency=afterok:<CE job>`; each fold's log shows `Initialized model weights from …/ce_seed42/fold<k>/…`. Epoch time once the cache is warm: 5–9 s (the smoke tests' 32–37 s included filling the cache).

### Results (test set, mean ± sd over 5 folds)

| Run | AUC | pAUC (TPR ≥ 0.8) | Per-fold AUC |
| --- | --- | --- | --- |
| CE | 0.677 ± 0.051 | 0.259 ± 0.116 | 0.755 0.672 0.675 0.668 0.613 |
| CE → CE (control) | 0.680 ± 0.049 | 0.255 ± 0.114 | 0.758 0.677 0.676 0.669 0.621 |
| CE → AUROC | 0.678 ± 0.050 | 0.258 ± 0.112 | 0.755 0.665 0.685 0.668 0.615 |
| CE → AUPRC | 0.678 ± 0.049 | 0.240 ± 0.112 | 0.753 0.668 0.670 0.681 0.616 |
| CE → pAUC | 0.676 ± 0.044 | 0.256 ± 0.104 | 0.749 0.662 0.683 0.651 0.634 |

Within-phase AUC for CE (pooled test predictions): ADNI1 0.589, ADNI2 0.558, ADNI3 0.662, ADNIGO 0.579 (8 pMCI); without late converters 0.702.

The subgroup tables printed on 2026-12-16 pooled **raw** scores across folds, which is invalid for the AUC-loss runs (e.g. CE → pAUC pooled 0.584 vs 0.676 per fold). `summarize_cv.py` now rank-normalizes scores within each fold before pooling; **re-run the summaries** before using any subgroup number for the AUC-loss runs.

### Non-imaging baselines (same 5 folds, out-of-fold)

| Predictor | AUC |
| --- | --- |
| ADNI phase only (training-fold pMCI rate of the subject's phase) | **0.692 ± 0.003** |
| Field strength only | 0.630 ± 0.023 |
| Age only | 0.568 (pMCI 73.8 vs sMCI 72.2 years) |

### Learning curves (from the logs)

| Run | Train loss (ep 1 → 10) | Val AUC over epochs | Best epoch, folds 0–4 |
| --- | --- | --- | --- |
| CE | 0.60 → 0.57 | nearly flat (±0.02) | 3, 10, 7, 7, 1 |
| CE → CE | 0.58 → 0.56 | flat | 4, 9, 9, 6, 1 |
| CE → AUROC | flat (AUCM loss 0.02 → 0.07) | flat | 8, 8, 6, 10, 1 |
| CE → AUPRC | ≈ 0 (surrogate) | flat / slightly down | 4, 7, 1, 8, 1 |
| CE → pAUC | flat | **erratic** (e.g. fold 3: 0.69 → 0.34 → 0.66) | 1, 8, 1, 1, 1 |

Reference: a constant prediction of the training pMCI rate (29%) has BCE ≈ 0.60.

## CE learning-rate sweep (2026-12-17)

Fold 0 only, CE, 50 epochs, everything else as in Common settings (head LR = 10 × backbone). `sbatch --array=0 --export=ALL,LOSS=ce,EPOCHS=50,EXTRA=--lr=<LR>,TAG=_e50_lr<LR>` → `results/ce_seed42_e50_lr<LR>/fold0`. Jobs 20983555 (1e-4), 20983558 (3e-4), 20983560 (1e-3).

| Backbone LR | Train loss ep 5 → 50 | Val AUC ep 5 → 50 | Behaviour | Test AUC | Test pAUC |
| --- | --- | --- | --- | --- | --- |
| 1e-4 | 0.58 → 0.50 | 0.66 → 0.70 | slow, still rising | 0.716 | 0.318 |
| **3e-4** | 0.58 → 0.42 | 0.67 → 0.76 | steady, still rising at 50 | **0.746** | 0.325 |
| 1e-3 | 0.58 → 0.30 | 0.66 → 0.78, erratic | unstable (val acc 0.34–0.42 at ep 30/45, val loss up to 2.4) | 0.708 | 0.275 |

Takeaways: with enough steps CE does learn (train loss well below the 0.60 constant-prediction level); 3e-4 is the usable rate, 1e-3 is unstable. Fold 0's test AUC did not improve over the 10-epoch run (0.755), but fold 0 tested high from epoch 1 and a 95-subject val set is noisy, so this needs all 5 folds. Next: 5-fold CE at 3e-4 × 100 epochs (`TAG=_e100_lr3e-4`), compared with the phase-only baseline and within-phase AUC.

## CE 5-fold, LR 3e-4 × 100 epochs (2026-12-17)

`sbatch --export=ALL,LOSS=ce,EPOCHS=100,EXTRA=--lr=3e-4,TAG=_e100_lr3e-4` → `results/ce_seed42_e100_lr3e-4`. Subgroups use rank-normalized pooling.

| CE run | Test AUC | Test pAUC | ADNI1 | ADNI2 | ADNI3 | ADNIGO (8 pMCI) |
| --- | --- | --- | --- | --- | --- | --- |
| 10 ep, LR 1e-4 | 0.677 ± 0.051 | 0.259 ± 0.116 | 0.589 | 0.558 | 0.662 | 0.579 |
| 100 ep, LR 3e-4 | 0.674 ± 0.043 | 0.210 ± 0.083 | 0.654 | 0.524 | 0.668 | 0.531 |
| phase-only baseline | 0.692 ± 0.003 | | | | | |

Per-fold AUC: 0.734 0.648 0.694 0.671 0.622. Without late converters 0.698.

Takeaway: fitting the training set better (train loss 0.42) did not generalize; within-phase AUC shifts are within noise. The images add little beyond phase/scanner so far, so a loss comparison on this model would be uninformative. Next: measure the anatomical signal ceiling (FreeSurfer hippocampal volume / ICV baseline, within phase), then augmentation, a 3T-only experiment, and a hippocampus-focused crop.

## CE 5-fold with augmentation, LR 3e-4 × 100 epochs (2026-12-18)

`EXTRA="--lr=3e-4 --augment" sbatch --export=ALL,LOSS=ce,EPOCHS=100,TAG=_e100_lr3e-4_aug` → `results/ce_seed42_e100_lr3e-4_aug`.

Augmentation (`datasets/mri_dataset.py: augment`, train split only): random left-right flip (axis 0; confirmed as the most symmetric axis on real data, flip correlation 0.91 vs 0.78), shift of up to ±3 voxels (4.5 mm) per axis by zero-pad + crop (not `torch.roll`: brain reaches the window edge in some subjects, up to ~4,700 voxels within 3 voxels of the edge), and intensity scale/offset (σ = 0.1) on brain voxels.

| CE, LR 3e-4, 100 ep | Test AUC | Test pAUC | ADNI1 | ADNI2 | ADNI3 | ADNIGO (8 pMCI) |
| --- | --- | --- | --- | --- | --- | --- |
| no augmentation | 0.674 ± 0.043 | 0.210 ± 0.083 | 0.654 | 0.524 | 0.668 | 0.531 |
| **augmentation** | **0.688 ± 0.036** | **0.265 ± 0.087** | 0.640 | 0.531 | 0.717 | 0.682 |
| phase-only baseline | 0.692 ± 0.003 | | | | | |

Per-fold AUC with augmentation: 0.721 0.702 0.698 0.691 0.627 (better than no-aug in 4/5 folds). Without late converters 0.722.

Takeaway: augmentation helps modestly and consistently (+0.014 AUC, +0.055 pAUC, smaller fold sd); keep it on. Still level with the phase-only baseline. ADNI2 is near chance (~0.53) in every run so far while ADNI3 reaches 0.72: worth investigating. Next: ResNet-18 with augmentation (`MODEL=resnet18`), then AD/CN → MCI transfer (Wen et al. 2020) if signal is still weak.

## Findings

1. **The 10-epoch CE runs underfit** (fixed by the LR sweep: 3e-4 × 50 epochs reaches train loss 0.42). Train loss only goes 0.60 → 0.57, barely below the constant-prediction loss, and val AUC is flat: 10 epochs × 66 steps at LR 1e-4 hardly adapt the network.
2. **No loss beats CE**, because stage 2 had little to build on and barely moved: differences ≤ 0.004 AUC vs fold sd ~0.05, and per-fold AUCs track the CE fold. For pAUC the best epoch is epoch 1 in 4/5 folds, so the selected "pAUC model" is essentially the CE model; its val AUC is erratic, suggesting the head LR (1e-3) is too high for that loss.
3. **The CNN does not beat the phase-only baseline** (0.677 vs 0.692). Within-phase AUC is 0.56–0.66, so most of the overall AUC reflects phase/scanner, not conversion. Report phase-only as the baseline and within-phase AUC as the measure of imaging signal.
4. pAUC varies hugely by fold (0.10–0.42) because it rests on the ~9 lowest-scored pMCI per test fold.

## Next steps

1. ~~CE LR / epoch sweep on fold 0~~ done (see above): 3e-4 chosen.
2. ~~Full 5-fold CE at 3e-4 × 100 epochs~~ done: no gain (see above); stage 2 on hold until imaging signal improves.
2a. FreeSurfer hippocampal-volume baseline (within phase) to gauge the achievable signal.
2b. ~~Augmentation~~ done (+0.014 AUC, keep on). ResNet-18 + aug next; then AD/CN → MCI transfer learning (field-standard, Wen et al. 2020); 3T-only experiment. Hippocampus crop deferred to stay comparable with whole-brain studies.
3. Re-run summaries with the rank-normalized pooling (needs `results/` copied over).
4. Add the non-imaging baselines as a script (`evaluation/baselines.py`).
5. Improve within-phase signal: intensity harmonization across scanners, augmentation, possibly a hippocampal crop.
6. Ablation: AUC losses trained directly from MedicalNet (no CE stage).
7. More seeds once a configuration is worth comparing.

## Training / evaluation caveats

**Losses and training**

- `auroc` has no separate head LR: LibAUC's `PESG` can't take param groups.
- Hyperparameters probably need tuning per loss (`--lr`, `--sampling_rate`, margin, `theta_0`, …); CE's values may not carry over.
- `--min_tpr` 0.8 is a placeholder; pick the TPR floor the thesis is about.
- **Resume doesn't restore LibAUC loss state** (`APLoss`/`tpAUC_CVaR_loss` per-sample state, `AUCMLoss` `a`, `b`, `alpha`), so resuming an AUC-loss run resets it. `--init_from` (stage 2) starts that state fresh on purpose.
- Resuming duplicates `metrics.json` rows past the last checkpoint; trim to `epoch <= start_epoch` on resume.
- AUC losses use `DualSampler`, CE plain shuffling: different class balance, and an epoch is a different number of steps. Compare budgets by steps; consider CE with the sampler as a control.
- CE has no class weighting; add `pos_weight` if it collapses to sMCI.
- `tpAUC_CVaR_loss` must be imported from `libauc.losses.auc`; its `data_length` is the full training-set length, despite the docstring.
- `ExponentialLR(gamma=0.99)` is hardcoded and barely decays over 10 epochs.
- bf16 autocast needs an A100/H100-class GPU.
- Checkpoint and metrics filenames don't include the loss name; each run needs its own `--output_dir` (`train_cv.slurm` does this).

**Evaluation**

- Best model chosen by val AUROC; val pAUC is too noisy on 95 subjects (28 pMCI) to select on.
- pAUC (TPR ≥ α, FPR open) has chance level ≈ (1 − α) / 2, **not 0.5**. State it when reporting.
- `libauc.metrics.pauc_roc_score` crashes with `max_fpr=1.0`, hence the custom `tpr_pauc_score`.
- Pooled subgroup numbers mix 5 models; scores are rank-normalized within fold first. Treat them as rough.
