# Loss + optimizer pairs for each training objective. LibAUC losses are built to be used with their own
# optimizers, so the two are chosen together here.
# LibAUC: https://github.com/Optimization-AI/LibAUC

import torch
from libauc.losses import AUCMLoss, APLoss
from libauc.losses.auc import tpAUC_CVaR_loss      # not exported from libauc.losses (as of 2.0.1)
from libauc.optimizers import PESG, SOAP

LOSSES = ['ce', 'auroc', 'auprc', 'pauc']

def build_loss(args, model, param_groups, data_len):
    """Returns (loss_fn, optimizer). Every loss_fn is called the same way: loss_fn(logits, labels, idx),
    with logits of shape (B,), float labels of shape (B,), and dataset indices idx of shape (B,)."""

    # Cross entropy baseline (binary, on the single logit)
    if args.loss == 'ce':
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        return (lambda logits, labels, idx: criterion(logits, labels)), optimizer

    # Full AUROC: AUC-margin min-max loss, solved by PESG
    if args.loss == 'auroc':
        criterion = AUCMLoss()
        # shortcut: PESG appends the loss's own variables (a, b) to a flat param list, so it can't take
        # param groups and the head gets the same lr as the backbone. Upgrade only if auroc underperforms.
        optimizer = PESG(model.parameters(), loss_fn=criterion, lr=args.lr, mode='adam',
                         weight_decay=args.weight_decay, verbose=False)
        return (lambda logits, labels, idx: criterion(torch.sigmoid(logits), labels)), optimizer

    # AUPRC: average precision loss, solved by SOAP
    if args.loss == 'auprc':
        criterion = APLoss(data_len=data_len)
        optimizer = SOAP(param_groups, mode='adam', weight_decay=args.weight_decay, verbose=False)
        return (lambda logits, labels, idx: criterion(torch.sigmoid(logits), labels, idx)), optimizer

    # Two-way pAUC over TPR >= min_tpr with FPR fully open:
    # theta_0 = fraction of hardest positives kept, theta_1 = 1.0 keeps all negatives.
    # The loss updates its own dual variables in forward, so a standard optimizer is used.
    if args.loss == 'pauc':
        criterion = tpAUC_CVaR_loss(data_length=data_len, theta_0=1 - args.min_tpr, theta_1=1.0)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        return (lambda logits, labels, idx: criterion(torch.sigmoid(logits), labels, idx)), optimizer

    raise ValueError(f"Unknown loss: {args.loss}")
