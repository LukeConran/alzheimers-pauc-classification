"""Summarize one CV run (all folds of one loss/seed). Run from experiments/:
  python -m evaluation.summarize_cv $SCRATCH/adni_mci36/results/ce_seed42
Headline: mean ± sd of per-fold test AUC / pAUC. Subgroups (phase, field strength) and sensitivity checks
(without late converters / reverters) use the pooled test predictions of all folds, because per fold the
groups are tiny (~2 ADNIGO pMCI). Scores are rank-normalized within each fold before pooling."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from training.train import tpr_pauc_score

root = Path(sys.argv[1])
folds = sorted(root.glob("fold*/test_metrics.json"))
assert folds, f"no fold*/test_metrics.json under {root}"
m = pd.DataFrame([json.loads(f.read_text()) for f in folds])
min_tpr = m.min_tpr.iloc[0]
print(f"{root.name}: {len(m)} fold(s)")
for k in ["auc", "pauc"]:
    print(f"  test {k:4s}: {m[k].mean():.3f} ± {m[k].std():.3f}   per fold: {' '.join(f'{x:.3f}' for x in m[k])}")

# rank within each fold first: the 5 models' raw scores are on different scales (AUC losses aren't calibrated),
# so pooling raw scores would compare fold A's 0.3 with fold B's 0.3. Ranks keep each fold's AUC unchanged.
pred = pd.concat(pd.read_csv(f.with_name("test_predictions.csv")).assign(score=lambda x: x.score.rank(pct=True))
                 for f in folds)
def score(d):
    y = (d.label == "pMCI").to_numpy().astype(int)
    ok = 0 < y.sum() < len(y)  # AUC needs both classes
    return {"n": len(d), "pMCI": int(y.sum()),
            "auc": roc_auc_score(y, d.score) if ok else np.nan,
            "pauc": tpr_pauc_score(y, d.score.to_numpy(), min_tpr) if ok else np.nan}

rows = {"all (pooled)": score(pred),
        "without late converters": score(pred[~pred.late_conv]),
        "without reverters": score(pred[~pred.reverted])}
for col in ["ORIGPROT", "field_T"]:
    for g, d in pred.groupby(col):
        rows[f"{col}={g}"] = score(d)
print(pd.DataFrame(rows).T.round(3).to_string())
