"""Step 6: stratified 5-fold CV splits -> <out>/seed<seed>/fold<k>_{train,val,test}.json for MRIDataset/train.py.
One scan per subject, so splitting by row = splitting by subject. Strata = label x phase (ORIGPROT), because
pMCI rate differs a lot by phase/scanner and every fold should have the same mix.
Usage: python make_folds.py <selected_or_downloaded_scans.csv> <out_dir> [--npz DIR] [--seed 42]"""
import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

K, VAL_FRAC = 5, 0.15
KEEP = ["PTID", "RID", "ORIGPROT", "field_T", "late_conv", "reverted"]  # extra fields for per-phase / sensitivity analysis

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("out")
p.add_argument("--npz", help="only keep subjects with <PTID>.npz here")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

d = pd.read_csv(a.csv)
if a.npz:
    d = d[[(Path(a.npz) / f"{x}.npz").exists() for x in d.PTID]]
assert d.PTID.is_unique
d = d.reset_index(drop=True)
strata = d.pMCI.astype(str) + "_" + d.ORIGPROT

def items(rows):
    return [{"id": r.PTID, "label": "pMCI" if r.pMCI else "sMCI", **{k: r[k] for k in KEEP if k != "PTID"}}
            for _, r in rows.iterrows()]

out = Path(a.out) / f"seed{a.seed}"
out.mkdir(parents=True, exist_ok=True)
tested = []
for k, (trv, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=a.seed).split(d, strata)):
    tr, va = train_test_split(trv, test_size=VAL_FRAC, stratify=strata[trv], random_state=a.seed)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    tested += list(te)
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        rows = d.iloc[idx]
        (out / f"fold{k}_{name}.json").write_text(json.dumps(items(rows), indent=1, default=lambda x: x.item()))
        print(f"fold{k} {name:5s} n={len(rows):3d} pMCI={rows.pMCI.sum():3d} ({rows.pMCI.mean():.0%})  "
              + " ".join(f"{g}:{n}" for g, n in rows.ORIGPROT.value_counts().sort_index().items()))
assert sorted(tested) == list(range(len(d)))  # every subject tested exactly once
print(f"wrote {K} folds for {len(d)} subjects to {out}")
