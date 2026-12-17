"""Before/after check: raw scan (straight from DICOM) vs the preprocessed 128^3 .npz, middle slices in 3 views.
Usage: python compare_before_after.py [PTID ...]   (no PTIDs = every subject that has a .npz; paths follow the $SCRATCH layout)"""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, ants
import matplotlib
matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt

S = Path(os.environ["SCRATCH"])
RAW, NPZ, OUT = S / "adni_download", S / "adni_mci36/mri_128cube_1p5mm", S / "adni_mci36/qc/before_after"
OUT.mkdir(parents=True, exist_ok=True)
scans = pd.read_csv(RAW / "downloaded_scans.csv").set_index("PTID")

def mids(v):
    m = [n // 2 for n in v.shape]
    return [np.rot90(v[m[0]]), np.rot90(v[:, m[1]]), np.rot90(v[:, :, m[2]])]

for ptid in sys.argv[1:] or [f.stem for f in sorted(NPZ.glob("*.npz"))]:
    with tempfile.TemporaryDirectory() as tmp:  # same conversion as preprocess_mri.py: largest dcm2niix output
        subprocess.run(["dcm2niix", "-z", "y", "-f", "img", "-o", tmp, str(RAW / scans.loc[ptid, "path"])],
                       check=True, capture_output=True)
        raw = ants.image_read(str(max(Path(tmp).glob("*.nii.gz"), key=lambda f: f.stat().st_size))).numpy()
    after = np.load(NPZ / f"{ptid}.npz")["image_mr"]

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for r, (name, v) in enumerate([("before (raw)", raw), ("after (preprocessed)", after)]):
        vmax = np.percentile(v[v > 0], 99)
        for c, sl in enumerate(mids(v)):
            axes[r, c].imshow(sl, cmap="gray", vmin=0, vmax=vmax)
            axes[r, c].axis("off")
        axes[r, 0].set_title(f"{name}  {v.shape}", fontsize=9, loc="left")
    fig.suptitle(ptid)
    fig.tight_layout()
    fig.savefig(OUT / f"{ptid}.png", dpi=90)
    plt.close(fig)
    print("wrote", OUT / f"{ptid}.png")
