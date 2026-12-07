"""Step 4: one subject's DICOM series -> <PTID>.npz (key "image_mr"), the format MRIDataset reads.
dcm2niix -> N4 bias correction -> SynthStrip skull strip -> affine to MNI -> 1.5 mm, 128^3 crop.
Runs one row of downloaded_scans.csv per Slurm array task (see jobs/preprocess_mri.slurm); skips finished subjects."""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, ants

SPACING = 1.5            # mm
SHAPE = (128, 128, 128)  # 128 * 1.5 mm = 192 mm per axis, enough for a whole brain

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True, help="downloaded_scans.csv from check_download.py")
p.add_argument("--root", required=True, help="dir that the csv's relative 'path' column starts from")
p.add_argument("--out", required=True, help="output dir for .npz files")
p.add_argument("--template", required=True, help="skull-stripped MNI T1 .nii.gz")
p.add_argument("--sif", required=True, help="SynthStrip singularity image")
p.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
a = p.parse_args()

row = pd.read_csv(a.csv).iloc[a.index]
out = Path(a.out) / f"{row.PTID}.npz"
if out.exists():
    print(f"{out} exists, skipping")
    sys.exit()  # exit 0: already done is not a failure
out.parent.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["dcm2niix", "-z", "y", "-f", "img", "-o", tmp, str(Path(a.root) / row.path)], check=True, capture_output=True)
    # dcm2niix can split a series into extra pieces (e.g. a localizer); the main volume is the largest file
    niis = sorted(Path(tmp).glob("*.nii.gz"), key=lambda f: f.stat().st_size)
    assert niis, f"dcm2niix produced no NIfTI for {row.path}"
    ants.image_write(ants.n4_bias_field_correction(ants.image_read(str(niis[-1]))), f"{tmp}/n4.nii.gz")
    subprocess.run(["singularity", "run", "-B", tmp, a.sif, "-i", f"{tmp}/n4.nii.gz", "-o", f"{tmp}/brain.nii.gz"],
                   check=True, capture_output=True)
    brain = ants.image_read(f"{tmp}/brain.nii.gz")

fixed = ants.resample_image(ants.image_read(a.template), (SPACING,) * 3)
# affine only: a non-linear warp would remove the atrophy differences the model should learn from
vol = ants.registration(fixed, brain, type_of_transform="Affine")["warpedmovout"].numpy()

# crop SHAPE around the template brain's centre, so every subject gets the identical window
c = np.argwhere(fixed.numpy() > 0).mean(0).round().astype(int)
v = np.pad(vol, [(n, n) for n in SHAPE])[tuple(slice(ci - n // 2 + n, ci - n // 2 + 2 * n) for ci, n in zip(c, SHAPE))]
kept = v.sum() / vol.sum()
assert v.shape == SHAPE, v.shape
np.savez_compressed(out, image_mr=v.astype(np.float32))
print(f"{row.PTID} I{row.image_id}: nii={niis[-1].name} kept={kept:.4f}{'  WARNING: brain cut off by crop' if kept < 0.99 else ''}")
