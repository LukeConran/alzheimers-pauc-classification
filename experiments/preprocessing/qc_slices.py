"""Step 5: visual QC of preprocessed volumes. Middle slices (3 views) per subject, 40 subjects per PNG page.
Usage: python qc_slices.py <npz_dir> <out_dir>
Subjects are ordered by brain volume (nonzero voxels), so failed strips collect on the first and last pages:
too small = brain cut away, too large = skull/neck left in."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt

npz_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
files = sorted(npz_dir.glob("*.npz"))
assert files, f"no .npz files in {npz_dir}"

load = lambda k: np.load(npz_dir / f"{k}.npz")["image_mr"]
size = {f.stem: int((load(f.stem) > 0).sum()) for f in files}  # one volume in memory at a time (788 x 8 MB won't fit)
order = sorted(size, key=size.get)
s = np.array([size[k] for k in order])
print(f"{len(order)} subjects | brain voxels median {np.median(s):.0f}, min {s.min()} ({order[0]}), max {s.max()} ({order[-1]})")
z = (s - np.median(s)) / max(1.4826 * np.median(np.abs(s - np.median(s))), 1)  # robust z-score (MAD floor avoids /0)
for k, zk in zip(order, z):
    if len(s) >= 20 and abs(zk) > 3:  # with a handful of subjects the MAD is meaningless
        print(f"  outlier {k}: {size[k]} voxels (robust z {zk:+.1f}, {size[k] / np.median(s) - 1:+.0%} vs median)")

PER_ROW, ROWS = 4, 10  # 4 subjects x 3 views per row
per_page = PER_ROW * ROWS
for p in range(0, len(order), per_page):
    page = order[p:p + per_page]
    fig, axes = plt.subplots(ROWS, PER_ROW * 3, figsize=(PER_ROW * 3 * 1.6, ROWS * 1.8))
    for ax in axes.flat:
        ax.axis("off")
    for i, k in enumerate(page):
        v = load(k)
        mid = [n // 2 for n in v.shape]
        views = [v[mid[0]], v[:, mid[1]], v[:, :, mid[2]]]
        vmax = np.percentile(v[v > 0], 99) if size[k] else 1
        for j, sl in enumerate(views):
            ax = axes[i // PER_ROW, (i % PER_ROW) * 3 + j]
            ax.imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=vmax)
            if j == 1:
                ax.set_title(f"{k}  ({size[k] // 1000}k)", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"qc_{p // per_page + 1:02d}.png", dpi=80)
    plt.close(fig)
print(f"wrote {(len(order) - 1) // per_page + 1} page(s) to {out_dir}")
