"""Step 3: check the IDA download has every selected scan.
Usage: python check_download.py <path/to/ADNI> [selected_scans.csv]
IDA layout: ADNI/<PTID>/<Description>/<date>/I<ImageID>/<files>. Writes downloaded_scans.csv next to the csv."""
import sys
from collections import Counter
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
csv = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "data/processed/selected_scans.csv"
want = pd.read_csv(csv)
want["image_id"] = want["Image Data ID"].astype(str).str.lstrip("I")

# one glob at fixed depth: cheap on Lustre compared with walking every file
dirs = {d.name.lstrip("I"): d for d in root.glob("*/*/*/I*") if d.is_dir()}
rows = []
for d in dirs.values():
    files = [f for f in d.iterdir() if f.is_file()]
    dcm = [f for f in files if f.suffix.lower() == ".dcm"]
    rows.append({"image_id": d.name.lstrip("I"), "path": str(d), "n_dcm": len(dcm),
                 "mb": round(sum(f.stat().st_size for f in dcm) / 1e6, 1),
                 "exts": ",".join(sorted(Counter(f.suffix.lower() or "<none>" for f in files)))})
got = pd.DataFrame(rows, columns=["image_id", "path", "n_dcm", "mb", "exts"])

missing = want[~want.image_id.isin(got.image_id)]
extra = got[~got.image_id.isin(want.image_id)]
empty = got[got.n_dcm == 0]
print(f"selected {len(want)} | downloaded {len(got)} | missing {len(missing)} | extra {len(extra)} | empty {len(empty)}")
print("file types:", got.exts.value_counts().to_dict())
print("dcm files per scan:", got.n_dcm.describe()[["min", "50%", "max"]].to_dict())
print("MB per scan:", got.mb.describe()[["min", "50%", "max"]].to_dict())
print("single-file (multi-frame) DICOMs:", (got.n_dcm == 1).sum())
if len(missing):
    print("missing:\n", missing[["PTID", "Image Data ID", "Description"]].to_string(index=False))
# judge truncation by size, not file count: Philips multi-frame DICOMs hold the whole volume in one file
small = got[got.mb < 0.5 * got.mb.median()]
if len(small):
    print("suspiciously small (possibly truncated):\n", small.to_string(index=False))

want.merge(got, on="image_id").to_csv(csv.with_name("downloaded_scans.csv"), index=False)
