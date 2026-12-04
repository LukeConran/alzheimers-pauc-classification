"""Step 2: pick one baseline T1 per subject from IDA Advanced Search CSV exports.
Put the exports in data/raw/scan-csvs/*.csv. Writes data/processed/selected_scans.csv (its "Image Data ID"
column is what to paste into IDA for the download; image_id_batches.txt has it batched) and prints who has no usable scan."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
MAX_GAP_DAYS = 90  # scan must be within this many days of the baseline diagnosis

files = sorted((DATA / "raw/scan-csvs").glob("*.csv"))
assert files, f"no IDA exports in {DATA / 'raw/scan-csvs'}"
s = pd.concat(map(pd.read_csv, files))
# IDA names these differently in Advanced Search vs collection exports
s = s.rename(columns={"Subject ID": "Subject", "Image ID": "Image Data ID", "Study Date": "Acq Date"})
need = {"Image Data ID", "Subject", "Acq Date", "Description"}
assert need <= set(s.columns), f"IDA export missing columns {need - set(s.columns)}; got {list(s.columns)}"
s = s.drop_duplicates("Image Data ID")
# structural T1 only (drops calibration/field-map/scout); processed versions have ';' in the name, e.g. "MPR; GradWarp; N3"
s = s[s.Description.str.contains("MPRAGE|MP-RAGE|SPGR|MP RAGE", case=False) & ~s.Description.str.contains(";|_MPR_")]  # _MPR_ = reformatted copy
if "Type" in s:
    s = s[s.Type == "Original"]  # raw scans only, so every subject gets the same preprocessing later
s["Acq Date"] = pd.to_datetime(s["Acq Date"])
if "Imaging Protocol" in s:  # e.g. "...;Field Strength=1.5;Manufacturer=GE MEDICAL SYSTEMS;..."
    s["field_T"] = s["Imaging Protocol"].str.extract(r"Field Strength=([\d.]+)", expand=False).astype(float)
    s["manufacturer"] = s["Imaging Protocol"].str.extract(r"Manufacturer=([^;]+)", expand=False)

lab = pd.read_csv(DATA / "processed/mci_36mo.csv", parse_dates=["EXAMDATE"])
m = s.merge(lab, left_on="Subject", right_on="PTID")
m["gap"] = (m["Acq Date"] - m.EXAMDATE).dt.days.abs()
m["repeat"] = m.Description.str.contains("repeat|rpt|_ND", case=False)  # prefer primary, distortion-corrected scan
best = m[m.gap <= MAX_GAP_DAYS].sort_values(["PTID", "repeat", "gap"]).groupby("PTID").head(1)
assert best.PTID.is_unique

best.to_csv(DATA / "processed/selected_scans.csv", index=False)
ids = best["Image Data ID"].astype(str).tolist()  # paste each line into IDA Advanced Search > Image ID
(DATA / "processed/image_id_batches.txt").write_text("\n\n".join(",".join(ids[i:i + 200]) for i in range(0, len(ids), 200)) + "\n")
print(f"{len(best)} of {len(lab)} subjects have a baseline T1")
print("series used:", best.Description.value_counts().to_dict())

missing = lab[~lab.PTID.isin(best.PTID)]
near = m[m.PTID.isin(missing.PTID)].groupby("PTID").gap.min()
print(f"\n{len(missing)} without one: {len(missing) - len(near)} have no T1 in the export at all; "
      f"closest-scan gap (days) for the rest:\n{near.describe().round()}")
# scanner check: if the pMCI rate differs a lot by protocol, the model can learn 1.5T-vs-3T instead of disease
print("\npMCI rate by protocol:\n", best.groupby("ORIGPROT").pMCI.agg(["size", "mean"]).round(2))
if "field_T" in best:
    print("\npMCI rate by field strength:\n", best.groupby("field_T").pMCI.agg(["size", "mean"]).round(2))
