"""Step 1: label MCI-at-baseline subjects as pMCI (dementia by 36mo) or sMCI, from ADNIMERGE2 DXSUM.
Writes data/processed/mci_36mo.csv and ptid_batches.txt (PTIDs to paste into IDA Advanced Search)."""
from pathlib import Path
import pyreadr, pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
dx = next(iter(pyreadr.read_r(DATA / "raw/adnimerge/ADNIMERGE2/data/DXSUM.rda").values()))

dx = dx[dx.DIAGNOSIS.isin(["CN", "MCI", "Dementia"])].dropna(subset=["EXAMDATE"]).copy()
dx["EXAMDATE"] = pd.to_datetime(dx.EXAMDATE)
dx = dx.sort_values(["RID", "EXAMDATE"])

first = dx.groupby("RID").first()
dx["months"] = (dx.EXAMDATE - dx.RID.map(first.EXAMDATE)).dt.days / 30.44

m = dx[dx.RID.isin(first[first.DIAGNOSIS == "MCI"].index)]
conv = m[m.DIAGNOSIS == "Dementia"].groupby("RID").months.min()
c = first.index.map(conv)
last = m.groupby("RID").months.max().reindex(first.index)

# pMCI: dementia by 36mo (any follow-up); sMCI: no dementia by 36mo and seen at >=35mo (visit-window slack)
first["pMCI"] = c <= 36
smci = first.DIAGNOSIS.eq("MCI") & ~first.pMCI & (last >= 35)
keep = first.loc[first.pMCI | smci, ["PTID", "ORIGPROT", "EXAMDATE", "pMCI"]].copy()
# ADNI4 began ~2023: almost nobody has 36mo of stable follow-up yet, so only fast converters qualify (biased)
keep = keep[keep.ORIGPROT != "ADNI4"]
keep["conv_month"] = keep.index.map(conv)
keep["late_conv"] = keep.conv_month > 36
# reverted: sMCI back to CN within 36mo, or pMCI non-dementia after conversion
w = m[m.RID.isin(keep.index)]
to_cn = w[(w.months <= 36) & (w.DIAGNOSIS == "CN") & ~w.RID.map(keep.pMCI)].RID
back = w[w.RID.map(keep.pMCI) & (w.months > w.RID.map(conv)) & (w.DIAGNOSIS != "Dementia")].RID
keep["reverted"] = keep.index.isin(set(to_cn) | set(back))

assert not (keep.pMCI & keep.late_conv).any()
keep.to_csv(DATA / "processed/mci_36mo.csv")
ids = keep.PTID.tolist()  # IDA chokes on very long ID lists, so batch them
(DATA / "processed/ptid_batches.txt").write_text("\n\n".join(",".join(ids[i:i + 200]) for i in range(0, len(ids), 200)) + "\n")
print(keep.pMCI.value_counts(), keep[["late_conv", "reverted"]].sum(), sep="\n")