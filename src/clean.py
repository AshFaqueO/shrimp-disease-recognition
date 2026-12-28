"""Merge shrimp numbers that show the same animal and drop animals with contradictory labels. Run once after prepare.py.

REPEATS: pairs with 28 or more geometrically consistent keypoint matches (find_repeats.py), all confirmed by eye.
Left out after checking by eye: BG-34 and BG-35, whose matches with many different animals are false."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; C = Path(os.environ.get("SHRIMP_SCRATCH", ROOT / "data")) / "cache"
H, B, W, X = "Healthy-", "BG-", "WSSV-", "BG+WSSV-"
REPEATS = [[H+"1", H+"39"], [H+"17", H+"40"], [H+"68", H+"69"], [H+"106", H+"112"], [B+"1", B+"2", B+"25"], [B+"17", B+"18"], [B+"36", B+"38"], [B+"59", B+"60"],
           [W+"19", W+"20"], [W+"63", W+"64"], [W+"78", W+"79"], [W+"81", W+"83"], [W+"108", W+"109"], [X+"1", X+"19"], [X+"21", X+"23"],
           [H+"27", B+"26", W+"12"], [H+"26", B+"5"]]           # the last two groups carry contradictory labels
if __name__ == "__main__":
    d = pd.read_csv(C / "index.csv")
    if "shrimp_id" in d: raise SystemExit("already cleaned")
    d["shrimp_id"] = d.shrimp; m = {s: g[0] for g in REPEATS for s in g}; assert set(m) <= set(d.shrimp)
    d["shrimp"] = d.shrimp.map(lambda s: m.get(s, s)); bad = d.groupby("shrimp").cls.transform("nunique") > 1
    keep = np.flatnonzero(~bad); new = {o: i for i, o in enumerate(keep)}; dropped = d[bad]
    for f in ("images_512.npy", "masks_512.npy"): a = np.load(C / f)[keep]; np.save(C / f, a)
    b = pd.read_csv(C / "boxes.csv"); b = b[b.i.isin(new)]; b["i"] = b.i.map(new); b.to_csv(C / "boxes.csv", index=False)
    d = d[~bad].reset_index(drop=True); d.to_csv(C / "index.csv", index=False)
    r = dict(repeat_groups=len(REPEATS), ids_involved=len(m), contradictory_animals=2, dropped_photos=dropped.file.tolist(), images=len(d), shrimp=int(d.shrimp.nunique()),
             images_per_class=d.groupby("cls").size().to_dict(), shrimp_per_class=d.groupby("cls").shrimp.nunique().to_dict(), boxes=len(b), boxes_per_disease=b.disease.value_counts().to_dict())
    (ROOT / "results/clean.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
