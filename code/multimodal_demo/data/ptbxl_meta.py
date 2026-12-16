"""PTB-XL step 1: labels, split, patient details (no signals read here).

Usage:  python -I ptbxl_meta.py <ptbxl_root> <out_dir>
  ptbxl_root holds ptbxl_database.csv and scp_statements.csv
Writes  <out_dir>/meta_base.csv and <out_dir>/meta_base_counts.json

Labels follow PTB-XL's own example code (example_physionet.py):
  keep scp_statements rows with diagnostic == 1; for each scp_codes key that is in that table,
  take its diagnostic_class; the set of classes is the label (likelihood values are ignored).
Written by the data-engineer agent (AI). Not checked by a human.
"""
import ast
import json
import os
import sys

import numpy as np
import pandas as pd

GROUPS = ["NORM", "MI", "STTC", "CD", "HYP"]
# "Clearly impossible" limits (PTB-XL includes children, so the lower limits are low).
HEIGHT_CM = (50.0, 230.0)
WEIGHT_KG = (3.0, 250.0)
# Extra rule for adults (age >= 18): below these values is clearly impossible (e.g. 5 kg, 66 cm).
ADULT_MIN_HEIGHT_CM = 100.0
ADULT_MIN_WEIGHT_KG = 25.0


def main(root, out):
    os.makedirs(out, exist_ok=True)
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    agg = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    agg = agg[agg["diagnostic"] == 1]

    def aggregate(d):
        return sorted({agg.loc[k, "diagnostic_class"] for k in d.keys() if k in agg.index})

    db["superclass"] = db["scp_codes"].apply(aggregate)
    counts = {"n_ecgs_in_database": int(len(db)), "n_patients_in_database": int(db["patient_id"].nunique())}
    unknown = sorted({c for s in db["superclass"] for c in s} - set(GROUPS))
    assert not unknown, f"unexpected classes {unknown}"
    no_group = db["superclass"].apply(len) == 0
    counts["dropped_no_group"] = int(no_group.sum())
    db = db[~no_group].copy()

    m = pd.DataFrame(index=db.index)
    m["patient_id"] = db["patient_id"].astype(int)
    m["strat_fold"] = db["strat_fold"].astype(int)
    m["split"] = np.where(m["strat_fold"] <= 8, "train", np.where(m["strat_fold"] == 9, "val", "test"))
    for g in GROUPS:
        m[g] = db["superclass"].apply(lambda s, g=g: int(g in s))

    # Patient-level split check.
    sp = m.groupby("patient_id")["split"].nunique()
    counts["patients_in_more_than_one_split"] = int((sp > 1).sum())
    assert counts["patients_in_more_than_one_split"] == 0, "patient in more than one split"

    # Age: 300 means "over 89" (privacy) -> 90.
    age = db["age"].astype(float)
    counts["age_300_set_to_90"] = int((age == 300).sum())
    counts["age_other_above_120"] = int(((age > 120) & (age != 300)).sum())
    age = age.where(age != 300, 90.0)
    m["age"] = age
    m["age_missing"] = m["age"].isna().astype(int)

    # Sex: PTB-XL code 0 = male, 1 = female (kept as is). MIMIC uses the same coding in this project.
    m["sex"] = db["sex"].astype(float)
    m["sex_missing"] = m["sex"].isna().astype(int)
    counts["sex_values"] = {str(k): int(v) for k, v in db["sex"].value_counts(dropna=False).items()}

    adult = m["age"] >= 18
    for col, (lo, hi), adult_lo in [("height", HEIGHT_CM, ADULT_MIN_HEIGHT_CM), ("weight", WEIGHT_KG, ADULT_MIN_WEIGHT_KG)]:
        v = db[col].astype(float)
        bad = v.notna() & ((v < lo) | (v > hi) | (adult & (v < adult_lo)))
        counts[f"{col}_present_raw"] = int(v.notna().sum())
        counts[f"{col}_impossible_set_missing"] = int(bad.sum())
        counts[f"{col}_impossible_values"] = sorted(v[bad].tolist())
        m[col] = v.where(~bad)
        m[f"{col}_missing"] = m[col].isna().astype(int)

    m["filename_lr"] = db["filename_lr"]
    m.index.name = "ecg_id"
    m.to_csv(os.path.join(out, "meta_base.csv"))
    counts["n_ecgs_kept"] = int(len(m))
    counts["n_patients_kept"] = int(m["patient_id"].nunique())
    counts["limits"] = {"height_cm": HEIGHT_CM, "weight_kg": WEIGHT_KG,
                        "adult_min_height_cm": ADULT_MIN_HEIGHT_CM, "adult_min_weight_kg": ADULT_MIN_WEIGHT_KG}
    with open(os.path.join(out, "meta_base_counts.json"), "w") as f:
        json.dump(counts, f, indent=1)
    print(json.dumps({k: v for k, v in counts.items() if not k.endswith("_values")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
