"""PTB-XL step 3: merge heart rates, flags, training-only scaler, final meta.csv and counts.

Usage:  python -I ptbxl_finalize.py <ptbxl_root> <prepared_dir> <img_dir>
Writes  <prepared_dir>/meta.csv, <prepared_dir>/scaler.json, <prepared_dir>/report_counts.json
Values in meta.csv are RAW (not scaled). scaler.json has mean/std from the TRAINING folds (1-8) only.
Written by the data-engineer agent (AI). Not checked by a human.
"""
import ast
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

GROUPS = ["NORM", "MI", "STTC", "CD", "HYP"]
NUMERIC = ["age", "sex", "height", "weight", "hr"]


def main(root, prep, img):
    m = pd.read_csv(os.path.join(prep, "meta_base.csv"))
    hr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(prep, "hr_chunks", "hr_*.csv")))])
    assert hr["ecg_id"].is_unique and len(hr) == len(m), (len(hr), len(m))
    m = m.merge(hr, on="ecg_id", how="left", validate="one_to_one")
    # Added by the lead after the early review (2026-12-14): gqrs sometimes counts each beat twice.
    # When gqrs gives more than 1.6 times the scipy second opinion, use the scipy value instead.
    dbl = m["hr"].notna() & m["hr_scipy_check"].notna() & (m["hr"] > 1.6 * m["hr_scipy_check"])
    m.loc[dbl, "hr"] = m.loc[dbl, "hr_scipy_check"]
    m.loc[dbl, "hr_method"] = "scipy_replaced_double_gqrs"
    m["hr_missing"] = m["hr"].isna().astype(int)
    m["image_path"] = [os.path.join(img, f"{e}.png").replace("\\", "/") for e in m["ecg_id"]]
    exists = np.array([os.path.exists(p) for p in m["image_path"]])
    c = {"n_ecgs": int(len(m)), "images_missing": int((~exists).sum())}

    # --- split / group counts
    c["ecgs_per_split"] = m["split"].value_counts().to_dict()
    c["patients_per_split"] = m.groupby("split")["patient_id"].nunique().to_dict()
    c["group_counts_all"] = {g: int(m[g].sum()) for g in GROUPS}
    c["group_counts_per_split"] = {s: {g: int(d[g].sum()) for g in GROUPS} for s, d in m.groupby("split")}
    c["n_labels_per_ecg"] = m[GROUPS].sum(axis=1).value_counts().sort_index().to_dict()
    ids = {s: set(d["patient_id"]) for s, d in m.groupby("split")}
    c["patient_overlap"] = {"train&val": len(ids["train"] & ids["val"]), "train&test": len(ids["train"] & ids["test"]),
                            "val&test": len(ids["val"] & ids["test"])}
    assert sum(c["patient_overlap"].values()) == 0

    # --- missing rates
    c["missing_rate"] = {v: {s: round(float(d[f"{v}_missing"].mean()), 4) for s, d in m.groupby("split")}
                         | {"all": round(float(m[f"{v}_missing"].mean()), 4)} for v in ["age", "sex", "height", "weight", "hr"]}

    # --- heart rate quality checks
    c["hr_method_counts"] = m["hr_method"].value_counts().to_dict()
    both = m["hr"].notna() & m["hr_scipy_check"].notna()
    rel = (m.loc[both, "hr"] - m.loc[both, "hr_scipy_check"]).abs() / m.loc[both, "hr"]
    c["hr_agree_with_scipy_within_10pct"] = f"{int((rel <= 0.1).sum())} of {int(both.sum())}"
    c["hr_summary"] = m["hr"].describe().round(1).to_dict()
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    codes = db.loc[m["ecg_id"], "scp_codes"].apply(ast.literal_eval).values
    for code, test, txt in [("STACH", lambda h: h > 100, "> 100 bpm"), ("SBRAD", lambda h: h < 60, "< 60 bpm"),
                            ("SR", lambda h: (h >= 50) & (h <= 110), "50-110 bpm")]:
        has = np.array([code in d for d in codes]) & m["hr"].notna().values
        c[f"hr_check_{code}"] = f"{int(test(m.loc[has, 'hr']).sum())} of {int(has.sum())} ECGs coded {code} have hr {txt}"

    # --- scaler on training folds only
    tr = m[m["split"] == "train"]
    scaler = {"fitted_on": "PTB-XL strat_fold 1-8 (training split) only, non-missing values",
              "n_train_ecgs": int(len(tr))}
    for v in NUMERIC:
        x = tr[v].dropna().astype(float)
        scaler[v] = {"mean": float(x.mean()), "std": float(x.std(ddof=0)), "n": int(len(x))}
    with open(os.path.join(prep, "scaler.json"), "w") as f:
        json.dump(scaler, f, indent=1)

    cols = (["ecg_id", "patient_id", "strat_fold", "split"] + GROUPS +
            ["age", "sex", "height", "weight", "hr", "age_missing", "sex_missing", "height_missing",
             "weight_missing", "hr_missing", "hr_method", "image_path"])
    m[cols].to_csv(os.path.join(prep, "meta.csv"), index=False)
    with open(os.path.join(prep, "report_counts.json"), "w") as f:
        json.dump(c, f, indent=1, default=str)
    print(json.dumps(c, indent=1, default=str))
    print(json.dumps(scaler, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
