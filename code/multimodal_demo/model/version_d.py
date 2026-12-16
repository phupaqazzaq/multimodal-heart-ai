"""Version D: run the 3 trained version C models on the MIMIC patients with ALL inputs filled
(ECG image, age, sex, height, weight, heart rate, systolic and diastolic blood pressure).

  python version_d.py [--results DIR] [--cases data/mimic/version_d_cases.csv]

Inputs: age capped at 90 (as PTB-XL), sex (0 = male, 1 = female, checked against MIMIC's patients
table), weight, height, heart rate computed from the ECG (`hr_ecg`, as in training; NOT the chart
heart rate), blood pressure `sbp`/`dbp` scaled with fixed constants (systolic 120 +/- 20, diastolic
80 +/- 12 mmHg), and the missing flags. Probabilities = mean of the 3 seeds.
This is a working-pipeline demo: NO accuracy claim (no MIMIC labels are used).
Writes version_d_outputs.csv and version_d.md in the results folder.
"""
import argparse
import gzip
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEEDS = [0, 1, 2]
SOURCE_COLS = {  # input -> (its subject_id column, the column that says it is missing)
    "sex": ("sex_source_subject_id", None),
    "sbp/dbp": ("bp_source_subject_id", "sbp_missing"),
    "weight": ("weight_source_subject_id", "weight_missing"),
    "height": ("height_source_subject_id", "height_missing"),
}


def check_same_subject(d):
    """Every input of a row must come from that row's subject_id."""
    sid = d["subject_id"].astype("int64")
    for name, (col, mcol) in SOURCE_COLS.items():
        src = pd.to_numeric(d[col], errors="coerce")
        present = np.ones(len(d), bool) if mcol is None else (d[mcol].to_numpy() == 0)
        assert src[present].notna().all(), f"{name}: present value without a source subject_id"
        ok = src[present].astype("int64").to_numpy() == sid[present].to_numpy()
        assert ok.all(), f"{name}: value from another subject in rows {np.flatnonzero(~ok).tolist()}"
        # values that are present-but-unused (e.g. too far in time) must also not belong to another subject
        anyv = src.notna().to_numpy()
        assert (src[anyv].astype("int64").to_numpy() == sid[anyv].to_numpy()).all(), f"{name}: foreign subject_id"
    for c in [c for c in d.columns if c.endswith("_source_subject_id")]:
        src = pd.to_numeric(d[c], errors="coerce"); nn = src.notna().to_numpy()
        assert (src[nn].astype("int64").to_numpy() == sid[nn].to_numpy()).all(), f"{c}: foreign subject_id"
    # the ECG (and so hr_ecg, computed from it) and its image belong to the same subject and study
    for i, r in d.iterrows():
        assert f"p{int(r.subject_id)}/s{int(r.study_id)}/" in str(r.ecg_path).replace("\\", "/"), (i, r.ecg_path)
        assert Path(r.image_path).name == f"{int(r.subject_id)}_{int(r.study_id)}.png", (i, r.image_path)


def check_sex_coding(d):
    """PTB-XL: 0 = male, 1 = female (data_report.md A4). MIMIC: gender M/F in hosp/patients."""
    p = C.ROOT / "data/mimic/demo/hosp/patients.csv.gz"
    with gzip.open(p, "rt") as f:
        pt = pd.read_csv(f, usecols=["subject_id", "gender"])
    g = d[["subject_id", "sex"]].merge(pt, on="subject_id", how="left")
    assert g["gender"].notna().all(), "subject missing from patients table"
    expect = g["gender"].map({"M": 0, "F": 1})
    assert (expect.to_numpy() == g["sex"].to_numpy()).all(), "sex coding does not match 0 = male, 1 = female"
    return int((g["sex"] == 0).sum()), int((g["sex"] == 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.RESULTS))
    ap.add_argument("--cases", default=str(C.ROOT / "data/mimic/version_d_cases.csv"))
    a = ap.parse_args()
    res = Path(a.results)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = pd.read_csv(a.cases)
    assert d["subject_id"].is_unique and d["study_id"].is_unique
    check_same_subject(d)
    n_male, n_female = check_sex_coding(d)
    print(f"{len(d)} cases; same-subject checks passed; sex coding 0 = male ({n_male}), 1 = female ({n_female})")

    # stale-image warning: images older than the drawing code
    draw_code = C.ROOT / "code/multimodal_demo/data/ecg_common.py"
    oldest_img = min(os.stat(C.ROOT / p).st_mtime for p in d["image_path"])
    stale = oldest_img < os.stat(draw_code).st_mtime
    if stale:
        print("WARNING: some MIMIC images are older than ecg_common.py (drawing code); rebuild them with "
              "mimic_cases.py so they are drawn exactly like the PTB-XL training images.")

    scaler = C.load_scaler()
    tab = C.tab_mimic(d, scaler)
    ecg_missing = np.zeros(len(d), dtype=np.float32)
    images = C.load_pngs(d["image_path"].tolist())
    idx = np.arange(len(d))
    t_noBP, e_noBP = C.apply_condition(tab, ecg_missing, "noBP")

    full, nobp = [], []
    for k in SEEDS:
        model, ck = C.load_model(res / "checkpoints" / f"C_seed{k}.pt", dev)
        assert ck["version"] == "C"
        w = model.tab[0].weight.detach().cpu()
        assert torch.all(w[:, C.BP_COLS] == 0), "blood-pressure weights are not exactly zero"
        torch.backends.cudnn.deterministic = True
        p1 = C.predict(model, images, tab, ecg_missing, idx, dev, amp=False)      # full precision
        p2 = C.predict(model, images, t_noBP, e_noBP, idx, dev, amp=False)
        assert np.array_equal(p1, p2), f"seed {k}: removing blood pressure changed the output " \
                                       f"(max diff {np.abs(p1 - p2).max()})"
        full.append(p1); nobp.append(p2)
    P = np.mean(full, 0); Pn = np.mean(nobp, 0)
    assert np.array_equal(P, Pn)

    o = pd.DataFrame({"subject_id": d["subject_id"], "study_id": d["study_id"], "ecg_time": d["ecg_time"],
                      "age_input": np.minimum(d["age"], 90), "age_raw": d["age"], "sex_0male_1female": d["sex"],
                      "height_cm": d["height"], "height_missing": d["height_missing"],
                      "weight_kg": d["weight"], "weight_missing": d["weight_missing"],
                      "hr_ecg_bpm": d["hr_ecg"], "hr_ecg_missing": d["hr_ecg_missing"],
                      "sbp_mmHg": d["sbp"], "sbp_missing": d["sbp_missing"],
                      "dbp_mmHg": d["dbp"], "dbp_missing": d["dbp_missing"]})
    for j, g in enumerate(C.GROUPS):
        o[f"prob_{g}"] = P[:, j]
    for j, g in enumerate(C.GROUPS):
        o[f"prob_{g}_noBP"] = Pn[:, j]
    o["max_abs_diff_noBP"] = np.abs(P - Pn).max(1)
    o.to_csv(res / "version_d_outputs.csv", index=False, float_format="%.6f")

    n_capped = int((d["age"] > 90).sum())
    ex = o.head(5)
    L = ["# Version D: all six inputs from the same real patients (MIMIC-IV)", "",
         f"Written by `code/multimodal_demo/model/version_d.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
         "AI-generated; not checked by a human. Full table: `version_d_outputs.csv`.", ""]
    if stale:
        L += ["> ⚠ **The MIMIC images are older than the current ECG drawing code.** Rebuild them with "
              "`mimic_cases.py` and rerun this script before using these outputs.", ""]
    L += [f"**It runs end to end for {len(d)} patients.** Each patient gives one electrocardiogram (ECG) image plus "
          "age, sex, height, weight, heart rate and blood pressure (systolic and diastolic), all from the same "
          "MIMIC-IV subject_id (checked in code with `assert` for every row: the `*_source_subject_id` columns, "
          "the ECG file path and the image name). The 3 trained version C models (seeds 0, 1, 2) each give 5 "
          "probabilities; the table shows their mean.", "",
          "**No accuracy claim.** The model was trained on PTB-XL (German hospital ECGs) that has no blood "
          "pressure, and these 92 patients have no diagnosis labels used here. This only shows that the pipeline "
          "accepts all six inputs from the same patients.", "",
          "**The blood-pressure slot has no effect yet, by design.** In training, the first-layer weights for "
          "systolic and diastolic blood pressure (values and missing flags) are fixed at exactly 0, because PTB-XL "
          "has no blood pressure to learn from. Check: the outputs with blood pressure removed are **identical** "
          f"(largest difference {o['max_abs_diff_noBP'].max():.1e}; asserted in code for every seed). "
          "**Training the blood-pressure part needs the full credentialed MIMIC-IV database.**", "",
          "**Input rules:** age capped at 90 to match PTB-XL ({0} patients were 91-92); sex 0 = male, 1 = female "
          "(same as PTB-XL; checked against MIMIC's `patients` table: {1} male, {2} female); heart rate = `hr_ecg`, "
          "computed from this ECG with the same method as PTB-XL (the bedside-chart heart rate is not used); "
          "age, sex, height, weight and heart rate scaled with PTB-XL's training-only `scaler.json`; blood "
          "pressure scaled with fixed constants (systolic mean 120, spread 20; diastolic mean 80, spread 12 mmHg); "
          "missing height = value 0 and missing flag 1, as in training.".format(n_capped, n_male, n_female), "",
          f"Missing inputs among the {len(d)}: height {int(d['height_missing'].sum())}, weight "
          f"{int(d['weight_missing'].sum())}, blood pressure {int(d['sbp_missing'].sum())}, heart rate "
          f"{int(d['hr_ecg_missing'].sum())}.", "",
          "## Example: 5 patients", "",
          "| subject_id | Age | Sex | Height cm | Weight kg | Heart rate (ECG) | Blood pressure | Normal | Heart attack | ST/T change | Conduction disturbance | Hypertrophy |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ex.iterrows():
        h = "missing" if r.height_missing else f"{r.height_cm:.0f}"
        L.append(f"| {r.subject_id} | {r.age_input:.0f} | {'female' if r.sex_0male_1female == 1 else 'male'} | {h} | "
                 f"{r.weight_kg:.0f} | {r.hr_ecg_bpm:.0f} | {r.sbp_mmHg:.0f}/{r.dbp_mmHg:.0f} | "
                 + " | ".join(f"{r[f'prob_{g}']:.2f}" for g in C.GROUPS) + " |")
    L += ["", "The last five columns are the model's probabilities (0 to 1) for: normal ECG; myocardial infarction "
          "(heart attack); ST/T change; conduction disturbance (a problem in the heart's electrical wiring); "
          "hypertrophy (thickened heart muscle). They are not checked against any diagnosis."]
    (res / "version_d.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {res / 'version_d_outputs.csv'} and {res / 'version_d.md'}; BP removed -> identical outputs OK")


if __name__ == "__main__":
    main()
