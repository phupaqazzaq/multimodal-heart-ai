"""MIMIC version D step 2: read the chosen ECG records, heart rate + image with the SAME code as
PTB-XL, and write data/mimic/version_d_cases.csv.

Usage:  python -I mimic_cases.py <mimic_dir> [machine_measurements.csv]
  <mimic_dir> holds version_d_selection.csv, ecg/files/... ; images go to <mimic_dir>/images/
Written by the data-engineer agent (AI). Not checked by a human.
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import wfdb                   # noqa: E402
import ecg_common as ec       # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
ECG_ROOT = os.environ.get("MIMIC_ECG_ROOT")  # testing only; default <mimic_dir>/ecg


def main(mdir, mm_path=None):
    sel = pd.read_csv(os.path.join(mdir, "version_d_selection.csv"))
    img_dir = os.path.join(mdir, "images")
    os.makedirs(img_dir, exist_ok=True)
    mm = None
    if mm_path and os.path.exists(mm_path):
        mm = pd.read_csv(mm_path, usecols=["subject_id", "study_id", "rr_interval", "ecg_time"])
        mm = mm[mm.study_id.isin(sel.study_id)]
    rows, qc = [], {"records": 0, "units_not_mv": 0, "fs_values": {}, "records_with_nan": 0, "nan_samples_total": 0}
    for r in sel.itertuples():
        # same-patient proof for the ECG file itself: path is files/pNNNN/p<subject_id>/s<study_id>/<study_id>
        parts = r.ecg_path.split("/")
        assert parts[2] == f"p{r.subject_id}" and parts[3] == f"s{r.study_id}" and parts[4] == str(r.study_id), r.ecg_path
        rec_path = os.path.join(ECG_ROOT or os.path.join(mdir, "ecg"), r.ecg_path)
        sig, f = wfdb.rdsamp(rec_path)
        qc["records"] += 1
        # same-patient proof inside the file: header comment "<subject_id>: N" and the header's own date/time
        hdr_sid = [c.split(":", 1)[1].strip() for c in f.get("comments", []) if "subject_id" in c]
        assert hdr_sid and int(hdr_sid[0]) == int(r.subject_id), (rec_path, hdr_sid)
        h = wfdb.rdheader(rec_path)
        hdr_time = pd.Timestamp.combine(h.base_date, h.base_time)
        assert hdr_time == pd.Timestamp(r.ecg_time), (rec_path, hdr_time, r.ecg_time)
        qc["header_subject_id_and_time_match"] = qc.get("header_subject_id_and_time_match", 0) + 1
        qc["fs_values"][str(f["fs"])] = qc["fs_values"].get(str(f["fs"]), 0) + 1
        if not ec.check_units_mv(f["units"]):
            qc["units_not_mv"] += 1
            raise ValueError(f"{rec_path}: units {f['units']}")
        n_nan = int(np.isnan(sig).sum())
        qc["records_with_nan"] += int(n_nan > 0)
        qc["nan_samples_total"] += n_nan
        sig = ec.reorder_leads(sig, f["sig_name"])
        s100 = ec.to_100hz(sig, f["fs"])
        bpm, method = ec.heart_rate_bpm(s100[:, 1], ec.FS)
        img_path = os.path.join(img_dir, f"{r.subject_id}_{r.study_id}.png").replace("\\", "/")
        ec.render_ecg(s100).save(img_path)
        row = r._asdict()
        row.pop("Index")
        row.update({"ecg_file": rec_path.replace("\\", "/"), "ecg_fs_hz": f["fs"], "ecg_nan_samples": n_nan,
                    "hr_ecg": bpm, "hr_ecg_method": method, "hr_ecg_missing": int(np.isnan(bpm)),
                    "image_path": img_path})
        if mm is not None:
            m = mm[mm.study_id == r.study_id]
            if len(m):
                assert int(m.subject_id.iloc[0]) == int(r.subject_id)
                rr = m.rr_interval.iloc[0]
                row["hr_machine"] = 60000.0 / rr if rr and rr > 0 else np.nan
                row["hr_machine_source_subject_id"] = int(m.subject_id.iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    # ---- the same-patient assertion for every value
    for col in [c for c in out.columns if c.endswith("_source_subject_id")]:
        ok = out[col].isna() | (out[col] == out["subject_id"])
        assert ok.all(), f"{col}: value from another patient"
    order = ["subject_id", "study_id", "ecg_time", "ecg_file", "image_path", "age", "sex", "sex_source_subject_id",
             "sbp", "dbp", "sbp_missing", "dbp_missing", "bp_too_far_flag", "bp_source", "bp_source_subject_id",
             "bp_time", "bp_time_is_date_only", "bp_gap_hours", "bp_nearest_value_even_if_too_far",
             "hr_chart", "hr_chart_missing", "hr_too_far_flag", "hr_source", "hr_source_subject_id", "hr_time",
             "hr_gap_hours", "hr_nearest_value_even_if_too_far",
             "weight", "weight_missing", "weight_too_far_flag", "weight_source", "weight_source_subject_id",
             "weight_time", "weight_time_is_date_only", "weight_gap_hours", "weight_nearest_value_even_if_too_far",
             "height", "height_missing", "height_too_far_flag", "height_source", "height_source_subject_id",
             "height_time", "height_time_is_date_only", "height_gap_hours", "height_nearest_value_even_if_too_far",
             "hr_ecg", "hr_ecg_method", "hr_ecg_missing", "hr_machine", "hr_machine_source_subject_id",
             "ecg_fs_hz", "ecg_nan_samples", "ecg_inside_admission_pm1d", "n_of_bp_weight_height"]
    order = [c for c in order if c in out.columns] + [c for c in out.columns if c not in order]
    out[order].to_csv(os.path.join(mdir, "version_d_cases.csv"), index=False)
    if "hr_machine" in out:
        both = out.hr_ecg.notna() & out.hr_machine.notna()
        d = (out.hr_ecg - out.hr_machine)[both]
        qc["hr_ecg_vs_machine"] = {"n": int(both.sum()), "median_abs_diff_bpm": round(float(d.abs().median()), 1),
                                   "within_10pct": int(((d.abs() / out.hr_machine[both]) <= 0.1).sum())}
        b2 = out.hr_chart.notna() & out.hr_machine.notna()
        qc["hr_chart_vs_machine_median_abs_diff_bpm"] = round(float((out.hr_chart - out.hr_machine)[b2].abs().median()), 1)
    qc["hr_ecg_methods"] = out.hr_ecg_method.value_counts().to_dict()
    qc["same_patient_assertions_passed"] = True
    with open(os.path.join(mdir, "mimic_cases_qc.json"), "w") as f:
        json.dump(qc, f, indent=1)
    print(json.dumps(qc, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
