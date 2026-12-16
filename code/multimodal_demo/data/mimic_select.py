"""MIMIC version D step 1: find demo patients with ECGs and pick one ECG per patient.

Usage:  python -I mimic_select.py <demo_dir> <record_list.csv> <out_dir>
Writes  <out_dir>/version_d_selection.csv  (one chosen ECG per patient, with matched values)
        <out_dir>/version_d_download_list.txt  (relative WFDB paths, .hea and .dat)
        <out_dir>/mimic_values_long.csv  (every candidate value used, with its own subject_id)
        <out_dir>/mimic_select_counts.json

Rules (chosen by the data engineer, stated in data_report.md):
  blood pressure (systolic + diastolic, a pair from one measurement) and heart rate: nearest value
  within 7 days of the ECG time; weight and height: nearest within 365 days. Farther = missing.
  ECG choice per patient: most of {blood pressure, weight, height} available, then heart rate
  available, then the smallest sum of (gap / limit), then the earliest ECG.
Written by the data-engineer agent (AI). Not checked by a human.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

LIMIT_H = {"bp": 7 * 24, "hr": 7 * 24, "weight": 365 * 24, "height": 365 * 24}
PLAUSIBLE = {"sbp": (50, 300), "dbp": (20, 200), "hr": (20, 250), "weight": (20, 300), "height": (120, 230)}
LB_TO_KG, IN_TO_CM = 0.45359237, 2.54
CE_ITEMS = {220179: "sbp", 220180: "dbp", 220045: "hr", 226512: "weight", 224639: "weight", 226730: "height"}
CE_SOURCE = {220179: "chartevents:220179 Non Invasive Blood Pressure systolic",
             220180: "chartevents:220180 Non Invasive Blood Pressure diastolic",
             220045: "chartevents:220045 Heart Rate",
             226512: "chartevents:226512 Admission Weight (Kg)",
             224639: "chartevents:224639 Daily Weight (kg)",
             226730: "chartevents:226730 Height (cm)"}


def load_values(demo):
    """Long table: subject_id, var (bp/hr/weight/height), value(s), time, source, time_is_date_only."""
    rows = []
    omr = pd.read_csv(os.path.join(demo, "hosp/omr.csv.gz"))
    omr["time"] = pd.to_datetime(omr["chartdate"]) + pd.Timedelta(hours=12)  # date only: use midday
    for r in omr.itertuples():
        name = r.result_name
        if name.startswith("Blood Pressure"):
            try:
                s, d = (float(x) for x in str(r.result_value).split("/"))
            except ValueError:
                continue
            rows.append((r.subject_id, "bp", s, d, r.time, f"omr:{name}", 1))
        elif name == "Weight (Lbs)":
            rows.append((r.subject_id, "weight", float(r.result_value) * LB_TO_KG, np.nan, r.time, "omr:Weight (Lbs) x 0.4536", 1))
        elif name == "Height (Inches)":
            rows.append((r.subject_id, "height", float(r.result_value) * IN_TO_CM, np.nan, r.time, "omr:Height (Inches) x 2.54", 1))
    ce = pd.read_csv(os.path.join(demo, "icu/chartevents.csv.gz"),
                     usecols=["subject_id", "charttime", "itemid", "valuenum"])
    ce = ce[ce["itemid"].isin(CE_ITEMS) & ce["valuenum"].notna()].copy()
    ce["time"] = pd.to_datetime(ce["charttime"])
    # Blood pressure: pair systolic and diastolic recorded at the same charttime for the same subject.
    s = ce[ce.itemid == 220179][["subject_id", "time", "valuenum"]].rename(columns={"valuenum": "sbp"})
    d = ce[ce.itemid == 220180][["subject_id", "time", "valuenum"]].rename(columns={"valuenum": "dbp"})
    s = s.groupby(["subject_id", "time"], as_index=False).first()
    d = d.groupby(["subject_id", "time"], as_index=False).first()
    bp = s.merge(d, on=["subject_id", "time"], how="inner")
    for r in bp.itertuples():
        rows.append((r.subject_id, "bp", r.sbp, r.dbp, r.time, "chartevents:220179/220180 Non Invasive Blood Pressure", 0))
    for r in ce[ce.itemid.isin([220045, 226512, 224639, 226730])].itertuples():
        rows.append((r.subject_id, CE_ITEMS[r.itemid], r.valuenum, np.nan, r.time, CE_SOURCE[r.itemid], 0))
    v = pd.DataFrame(rows, columns=["subject_id", "var", "value", "value2", "time", "source", "date_only"])
    # plausibility
    ok = pd.Series(True, index=v.index)
    for var, col, key in [("bp", "value", "sbp"), ("bp", "value2", "dbp"), ("hr", "value", "hr"),
                          ("weight", "value", "weight"), ("height", "value", "height")]:
        lo, hi = PLAUSIBLE[key]
        sel = v["var"] == var
        ok &= ~(sel & ((v[col] < lo) | (v[col] > hi)))
    ok &= ~((v["var"] == "bp") & (v["value"] <= v["value2"]))
    v["implausible"] = (~ok).astype(int)
    return v


def nearest(vals, sid, var, t):
    c = vals[(vals["subject_id"] == sid) & (vals["var"] == var) & (vals["implausible"] == 0)]
    if c.empty:
        return None
    gap = (c["time"] - t).dt.total_seconds() / 3600.0
    i = gap.abs().idxmin()
    r = c.loc[i].to_dict()
    r["gap_h"] = float(gap.loc[i])   # value time minus ECG time (negative = before the ECG)
    return r


def main(demo, rl_path, out):
    os.makedirs(out, exist_ok=True)
    demo_ids = pd.read_csv(os.path.join(demo, "demo_subject_id.csv"))["subject_id"].astype(int)
    pts = pd.read_csv(os.path.join(demo, "hosp/patients.csv.gz"))
    assert set(pts.subject_id) == set(demo_ids)
    rl = pd.read_csv(rl_path)
    rl["ecg_time"] = pd.to_datetime(rl["ecg_time"])
    ecg = rl[rl["subject_id"].isin(demo_ids)].copy()
    vals = load_values(demo)
    vals.to_csv(os.path.join(out, "mimic_values_long.csv"), index=False)

    c = {"record_list_rows": int(len(rl)), "record_list_subjects": int(rl.subject_id.nunique()),
         "demo_subjects": int(len(demo_ids)), "demo_subjects_with_ecg": int(ecg.subject_id.nunique()),
         "demo_ecgs_total": int(len(ecg)),
         "ecgs_per_patient": ecg.groupby("subject_id").size().describe().round(1).to_dict(),
         "values_rows_by_source": vals.groupby("source").size().to_dict(),
         "values_patients_by_var": vals[vals.implausible == 0].groupby("var").subject_id.nunique().to_dict(),
         "values_implausible_by_var": vals.groupby("var").implausible.sum().to_dict(),
         "limits_hours": LIMIT_H, "plausible": PLAUSIBLE}

    # Time-alignment check: is each ECG inside (or within 1 day of) one of the same patient's
    # hospital admissions or ICU stays? This tests that ECG times and clinical times share one clock.
    adm = pd.read_csv(os.path.join(demo, "hosp/admissions.csv.gz"), parse_dates=["admittime", "dischtime"])
    inside = []
    for r in ecg.itertuples():
        a = adm[adm.subject_id == r.subject_id]
        hit = ((a.admittime - pd.Timedelta(days=1) <= r.ecg_time) & (r.ecg_time <= a.dischtime + pd.Timedelta(days=1))).any()
        inside.append(bool(hit))
    ecg["inside_admission_pm1d"] = inside
    c["demo_ecgs_inside_same_patient_admission_pm1day"] = f"{int(sum(inside))} of {len(inside)}"
    c["demo_patients_with_any_ecg_inside_admission"] = int(ecg[ecg.inside_admission_pm1d].subject_id.nunique())

    cand = []
    for r in ecg.itertuples():
        rec = {"subject_id": r.subject_id, "study_id": r.study_id, "ecg_time": r.ecg_time, "path": r.path,
               "inside_admission_pm1d": r.inside_admission_pm1d}
        score, cost = 0, 0.0
        for var in ["bp", "hr", "weight", "height"]:
            n = nearest(vals, r.subject_id, var, r.ecg_time)
            within = n is not None and abs(n["gap_h"]) <= LIMIT_H[var]
            rec[f"{var}_n"] = n
            rec[f"{var}_ok"] = within
            if var != "hr":
                score += int(within)
            if within:
                cost += abs(n["gap_h"]) / LIMIT_H[var]
        rec["score"], rec["cost"] = score, cost
        cand.append(rec)
    cd = pd.DataFrame(cand)
    cd["hr_ok_i"] = cd["hr_ok"].astype(int)
    cd = cd.sort_values(["subject_id", "score", "hr_ok_i", "cost", "ecg_time"], ascending=[True, False, False, True, True])
    best = cd.groupby("subject_id").head(1)

    out_rows = []
    for r in best.itertuples():
        row = {"subject_id": r.subject_id, "study_id": r.study_id, "ecg_time": r.ecg_time, "ecg_path": r.path,
               "ecg_inside_admission_pm1d": int(r.inside_admission_pm1d), "n_of_bp_weight_height": r.score}
        for var, names in [("bp", ["sbp", "dbp"]), ("hr", ["hr_chart"]), ("weight", ["weight"]), ("height", ["height"])]:
            n = getattr(r, f"{var}_n")
            ok = getattr(r, f"{var}_ok")
            vals_ = ([n["value"], n["value2"]] if var == "bp" else [n["value"]]) if n else [np.nan] * len(names)
            for nm, val in zip(names, vals_):
                row[nm] = val if ok else np.nan
                row[f"{nm}_missing"] = int(not ok)
            row[f"{var}_nearest_value_even_if_too_far"] = (f"{n['value']:.1f}" + (f"/{n['value2']:.0f}" if var == "bp" else "")) if n else ""
            row[f"{var}_too_far_flag"] = int(n is not None and not ok)
            row[f"{var}_source"] = n["source"] if n else ""
            row[f"{var}_source_subject_id"] = int(n["subject_id"]) if n else np.nan
            row[f"{var}_time"] = n["time"] if n else pd.NaT
            row[f"{var}_time_is_date_only"] = int(n["date_only"]) if n else np.nan
            row[f"{var}_gap_hours"] = round(n["gap_h"], 2) if n else np.nan
            if n:   # same-patient proof
                assert int(n["subject_id"]) == int(r.subject_id), (var, n["subject_id"], r.subject_id)
        p = pts[pts.subject_id == r.subject_id].iloc[0]
        assert int(p.subject_id) == int(r.subject_id)
        row["age"] = int(p.anchor_age) + (pd.Timestamp(r.ecg_time).year - int(p.anchor_year))
        row["sex"] = {"M": 0, "F": 1}[p.gender]
        row["sex_source_subject_id"] = int(p.subject_id)
        out_rows.append(row)
    sel = pd.DataFrame(out_rows)
    sel.to_csv(os.path.join(out, "version_d_selection.csv"), index=False)
    with open(os.path.join(out, "version_d_download_list.txt"), "w") as f:
        for pth in sel["ecg_path"]:
            f.write(pth + ".hea\n" + pth + ".dat\n")
    c["chosen_ecgs"] = int(len(sel))
    c["chosen_available"] = {k: int((sel[f"{k}_missing"] == 0).sum()) for k in ["sbp", "hr_chart", "weight", "height"]}
    c["chosen_all_four"] = int(((sel[["sbp_missing", "hr_chart_missing", "weight_missing", "height_missing"]] == 0).all(1)).sum())
    c["chosen_score_counts"] = sel["n_of_bp_weight_height"].value_counts().sort_index().to_dict()
    c["chosen_inside_admission_pm1d"] = int(sel["ecg_inside_admission_pm1d"].sum())
    for var in ["bp", "hr", "weight", "height"]:
        ok = sel[{"bp": "sbp_missing", "hr": "hr_chart_missing", "weight": "weight_missing", "height": "height_missing"}[var]] == 0
        g = sel.loc[ok, f"{var}_gap_hours"].abs()
        c[f"gap_hours_abs_{var}"] = g.describe().round(1).to_dict()
    c["age_range"] = [int(sel.age.min()), int(sel.age.max())]
    with open(os.path.join(out, "mimic_select_counts.json"), "w") as f:
        json.dump(c, f, indent=1, default=str)
    print(json.dumps(c, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
