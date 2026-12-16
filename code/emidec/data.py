"""EMIDEC loader: heart MRI + ECG finding + patient details for the same patients.

EMIDEC (Lalande et al. 2020, doi 10.3390/data5040089), CC BY-NC-SA 4.0, non-commercial research only.
train/: 100 cases, label in the file name (N = normal, P = pathological), with doctors' outlines.
test/:  50 cases without labels or outlines, so they cannot be scored.
Written by Claude (AI), 2026-12-16.
"""
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/emidec/train/emidec-dataset-1.0.1"
TEST = ROOT / "data/emidec/test/emidec-segmentation-testset-1.0.0"
KEYS = {"sex": "sex", "age": "age", "tobacco": "tobacco", "overweight": "overweight", "arterial": "hypertension",
        "diabetes": "diabetes", "familial": "family", "ecg": "ecg_st", "troponin": "troponin", "killip": "killip",
        "fevg": "lvef", "ntprobnp": "ntprobnp", "gap": "gap_mm"}


def parse(path):
    """One patient's text file -> dict. Unknown or non-numeric values become NaN."""
    row = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1); v = v.strip()
        name = next((n for p, n in KEYS.items() if k.strip().lower().startswith(p)), None)
        if name is None:
            raise ValueError(f"unknown field in {path.name}: {line!r}")
        if v.upper() in ("Y", "N", "M", "F"):
            row[name] = float(v.upper() in ("Y", "M"))
        else:
            n = re.search(r"-?\d+(?:[.,]\d+)?", v)
            row[name] = float(n.group().replace(",", ".")) if n else np.nan
        row[name + "_raw"] = v
    return row


def table(split="train"):
    root = TRAIN if split == "train" else TEST; rows = []
    for f in sorted(root.glob("Case *.txt")):
        cid = f.stem.replace("Case ", ""); r = parse(f); r["id"] = cid
        if split == "train":
            r["y"] = int(cid[0] == "P")
        r["img"] = root / f"Case_{cid}/Images/Case_{cid}.nii.gz"; r["msk"] = root / f"Case_{cid}/Contours/Case_{cid}.nii.gz"
        rows.append(r)
    return pd.DataFrame(rows)


def volume(path):
    n = nib.load(path); return np.asarray(n.dataobj, dtype=np.float32), n.header.get_zooms()
