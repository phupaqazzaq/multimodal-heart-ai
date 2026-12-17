"""Cache PTB-XL 100 Hz signals for the research ECG model, in v1's meta.csv row order.

    python code/research_ecg/build_signal_cache.py

Writes data/ptbxl/cache/signals100_f32.npy (21388, 1000, 12) float32 mV, leads in PTB-XL order
(I, II, III, aVR, aVL, aVF, V1-V6), NaN -> 0. Written by the lead Claude session (AI), 2026-12-14.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/ptbxl/raw/ptb-xl-1.0.3"
OUT = ROOT / "data/ptbxl/cache/signals100_f32.npy"
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def main():
    m = pd.read_csv(ROOT / "data/ptbxl/prepared/meta.csv")
    base = pd.read_csv(ROOT / "data/ptbxl/prepared/meta_base.csv")[["ecg_id", "filename_lr"]]
    m = m.merge(base, on="ecg_id", how="left", validate="one_to_one")
    assert m.filename_lr.notna().all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float32, shape=(len(m), 1000, 12))

    def load(i):
        sig, f = wfdb.rdsamp(str(RAW / m.filename_lr.iloc[i]))
        names = [n.upper() for n in f["sig_name"]]
        assert f["fs"] == 100 and names == LEADS and sig.shape == (1000, 12), (i, f["fs"], names, sig.shape)
        arr[i] = np.nan_to_num(sig, nan=0.0)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(load, range(len(m))))
    arr.flush()
    (OUT.with_suffix(".json")).write_text(json.dumps({"ecg_ids": m.ecg_id.tolist(), "shape": [len(m), 1000, 12]}))
    print("saved", OUT, (len(m), 1000, 12))


if __name__ == "__main__":
    main()
