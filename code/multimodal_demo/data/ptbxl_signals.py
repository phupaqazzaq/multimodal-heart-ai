"""PTB-XL step 2: read 100 Hz records, compute heart rate from lead II, draw the ECG image.

Usage:  python -I ptbxl_signals.py <ptbxl_root> <meta_base.csv> <img_dir> <hr_dir> <start> <end> [workers]
  processes rows start..end-1 of meta_base.csv; writes <hr_dir>/hr_<start>_<end>.csv
  and <img_dir>/<ecg_id>.png. Safe to re-run (overwrites).
Written by the data-engineer agent (AI). Not checked by a human.
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import wfdb                   # noqa: E402
import ecg_common as ec       # noqa: E402

ROOT = IMG = None
warnings.filterwarnings("ignore", category=DeprecationWarning)  # wfdb.rdsamp deprecation notice


def _init(root, img):
    global ROOT, IMG
    ROOT, IMG = root, img


def work(args):
    ecg_id, fn = args
    try:
        sig, f = wfdb.rdsamp(os.path.join(ROOT, fn))
        if int(round(f["fs"])) != 100:
            raise ValueError(f"fs={f['fs']}")
        if not ec.check_units_mv(f["units"]):
            raise ValueError(f"units={f['units']}")
        n_nan = int(np.isnan(sig).sum())
        sig = ec.reorder_leads(sig, f["sig_name"])
        bpm, method = ec.heart_rate_bpm(sig[:, 1], ec.FS)
        bpm_check = ec.heart_rate_scipy_check(sig[:, 1], ec.FS)
        ec.render_ecg(sig).save(os.path.join(IMG, f"{ecg_id}.png"), optimize=False)
        return ecg_id, bpm, method, bpm_check, n_nan, ""
    except Exception as e:  # recorded, not hidden
        return ecg_id, float("nan"), "fail", float("nan"), -1, repr(e)[:200]


def main(root, meta, img, hrdir, start, end, workers=6):
    os.makedirs(img, exist_ok=True)
    os.makedirs(hrdir, exist_ok=True)
    m = pd.read_csv(meta).iloc[start:end]
    jobs = list(zip(m["ecg_id"].tolist(), m["filename_lr"].tolist()))
    t = time.time()
    with Pool(workers, initializer=_init, initargs=(root, img)) as p:
        res = p.map(work, jobs, chunksize=16)
    dt = time.time() - t
    out = pd.DataFrame(res, columns=["ecg_id", "hr", "hr_method", "hr_scipy_check", "n_nan", "error"])
    out.to_csv(os.path.join(hrdir, f"hr_{start:05d}_{end:05d}.csv"), index=False)
    print(f"rows {start}-{end}: {len(out)} done in {dt:.1f} s ({dt / max(len(out), 1) * 1000:.1f} ms each), "
          f"hr methods {out['hr_method'].value_counts().to_dict()}, errors {int((out['error'] != '').sum())}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7]) if len(a) > 7 else 6)
