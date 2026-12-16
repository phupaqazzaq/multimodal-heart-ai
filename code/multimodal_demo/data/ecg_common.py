"""Shared ECG helpers for the multimodal demo (PTB-XL and MIMIC-IV-ECG).

The SAME functions are used for both datasets, so the image and the heart rate
are made the same way:
  - to_100hz():       resample any record to 100 Hz (PTB-XL records100 are already 100 Hz)
  - heart_rate_bpm(): R-peaks on lead II (WFDB gqrs, scipy fallback) -> median RR interval -> bpm
  - render_ecg():     standard printed 12-lead layout, 512 x 256, 8-bit greyscale

Written by the data-engineer agent (AI). Not checked by a human.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import signal as sps

FS = 100                      # working sampling frequency (Hz)
# gqrs expected QRS amplitude and minimum QRS amplitude, in microvolts. WFDB defaults are 750 and 130;
# lowered because the defaults missed every second beat in low-voltage ECGs (see data_report.md A5).
GQRS_QRSA_UV = 300
GQRS_QRSAMIN_UV = 50
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Printed layout: 3 rows x 4 columns of 2.5-second strips, then a 10-second lead II rhythm strip.
GRID = [["I", "aVR", "V1", "V4"],
        ["II", "aVL", "V2", "V5"],
        ["III", "aVF", "V3", "V6"]]
RHYTHM_LEAD = "II"

W, H = 512, 256               # image size in pixels
ROW_H = H // 4                # 64 pixels per row
PX_PER_MV = 16.0              # FIXED voltage scale for every image: one row = 4 mV (+/- 2 mV)
#   (a paper printout uses 10 mm/mV with about 40 mm between rows, i.e. the same 4 mV per row)
STRIP_S = 2.5                 # seconds per grid strip
STRIP_N = int(STRIP_S * FS)   # 250 samples per strip
COL_W = W // 4                # 128 pixels per 2.5 s strip  (51.2 px per second)
TRACE = 0                     # black trace
BACKGROUND = 255              # white paper, no grid

# Lead-name aliases seen in WFDB headers (MIMIC-IV-ECG uses e.g. 'aVR' or 'AVR').
_ALIAS = {name.upper(): name for name in LEADS}


def reorder_leads(sig, sig_names):
    """Return a (n_samples, 12) array in LEADS order. Raises KeyError if a lead is missing."""
    idx = {}
    for i, n in enumerate(sig_names):
        key = _ALIAS.get(str(n).strip().upper())
        if key is not None:
            idx[key] = i
    missing = [l for l in LEADS if l not in idx]
    if missing:
        raise KeyError(f"leads missing: {missing} (have {list(sig_names)})")
    return sig[:, [idx[l] for l in LEADS]]


def to_100hz(sig, fs):
    """Resample (n_samples, n_leads) from fs to 100 Hz with an anti-aliasing polyphase filter."""
    fs = int(round(fs))
    if fs == FS:
        return sig.astype(np.float32)
    g = np.gcd(fs, FS)
    sig = np.nan_to_num(sig, nan=0.0)   # resample_poly cannot take NaN; NaNs are counted by the caller
    return sps.resample_poly(sig, FS // g, fs // g, axis=0).astype(np.float32)


# --------------------------------------------------------------------------- heart rate
def _scipy_rpeaks(x, fs):
    """Fallback R-peak detector: 5-15 Hz band-pass, squared, peaks at least 0.25 s apart
    and above 30 % of the 98th percentile of the squared signal."""
    b, a = sps.butter(2, [5 / (fs / 2), min(15 / (fs / 2), 0.99)], btype="band")
    y = sps.filtfilt(b, a, x) ** 2
    thr = 0.3 * np.percentile(y, 98)
    peaks, _ = sps.find_peaks(y, height=thr, distance=int(0.25 * fs))
    return peaks


def heart_rate_bpm(lead2, fs=FS):
    """Heart rate from lead II.

    Method: wfdb.processing.gqrs_detect (the WFDB "gqrs" QRS detector; signal given in mV,
    adc_gain=1000 so it works in microvolts as it expects) finds R-peaks; the median RR interval
    (seconds) gives bpm = 60 / median_RR. If gqrs raises an error or finds fewer than 3 peaks,
    the scipy fallback above is used. The result is a failure (NaN) if there are still fewer
    than 3 peaks or the rate is outside 20-250 bpm.
    Why not wfdb xqrs_detect: tested on the first 300 PTB-XL records at 100 Hz, xqrs disagreed
    by more than 10 % with both other detectors on 95 of 300 (for example 176 bpm on ecg_id 1,
    a normal sinus rhythm of about 64 bpm), while gqrs and scipy disagreed on 11 of 300.
    Returns (bpm or nan, method) with method in {"gqrs", "scipy", "fail"}.
    """
    import wfdb.processing as wp
    x = np.nan_to_num(np.asarray(lead2, dtype=np.float64), nan=0.0)
    if np.ptp(x) < 1e-6:
        return float("nan"), "fail"
    method = "gqrs"
    try:
        peaks = np.asarray(wp.gqrs_detect(sig=x, fs=fs, adc_gain=1000, adc_zero=0,
                                            QRSa=GQRS_QRSA_UV, QRSamin=GQRS_QRSAMIN_UV), dtype=int)
    except Exception:
        peaks = np.array([], dtype=int)
    if len(peaks) < 3:
        method = "scipy"
        peaks = _scipy_rpeaks(x, fs)
    if len(peaks) < 3:
        return float("nan"), "fail"
    rr = np.diff(np.sort(peaks)) / fs
    bpm = 60.0 / float(np.median(rr))
    if not (20.0 <= bpm <= 250.0):
        return float("nan"), "fail"
    return bpm, method


# --------------------------------------------------------------------------- image
def _y(values_mv, row):
    """Millivolts -> pixel rows, centred in the row.

    Changed by the lead after the early review (2026-12-14): tall waves may now run into the
    neighbouring row, as on a paper printout, and are clipped only at the image edge.
    Before, they were clipped at the row edge (+/- 2 mV), which cut 84 % of hypertrophy ECGs.
    """
    top = row * ROW_H
    mid = top + ROW_H / 2.0
    y = mid - values_mv * PX_PER_MV
    return np.clip(y, 0, H - 1)


def render_ecg(sig100):
    """Draw a (n_samples>=1000, 12) 100 Hz signal in mV (LEADS order) as a 512x256 'L' image.

    Each strip has its own median removed (moves the baseline to the row centre; it does
    not change the voltage scale). NaN samples are drawn at the baseline.
    """
    sig = np.asarray(sig100, dtype=np.float64)
    if sig.shape[0] < 4 * STRIP_N:
        sig = np.vstack([sig, np.zeros((4 * STRIP_N - sig.shape[0], sig.shape[1]))])
    img = Image.new("L", (W, H), BACKGROUND)
    d = ImageDraw.Draw(img)
    li = {l: i for i, l in enumerate(LEADS)}
    xs_strip = np.arange(STRIP_N) * (COL_W / STRIP_N)
    for r, row_leads in enumerate(GRID):
        for c, lead in enumerate(row_leads):
            seg = sig[c * STRIP_N:(c + 1) * STRIP_N, li[lead]]
            seg = np.nan_to_num(seg - np.nanmedian(seg) if np.isfinite(seg).any() else seg * 0, nan=0.0)
            ys = _y(seg, r)
            xs = c * COL_W + xs_strip
            d.line(list(zip(xs.tolist(), ys.tolist())), fill=TRACE, width=1)
            if c > 0:   # small lead-change mark, as on a printed ECG
                top = r * ROW_H
                d.line([(c * COL_W, top + ROW_H * 0.375), (c * COL_W, top + ROW_H * 0.625)], fill=TRACE, width=1)
    seg = sig[:4 * STRIP_N, li[RHYTHM_LEAD]]
    seg = np.nan_to_num(seg - np.nanmedian(seg) if np.isfinite(seg).any() else seg * 0, nan=0.0)
    ys = _y(seg, 3)
    xs = np.arange(4 * STRIP_N) * (W / (4 * STRIP_N))
    d.line(list(zip(xs.tolist(), ys.tolist())), fill=TRACE, width=1)
    return img


def check_units_mv(units):
    """True if every channel's unit is millivolts."""
    return all(str(u).strip().lower() == "mv" for u in units)


def heart_rate_scipy_check(lead2, fs=FS):
    """Second opinion for quality control only (not used as the value): scipy detector bpm."""
    x = np.nan_to_num(np.asarray(lead2, dtype=np.float64), nan=0.0)
    if np.ptp(x) < 1e-6:
        return float("nan")
    p = _scipy_rpeaks(x, fs)
    return 60.0 / float(np.median(np.diff(p) / fs)) if len(p) >= 3 else float("nan")
