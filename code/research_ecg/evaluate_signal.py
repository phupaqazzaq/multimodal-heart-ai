"""Compare the research ECG model (raw signal) with v1's image models on PTB-XL fold 10.

    python code/research_ecg/evaluate_signal.py

Versions: Asig, Csig, C0sig (fair control), Csig-noDetails, Csig-noECG (runs/research_ecg/results) and v1's A, C
(runs/multimodal_demo/results). Per seed: macro AUROC and macro F1 (per-group thresholds that maximise F1
on the validation fold 9, as v1). Mean over seeds with a 95% range from resampling test PATIENTS 2,000 times
(same resamples for all versions, so differences are paired); seeds won for same-seed pairs.
Writes runs/research_ecg/results/metrics.md and metrics.json. Written by the lead Claude session (AI).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/multimodal_demo/model"))
import common as C  # noqa: E402

R_SIG = ROOT / "runs/research_ecg/results"
R_V1 = ROOT / "runs/multimodal_demo/results"
SRC = {"Asig": R_SIG, "Csig": R_SIG, "C0sig": R_SIG, "Csig-noDetails": R_SIG, "Csig-noECG": R_SIG, "A": R_V1, "C": R_V1}
LABEL = {"A": "v1 ECG image only", "C": "v1 ECG image + details",
         "Asig": "research ECG signal model only", "Csig": "research ECG signal model + details",
         "C0sig": "control: trained exactly as Csig, details always marked missing",
         "Csig-noDetails": "Csig with details left out at test", "Csig-noECG": "Csig with the ECG left out at test"}
PAIRS = [("Csig", "C0sig"), ("C0sig", "Asig"), ("Csig", "Asig"), ("Csig", "Csig-noDetails"), ("Asig", "A"), ("Csig", "C")]
N_BOOT = 2000


def best_thr(y, p):
    c = np.unique(np.round(p, 4))
    tp = ((p[None, :] >= c[:, None]) & (y[None, :] == 1)).sum(1)
    pp = (p[None, :] >= c[:, None]).sum(1)
    f1 = 2 * tp / np.maximum(pp + y.sum(), 1)
    return float(c[int(np.argmax(f1))])


def auroc(y, P):           # P (seeds, n) -> (seeds,)
    pos = y == 1; n1 = pos.sum(); n0 = len(y) - n1
    r = rankdata(P, axis=1)
    return (r[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def f1(y, Yh):
    tp = (Yh * y).sum(1); fp = (Yh * (1 - y)).sum(1); fn = ((1 - Yh) * y).sum(1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def load(v, ref):
    P, Yh, seeds = [], [], []
    for s in range(20):
        f = SRC[v] / f"predictions_{v}_seed{s}.csv"
        fv = SRC[v] / f"val_predictions_{v}_seed{s}.csv"
        if not (f.exists() and fv.exists()):
            continue
        d = pd.read_csv(f).set_index("ecg_id").loc[ref]
        dv = pd.read_csv(fv)
        thr = np.array([best_thr(dv[f"true_{g}"].to_numpy(), dv[f"prob_{g}"].to_numpy()) for g in C.GROUPS])
        p = d[[f"prob_{g}" for g in C.GROUPS]].to_numpy()
        P.append(p.T); Yh.append((p >= thr).T.astype(float)); seeds.append(s)
    return np.array(P), np.array(Yh), seeds        # (seeds, 5, n)


def scores(Y, P, Yh, idx=None):
    if idx is not None:
        Y, P, Yh = Y[:, idx], P[:, :, idx], Yh[:, :, idx]
    au = np.mean([auroc(Y[k], P[:, k]) for k in range(Y.shape[0])], axis=0)
    fs = np.mean([f1(Y[k], Yh[:, k]) for k in range(Y.shape[0])], axis=0)
    return au, fs                                      # each (seeds,)


def main():
    m = C.load_meta()
    te = m[m.split == "test"].sort_values("ecg_id")
    ref = te.ecg_id.to_numpy()
    Y = te[C.GROUPS].to_numpy().T.astype(int)          # (5, n)
    data = {v: load(v, ref) for v in SRC}
    data = {v: d for v, d in data.items() if d[2]}
    rng = np.random.default_rng(0)
    pats = te.patient_id.to_numpy(); up = np.unique(pats)
    rows_of = {p: np.where(pats == p)[0] for p in up}
    boots = [np.concatenate([rows_of[p] for p in rng.choice(up, len(up))]) for _ in range(N_BOOT)]
    res = {"n_test_ecgs": int(len(ref)), "versions": {}, "differences": {}}
    pt, bs = {}, {}
    for v, (P, Yh, seeds) in data.items():
        au, fs = scores(Y, P, Yh)
        pt[v] = (au, fs, seeds)
        b = np.array([[x.mean() for x in scores(Y, P, Yh, i)] for i in boots])   # (boot, 2)
        bs[v] = b
        res["versions"][v] = {"label": LABEL[v], "seeds": seeds,
                              "macro_auroc": {"mean": float(au.mean()), "sd": float(au.std()),
                                              "ci95": np.percentile(b[:, 0], [2.5, 97.5]).round(4).tolist()},
                              "macro_f1": {"mean": float(fs.mean()), "sd": float(fs.std()),
                                           "ci95": np.percentile(b[:, 1], [2.5, 97.5]).round(4).tolist()}}
    for a, b in PAIRS:
        if a not in pt or b not in pt:
            continue
        common = sorted(set(pt[a][2]) & set(pt[b][2]))
        ia = [pt[a][2].index(s) for s in common]; ib = [pt[b][2].index(s) for s in common]
        d = {}
        for j, k in enumerate(["macro_auroc", "macro_f1"]):
            per = pt[a][j][ia] - pt[b][j][ib]
            diff = bs[a][:, j] - bs[b][:, j]
            d[k] = {"mean": float(pt[a][j].mean() - pt[b][j].mean()),
                    "ci95": np.percentile(diff, [2.5, 97.5]).round(4).tolist(),
                    "seeds_won": f"{int((per > 0).sum())} of {len(common)}"}
        res["differences"][f"{a} minus {b}"] = d
    (R_SIG / "metrics.json").write_text(json.dumps(res, indent=1))
    L = ["# Research ECG model (raw signal) vs v1 image models, PTB-XL test fold 10", "",
         f"{res['n_test_ecgs']} test ECGs. Macro = average over the 5 groups. 95% ranges: test patients resampled "
         f"{N_BOOT} times. Asig/Csig: our re-implementation of resnet1d_wang (Strodthoff et al. 2021).", "",
         "| Version | What | Seeds | Macro AUROC (sd) | 95% range | Macro F1 (sd) | 95% range |", "|---|---|---|---|---|---|---|"]
    for v, r in res["versions"].items():
        a_, f_ = r["macro_auroc"], r["macro_f1"]
        L.append(f"| {v} | {r['label']} | {len(r['seeds'])} | {a_['mean']:.3f} ({a_['sd']:.3f}) | {a_['ci95'][0]:.3f} to "
                 f"{a_['ci95'][1]:.3f} | {f_['mean']:.3f} ({f_['sd']:.3f}) | {f_['ci95'][0]:.3f} to {f_['ci95'][1]:.3f} |")
    L += ["", "| Comparison | AUROC difference | 95% range | Seeds won | F1 difference | 95% range | Seeds won |",
          "|---|---|---|---|---|---|---|"]
    for k, d in res["differences"].items():
        a_, f_ = d["macro_auroc"], d["macro_f1"]
        L.append(f"| {k} | {a_['mean']:+.3f} | {a_['ci95'][0]:+.3f} to {a_['ci95'][1]:+.3f} | {a_['seeds_won']} | "
                 f"{f_['mean']:+.3f} | {f_['ci95'][0]:+.3f} to {f_['ci95'][1]:+.3f} | {f_['seeds_won']} |")
    L += ["", "Published for comparison (not rerun by us): resnet1d_wang 0.930 macro AUROC on the same 5 groups "
          "(Strodthoff et al. 2021, signal only)."]
    (R_SIG / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
