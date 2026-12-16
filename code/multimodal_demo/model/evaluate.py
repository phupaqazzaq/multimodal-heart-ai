"""Evaluate the multimodal demo from the saved prediction files (no model needed).

  python evaluate.py [--results DIR] [--n-boot 2000] [--boot-seed 20261214] [--partial]

Reads predictions_<name>_seed<k>.csv (test, fold 10) and val_predictions_<name>_seed<k>.csv (fold 9)
for name in A, B, Bflags, C, C-noHW, C-noDetails, C-noECG and seeds 0, 1, 2.
Writes metrics.json and metrics.md in the results folder.

Metrics: macro AUROC, per-group AUROC, macro F1 (per-group thresholds chosen on each seed's
validation predictions, maximising F1 there). Point value = mean over each version's seeds on the full test set.
Seeds are found per version from the files present (lead, after the final review: A and C have 8 seeds,
B and B-flags 3). Section 2b adds a seed-aware comparison (paired over seeds, and a bootstrap over both
seeds and test patients), because the final review found the patient-only range ignores training randomness.
95% ranges: bootstrap over test PATIENTS (all ECGs of a drawn patient go in), statistic = the
seed-averaged metric; paired differences use the same resamples.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

NAMES = ["A", "B", "Bflags", "C", "C-noHW", "C-noDetails", "C-noECG"]
LABEL = {
    "A": "A: ECG image only",
    "B": "B: age, sex, height, weight (+ missing flags)",
    "Bflags": "B-flags: only the 4 missing flags of B",
    "C": "C: ECG image + all patient details",
    "C-noHW": "C with height and weight removed",
    "C-noDetails": "C with all patient details removed",
    "C-noECG": "C with the ECG removed",
}
DIFFS = [("C", "A"), ("C", "B"), ("B", "Bflags"), ("C-noHW", "C"), ("C-noDetails", "C"), ("C-noECG", "C"),
         ("C-noDetails", "A"), ("C-noECG", "B")]
SEEDS = [0, 1, 2]          # fallback only
SEEDS_BY = {}              # version -> seeds found
SEED_AWARE = [("C", "A"), ("C", "C-noDetails")]


def seeds_for(res, n):
    ks = sorted(int(f.stem.rsplit("seed", 1)[1]) for f in res.glob(f"predictions_{n}_seed*.csv"))
    return [k for k in ks if (res / f"val_predictions_{n}_seed{k}.csv").exists()]


# ---------------------------------------------------------------- weighted (bootstrap) metrics
def auroc_weighted(W, y, s):
    """AUROC for every row of weights W (B, N): Mann-Whitney with ties counted 1/2.
    Integer weights = number of copies of each ECG in a bootstrap resample."""
    order = np.argsort(s, kind="mergesort")
    s_s, y_s, Ws = s[order], y[order].astype(np.float64), W[:, order]
    start = np.r_[True, s_s[1:] != s_s[:-1]]
    gid = np.cumsum(start) - 1
    starts = np.flatnonzero(start)
    ends = np.r_[starts[1:], len(s_s)]
    Wp = Ws * y_s
    Cn = np.zeros((W.shape[0], len(s_s) + 1))
    np.cumsum(Ws * (1.0 - y_s), axis=1, out=Cn[:, 1:])
    below = Cn[:, starts[gid]]
    equal = Cn[:, ends[gid]] - below
    num = (Wp * (below + 0.5 * equal)).sum(1)
    den = Wp.sum(1) * Cn[:, -1]
    return num / den


def f1_weighted(W, y, pred):
    tp = W @ (y * pred); fp = W @ ((1 - y) * pred); fn = W @ (y * (1 - pred))
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1), 0)[:-1]
    return float(thr[int(np.argmax(f1))])


def self_test(rng):
    """Check the fast weighted AUROC against sklearn (with ties and with duplicated rows)."""
    y = rng.integers(0, 2, 300).astype(float); s = np.round(rng.random(300), 1)   # many ties
    assert abs(auroc_weighted(np.ones((1, 300)), y, s)[0] - roc_auc_score(y, s)) < 1e-12
    w = rng.integers(0, 3, 300)
    rep = np.repeat(np.arange(300), w)
    assert abs(auroc_weighted(w[None, :].astype(float), y, s)[0] - roc_auc_score(y[rep], s[rep])) < 1e-12
    pred = (s > 0.5).astype(float)
    from sklearn.metrics import f1_score
    assert abs(f1_weighted(w[None, :].astype(float), y, pred)[0] - f1_score(y[rep], pred[rep])) < 1e-12


# ---------------------------------------------------------------- loading and checks
def load_preds(path, ref, kind):
    d = pd.read_csv(path)
    assert d["ecg_id"].is_unique, f"{path}: duplicate ecg_id"
    assert set(d["ecg_id"]) == set(ref["ecg_id"]) and len(d) == len(ref), \
        f"{path}: ecg_id set differs from fold {'10' if kind == 'test' else '9'}"
    d = d.set_index("ecg_id").loc[ref["ecg_id"]].reset_index()
    assert (d["patient_id"].to_numpy() == ref["patient_id"].to_numpy()).all(), f"{path}: patient_id mismatch"
    for g in C.GROUPS:
        assert (d[f"true_{g}"].to_numpy() == ref[g].to_numpy()).all(), f"{path}: labels differ from meta.csv"
    P = d[[f"prob_{g}" for g in C.GROUPS]].to_numpy(dtype=np.float64)
    assert np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all(), f"{path}: bad probabilities"
    return P


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.RESULTS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261214)
    ap.add_argument("--partial", action="store_true", help="skip versions whose files are missing (testing only)")
    a = ap.parse_args()
    res = Path(a.results)
    rng = np.random.default_rng(a.boot_seed)
    self_test(np.random.default_rng(0))

    m = C.load_meta()
    te = m[m["strat_fold"] == 10].reset_index(drop=True)
    va = m[m["strat_fold"] == 9].reset_index(drop=True)
    Yt = te[C.GROUPS].to_numpy().astype(np.float64)
    Yv = va[C.GROUPS].to_numpy().astype(np.float64)

    # ---- load every prediction file; check ecg_id sets
    preds, names, missing = {}, [], []
    for n in NAMES:
        SEEDS_BY[n] = seeds_for(res, n)
        files = [(res / f"predictions_{n}_seed{k}.csv", res / f"val_predictions_{n}_seed{k}.csv") for k in SEEDS_BY[n]]
        if not files or not all(f.exists() and v.exists() for f, v in files):
            missing.append(n)
            continue
        preds[n] = [(load_preds(f, te, "test"), load_preds(v, va, "val")) for f, v in files]
        names.append(n)
    if missing and not a.partial:
        sys.exit(f"missing prediction files for: {missing} (use --partial only for testing)")
    print(f"loaded {len(names)} versions, seeds {SEEDS_BY}; every test file has exactly the "
          f"{len(te)} fold-10 ECGs, every validation file the {len(va)} fold-9 ECGs")

    # ---- training settings, for the report
    summaries = {}
    for n in ["A", "B", "Bflags", "C"]:
        for k in SEEDS_BY.get(n, []):
            p = res / f"train_summary_{n}_seed{k}.json"
            if p.exists():
                summaries[f"{n}_seed{k}"] = json.loads(p.read_text())
    smoke = any(s["args"].get("limit_train", 0) for s in summaries.values())

    # ---- bootstrap weights over test patients
    pats, pidx = np.unique(te["patient_id"].to_numpy(), return_inverse=True)
    draws = rng.integers(0, len(pats), size=(a.n_boot, len(pats)))
    counts = np.stack([np.bincount(r, minlength=len(pats)) for r in draws]).astype(np.float64)
    W = counts[:, pidx]                                  # (n_boot, n_test_ecgs)
    ones = np.ones((1, len(te)))

    out = {"settings": {"n_boot": a.n_boot, "boot_seed": a.boot_seed, "seeds": SEEDS_BY,
                        "n_test_ecgs": int(len(te)), "n_test_patients": int(len(pats)),
                        "n_val_ecgs": int(len(va)), "smoke_test": bool(smoke),
                        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "statistic": "mean over seeds of each metric; 95% range = 2.5th-97.5th percentile "
                                     "of the bootstrap over test patients",
                        "f1_thresholds": "per seed and group, the threshold maximising F1 on that seed's "
                                         "validation (fold 9) predictions under the same input condition"},
           "versions": {}, "differences": {}, "training": {}}
    boot = {}
    boot_seed_macro = {}   # version -> {seed: (n_boot,) macro AUROC of that seed alone}
    for n in names:
        per_seed, b_auc, b_f1 = [], [], []
        for k, (Pt, Pv) in enumerate(preds[n]):
            thr = [best_threshold(Yv[:, j], Pv[:, j]) for j in range(5)]
            pred = (Pt >= np.array(thr)).astype(np.float64)
            auc_full = [roc_auc_score(Yt[:, j], Pt[:, j]) for j in range(5)]
            f1_full = [float(f1_weighted(ones, Yt[:, j], pred[:, j])[0]) for j in range(5)]
            per_seed.append({"seed": SEEDS_BY[n][k], "macro_auroc": float(np.mean(auc_full)),
                             "auroc": dict(zip(C.GROUPS, auc_full)),
                             "macro_f1": float(np.mean(f1_full)), "f1": dict(zip(C.GROUPS, f1_full)),
                             "thresholds": dict(zip(C.GROUPS, thr))})
            b_auc.append(np.stack([auroc_weighted(W, Yt[:, j], Pt[:, j]) for j in range(5)], 1))
            boot_seed_macro.setdefault(n, {})[SEEDS_BY[n][k]] = b_auc[-1].mean(1)
            b_f1.append(np.stack([f1_weighted(W, Yt[:, j], pred[:, j]) for j in range(5)], 1))
        b_auc = np.mean(b_auc, 0); b_f1 = np.mean(b_f1, 0)            # seed-averaged, (n_boot, 5)
        boot[n] = {"macro_auroc": b_auc.mean(1), "macro_f1": b_f1.mean(1),
                   **{f"auroc_{g}": b_auc[:, j] for j, g in enumerate(C.GROUPS)},
                   **{f"f1_{g}": b_f1[:, j] for j, g in enumerate(C.GROUPS)}}
        ms = np.array([s["macro_auroc"] for s in per_seed]); fs = np.array([s["macro_f1"] for s in per_seed])
        v = {"label": LABEL[n],
             "macro_auroc": {"mean": float(ms.mean()), "sd_over_seeds": float(ms.std(ddof=1)),
                             "per_seed": ms.tolist(), "ci95": pct(boot[n]["macro_auroc"])},
             "macro_f1": {"mean": float(fs.mean()), "sd_over_seeds": float(fs.std(ddof=1)),
                          "per_seed": fs.tolist(), "ci95": pct(boot[n]["macro_f1"])},
             "auroc": {}, "f1": {}, "per_seed": per_seed}
        for g in C.GROUPS:
            for met in ["auroc", "f1"]:
                vals = np.array([s[met][g] for s in per_seed])
                v[met][g] = {"mean": float(vals.mean()), "sd_over_seeds": float(vals.std(ddof=1)),
                             "ci95": pct(boot[n][f"{met}_{g}"])}
        out["versions"][n] = v

    for x, y in DIFFS:
        if x not in boot or y not in boot:
            continue
        d = {}
        for met in ["macro_auroc", "macro_f1"] + [f"auroc_{g}" for g in C.GROUPS]:
            if met.startswith("auroc_"):
                g = met[6:]; pt = out["versions"][x]["auroc"][g]["mean"] - out["versions"][y]["auroc"][g]["mean"]
            else:
                pt = out["versions"][x][met]["mean"] - out["versions"][y][met]["mean"]
            lo, hi = pct(boot[x][met] - boot[y][met])
            d[met] = {"diff": float(pt), "ci95": [lo, hi], "excludes_0": bool(lo > 0 or hi < 0)}
        out["differences"][f"{x} minus {y}"] = d

    # ---- seed-aware comparison (lead, after the final review)
    from scipy import stats
    srng = np.random.default_rng(a.boot_seed + 1)
    out["seed_aware"] = {}
    for x, y in SEED_AWARE:
        if x not in out["versions"] or y not in out["versions"]:
            continue
        common = sorted(set(SEEDS_BY[x]) & set(SEEDS_BY[y]))
        px = {s_["seed"]: s_["macro_auroc"] for s_ in out["versions"][x]["per_seed"]}
        py = {s_["seed"]: s_["macro_auroc"] for s_ in out["versions"][y]["per_seed"]}
        dif = np.array([px[k] - py[k] for k in common])
        t = stats.ttest_rel([px[k] for k in common], [py[k] for k in common]) if len(common) > 1 else None
        bx = np.stack([boot_seed_macro[x][k] for k in common]); by = np.stack([boot_seed_macro[y][k] for k in common])
        pick = srng.integers(0, len(common), size=(a.n_boot, len(common)))      # resample seed pairs too
        cols = np.arange(a.n_boot)[:, None]
        two = (bx.T[cols, pick] - by.T[cols, pick]).mean(1)
        out["seed_aware"][f"{x} minus {y}"] = {
            "seeds": common, "per_seed_diff": dif.tolist(), "mean_diff": float(dif.mean()),
            "sd_diff": float(dif.std(ddof=1)) if len(dif) > 1 else None,
            "n_seeds_positive": int((dif > 0).sum()),
            "paired_t": float(t.statistic) if t else None, "paired_p": float(t.pvalue) if t else None,
            "ci95_seeds_and_patients": pct(two), "share_le_0": float((two <= 0).mean())}

    for key, s in summaries.items():
        out["training"][key] = {k: s.get(k) for k in ["best_epoch", "best_val_macro_auroc", "total_seconds",
                                                       "gpu_peak_reserved_MiB", "git_commit"]}
        out["training"][key]["epochs"] = s["args"]["epochs"]; out["training"][key]["batch"] = s["args"]["batch"]
        out["training"][key]["limit_train"] = s["args"].get("limit_train", 0)

    (res / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (res / "metrics.md").write_text(make_md(out, names), encoding="utf-8")
    print(f"wrote {res / 'metrics.json'} and {res / 'metrics.md'}")
    for n in names:
        v = out["versions"][n]["macro_auroc"]
        print(f"  {n:12s} macro AUROC {v['mean']:.4f} (sd {v['sd_over_seeds']:.4f}) 95% {v['ci95'][0]:.4f}-{v['ci95'][1]:.4f}")
    for k, d in out["differences"].items():
        dd = d["macro_auroc"]
        print(f"  {k:24s} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}] excludes 0: {dd['excludes_0']}")


def f3(x): return f"{x:.3f}"
def rng3(c): return f"{c[0]:.3f} to {c[1]:.3f}"
def sgn(x): return f"{x:+.3f}"


def make_md(o, names):
    s = o["settings"]
    L = ["# Results: multimodal demo (versions A, B, B-flags and C side by side)", "",
         f"Written by `code/multimodal_demo/model/evaluate.py` on {s['date']} from the saved prediction files in "
         "this folder (`predictions_*.csv`, `val_predictions_*.csv`). AI-generated; not checked by a human.", ""]
    if s["smoke_test"]:
        L += ["> **SMOKE TEST ONLY.** These models were trained for 1 epoch on a few hundred ECGs to test the code. "
              "The numbers below mean nothing.", ""]
    L += ["**Abbreviations.** Electrocardiogram (ECG). Area under the receiver operating characteristic curve "
          "(AUROC): 0.5 = guessing, 1.0 = perfect; *macro* = the average over the 5 groups. F1 score: balance of "
          "catching true cases and avoiding false alarms, 0 to 1, at a yes/no threshold chosen on the validation "
          "set (fold 9), never on the test set.", "",
          "**The 5 diagnostic groups:** normal ECG; myocardial infarction (heart attack); ST/T change (an abnormal "
          "pattern in the recovery part of each heartbeat); conduction disturbance (a problem in the heart's "
          "electrical wiring); hypertrophy (thickened heart muscle).", "",
          f"**Test set:** PTB-XL fold 10, {s['n_test_ecgs']:,} ECGs from {s['n_test_patients']:,} patients, the same "
          "for every version (checked in code: every prediction file has exactly these ECGs). Each number is the "
          f"mean over the training seeds of that version ({', '.join(f'{k}: {len(v)}' for k, v in s['seeds'].items() if not k.startswith('C-'))}). **95% range** = bootstrap over test patients "
          f"({s['n_boot']:,} resamples, all ECGs of a drawn patient included, seed {s['boot_seed']}). "
          "*sd* = spread (standard deviation) over the seeds.", "",
          "## 1. Versions side by side", "",
          "| Version | Inputs | Macro AUROC (sd) | 95% range | Macro F1 (sd) | 95% range |",
          "|---|---|---|---|---|---|"]
    for n in names:
        v = o["versions"][n]
        if n.startswith("C-"):
            continue
        L.append(f"| {n} | {v['label'].split(': ', 1)[-1]} | {f3(v['macro_auroc']['mean'])} ({v['macro_auroc']['sd_over_seeds']:.3f}) | "
                 f"{rng3(v['macro_auroc']['ci95'])} | {f3(v['macro_f1']['mean'])} ({v['macro_f1']['sd_over_seeds']:.3f}) | "
                 f"{rng3(v['macro_f1']['ci95'])} |")
    L += ["", "⚠ Context only, not comparable: Strodthoff et al. 2021 report macro AUROC **0.930** for the same 5 groups "
          "on the same fold 10 with the best single model on the **raw electrical signal** (`resnet1d_wang`; "
          "see `runs/multimodal_demo/candidates.md`). Our models see a 512 x 256 picture of the ECG instead, so a "
          "lower score is expected. ⚠ Not rerun by us.", "",
          "## 2. Does combining help? Paired differences on the same resampled patients", "",
          "| Comparison | Macro AUROC difference | 95% range | Range excludes 0? | Macro F1 difference | 95% range |",
          "|---|---|---|---|---|---|"]
    for k, d in o["differences"].items():
        a, f = d["macro_auroc"], d["macro_f1"]
        L.append(f"| {k} | {sgn(a['diff'])} | {sgn(a['ci95'][0])} to {sgn(a['ci95'][1])} | "
                 f"{'**yes**' if a['excludes_0'] else 'no'} | {sgn(f['diff'])} | {sgn(f['ci95'][0])} to {sgn(f['ci95'][1])} |")
    L += ["", "How to read it: these ranges cover only the luck of which test patients were drawn, for the trained "
          "models we have. They do **not** cover training randomness (a different seed gives a slightly different "
          "model). Section 2b covers both. Also note that C is trained with modality dropout and A is not, so "
          "\"C minus A\" compares two training recipes, not only \"with vs without details\". \"B minus B-flags\" shows how much of B comes "
          "from the actual body measurements rather than from *which* measurements are missing (in PTB-XL, missing "
          "height and weight mostly reflect the recording site, not the patient).", "",
          ""]
    if o.get("seed_aware"):
        L += ["## 2b. Seed-aware comparison (added after the final review)", "",
              "Each seed gives one trained model. Here the difference is computed per seed on the full test set, then "
              "tested over seeds (paired t-test), and a 95% range is drawn by resampling both the seeds and the test "
              "patients.", "",
              "| Comparison | Seeds | Mean difference | Per-seed differences | Seeds above 0 | Paired t-test p | 95% range (seeds and patients) |",
              "|---|---|---|---|---|---|---|"]
        for k, d in o["seed_aware"].items():
            L.append(f"| {k} | {len(d['seeds'])} | {sgn(d['mean_diff'])} | {', '.join(f'{v:+.4f}' for v in d['per_seed_diff'])} | "
                     f"{d['n_seeds_positive']} of {len(d['seeds'])} | {d['paired_p']:.3f} | "
                     f"{sgn(d['ci95_seeds_and_patients'][0])} to {sgn(d['ci95_seeds_and_patients'][1])} |")
        L += ["", "\"C minus C-noDetails\" compares the same trained C models with and without the patient details, so "
              "the training recipe is identical; the details here include heart rate (measured from the ECG) and the "
              "missing flags (which partly track the recording site).", ""]
    L += ["## 3. Per-group AUROC (mean over seeds; 95% range below)", ""]
    groups_hdr = "| Group | " + " | ".join(n for n in names if not n.startswith("C-")) + " |"
    L += [groups_hdr, "|---|" + "---|" * len([n for n in names if not n.startswith("C-")])]
    for g in C.GROUPS:
        cells = [f"{f3(o['versions'][n]['auroc'][g]['mean'])}<br>({rng3(o['versions'][n]['auroc'][g]['ci95'])})"
                 for n in names if not n.startswith("C-")]
        L.append(f"| {C.GROUP_NAMES[g]} | " + " | ".join(cells) + " |")
    if "C minus A" in o["differences"]:
        L += ["", "Per-group difference C minus A (AUROC): " + "; ".join(
            f"{C.GROUP_NAMES[g]} {sgn(o['differences']['C minus A'][f'auroc_{g}']['diff'])} "
            f"({sgn(o['differences']['C minus A'][f'auroc_{g}']['ci95'][0])} to "
            f"{sgn(o['differences']['C minus A'][f'auroc_{g}']['ci95'][1])})" for g in C.GROUPS) + "."]
    L += ["", "## 4. Missing inputs: the trained C models with inputs removed (C-missing test)", "",
          "Removed inputs are set exactly as during training: values 0 and their missing flags 1; a removed ECG "
          "is replaced by zeros plus the \"ECG missing\" indicator. F1 thresholds come from the validation set "
          "under the same condition.", "",
          "| Test condition | Macro AUROC (sd) | 95% range | Change vs full C | 95% range of change | Macro F1 |",
          "|---|---|---|---|---|---|"]
    for n in ["C", "C-noHW", "C-noDetails", "C-noECG"]:
        if n not in o["versions"]:
            continue
        v = o["versions"][n]
        if n == "C":
            ch, chr_ = "-", "-"
        else:
            d = o["differences"].get(f"{n} minus C", {}).get("macro_auroc")
            ch, chr_ = (sgn(d["diff"]), f"{sgn(d['ci95'][0])} to {sgn(d['ci95'][1])}") if d else ("-", "-")
        L.append(f"| {v['label']} | {f3(v['macro_auroc']['mean'])} ({v['macro_auroc']['sd_over_seeds']:.3f}) | "
                 f"{rng3(v['macro_auroc']['ci95'])} | {ch} | {chr_} | {f3(v['macro_f1']['mean'])} |")
    L += ["", "⚠ Removing height and weight also sets their missing flags to 1, and those flags partly track the "
          "recording site (see B-flags), so this row mixes both effects.", "",
          "## 5. Training runs", "", "| Run | Epochs | Batch | Best epoch (validation) | Validation macro AUROC | Minutes | GPU memory peak (MiB) |",
          "|---|---|---|---|---|---|---|"]
    for k, t in o["training"].items():
        L.append(f"| {k} | {t['epochs']} | {t['batch']} | {t['best_epoch']} | {t['best_val_macro_auroc']:.4f} | "
                 f"{(t['total_seconds'] or 0) / 60:.1f} | {t['gpu_peak_reserved_MiB']:.0f} |")
    L += ["", "Every number here is in `metrics.json` (same folder), including per-seed values, F1 thresholds and "
          "per-group F1."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
