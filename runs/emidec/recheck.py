"""Independent recount of the main EMIDEC scores from the saved predictions, plus: what do ultrasound (LVEF) and blood tests add?
Processor only. Extra check made after the results were seen, so it is exploratory. Written by Claude (AI), 2026-12-16."""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "code/emidec")); import data as D
d = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "runs/emidec/predictions/rep*_fold*.csv")) if re.match(r"rep\d", Path(f).name)])
t = D.table("train"); t["troponin"] = np.log10(t.troponin); t["ntprobnp"] = np.log10(t.ntprobnp)
for k in (1, 2, 3): t[f"tob{k}"] = (t.tobacco == k).astype(float)
idc = "id" if "id" in t else t.columns[0]; t = t.set_index(idc)
bed = ["ecg_st", "age", "sex", "tob1", "tob2", "tob3", "overweight", "hypertension", "diabetes", "family"]
S = {"LR bed": bed, "LR bed+ultrasound": bed + ["lvef"], "LR bed+blood": bed + ["troponin", "ntprobnp"], "LR bed+troponin": bed + ["troponin"], "LR all": bed + ["troponin", "ntprobnp", "killip", "lvef"], "LR all no ultrasound": bed + ["troponin", "ntprobnp", "killip"], "LR ultrasound only": ["lvef"], "LR troponin only": ["troponin"]}
out = []
for (r, f), g in d.groupby(["rep", "fold"]):
    te = g.id.tolist(); tr = [i for i in t.index if i not in set(te)]; g = g.copy(); ytr = d[d.rep == r].set_index("id").y.loc[tr]
    for n, c in S.items():
        X = t[c].astype(float); mu, sd = X.loc[tr].mean(), X.loc[tr].std() + 1e-9
        g[n] = LogisticRegression(C=1.0, max_iter=2000).fit(((X.loc[tr] - mu) / sd).values, ytr).predict_proba(((X.loc[te] - mu) / sd).values)[:, 1]
    out.append(g)
d = pd.concat(out); d["avg_mri_all"] = (d.mri + d.lr_all) / 2; ids = sorted(d.id.unique()); y = d.drop_duplicates("id").set_index("id").y.loc[ids].to_numpy()
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
P = {c: np.stack([g.set_index("id")[c].loc[ids].to_numpy() for _, g in d.groupby("rep")]) for c in [*S, "lr_all", "mri", "mri_ecg", "mri_bed", "mri_all", "scar_mri", "avg_mri_all"]}
for c in P: print(f"{c:24s}{np.mean([auc(y, p) for p in P[c]]):.3f}")
rng = np.random.default_rng(1); B = [(rng.integers(0, 100, 100), rng.integers(0, 5, 5)) for _ in range(2000)]; B = [b for b in B if 0 < y[b[0]].sum() < 100]
for a, b in [("mri_bed", "mri"), ("mri_all", "mri"), ("mri_all", "lr_all"), ("avg_mri_all", "mri"), ("avg_mri_all", "lr_all"), ("LR bed+ultrasound", "LR bed"), ("LR bed+blood", "LR bed"), ("LR all", "LR all no ultrasound")]:
    q = [np.mean([auc(y[i], P[a][k][i]) - auc(y[i], P[b][k][i]) for k in r]) for i, r in B]; e = [auc(y, P[a][k]) - auc(y, P[b][k]) for k in range(5)]
    print(f"{a} minus {b}: {np.mean(e):+.3f} ({np.percentile(q, 2.5):+.3f} to {np.percentile(q, 97.5):+.3f}), better in {sum(v > 0 for v in e)} of 5")
