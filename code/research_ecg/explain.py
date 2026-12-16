"""What does the multimodal model (Csig) look at? Hide one input at a time on the test ECGs and measure the AUROC lost.

    envs/stage1/Scripts/python.exe code/research_ecg/explain.py

Occlusion test: each of the 12 leads is replaced by that lead's training average (0 after scaling); each patient detail is
set to "missing". 5 trained models, test fold 10. Sanity check: a lead hidden twice changes nothing more, and blood pressure
(never trained) must change nothing. Writes runs/explain/occlusion.{csv,md}. Written by Claude (AI), 2026-12-16.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_signal as T  # noqa: E402
C = T.C
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
OUT = T.ROOT / "runs/explain"


def main():
    dev = torch.device("cuda"); m = C.load_meta(); tr, te = [np.where(m.split == s)[0] for s in ("train", "test")]
    S = np.load(T.SIG); S = ((S - S[tr].mean(axis=(0, 1))) / S[tr].std(axis=(0, 1))).astype(np.float32)[te]
    tab = C.tab_ptbxl(m, C.load_scaler())[te]; Y = m[C.GROUPS].to_numpy()[te]; em = np.zeros(len(te), np.float32); idx = np.arange(len(te)); rows = []
    def auc(model, s, t): p = T.predict(model, s, t, em, idx, dev, 128); return np.array([roc_auc_score(Y[:, k], p[:, k]) for k in range(5)])
    for seed in range(5):
        ck = torch.load(T.OUT / f"ckpt_Csig_seed{seed}.pt", map_location="cpu", weights_only=False)  # our own files
        net = T.SignalNet("Csig").to(dev); net.load_state_dict(ck["state_dict"]); full = auc(net, S, tab)
        rows.append(["nothing hidden", seed, *full]); print("seed", seed, "full macro AUROC %.4f" % full.mean(), flush=True)
        groups = {f"lead {l}": [i] for i, l in enumerate(LEADS)} | {"limb leads (6)": list(range(6)), "chest leads (6)": list(range(6, 12))}
        for n, ch in groups.items():
            s = S.copy(); s[:, :, ch] = 0; rows.append([n, seed, *auc(net, s, tab)])
        for n, vs in {"age": ["age"], "sex": ["sex"], "height and weight": ["height", "weight"], "heart rate": ["hr"], "blood pressure": ["sbp", "dbp"], "all details": C.TAB_VARS}.items():
            t = tab.copy()
            for v in vs:
                t[:, C.vcol(v)] = 0; t[:, C.fcol(v)] = 1
            rows.append([n, seed, *auc(net, S, t)])
    d = pd.DataFrame(rows, columns=["hidden", "seed", *C.GROUPS]); d["macro"] = d[C.GROUPS].mean(axis=1); OUT.mkdir(exist_ok=True); d.to_csv(OUT / "occlusion.csv", index=False)
    b = d[d.hidden == "nothing hidden"].set_index("seed"); cols = [*C.GROUPS, "macro"]; L = ["# AUROC lost when one input is hidden (Csig, 2,158 test ECGs, mean of 5 runs)", "", "| Hidden | " + " | ".join(cols) + " | runs with a loss |", "|---" * (len(cols) + 2) + "|"]
    for n in d.hidden.unique():
        e = d[d.hidden == n].set_index("seed"); x = (b[cols] - e[cols]) if n != "nothing hidden" else e[cols]; L.append(f"| {n} | " + " | ".join(f"{v:.4f}" for v in x.mean()) + f" | {(x.macro > 1e-9).sum() if n != 'nothing hidden' else ''} |")
    (OUT / "occlusion.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
