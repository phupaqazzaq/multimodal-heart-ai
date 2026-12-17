"""v1 with the ECG branch from the research literature: a 1-D ResNet on the raw 100 Hz signal.

    python code/research_ecg/train_signal.py --version {Asig,Csig,C0sig} --seed S [--epochs 50]

ECG branch: our own re-implementation (not a copy; the original code is GPL-3.0) of "resnet1d_wang" as
configured in Strodthoff, Wagner, Schaeffter, Samek (2021), "Deep Learning for ECG Analysis: Benchmarks and
Insights from PTB-XL", IEEE JBHI; repository helme/ecg_ptbxl_benchmarking (read 2026-12-14):
  stem Conv1d(12 -> 128, kernel 7, stride 1) + BatchNorm + ReLU, no pooling;
  3 basic residual blocks, 128 channels, kernels [5, 3], strides 1, 2, 2 (1x1 conv shortcut when needed);
  head: concat(adaptive max pool, adaptive average pool) -> 256 features.
  Training as the paper: random 2.5 s crops (250 samples), batch 128, AdamW weight decay 1e-2,
  one-cycle learning rate up to 1e-2, 50 epochs, binary cross-entropy; signals standardised per lead with
  training-set mean and sd; test = 2.5 s windows every 1.25 s, maximum over windows.
Details branch, fusion, modality dropout (C), blood-pressure mask, data split (folds 1-8 / 9 / 10), best
epoch by validation (fold 9) macro AUROC: all exactly as v1 (code/multimodal_demo/model/common.py).
Outputs in runs/research_ecg/results/, same CSV format as v1. Written by the lead Claude session (AI).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/multimodal_demo/model"))
import common as C  # noqa: E402

OUT = ROOT / "runs/research_ecg/results"
SIG = ROOT / "data/ptbxl/cache/signals100_f32.npy"
WIN, STRIDE = 250, 125
VERS = {"Asig": "A", "Csig": "C", "C0sig": "C"}   # which v1 version's inputs each one mirrors
# C0sig = fair control for Csig: same network, same training recipe (random input hiding), but the details are
# always marked missing, in training and in testing. Csig minus C0sig is what the details themselves add.


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 5, stride=stride, padding=2, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1, bias=False); self.b2 = nn.BatchNorm1d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNet1dWang(nn.Module):
    def __init__(self, n_leads=12, ch=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_leads, ch, 7, padding=3, bias=False), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(Block(ch, ch, 1), Block(ch, ch, 2), Block(ch, ch, 2))
        self.out_dim = 2 * ch

    def forward(self, x):                     # x (B, 12, T)
        h = self.blocks(self.stem(x))
        return torch.cat([h.amax(-1), h.mean(-1)], dim=1)


class SignalNet(nn.Module):
    """v1's MultiModalNet with the image branch replaced by ResNet1dWang."""

    def __init__(self, version):
        super().__init__()
        base = C.MultiModalNet(VERS[version], pretrained=False)
        self.use_ecg, self.use_tab, self.has_ecg_flag = True, base.use_tab, base.has_ecg_flag
        self.ecg = ResNet1dWang()
        n = self.ecg.out_dim + (64 if self.use_tab else 0) + int(self.has_ecg_flag)
        if self.use_tab:
            self.register_buffer("inmask", base.inmask.clone())
            self.tab = base.tab                      # MaskedLinear: BP columns held at exactly 0, as v1
        self.head = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, len(C.GROUPS)))

    def forward(self, sig, tab=None, ecg_missing=None):
        f = self.ecg(sig)
        feats = []
        if self.has_ecg_flag:
            em = ecg_missing.float().view(-1, 1)
            f = f * (1.0 - em)
        feats.append(f)
        if self.use_tab:
            feats.append(self.tab(tab.float() * self.inmask))
        if self.has_ecg_flag:
            feats.append(em)
        return self.head(torch.cat(feats, dim=1))


@torch.no_grad()
def predict(model, S, tab, em, idx, dev, batch=256):
    """Max over 2.5 s windows every 1.25 s of the sigmoid probabilities (as the paper)."""
    model.eval()
    starts = list(range(0, 1000 - WIN + 1, STRIDE))
    out = []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x = torch.from_numpy(S[b]).to(dev).transpose(1, 2)            # (B, 12, 1000)
        t = torch.from_numpy(tab[b]).to(dev); e = torch.from_numpy(em[b]).to(dev)
        ps = []
        for st in starts:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                ps.append(torch.sigmoid(model(x[:, :, st:st + WIN].contiguous(), t, e).float()))
        out.append(torch.stack(ps).amax(0).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=list(VERS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--p-drop", type=float, default=0.15)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.version}_seed{a.seed}"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = C.load_meta(); sc = C.load_scaler()
    ids = json.loads(SIG.with_suffix(".json").read_text())["ecg_ids"]
    assert ids == m.ecg_id.tolist(), "signal cache is not in meta.csv order"
    S = np.load(SIG)
    tr = np.where(m.split == "train")[0]; va = np.where(m.split == "val")[0]; te = np.where(m.split == "test")[0]
    mu = S[tr].mean(axis=(0, 1)); sd = S[tr].std(axis=(0, 1))                 # training set only
    S = ((S - mu) / sd).astype(np.float32)
    tab = C.tab_ptbxl(m, sc); Y = m[C.GROUPS].to_numpy().astype(np.float32)
    em0 = np.zeros(len(m), dtype=np.float32)
    if a.version == "C0sig":
        tab, _ = C.apply_condition(tab, em0, "noDetails")
    model = SignalNet(a.version).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    steps = a.epochs * int(np.ceil(len(tr) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=steps)
    best, best_ep, ckpt = -1.0, -1, out / f"ckpt_{tag}.pt"
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), 128):
            b = order[s:s + 128]
            st = rng.integers(0, 1000 - WIN + 1, len(b))
            x = np.stack([S[i, k:k + WIN] for i, k in zip(b, st)])
            tb = tab[b].copy(); em = em0[b].copy()
            if a.version in ("Csig", "C0sig") and a.p_drop > 0:       # v1's modality dropout, mutually exclusive
                u = rng.random(len(b)); p = a.p_drop
                em[u < p] = 1.0
                det = (u >= p) & (u < 2 * p)
                tb[det, :len(C.TAB_VARS)] = 0.0; tb[det, len(C.TAB_VARS):] = 1.0
                hw = (u >= 2 * p) & (u < 3 * p)
                for v in ["height", "weight"]:
                    tb[hw, C.vcol(v)] = 0.0; tb[hw, C.fcol(v)] = 1.0
            xd = torch.from_numpy(x).to(dev).transpose(1, 2).contiguous()
            if em.any():
                xd[torch.from_numpy(em > 0).to(dev)] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(xd, torch.from_numpy(tb).to(dev), torch.from_numpy(em).to(dev))
            loss = F.binary_cross_entropy_with_logits(logits.float(), torch.from_numpy(Y[b]).to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        pv = predict(model, S, tab, em0, va, dev)
        mac = C.macro_auroc(Y[va], pv)[0]
        if mac > best:
            best, best_ep = mac, ep
            torch.save({"version": a.version, "seed": a.seed, "epoch": ep, "state_dict": model.state_dict(),
                        "signal_mean": mu, "signal_sd": sd}, ckpt)
        print(f"{tag} epoch {ep}: val macro AUROC {mac:.4f}{' *best*' if mac == best else ''} ({time.time() - t0:.0f} s)",
              flush=True)
    model.load_state_dict(torch.load(ckpt, weights_only=False)["state_dict"])
    if model.use_tab:
        assert torch.all(model.tab[0].weight.detach().cpu()[:, C.BP_COLS] == 0), "BP weights not zero"
    if a.version == "Csig":
        for cond in ["noDetails", "noECG"]:
            t2, e2 = C.apply_condition(tab, em0, cond)
            if cond == "noECG":
                S2 = np.zeros_like(S)
            else:
                S2 = S
            for name, idx in [("val_predictions", va), ("predictions", te)]:
                C.write_predictions(out / f"{name}_Csig-{cond}_seed{a.seed}.csv", m.iloc[idx],
                                    predict(model, S2, t2, e2, idx, dev))
    C.write_predictions(out / f"val_predictions_{tag}.csv", m.iloc[va], predict(model, S, tab, em0, va, dev))
    (out / f"train_summary_{tag}.json").write_text(json.dumps(
        {"version": a.version, "seed": a.seed, "best_epoch": best_ep, "best_val_macro_auroc": best,
         "epochs": a.epochs, "seconds": time.time() - t0}, indent=1))
    C.write_predictions(out / f"predictions_{tag}.csv", m.iloc[te], predict(model, S, tab, em0, te, dev))
    print(f"{tag} done: best epoch {best_ep}, val macro AUROC {best:.4f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
