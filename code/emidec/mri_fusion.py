"""Heart MRI + ECG finding + patient details -> one neural network (EMIDEC, same patients).

    envs/stage1/Scripts/python.exe code/emidec/mri_fusion.py selftest | train [--repeats 5] | shuffle | evaluate

  finder   small U-Net on the whole picture (3 mm) -> where the heart is. Trained inside each training fold.
  MRI      heart crop, 128 x 128 at 1.25 mm, every slice -> ResNet18 encoder -> 64 numbers per slice -> mean + max = 128
           a decoder (U-Net) draws the cavity, muscle and damage from the same encoder during training (helps it learn)
  details  ECG ST finding and patient details -> small encoder -> 32 numbers
  joined   (128 + 32) -> 64 -> ReLU -> 1 score -> sigmoid = chance of heart attack damage

PLAN, fixed before any result was seen (2026-12-16):
  - 100 labelled cases only; 5 repeats of 5-fold cross-validation (new folds each repeat, stratified by label).
  - Fixed number of epochs, last epoch used. Nothing is chosen on the held-out fold.
  - Held-out patients: crop centre comes from the finder, never from the doctors' outlines.
  - Versions: mri | mri_ecg | mri_bed (ECG + 7 details) | mri_all (+ troponin, NT-proBNP, Killip, ejection fraction),
    and without MRI: ecg | bed | all.
  - Main question: mri_bed minus mri (AUROC). Second: mri_all minus mri. Both with patient + repeat bootstrap.
  - `shuffle` repeats mri_all with mixed-up labels; it must score about 0.5, otherwise something leaks.
Written by Claude (AI), 2026-12-16.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

OUT = D.ROOT / "runs/emidec"; PRED = OUT / "predictions"; DEV = torch.device("cuda")
N, MM = 128, 1.25
BED = ["ecg_st", "age", "sex", "tob1", "tob2", "tob3", "overweight", "hypertension", "diabetes", "family"]
SETS = {"none": [], "ecg": ["ecg_st"], "bed": BED, "all": BED + ["troponin", "ntprobnp", "killip", "lvef"]}
MRI_VERSIONS = {"mri": "none", "mri_ecg": "ecg", "mri_bed": "bed", "mri_all": "all"}
EPOCHS, BATCH, LR = 40, 4, 3e-4


# ---------- data ----------
def load(split="train"):
    t = D.table(split); vols, msks, zooms = [], [], []
    for r in t.itertuples():
        v, z = D.volume(r.img); v = v.reshape(v.shape[:3]); vols.append(torch.from_numpy((v - v.mean()) / (v.std() + 1e-6)).permute(2, 0, 1).to(DEV)); zooms.append(z[:2])
        if split == "train":
            m = D.volume(r.msk)[0].reshape(v.shape); m = np.where(m == 4, 3, m)      # 1 and 2 = cavity/muscle, 3 = damage
            msks.append(torch.from_numpy(m).permute(2, 0, 1).to(DEV))
    for c in ("troponin", "ntprobnp"):
        t[c] = np.log10(t[c])
    for k in (1, 2, 3):
        t[f"tob{k}"] = (t.tobacco == k).astype(float)
    return t, vols, msks, zooms


def centre(mask, zoom):                       # heart centre in mm from the picture centre (x, y)
    w = mask.float().sum(0); s = w.sum().clamp(min=1e-6)
    x = (w.sum(1) * torch.arange(w.shape[0], device=w.device)).sum() / s - (w.shape[0] - 1) / 2
    y = (w.sum(0) * torch.arange(w.shape[1], device=w.device)).sum() / s - (w.shape[1] - 1) / 2
    return np.array([float(x) * zoom[0], float(y) * zoom[1]])


def sample(vol, zoom, c, n, mm, aug=None, mask=False):
    """Cut an n x n square of mm-sized pixels around centre c (mm). aug = (angle, scale, flip)."""
    ang, sc, fl = aug or (0.0, 1.0, 1.0)
    g = (torch.arange(n, device=vol.device) - (n - 1) / 2) * mm * sc; gx, gy = torch.meshgrid(g * fl, g, indexing="ij")
    px = np.cos(ang) * gx - np.sin(ang) * gy + c[0]; py = np.sin(ang) * gx + np.cos(ang) * gy + c[1]
    hx, hy = vol.shape[1] * zoom[0] / 2, vol.shape[2] * zoom[1] / 2
    grid = torch.stack([py / hy, px / hx], -1).float()[None]
    return F.grid_sample(vol[None].float(), grid, mode="nearest" if mask else "bilinear", padding_mode="zeros", align_corners=False)[0]


# ---------- networks ----------
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU())


class Finder(nn.Module):
    def __init__(self, w=(16, 32, 64, 96)):
        super().__init__()
        self.d = nn.ModuleList([block(1, w[0])] + [block(w[i], w[i + 1]) for i in range(3)])
        self.u = nn.ModuleList([block(w[i + 1] + w[i], w[i]) for i in (2, 1, 0)]); self.o = nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        s = []
        for i, b in enumerate(self.d):
            x = b(F.max_pool2d(x, 2) if i else x); s.append(x)
        for b, k in zip(self.u, (2, 1, 0)):
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear"), s[k]], 1))
        return self.o(x)


class Net(nn.Module):
    def __init__(self, n_det):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.s0 = nn.Sequential(r.conv1, r.bn1, r.relu); self.s = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.u = nn.ModuleList([block(512 + 256, 128), block(128 + 128, 64), block(64 + 64, 48), block(48 + 64, 32)]); self.o = nn.Conv2d(32, 4, 1)
        self.mri = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 64), nn.ReLU())
        self.n_det = n_det
        if n_det:
            self.det = details_encoder(n_det)
        self.head = head(128 + (32 if n_det else 0))

    def train(self, mode=True):               # ImageNet batch-norm statistics stay fixed (batches are only 4 patients)
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x, owner, n_pat, det):
        f = [self.s0(x.repeat(1, 3, 1, 1))]
        for b in self.s:
            f.append(b(f[-1]))
        z = f[-1]
        for b, k in zip(self.u, (3, 2, 1, 0)):
            z = b(torch.cat([F.interpolate(z, scale_factor=2, mode="bilinear"), f[k]], 1))
        seg = self.o(F.interpolate(z, scale_factor=2, mode="bilinear"))
        e = self.mri(f[-1].mean((2, 3)))
        p = torch.stack([torch.cat([e[owner == i].mean(0), e[owner == i].amax(0)]) for i in range(n_pat)])
        if self.n_det:
            p = torch.cat([p, self.det(det)], 1)
        return self.head(p)[:, 0], seg


def details_encoder(n):
    return nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU())


def head(n):
    return nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))


class DetailsNet(nn.Module):
    def __init__(self, n):
        super().__init__(); self.det, self.head = details_encoder(n), head(32)

    def forward(self, d):
        return self.head(self.det(d))[:, 0]


# ---------- training ----------
def seg_loss(logit, m):
    m = m.long(); p = logit.softmax(1); o = F.one_hot(m, logit.shape[1]).permute(0, 3, 1, 2).float()
    dice = 1 - ((2 * (p * o).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + o.sum((0, 2, 3)) + 1))[1:].mean()
    return F.cross_entropy(logit, m) + dice


def train_finder(vols, msks, zooms, tr, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Finder().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3); ep = 30
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=ep * int(np.ceil(len(tr) / 8)))
    for _ in range(ep):
        o = rng.permutation(tr)
        for s in range(0, len(o), 8):
            X, M = [], []
            for i in o[s:s + 8]:
                a = (rng.uniform(-.35, .35), rng.uniform(.85, 1.15), rng.choice([-1., 1.])); c = rng.uniform(-40, 40, 2)
                X.append(sample(vols[i], zooms[i], c, 128, 3.0, a)); M.append(sample(msks[i], zooms[i], c, 128, 3.0, a, True) > 0)
            l = net(torch.cat(X)[:, None])[:, 0]; m = torch.cat(M).float(); p = l.sigmoid()
            loss = F.binary_cross_entropy_with_logits(l, m) + 1 - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def find(net, vol, zoom):                     # two looks: whole picture, then again centred on the first answer
    c = np.zeros(2)
    for _ in range(2):
        p = net(sample(vol, zoom, c, 128, 3.0)[:, None])[:, 0].sigmoid(); q = torch.where(p > 0.5, p, 0 * p)
        if q.sum() < 1:
            q = p
        c = c + centre(q, (3.0, 3.0))
    return c


def scale_details(t, cols, tr):
    x = t[cols].to_numpy(float); mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    return torch.from_numpy(((x - mu) / sd).astype(np.float32)).to(DEV), mu, sd


def train_net(vols, msks, zooms, true_c, det, y, tr, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(det.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(tr) / BATCH)))
    Y = torch.from_numpy(y.astype(np.float32)).to(DEV); log = []
    for _ in range(EPOCHS):
        net.train(); o = rng.permutation(tr); acc = []
        for s in range(0, len(o), BATCH):
            b = o[s:s + BATCH]; X, M, own = [], [], []
            for k, i in enumerate(b):
                a = (rng.uniform(-.5, .5), rng.uniform(.85, 1.15), rng.choice([-1., 1.])); c = true_c[i] + rng.uniform(-12, 12, 2)
                v = sample(vols[i], zooms[i], c, N, MM, a) * rng.uniform(.85, 1.15) + rng.uniform(-.15, .15)
                X.append(v); M.append(sample(msks[i], zooms[i], c, N, MM, a, True)); own += [k] * len(v)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, seg = net(torch.cat(X)[:, None], torch.tensor(own, device=DEV), len(b), det[b])
            cl = F.binary_cross_entropy_with_logits(l.float(), Y[b]); sl = seg_loss(seg.float(), torch.cat(M))
            opt.zero_grad(); (cl + sl).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); acc.append((cl.item(), sl.item()))
        log.append(np.mean(acc, 0))
    return net.eval(), log


@torch.no_grad()
def predict(net, vols, zooms, cen, det, idx):
    """Average over the crop and its mirror image. Also returns the damage the decoder drew, in ml-free units (cm2 summed)."""
    P, S, segs = [], [], {}
    for i in idx:
        p, a = [], []
        for fl in (1.0, -1.0):
            x = sample(vols[i], zooms[i], cen[i], N, MM, (0.0, 1.0, fl))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, seg = net(x[:, None], torch.zeros(len(x), dtype=torch.long, device=DEV), 1, det[[i]])
            p.append(l.float().sigmoid().item()); lab = seg.argmax(1); a.append((lab == 3).sum().item() * MM * MM / 100)
            if fl == 1.0:
                segs[i] = lab
        P.append(np.mean(p)); S.append(np.mean(a))
    return np.array(P), np.array(S), segs


def train_details(x, y, tr, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = DetailsNet(x.shape[1]).to(DEV); Y = torch.from_numpy(y.astype(np.float32)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(60):
        o = rng.permutation(tr)
        for s in range(0, len(o), 16):
            b = o[s:s + 16]; loss = F.binary_cross_entropy_with_logits(net(x[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def folds(y, rep):
    return list(StratifiedKFold(5, shuffle=True, random_state=1000 + rep).split(np.zeros(len(y)), y))


def run(repeats, versions, tag="", shuffle=False, save=True):
    PRED.mkdir(parents=True, exist_ok=True); t, vols, msks, zooms = load(); y = t.y.to_numpy()
    if shuffle:
        y = np.random.default_rng(7).permutation(y)
    true_c = [centre(m > 0, z) for m, z in zip(msks, zooms)]; tt, tvol, _, tz = load("test")
    for rep in range(repeats):
        for k, (tr, te) in enumerate(folds(y, rep)):
            f = PRED / f"{tag}rep{rep}_fold{k}.csv"
            if f.exists():
                print(f.name, "exists, skipped", flush=True); continue
            assert not set(tr) & set(te); t0 = time.time(); seed = 100 * rep + k; R = pd.DataFrame({"id": t.id.to_numpy()[te], "y": y[te], "rep": rep, "fold": k})
            fnet = train_finder(vols, msks, zooms, tr, seed); cen = {i: find(fnet, vols[i], zooms[i]) for i in te}; tcen = {i: find(fnet, tvol[i], tz[i]) for i in range(len(tt))}
            R["centre_err_mm"] = [float(np.linalg.norm(cen[i] - true_c[i])) for i in te]; U = pd.DataFrame({"id": tt.id, "rep": rep, "fold": k})
            for name, cols in SETS.items():
                if name == "none" or shuffle:
                    continue
                x, _, _ = scale_details(t, SETS[name], tr); net = train_details(x, y, tr, seed)
                with torch.no_grad():
                    R[name] = net(x[te]).sigmoid().cpu().numpy()
                X = x.cpu().numpy(); R["lr_" + name] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            for v in versions:
                cols = SETS[MRI_VERSIONS[v]]; x, mu, sd = scale_details(t, cols, tr); net, log = train_net(vols, msks, zooms, true_c, x, y, tr, seed)
                R[v], R["scar_" + v], segs = predict(net, vols, zooms, cen, x, te)
                for name, lab in (("heart", (1, 2, 3)), ("scar", (3,))):
                    d = []
                    for i in te:
                        g = sum(sample(msks[i], zooms[i], cen[i], N, MM, None, True) == q for q in lab) > 0; q = sum(segs[i] == q for q in lab) > 0
                        d.append((2 * (g & q).sum() / (g.sum() + q.sum()).clamp(min=1)).item() if g.any() else np.nan)
                    R[f"dice_{name}_{v}"] = d
                xt = torch.from_numpy(((tt[cols].to_numpy(float) - mu) / sd).astype(np.float32)).to(DEV); U[v], U["scar_" + v], _ = predict(net, tvol, tz, tcen, xt, range(len(tt)))
                print(f"{tag}rep{rep} fold{k} {v}: train loss {log[-1][0]:.3f} diagnosis, {log[-1][1]:.3f} outline; {time.time() - t0:.0f}s; GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
                if save and rep == 0 and not shuffle:
                    (OUT / "ckpt").mkdir(exist_ok=True); torch.save({"net": net.state_dict(), "finder": fnet.state_dict(), "cols": cols, "mu": mu, "sd": sd, "test_ids": list(R.id)}, OUT / f"ckpt/{v}_rep0_fold{k}.pt")
            R.to_csv(f, index=False)
            if not shuffle:
                U.to_csv(PRED / f"unlabelled_rep{rep}_fold{k}.csv", index=False)


# ---------- evaluation ----------
def evaluate(n_boot=5000):
    fs = sorted(PRED.glob("rep*_fold*.csv")); d = pd.concat([pd.read_csv(f) for f in fs]); reps = sorted(d.rep.unique()); d["avg_mri_bed"] = (d.mri + d.lr_bed) / 2; d["avg_mri_all"] = (d.mri + d.lr_all) / 2
    W = {r: d[d.rep == r].sort_values("id").reset_index(drop=True) for r in reps}; y = W[reps[0]].y.to_numpy(); assert all((W[r].y == y).all() and len(W[r]) == 100 for r in reps)
    cols = ["ecg", "lr_ecg", "bed", "lr_bed", "all", "lr_all", "mri", "mri_ecg", "mri_bed", "mri_all", "scar_mri", "avg_mri_bed", "avg_mri_all"]
    P = {c: np.stack([W[r][c].to_numpy() for r in reps]) for c in cols}; rng = np.random.default_rng(0); draws = []
    for _ in range(n_boot):
        draws.append((np.concatenate([rng.choice(np.where(y == v)[0], (y == v).sum()) for v in (0, 1)]), rng.integers(len(reps), size=len(reps))))
    score = lambda c, i, r: np.mean([roc_auc_score(y[i], P[c][q][i]) for q in r]); B = {c: np.array([score(c, i, r) for i, r in draws]) for c in cols}
    full = np.arange(len(y)); M = {}; L = ["# EMIDEC: heart MRI + ECG finding + patient details (same 100 patients)", "", f"{len(reps)} repeats of 5-fold cross-validation; AUROC averaged over repeats; 95% ranges resample patients and repeats.", "", "| Version | AUROC | 95% range | Sensitivity | Specificity | Right of 100 |", "|---|---|---|---|---|---|"]
    for c in cols:
        a = score(c, full, range(len(reps))); lo, hi = np.percentile(B[c], [2.5, 97.5]); M[c] = {"auroc": a, "lo": lo, "hi": hi, "per_repeat": [roc_auc_score(y, p) for p in P[c]]}
        if c == "scar_mri":
            L.append(f"| {c} | {a:.3f} | {lo:.3f} to {hi:.3f} | | | |"); continue
        h = P[c] >= 0.5; se, sp, ok = h[:, y == 1].mean(), (~h[:, y == 0]).mean(), (h == y).sum(1).mean(); M[c].update(sens=se, spec=sp, right=ok); L.append(f"| {c} | {a:.3f} | {lo:.3f} to {hi:.3f} | {se:.2f} | {sp:.2f} | {ok:.1f} |")
    L += ["", "| Difference | AUROC | 95% range | Repeats better |", "|---|---|---|---|"]; M["diff"] = {}
    for a, b in [("mri_bed", "mri"), ("mri_all", "mri"), ("mri_ecg", "mri"), ("mri_bed", "lr_bed"), ("mri_all", "lr_all"), ("lr_bed", "lr_ecg"), ("avg_mri_bed", "mri"), ("avg_mri_all", "mri")]:
        # exact ties do not count as better
        e = M[a]["auroc"] - M[b]["auroc"]; lo, hi = np.percentile(B[a] - B[b], [2.5, 97.5]); w = int(sum(p > q + 1e-9 for p, q in zip(M[a]["per_repeat"], M[b]["per_repeat"]))); M["diff"][f"{a}-{b}"] = [e, lo, hi, w]; L.append(f"| {a} minus {b} | {e:+.3f} | {lo:+.3f} to {hi:+.3f} | {w} of {len(reps)} |")
    e = d.centre_err_mm; L += ["", f"Heart finder, held-out patients: centre off by median {e.median():.1f} mm, worst {e.max():.1f} mm.", f"Decoder drawings on held-out patients (Dice, mri): heart {d.dice_heart_mri.mean():.3f}, damage {d.dice_scar_mri.mean():.3f} (P cases)."]
    u = pd.concat([pd.read_csv(f) for f in PRED.glob("unlabelled_rep*.csv")]).groupby("id").mean()
    L.append("50 unlabelled contest cases (official counts: 33 pathological, 17 normal; which is which is not published): called abnormal " + ", ".join(f"{v} {(u[v] >= .5).sum()}" for v in MRI_VERSIONS) + ".")
    sh = list(PRED.glob("shuffled_rep*.csv"))
    if sh:
        s = pd.concat([pd.read_csv(f) for f in sh]); L.append(f"Mixed-up-label check (mri_all, should be about 0.5): {np.mean([roc_auc_score(g.y, g.mri_all) for _, g in s.groupby('rep')]):.3f}.")
    (OUT / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8"); (OUT / "metrics.json").write_text(json.dumps(M, indent=1, default=float)); print("\n".join(L))


def selftest():
    t, vols, msks, zooms = load(); assert len(t) == 100 and t.y.sum() == 67
    for i in (0, 50, 99):                      # the crop is centred on the outlined heart and keeps its area
        c = centre(msks[i] > 0, zooms[i]); m = sample(msks[i], zooms[i], c, N, MM, None, True) > 0; off = centre(m, (MM, MM)); area = m.sum().item() * MM**2 / ((msks[i] > 0).sum().item() * np.prod(zooms[i])); assert np.abs(off).max() < 1.5 and .97 < area < 1.03, (off, area)
        a = (0.4, 1.0, -1.0); m2 = sample(msks[i], zooms[i], c, N, MM, a, True) > 0; assert .95 < m2.sum().item() / m.sum().item() < 1.05
    clipped = [1 - (sample(m, z, centre(m > 0, z), N, MM, None, True) > 0).sum().item() * MM**2 / ((m > 0).sum().item() * np.prod(z)) for m, z in zip(msks, zooms)]; print("heart cut off by the crop, worst case: %.3f" % max(clipped)); assert max(clipped) < .03
    labs = [torch.unique(m).tolist() for m in msks]; assert all((3 in l) == bool(v) for l, v in zip(labs, t.y))
    torch.manual_seed(0); net = Net(3).to(DEV).eval(); x = torch.randn(9, 1, N, N, device=DEV); own = torch.tensor([0] * 4 + [1] * 5, device=DEV); dt = torch.randn(2, 3, device=DEV)
    with torch.no_grad():
        a, seg = net(x, own, 2, dt); b, _ = net(x[:4], own[:4], 1, dt[:1]); c, _ = net(x, own, 2, dt + 1); perm = torch.tensor([3, 1, 0, 2, 4, 5, 6, 7, 8], device=DEV); e, _ = net(x[perm], own, 2, dt)
    assert seg.shape == (9, 4, N, N) and torch.allclose(a[0], b[0], atol=1e-4), "patients mix"; assert not torch.allclose(a, c); assert torch.allclose(a, e, atol=1e-4)
    for r in range(5):
        fo = folds(t.y.to_numpy(), r); assert sorted(np.concatenate([b for _, b in fo])) == list(range(100))
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "train", "shuffle", "evaluate"]); ap.add_argument("--repeats", type=int, default=5); a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "train":
        run(a.repeats, list(MRI_VERSIONS))
    elif a.cmd == "shuffle":
        run(1, ["mri_all"], tag="shuffled_", shuffle=True)
    else:
        evaluate()
