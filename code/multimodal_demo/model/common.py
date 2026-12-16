"""Shared code for the multimodal demo model (versions A, B, B-flags, C and D).

One model design for every version:
  ECG branch      ResNet-18 (torchvision, ImageNet weights), grey image repeated to 3 channels,
                  full 256 x 512 input, ImageNet normalisation -> 512 features.
  Details branch  small multilayer perceptron on 14 inputs: 7 values
                  [age, sex, height, weight, heart rate, systolic BP, diastolic BP] scaled with the
                  train-only scaler (missing -> 0) + 7 missing flags. The first-layer weights of the
                  4 blood-pressure columns (2 values, 2 flags) are masked to exactly zero, so they get
                  no gradient and have no effect (PTB-XL has no blood pressure).
  Fusion          concat(available branch features [+ "ECG missing" indicator for C]) -> MLP -> 5 logits.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]          # project folder
META = ROOT / "data/ptbxl/prepared/meta.csv"
SCALER = ROOT / "data/ptbxl/prepared/scaler.json"
CACHE_DIR = ROOT / "data/ptbxl/cache"
CACHE_NPY = CACHE_DIR / "images_u8_256x512.npy"
CACHE_INFO = CACHE_DIR / "images_u8_256x512.json"
RESULTS = ROOT / "runs/multimodal_demo/results"

GROUPS = ["NORM", "MI", "STTC", "CD", "HYP"]
GROUP_NAMES = {
    "NORM": "normal",
    "MI": "myocardial infarction (heart attack)",
    "STTC": "ST/T change",
    "CD": "conduction disturbance",
    "HYP": "hypertrophy (thickened heart muscle)",
}
IMG_H, IMG_W = 256, 512

# 14 patient-detail inputs: 7 values then 7 missing flags, in this order.
TAB_VARS = ["age", "sex", "height", "weight", "hr", "sbp", "dbp"]
N_TAB = 2 * len(TAB_VARS)
def vcol(v): return TAB_VARS.index(v)
def fcol(v): return len(TAB_VARS) + TAB_VARS.index(v)
BP_COLS = [vcol("sbp"), vcol("dbp"), fcol("sbp"), fcol("dbp")]
# Version D only: blood pressure scaled with fixed clinical constants (no training data has it).
BP_CONST = {"sbp": (120.0, 20.0), "dbp": (80.0, 12.0)}

# Which of the 14 inputs each version may see (others are set to 0 before the branch).
def _mask(cols):
    m = np.zeros(N_TAB, dtype=np.float32); m[cols] = 1.0; return m
VERSIONS = {
    #          ECG branch, details branch, details input mask
    "A":      dict(ecg=True,  tab=False, inmask=None),
    "B":      dict(ecg=False, tab=True,  inmask=_mask([vcol(v) for v in ["age", "sex", "height", "weight"]]
                                                     + [fcol(v) for v in ["age", "sex", "height", "weight"]])),
    "Bflags": dict(ecg=False, tab=True,  inmask=_mask([fcol(v) for v in ["age", "sex", "height", "weight"]])),
    "C":      dict(ecg=True,  tab=True,  inmask=np.ones(N_TAB, dtype=np.float32)),
}
# Test-time conditions for version C (C-missing test) and D.
CONDITIONS = ["full", "noHW", "noDetails", "noECG", "noBP"]


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def load_meta():
    m = pd.read_csv(META)
    assert len(m) == m["ecg_id"].nunique()
    assert set(m["split"]) == {"train", "val", "test"}
    assert (m.loc[m.split == "train", "strat_fold"] <= 8).all()
    assert (m.loc[m.split == "val", "strat_fold"] == 9).all()
    assert (m.loc[m.split == "test", "strat_fold"] == 10).all()
    return m


def load_scaler():
    with open(SCALER) as f:
        return json.load(f)


def _scale(values, missing, mean, std):
    z = (np.asarray(values, dtype=np.float64) - mean) / std
    z = np.where(np.asarray(missing) == 1, 0.0, z)
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


def tab_ptbxl(m, scaler):
    """14-column details array for PTB-XL rows. Blood pressure: always missing (value 0, flag 1)."""
    X = np.zeros((len(m), N_TAB), dtype=np.float32)
    for v in ["age", "sex", "height", "weight", "hr"]:
        miss = m[f"{v}_missing"].to_numpy().astype(int) | m[v].isna().to_numpy().astype(int)
        X[:, vcol(v)] = _scale(m[v].to_numpy(), miss, scaler[v]["mean"], scaler[v]["std"])
        X[:, fcol(v)] = miss
    for v in ["sbp", "dbp"]:
        X[:, vcol(v)] = 0.0
        X[:, fcol(v)] = 1.0
    return X


def tab_mimic(d, scaler):
    """14-column details array for version D (MIMIC). Age capped at 90 like PTB-XL; heart rate = hr_ecg
    (computed from the ECG, as in training); blood pressure scaled with fixed constants BP_CONST."""
    X = np.zeros((len(d), N_TAB), dtype=np.float32)
    src = {"age": ("age", None), "sex": ("sex", None), "height": ("height", "height_missing"),
           "weight": ("weight", "weight_missing"), "hr": ("hr_ecg", "hr_ecg_missing"),
           "sbp": ("sbp", "sbp_missing"), "dbp": ("dbp", "dbp_missing")}
    for v, (col, mcol) in src.items():
        vals = d[col].to_numpy(dtype=np.float64)
        if v == "age":
            vals = np.minimum(vals, 90.0)
        miss = np.isnan(vals).astype(int)
        if mcol is not None:
            miss = miss | d[mcol].to_numpy().astype(int)
        mean, std = BP_CONST[v] if v in BP_CONST else (scaler[v]["mean"], scaler[v]["std"])
        X[:, vcol(v)] = _scale(vals, miss, mean, std)
        X[:, fcol(v)] = miss
    return X


def _png_dir_stats(m):
    newest = 0.0
    for p in m["image_path"]:
        newest = max(newest, os.stat(ROOT / p).st_mtime)
    return newest


def ensure_image_cache(m, log=print):
    """uint8 array (N, 256, 512) in meta.csv row order, stored as .npy in data/ptbxl/cache/.
    Rebuilt if missing, if the ecg_id order differs, or if any PNG is newer than the cache."""
    ids = m["ecg_id"].to_numpy()
    newest_png = _png_dir_stats(m)
    if CACHE_NPY.exists() and CACHE_INFO.exists():
        info = json.loads(CACHE_INFO.read_text())
        if (info.get("ecg_ids") == ids.tolist() and info.get("complete")
                and newest_png <= info["built_after_newest_png_mtime"] + 1e-6):
            arr = np.load(CACHE_NPY, mmap_mode="r")
            assert arr.shape == (len(m), IMG_H, IMG_W)
            return arr
        log("image cache out of date -> rebuilding")
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    arr = np.lib.format.open_memmap(CACHE_NPY, mode="w+", dtype=np.uint8, shape=(len(m), IMG_H, IMG_W))
    paths = [ROOT / p for p in m["image_path"]]

    def load(i):
        with Image.open(paths[i]) as im:
            a = np.asarray(im.convert("L"))
        assert a.shape == (IMG_H, IMG_W), (paths[i], a.shape)
        arr[i] = a
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(load, range(len(paths))))
    arr.flush(); del arr
    CACHE_INFO.write_text(json.dumps({"ecg_ids": ids.tolist(), "complete": True,
                                      "built_after_newest_png_mtime": newest_png,
                                      "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "source": "data/ptbxl/images/<ecg_id>.png, meta.csv order"}))
    log(f"image cache built: {len(paths)} images in {time.time() - t0:.0f} s -> {CACHE_NPY}")
    return np.load(CACHE_NPY, mmap_mode="r")


def load_pngs(paths):
    from PIL import Image
    out = np.zeros((len(paths), IMG_H, IMG_W), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(ROOT / p) as im:
            a = np.asarray(im.convert("L"))
        assert a.shape == (IMG_H, IMG_W), (p, a.shape)
        out[i] = a
    return out


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
class MaskedLinear(nn.Linear):
    """Linear layer whose weight columns in `zero_cols` are multiplied by an exact 0 mask:
    those inputs have no effect and their weights receive zero gradient (AdamW keeps them at 0)."""
    def __init__(self, n_in, n_out, zero_cols):
        super().__init__(n_in, n_out)
        mask = torch.ones(1, n_in)
        mask[0, zero_cols] = 0.0
        self.register_buffer("col_mask", mask)
        with torch.no_grad():
            self.weight.mul_(self.col_mask)

    def forward(self, x):
        return F.linear(x, self.weight * self.col_mask, self.bias)


class MultiModalNet(nn.Module):
    def __init__(self, version, pretrained=True, tab_hidden=64, fusion_hidden=256, dropout=0.2):
        super().__init__()
        cfg = VERSIONS[version]
        self.version = version
        self.use_ecg, self.use_tab = cfg["ecg"], cfg["tab"]
        n_fuse = 0
        if self.use_ecg:
            import torchvision
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.resnet18(weights=w)
            net.fc = nn.Identity()
            self.ecg = net
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            n_fuse += 512
        if self.use_tab:
            self.register_buffer("inmask", torch.tensor(cfg["inmask"]).view(1, -1))
            self.tab = nn.Sequential(MaskedLinear(N_TAB, tab_hidden, BP_COLS), nn.ReLU(),
                                     nn.Linear(tab_hidden, tab_hidden), nn.ReLU())
            n_fuse += tab_hidden
        self.has_ecg_flag = self.use_ecg and self.use_tab   # version C: "ECG missing" indicator input
        n_fuse += int(self.has_ecg_flag)
        self.head = nn.Sequential(nn.Linear(n_fuse, fusion_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(fusion_hidden, len(GROUPS)))

    def backbone_params(self):
        return list(self.ecg.parameters()) if self.use_ecg else []

    def forward(self, img_u8=None, tab=None, ecg_missing=None):
        """img_u8: (B, H, W) uint8 tensor; tab: (B, 14) float; ecg_missing: (B,) float 0/1."""
        feats = []
        if self.use_ecg:
            x = img_u8.unsqueeze(1).float().div_(255.0).expand(-1, 3, -1, -1)
            x = ((x - self.img_mean) / self.img_std).contiguous(memory_format=torch.channels_last)
            f = self.ecg(x).float()
            if self.has_ecg_flag:
                em = ecg_missing.float().view(-1, 1)
                f = f * (1.0 - em)
            feats.append(f)
        if self.use_tab:
            feats.append(self.tab(tab.float() * self.inmask).float())
        if self.has_ecg_flag:
            feats.append(em)
        return self.head(torch.cat(feats, dim=1))


def apply_condition(tab, ecg_missing, cond):
    """Remove inputs for a test condition (numpy arrays, copied). Returns (tab, ecg_missing)."""
    tab = tab.copy(); ecg_missing = ecg_missing.copy()
    if cond == "full":
        pass
    elif cond == "noHW":           # height and weight removed
        for v in ["height", "weight"]:
            tab[:, vcol(v)] = 0.0; tab[:, fcol(v)] = 1.0
    elif cond == "noDetails":      # all patient details removed
        tab[:, :len(TAB_VARS)] = 0.0; tab[:, len(TAB_VARS):] = 1.0
    elif cond == "noECG":          # ECG removed
        ecg_missing[:] = 1.0
    elif cond == "noBP":           # blood pressure removed (version D check)
        for v in ["sbp", "dbp"]:
            tab[:, vcol(v)] = 0.0; tab[:, fcol(v)] = 1.0
    else:
        raise ValueError(cond)
    return tab, ecg_missing


@torch.no_grad()
def predict(model, images, tab, ecg_missing, idx, device, batch=64, amp=True):
    """Sigmoid probabilities (len(idx), 5). images may be a memmap/array indexed by idx, or None."""
    model.eval()
    out = []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        img = torch.from_numpy(np.ascontiguousarray(images[b])).to(device) if model.use_ecg else None
        t = torch.from_numpy(tab[b]).to(device)
        em = torch.from_numpy(ecg_missing[b]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = model(img, t, em)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MultiModalNet(ck["version"], pretrained=False, **ck.get("model_kwargs", {}))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).to(memory_format=torch.channels_last), ck


def macro_auroc(y, p):
    from sklearn.metrics import roc_auc_score
    per = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]
    return float(np.mean(per)), per


def write_predictions(path, m_rows, probs):
    df = pd.DataFrame({"ecg_id": m_rows["ecg_id"].to_numpy(), "patient_id": m_rows["patient_id"].to_numpy()})
    for g in GROUPS:
        df[f"true_{g}"] = m_rows[g].to_numpy().astype(int)
    for k, g in enumerate(GROUPS):
        df[f"prob_{g}"] = probs[:, k]
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.8f")
    os.replace(tmp, path)
