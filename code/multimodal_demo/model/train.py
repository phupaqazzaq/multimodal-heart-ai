"""Train one version x seed of the multimodal demo model on PTB-XL.

  python train.py --version {A,B,Bflags,C} --seed {0,1,2} --epochs E [--out DIR] [--limit-train N]

Writes to --out (default runs/multimodal_demo/results):
  log_<v>_seed<k>.csv                per-epoch train loss, validation loss, validation macro AUROC (+ per group)
  train_summary_<v>_seed<k>.json     settings, best epoch, timings, GPU memory, git commit
  checkpoints/<v>_seed<k>.pt         best checkpoint (by validation macro AUROC, fold 9)
  val_predictions_<v>_seed<k>.csv    validation (fold 9) predictions of the best checkpoint
  predictions_<v>_seed<k>.csv        test (fold 10) predictions of the best checkpoint  <- written LAST
  for C also predictions_C-<cond>_seed<k>.csv and val_predictions_C-<cond>_seed<k>.csv,
  cond in noHW (height+weight removed), noDetails (all details removed), noECG (ECG removed).
The test fold is used only once, after training, with the checkpoint chosen on validation.
"""
import argparse
import json
import math
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def batches_thread(images, order, bs, use_img, q):
    """Background thread: slices image batches from the memmap into pinned tensors."""
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        img = None
        if use_img:
            bsorted = np.sort(b)                      # sorted reads from the memmap, then undo
            arr = images[bsorted]
            inv = np.argsort(np.argsort(b))
            img = torch.from_numpy(np.ascontiguousarray(arr[inv])).pin_memory()
        q.put((b, img))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=list(C.VERSIONS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--p-drop", type=float, default=0.15, help="modality dropout prob. for each of 3 blank types (C only)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--out", default=str(C.RESULTS))
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test: use only the first N shuffled train ECGs")
    ap.add_argument("--max-steps", type=int, default=0, help="timing test: stop each epoch after N steps")
    ap.add_argument("--no-test", action="store_true", help="timing test: skip the final val/test predictions")
    a = ap.parse_args()

    out = Path(a.out); (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    tag = f"{a.version}_seed{a.seed}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)
    cfg = C.VERSIONS[a.version]
    t_start = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {tag}: {msg}", flush=True)

    m = C.load_meta()
    scaler = C.load_scaler()
    tab = C.tab_ptbxl(m, scaler)
    ecg_missing0 = np.zeros(len(m), dtype=np.float32)
    Y = m[C.GROUPS].to_numpy().astype(np.float32)
    images = C.ensure_image_cache(m, log) if cfg["ecg"] else None
    tr = np.where(m["split"].to_numpy() == "train")[0]
    va = np.where(m["split"].to_numpy() == "val")[0]
    te = np.where(m["split"].to_numpy() == "test")[0]
    if a.limit_train:
        tr = np.sort(rng.permutation(tr)[:a.limit_train])
    log(f"train {len(tr)}  val {len(va)}  test {len(te)}  device {dev}")

    model = C.MultiModalNet(a.version).to(dev).to(memory_format=torch.channels_last)
    bb = set(id(p) for p in model.backbone_params())
    head = [p for p in model.parameters() if id(p) not in bb]
    groups = [{"params": head, "lr": a.lr_head}]
    if bb:
        groups.append({"params": model.backbone_params(), "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = math.ceil(len(tr) / a.batch)
    if a.max_steps:
        steps_per_epoch = min(steps_per_epoch, a.max_steps)
    total = steps_per_epoch * a.epochs
    warm = max(1, int(a.warmup_frac * total))

    def lr_factor(step):   # linear warm-up, then cosine to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    amp = dev.type == "cuda"
    log_rows, best, best_ep, step = [], -1.0, -1, 0
    ckpt = out / "checkpoints" / f"{tag}.pt"
    model_kwargs = {}
    epoch_times = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        order = rng.permutation(tr)
        if a.max_steps:
            order = order[:a.max_steps * a.batch]
        q = queue.Queue(maxsize=4)
        th = threading.Thread(target=batches_thread, args=(images, order, a.batch, cfg["ecg"], q), daemon=True)
        th.start()
        tot_loss, n_seen = 0.0, 0
        while True:
            item = q.get()
            if item is None:
                break
            b, img = item
            tb = tab[b].copy()
            em = ecg_missing0[b].copy()
            if a.version == "C" and a.p_drop > 0:
                # modality dropout, mutually exclusive per sample: ECG blank / all details blank / height+weight blank
                u = rng.random(len(b)); p = a.p_drop
                em[u < p] = 1.0
                det = (u >= p) & (u < 2 * p)
                tb[det, :len(C.TAB_VARS)] = 0.0; tb[det, len(C.TAB_VARS):] = 1.0
                hw = (u >= 2 * p) & (u < 3 * p)
                for v in ["height", "weight"]:
                    tb[hw, C.vcol(v)] = 0.0; tb[hw, C.fcol(v)] = 1.0
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * lr_factor(step)
            img_d = img.to(dev, non_blocking=True) if img is not None else None
            tb_d = torch.from_numpy(tb).to(dev, non_blocking=True)
            em_d = torch.from_numpy(em).to(dev, non_blocking=True)
            y_d = torch.from_numpy(Y[b]).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(img_d, tb_d, em_d)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y_d)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            tot_loss += loss.item() * len(b); n_seen += len(b)
        th.join()
        t_train = time.time() - t0
        if dev.type == "cuda" and ep == 1:
            train_peak = (torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20)
            log(f"GPU peak during training: allocated {train_peak[0]:.0f} MiB, reserved {train_peak[1]:.0f} MiB")
        # validation (fold 9) only
        pv = C.predict(model, images, tab, ecg_missing0, va, dev)
        val_loss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(Y[va].astype(np.float64))))
        mac, per = C.macro_auroc(Y[va], pv)
        t_ep = time.time() - t0
        epoch_times.append({"train_s": t_train, "epoch_s": t_ep})
        row = {"epoch": ep, "train_loss": tot_loss / n_seen, "val_loss": val_loss, "val_macro_auroc": mac,
               **{f"val_auroc_{g}": v for g, v in zip(C.GROUPS, per)},
               "lr_head_end": opt.param_groups[0]["lr"], "train_seconds": t_train, "epoch_seconds": t_ep}
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(out / f"log_{tag}.csv", index=False)
        improved = mac > best
        if improved:
            best, best_ep = mac, ep
            torch.save({"version": a.version, "seed": a.seed, "epoch": ep, "val_macro_auroc": mac,
                        "model_kwargs": model_kwargs, "state_dict": model.state_dict(), "args": vars(a)},
                       str(ckpt) + ".tmp")
            Path(str(ckpt) + ".tmp").replace(ckpt)
        log(f"epoch {ep}/{a.epochs} train_loss {row['train_loss']:.4f} val_loss {val_loss:.4f} "
            f"val_macroAUROC {mac:.4f}{' *best*' if improved else ''}  ({t_train:.1f}s train, {t_ep:.1f}s total)")

    gpu_peak = torch.cuda.max_memory_reserved() / 2**20 if dev.type == "cuda" else 0
    gpu_alloc = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0
    summary = {"version": a.version, "seed": a.seed, "args": vars(a), "git_commit": git_commit(),
               "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
               "best_epoch": best_ep, "best_val_macro_auroc": best, "epoch_times": epoch_times,
               "gpu_peak_reserved_MiB": gpu_peak, "gpu_peak_allocated_MiB": gpu_alloc, "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
    if not a.no_test:
        model, _ = C.load_model(ckpt, dev)
        # BP weights must still be exactly zero
        if model.use_tab:
            w = model.tab[0].weight.detach().cpu()
            assert torch.all(w[:, C.BP_COLS] == 0), "blood-pressure weights are not zero"
        conds = ["noHW", "noDetails", "noECG"] if a.version == "C" else []
        for cond in conds:
            for name, idx in [("val_predictions", va), ("predictions", te)]:
                t2, e2 = C.apply_condition(tab, ecg_missing0, cond)
                p = C.predict(model, images, t2, e2, idx, dev)
                C.write_predictions(out / f"{name}_C-{cond}_seed{a.seed}.csv", m.iloc[idx], p)
        pv = C.predict(model, images, tab, ecg_missing0, va, dev)
        C.write_predictions(out / f"val_predictions_{tag}.csv", m.iloc[va], pv)
        pt = C.predict(model, images, tab, ecg_missing0, te, dev)
        summary["val_macro_auroc_check"] = C.macro_auroc(Y[va], pv)[0]
        summary["total_seconds"] = time.time() - t_start
        (out / f"train_summary_{tag}.json").write_text(json.dumps(summary, indent=1))
        C.write_predictions(out / f"predictions_{tag}.csv", m.iloc[te], pt)   # last: marks the run complete
    else:
        summary["total_seconds"] = time.time() - t_start
        (out / f"train_summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    log(f"done: best epoch {best_ep} val macro AUROC {best:.4f}; GPU peak reserved {gpu_peak:.0f} MiB; "
        f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
