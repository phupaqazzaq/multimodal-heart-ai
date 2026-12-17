"""Build notebooks/training_pipeline.ipynb: the whole training process of the multimodal models, step by step.

    python notebooks/make_pipeline_notebook.py
    cd notebooks && python -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 training_pipeline.ipynb
    python -m jupyter nbconvert --to html training_pipeline.ipynb

It goes into the package, so it shows EMIDEC only as totals and scores, never single patients or pictures.
Written by Claude (AI), 2026-12-17.
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
CELLS = [md("""# How the multimodal heart models are trained, step by step

Natdanai Chuwong-apichat, December 2026. Student research, not a medical device. Most of the code was made with an AI assistant (Claude); no doctor has checked the results.

| Part | Model | Data | Trained live in this notebook |
|---|---|---|---|
| **A** | ECG recording + patient details (main model) | PTB-XL, 21,388 ECGs | 1 of 5 runs, for "ECG only" and "ECG + details" |
| **B** | Heart MRI + ECG finding + patient details | EMIDEC, 100 labelled patients | 1 of 25 train/test splits, for "MRI only" and "MRI + everything" |

Both multimodal models follow the same pipeline:

```
data type 1 (ECG or MRI) -> its own encoder -> a short list of numbers --+
                                                                         +-> joined -> neural network -> chance of each diagnosis
data type 2 (details)    -> its own encoder -> a short list of numbers --+
```

All inputs come from the **same patient**, and both encoders and the joined network learn **together**.

**Words used here**
- **Encoder:** the part that turns raw data into a short list of numbers.
- **AUROC:** how well a model ranks sick above healthy. 0.5 is guessing, 1.0 is perfect. "Average AUROC" is the mean over the 5 ECG groups.
- **Epoch:** one pass through all the training data.
- **Run:** training again from a different random start.

The outputs below are saved from a real run. To run it again you need the datasets (see `DATASETS.md`) and an NVIDIA graphics card."""),
         code("""import inspect, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F
from IPython.display import Code, display
from sklearn.metrics import roc_auc_score

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
for p in ("code/multimodal_demo/model", "code/research_ecg", "code/emidec"):
    sys.path.insert(0, str(ROOT / p))
import common as C          # data table, patient details, scores
import train_signal as TS   # the ECG model

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True})
pd.set_option("display.precision", 3)

def show(*things):
    \"\"\"Print the project's real code, so what you read is what runs.\"\"\"
    display(Code("\\n\\n".join(inspect.getsource(t) for t in things), language="python"))

print("Graphics card:", torch.cuda.get_device_name(0) if DEV.type == "cuda" else "none", "| PyTorch", torch.__version__)"""),
         md("""# Part A. ECG recording + patient details (PTB-XL)

## A1. The data, and how it is split

The split was made by the PTB-XL authors. Training ECGs teach the model, validation ECGs choose the best epoch, and test ECGs only measure the score. They are never used for training or for choosing an epoch. During the whole project about 13 model versions were scored on this same test set, so small differences deserve caution."""),
         code("""meta, scaler = C.load_meta(), C.load_scaler()
tr, va, te = (np.where(meta.split == s)[0] for s in ("train", "val", "test"))
who = {s: set(meta.patient_id[meta.split == s]) for s in ("train", "val", "test")}
assert not (who["train"] & who["val"] or who["train"] & who["test"] or who["val"] & who["test"])
print("No patient is in more than one part.")
t = meta.groupby("split")[C.GROUPS].sum().loc[["train", "val", "test"]]
t.insert(0, "ECGs", [len(tr), len(va), len(te)]); t.insert(1, "patients", [len(who[s]) for s in t.index])
t.index = ["training", "validation", "test"]
t.rename(columns=C.GROUP_NAMES)"""),
         md("""One ECG can belong to several groups, so the groups add up to more than the number of ECGs.

## A2. One patient: both kinds of data

This is a test patient whom doctors labelled normal. The model reads all 12 leads; three are drawn here. The slow up-and-down drift is recording noise, for example from breathing. Real ECGs have it, so the model must learn to ignore it."""),
         code("""cache = json.loads(TS.SIG.with_suffix(".json").read_text())["ecg_ids"]
assert cache == meta.ecg_id.tolist(), "This folder holds only the demo's ECGs. Download PTB-XL and run code/research_ecg/build_signal_cache.py (see README)."
S = np.load(TS.SIG)                                     # ECGs x 1000 time points x 12 leads, in millivolts
i = int(np.where(meta.ecg_id == 334)[0][0]); sec = np.arange(1000) / 100
fig, ax = plt.subplots(3, 1, figsize=(10, 4.4), sharex=True)
for a, (name, k) in zip(ax, [("Lead II", 1), ("Lead V1", 6), ("Lead V5", 10)]):
    a.plot(sec, S[i, :, k], color=BLUE, lw=1.1); a.set_ylabel(f"{name}\\n(mV)")
ax[0].set_title("Data type 1: the ECG recording (10 seconds)", loc="left", color=INK); ax[-1].set_xlabel("seconds"); plt.tight_layout(); plt.show()
r = meta.iloc[i]
print("Data type 2: the patient details")
pd.DataFrame([{"age": r.age, "sex": "female" if r.sex == 1 else "male", "height (cm)": r.height, "weight (kg)": r.weight, "heart rate (from the ECG)": round(r.hr, 1)}]).style.hide(axis="index").format(precision=1)"""),
         md("""## A3. Preparing the data

- **ECG:** each lead is standardised (minus the average, divided by the spread). The average and spread come from the **training ECGs only**, so nothing leaks from the test set.
- **Details:** scaled the same way. Each value gets a second number that says whether it is missing. A missing value is marked as missing, never invented. PTB-XL has no blood pressure, so those inputs are switched off."""),
         code("""mean, spread = S[tr].mean(axis=(0, 1)), S[tr].std(axis=(0, 1))
S -= mean; S /= spread
tab = C.tab_ptbxl(meta, scaler)                         # 7 values + 7 "missing" marks for each ECG
Y = meta[C.GROUPS].to_numpy().astype(np.float32)        # the doctors' labels: 1 = the ECG is in this group
print("Missing in the training ECGs:", {v: f"{meta[v + '_missing'].iloc[tr].mean():.0%}" for v in ("age", "height", "weight", "hr")})
pd.DataFrame(tab[[i]][:, :14], columns=C.TAB_VARS + [v + " missing?" for v in C.TAB_VARS], index=["what the model gets"]).T"""),
         md("""## A4. The model: two encoders and one joined network

- The **ECG encoder** is our own version of `resnet1d_wang` from the published PTB-XL benchmark (Strodthoff et al. 2021).
- The **details encoder** is two small layers.
- **ReLU** between layers keeps positive numbers and turns negative ones into 0. **Sigmoid** at the end turns each score into a chance between 0 and 1.

This is the project's real code:"""),
         code("""show(TS.Block, TS.ResNet1dWang, TS.SignalNet)"""),
         code("""torch.manual_seed(0); model = TS.SignalNet("Csig")
print("Details encoder:\\n", model.tab, "\\n\\nJoined network:\\n", model.head, sep="")
shapes = []
hooks = [m.register_forward_hook(lambda m, x, y, n=n: shapes.append((n, tuple(x[0].shape[1:]), tuple(y.shape[1:])))) for n, m in
         [("ECG: first layer", model.ecg.stem), *[(f"ECG: residual block {k + 1}", b) for k, b in enumerate(model.ecg.blocks)], ("ECG encoder, whole", model.ecg), ("Details encoder", model.tab), ("Joined network", model.head)]]
model.eval()(torch.zeros(1, 12, 250), torch.zeros(1, 14), torch.zeros(1)); [h.remove() for h in hooks]
print(f"\\nNumbers the model learns: {sum(p.numel() for p in model.parameters()):,}")
pd.DataFrame(shapes, columns=["part", "goes in", "comes out"]).style.hide(axis="index")"""),
         md("""256 ECG numbers + 64 details numbers + 1 "ECG missing" mark = **321 numbers** go into the joined network. Five scores come out, one for each group.

## A5. The training loop

For every group of 128 ECGs:
1. Cut a random 2.5-second piece from each ECG.
2. Sometimes hide the ECG, all details, or height and weight (15% each). This teaches the model to cope with missing data and to use both sides.
3. The model guesses; the **loss** measures how wrong the guesses are.
4. Every learned number in **both encoders and the joined network** moves a little to make the loss smaller.

After each epoch the validation ECGs are scored, and the best epoch is kept. The steps and settings are the same as in `code/research_ecg/train_signal.py`."""),
         code("""def train(version, seed=0, epochs=50, batch=128, hide=0.15):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = TS.SignalNet(version).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=epochs * int(np.ceil(len(tr) / batch)))
    nothing_missing = np.zeros(len(meta), dtype=np.float32); best, log, t0 = -1, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train(); losses = []; order = rng.permutation(tr)
        for k in range(0, len(order), batch):
            b = order[k:k + batch]
            # 1. a random 2.5-second piece of each ECG
            start = rng.integers(0, 1000 - TS.WIN + 1, len(b)); x = np.stack([S[i, s:s + TS.WIN] for i, s in zip(b, start)])
            d, ecg_missing = tab[b].copy(), nothing_missing[b].copy()
            # 2. sometimes hide a kind of data
            if version == "Csig":
                u = rng.random(len(b)); ecg_missing[u < hide] = 1
                no_details = (u >= hide) & (u < 2 * hide); d[no_details, :7] = 0; d[no_details, 7:] = 1
                no_size = (u >= 2 * hide) & (u < 3 * hide)
                for v in ("height", "weight"):
                    d[no_size, C.vcol(v)] = 0; d[no_size, C.fcol(v)] = 1
            x = torch.from_numpy(x).to(DEV).transpose(1, 2).contiguous(); x[torch.from_numpy(ecg_missing > 0).to(DEV)] = 0
            # 3. guess, and measure how wrong the guesses are
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                scores = model(x, torch.from_numpy(d).to(DEV), torch.from_numpy(ecg_missing).to(DEV))
            loss = F.binary_cross_entropy_with_logits(scores.float(), torch.from_numpy(Y[b]).to(DEV))
            # 4. learn: both encoders and the joined network together
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        auroc = C.macro_auroc(Y[va], TS.predict(model, S, tab, nothing_missing, va, DEV))[0]
        log.append({"epoch": epoch, "loss": np.mean(losses), "validation AUROC": auroc})
        if auroc > best:
            best, best_epoch, weights = auroc, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    print(f"{version}: best epoch {best_epoch} of {epochs}, validation AUROC {best:.4f}, {(time.time() - t0) / 60:.1f} minutes")
    return model, pd.DataFrame(log)

ecg_only, log_a = train("Asig")          # ECG only
combined, log_c = train("Csig")          # ECG + details, one model"""),
         code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, col, title in [(ax[0], "loss", "Training loss (lower is better)"), (ax[1], "validation AUROC", "Validation AUROC (higher is better)")]:
    for log, name, c in [(log_a, "ECG only", BLUE), (log_c, "ECG + details", ORANGE)]:
        a.plot(log.epoch, log[col], color=c, lw=2, label=name)
    a.set_title(title, loc="left", color=INK); a.set_xlabel("epoch"); a.legend(frameon=False)
plt.tight_layout(); plt.show()"""),
         md("""The two training losses cannot be compared directly: the combined model has a harder exercise, because data is sometimes hidden from it.

## A6. The test: ECGs the models never saw

Each 10-second test ECG is read in 2.5-second windows, and the highest chance for each group is used (as in the published benchmark)."""),
         code("""full = np.zeros(len(meta), dtype=np.float32)
test = {"ECG only": TS.predict(ecg_only, S, tab, full, te, DEV), "ECG + details": TS.predict(combined, S, tab, full, te, DEV)}
live = pd.DataFrame({k: [roc_auc_score(Y[te][:, j], p[:, j]) for j in range(5)] for k, p in test.items()}, index=[C.GROUP_NAMES[g] for g in C.GROUPS])
live.loc["average of the 5 groups"] = live.mean(); live"""),
         md("""**One run is not enough to judge a difference this small.** The project trained each version 5 times, and these are the results used in the report:"""),
         code("""SAVED = ROOT / "runs/research_ecg/results"
def saved(v, s):
    d = pd.read_csv(SAVED / f"predictions_{v}_seed{s}.csv"); return np.mean([roc_auc_score(d[f"true_{g}"], d[f"prob_{g}"]) for g in C.GROUPS])
five = pd.DataFrame({"ECG only": [saved("Asig", s) for s in range(5)], "ECG + details": [saved("Csig", s) for s in range(5)]}, index=[f"run {s + 1}" for s in range(5)])
five["gain"] = five["ECG + details"] - five["ECG only"]; n_better = int((five.gain > 0).sum()); five.loc["average"] = five.mean()
print(f"Adding the details is better in {n_better} of 5 runs. The run trained above repeats run 1.")
five.style.format("{:.4f}")"""),
         md("""**Is that gain really from the details?** Not only. The combined model was also trained with inputs hidden at random, and the ECG-only model was not. So the project ran a fair control: the same network and the same training, but with the details **always marked missing**. The rule was written before the runs: the details help only if the 95% range is above 0 and at least 4 of 5 runs agree."""),
         code("""control = [saved("C0sig", s) for s in range(5)]
fair = pd.DataFrame({"control: details always missing": control, "ECG + details": [saved("Csig", s) for s in range(5)]}, index=[f"run {s + 1}" for s in range(5)])
fair["gain from the details"] = fair.iloc[:, 1] - fair.iloc[:, 0]; fair_better = int((fair.iloc[:, 2] > 0).sum()); fair.loc["average"] = fair.mean()
lo, hi = json.loads((SAVED / "metrics.json").read_text())["differences"]["Csig minus C0sig"]["macro_auroc"]["ci95"]
print(f"Fair gain: {fair.iloc[-1, 2]:+.4f} (95% range {lo:+.4f} to {hi:+.4f}), better in {fair_better} of 5 runs.")
fair.style.format("{:.4f}")"""),
         md("""The details pass the rule, but **only just**: the gain is about 0.002. The range counts different test patients, not the luck of each training run; counting both, it would touch 0. Part of the gain may also come from whether height and weight were recorded, not from their values.

The gain is small because doctors chose these five groups by reading the ECG itself, so the ECG already holds almost all of the answer.

## A7. Does the model really use both kinds of data?

The combined model is tested again with one kind of data hidden."""),
         code("""rows = {"everything": live.loc["average of the 5 groups", "ECG + details"]}
d2, e2 = C.apply_condition(tab, full, "noDetails"); rows["details hidden"] = C.macro_auroc(Y[te], TS.predict(combined, S, d2, e2, te, DEV))[0]
d2, e2 = C.apply_condition(tab, full, "noECG"); rows["ECG hidden"] = C.macro_auroc(Y[te], TS.predict(combined, np.zeros((len(S), 1000, 12), np.float32), d2, e2, te, DEV))[0]
pd.Series(rows, name="average AUROC on the test ECGs").to_frame()"""),
         code("""del S, ecg_only, combined, model                    # free memory before the MRI part
import gc; gc.collect(); torch.cuda.empty_cache()"""),
         md("""# Part B. Heart MRI + ECG finding + patient details (EMIDEC)

Here the main data type is a **medical image**: slices of the heart taken after a contrast dye that makes damaged muscle bright. The question is whether the heart muscle has heart attack damage.

EMIDEC (Lalande et al. 2020) is for non-commercial research only, and every user must accept its terms. So this notebook shows totals and scores, not single patients or pictures.

## B1. The data"""),
         code("""import mri_fusion as M
table, vols, outlines, zooms = M.load(); y = table.y.to_numpy()
print(f"{len(y)} patients with a label: {y.sum()} with heart attack damage, {(y == 0).sum()} with a normal heart")
print(f"MRI slices per patient: {min(map(len, vols))} to {max(map(len, vols))}")
words = {"ecg_st": "ECG finding (raised ST segment)", "tob1": "smoker", "tob2": "non-smoker", "tob3": "former smoker", "hypertension": "high blood pressure", "family": "family history",
         "troponin": "troponin (blood test)", "ntprobnp": "NT-proBNP (blood test)", "killip": "Killip score (heart failure signs)", "lvef": "ejection fraction (pumping strength, from ultrasound)"}
print("Details the model gets:", ", ".join(words.get(c, c) for c in M.SETS["all"]))"""),
         md("""## B2. The model

1. A small **finder** network locates the heart, and each slice is cut to 128 x 128 pixels around it.
2. The **MRI encoder** (ResNet-18, pre-trained on everyday photos) turns each slice into 64 numbers. Their average and maximum over the slices give 128 numbers.
3. The **details encoder** gives 32 numbers.
4. The **joined network** turns 128 + 32 numbers into one chance.
5. A **decoder** draws the heart muscle and the damage from the same MRI encoder. This extra exercise helps the encoder learn from few patients."""),
         code("""show(M.Net, M.details_encoder, M.head)"""),
         md("""## B3. Training, on one of the 25 splits

With only 100 patients, one test set would be too small. So the patients are divided into 5 parts: the model trains on 4 parts and is tested on the fifth, until everyone has been tested. All of this is repeated 5 times with new parts, giving 25 trainings for each version.

Here the **first** split is trained live: 80 patients to learn from, 20 the model never sees. The number of epochs (40) was fixed before any result was seen."""),
         code("""show(M.train_net)"""),
         code("""learn, held_out = M.folds(y, 0)[0]; assert not set(learn) & set(held_out)
true_centre = [M.centre(m > 0, z) for m, z in zip(outlines, zooms)]
t0 = time.time(); finder = M.train_finder(vols, outlines, zooms, learn, 0)
centres = {i: M.find(finder, vols[i], zooms[i]) for i in held_out}       # no doctor's outline is used for held-out patients
off = np.median([np.linalg.norm(centres[i] - true_centre[i]) for i in held_out])
print(f"Finder trained in {time.time() - t0:.0f} s. On held-out patients its heart centre is off by {off:.1f} mm (median).")
logs, split = {}, {}
for name, cols in [("MRI only", "none"), ("MRI + everything", "all")]:
    t0 = time.time(); details, _, _ = M.scale_details(table, M.SETS[cols], learn)      # scaled with the 80 training patients only
    net, log = M.train_net(vols, outlines, zooms, true_centre, details, y, learn, 0)
    p, _, _ = M.predict(net, vols, zooms, centres, details, held_out); logs[name] = np.array(log)
    split[name] = {"AUROC on the 20 held-out patients": roc_auc_score(y[held_out], p), "right out of 20": int(((p >= .5) == y[held_out]).sum())}
    print(f"{name}: trained in {time.time() - t0:.0f} s")
pd.DataFrame(split).T.astype({"right out of 20": int})"""),
         code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, k, title in [(ax[0], 0, "Diagnosis loss (lower is better)"), (ax[1], 1, "Drawing loss of the decoder (lower is better)")]:
    for (name, log), c in zip(logs.items(), (BLUE, ORANGE)):
        a.plot(range(1, len(log) + 1), log[:, k], color=c, lw=2, label=name)
    a.set_title(title, loc="left", color=INK); a.set_xlabel("epoch"); a.set_ylim(bottom=0); a.legend(frameon=False)
plt.tight_layout(); plt.show()"""),
         md("""**Do not read much into these scores.** Twenty patients are far too few: even a perfect 1.000 here proves very little, because one patient more or less changes the score a lot. That is why the results below use all 25 splits.

## B4. The full result: all 100 patients, 5 repeats"""),
         code("""res = json.loads((ROOT / "runs/emidec/metrics.json").read_text())
names = {"mri": "MRI only", "mri_ecg": "MRI + ECG finding", "mri_bed": "MRI + ECG finding + simple details", "mri_all": "MRI + everything", "lr_all": "No MRI: everything else", "scar_mri": "Amount of damage drawn from the MRI alone (not planned)"}
fig, ax = plt.subplots(figsize=(9, 2.9))
for k, (v, n) in enumerate(names.items()):
    r = res[v]; ax.plot([r["lo"], r["hi"]], [k, k], color=BLUE, lw=2, solid_capstyle="round"); ax.plot(r["auroc"], k, "o", color=BLUE, ms=8, mec="white", mew=2)
    ax.annotate(f"{r['auroc']:.3f}", (r["auroc"], k), xytext=(0, 8), textcoords="offset points", ha="center", color=INK)
ax.set_yticks(range(len(names)), names.values(), color=INK); ax.invert_yaxis(); ax.set_ylim(len(names) - .6, -.8); ax.set_xlabel("AUROC (dot) and 95% range (line)"); ax.grid(axis="y", visible=False)
ax.set_title("The ranges overlap: 100 patients are too few to separate the versions", loc="left", color=INK); plt.tight_layout(); plt.show()
pd.DataFrame({names[v]: {"AUROC": res[v]["auroc"], "95% range, low": res[v]["lo"], "95% range, high": res[v]["hi"], "right out of 100 (average)": res[v].get("right", np.nan)} for v in names}).T"""),
         code("""gain, lo, hi, better = res["diff"]["mri_all-mri"]
print(f"MRI + everything minus MRI only: {gain:+.3f} (95% range {lo:+.3f} to {hi:+.3f}), better in {better} of 5 repeats.")
print("The range includes 0, so the gain is likely but NOT proven.")
mixed = pd.concat([pd.read_csv(f) for f in (ROOT / "runs/emidec/predictions").glob("shuffled_rep*.csv")])
print(f"\\nMixed-up labels: the model scores {roc_auc_score(mixed.y, mixed.mri_all):.3f}. It should be about 0.5 (guessing).")
print("This shows that test patients do not leak into training. It cannot show whether an input already contains the diagnosis.")"""),
         md("""Three honest points:
- The other inputs **without any MRI** already score 0.934, so this test does not show that the MRI adds something on top of them.
- The planned main question, adding only the ECG finding and simple details to the MRI, showed no clear gain (0.902 to 0.909).
- The amount of damage that the decoder draws from the **MRI alone** scores 0.951, and no joined model beat it. That check was not planned, and the doctors' outlines it learned from exist only for patients with damage."""),
         md("""# Summary"""),
         code("""pd.DataFrame([
    ["A. ECG recording + details", f"{five.loc['average', 'ECG only']:.3f} (ECG only)", f"{five.loc['average', 'ECG + details']:.3f}", f"The details themselves add about {fair.iloc[-1, 2]:.3f} in a fair test, only just above 0"],
    ["B. Heart MRI + ECG finding + details", f"{res['mri']['auroc']:.3f} (MRI only)", f"{res['mri_all']['auroc']:.3f}", "Larger gain, not proven: only 100 patients. The damage drawn from the MRI alone scores 0.951"]],
    columns=["Model", "One kind of data", "Combined", "What it means"]).style.hide(axis="index")"""),
         md("""**Limits**
- In part A, the labels come from the ECG itself, so other data can only add a little.
- In part B, the diagnosis was made from the same MRI together with clinical information, which makes both look strong.
- Neither model has been tested on patients from another hospital.

**Next step:** a larger dataset where the diagnosis comes from a different test than the model's inputs, such as ECG recordings with diagnoses from heart ultrasound.""")]

nb = nbf.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
out = Path(__file__).resolve().parent / "training_pipeline.ipynb"
nbf.write(nb, out)
print("wrote", out.name, len(CELLS), "cells")
