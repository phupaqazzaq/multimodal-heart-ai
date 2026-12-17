# Research ECG model in v1: summary (2026-12-14)

v1's ECG-picture branch replaced by the ECG model from the research literature: our own re-implementation of
`resnet1d_wang` (Strodthoff, Wagner, Schaeffter, Samek 2021, IEEE JBHI), which reads the raw 100 Hz 12-lead
signal. The original code (helme/ecg_ptbxl_benchmarking) is GPL-3.0, so it was read but not copied.
Everything else as v1: same patient details, same fusion and modality dropout, blood pressure held at zero,
same split (train folds 1-8, validation 9, test 10 = 2,158 ECGs), same scoring. 5 seeds per version.
Full table: `results/metrics.md`. Code: `code/research_ecg/`.

| Version | Macro AUROC | Macro F1 |
|---|---|---|
| v1 A: ECG picture only | 0.915 | 0.730 |
| v1 C: ECG picture + details | 0.918 | 0.736 |
| Asig: research ECG signal model only | **0.930** (paper: 0.930) | 0.752 |
| Csig: research ECG signal model + details | **0.933** | **0.757** |

- **Reproduction:** Asig matches the published 0.930 exactly, so the re-implementation is faithful.
- **Fair control (C0sig, added 2026-12-17):** Csig was trained with inputs hidden at random and Asig was not, so their
  difference mixes two things. C0sig has the same network and training as Csig, but its details are always marked missing.
  It scores 0.930.
- **Details help a little, borderline:** Csig minus C0sig = +0.0022 AUROC (95% range +0.0004 to +0.0041, 4 of 5 seeds).
  This passes the rule written before the runs. If the luck of the training runs is counted too, the range is
  -0.0005 to +0.0049. Csig minus Asig, the difference reported before, is +0.003 (+0.001 to +0.005, 5 of 5 seeds).
- **The model uses the details:** blanking them at test lowers Csig by 0.002 (5 of 5 seeds).
- **Signal beats picture:** +0.014 AUROC and +0.022 F1 over v1 (5 of 5 seeds), because a picture loses detail.
- **Part of the gain may come from whether height and weight were recorded, not from their values.** With the trained model,
  replacing the values by the average but keeping the missing marks lost 0.0001; marking them missing lost 0.0012.
  These checks changed the inputs at test time only; nothing was trained again.
- Caveat: the 5 seeds share the same test patients; the ranges in `metrics.md` resample patients only. About 13 model
  versions were scored on this same test set during the project, so small differences deserve caution.
- Checked by AI reviewers only, not by a person. Both versions are in the demos.
