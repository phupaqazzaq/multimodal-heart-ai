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
- **Details help:** Csig minus Asig = +0.003 AUROC (95% range +0.001 to +0.005, 5 of 5 seeds) and
  +0.006 F1 (+0.000 to +0.011, 5 of 5). Unlike v1, the AUROC range stays above zero. Size matches the
  published +0.002 to +0.010 (Mehari and Strodthoff 2023).
- **The model uses the details:** blanking them at test lowers Csig by 0.002 (5 of 5 seeds).
- **Signal beats picture:** +0.014 AUROC and +0.022 F1 over v1 (5 of 5 seeds), because a picture loses detail.
- Caveat: the 5 seeds share the same test patients; ranges resample patients only.
- Not reviewed independently yet. Not in the demo page or online Space yet (the page draws ECG pictures).
