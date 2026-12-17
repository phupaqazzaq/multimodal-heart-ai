# Research ECG model (raw signal) vs v1 image models, PTB-XL test fold 10

2158 test ECGs. Macro = average over the 5 groups. 95% ranges: test patients resampled 2000 times. Asig/Csig: our re-implementation of resnet1d_wang (Strodthoff et al. 2021).

| Version | What | Seeds | Macro AUROC (sd) | 95% range | Macro F1 (sd) | 95% range |
|---|---|---|---|---|---|---|
| Asig | research ECG signal model only | 5 | 0.930 (0.001) | 0.923 to 0.936 | 0.752 (0.002) | 0.737 to 0.765 |
| Csig | research ECG signal model + details | 5 | 0.933 (0.001) | 0.926 to 0.939 | 0.757 (0.003) | 0.743 to 0.770 |
| C0sig | control: trained exactly as Csig, details always marked missing | 5 | 0.930 (0.002) | 0.923 to 0.937 | 0.752 (0.004) | 0.738 to 0.765 |
| Csig-noDetails | Csig with details left out at test | 5 | 0.931 (0.001) | 0.924 to 0.937 | 0.753 (0.002) | 0.738 to 0.766 |
| Csig-noECG | Csig with the ECG left out at test | 5 | 0.698 (0.002) | 0.683 to 0.713 | 0.470 (0.002) | 0.457 to 0.484 |
| A | v1 ECG image only | 8 | 0.915 (0.003) | 0.908 to 0.923 | 0.730 (0.005) | 0.715 to 0.743 |
| C | v1 ECG image + details | 8 | 0.918 (0.003) | 0.910 to 0.925 | 0.736 (0.004) | 0.721 to 0.749 |

| Comparison | AUROC difference | 95% range | Seeds won | F1 difference | 95% range | Seeds won |
|---|---|---|---|---|---|---|
| Csig minus C0sig | +0.002 | +0.000 to +0.004 | 4 of 5 | +0.005 | +0.000 to +0.011 | 4 of 5 |
| C0sig minus Asig | +0.001 | -0.001 to +0.002 | 3 of 5 | +0.000 | -0.005 to +0.005 | 2 of 5 |
| Csig minus Asig | +0.003 | +0.001 to +0.005 | 5 of 5 | +0.006 | +0.000 to +0.011 | 5 of 5 |
| Csig minus Csig-noDetails | +0.002 | +0.000 to +0.003 | 5 of 5 | +0.004 | -0.000 to +0.009 | 5 of 5 |
| Asig minus A | +0.014 | +0.010 to +0.018 | 5 of 5 | +0.022 | +0.013 to +0.031 | 5 of 5 |
| Csig minus C | +0.014 | +0.010 to +0.019 | 5 of 5 | +0.021 | +0.013 to +0.031 | 5 of 5 |

Published for comparison (not rerun by us): resnet1d_wang 0.930 macro AUROC on the same 5 groups (Strodthoff et al. 2021, signal only).
