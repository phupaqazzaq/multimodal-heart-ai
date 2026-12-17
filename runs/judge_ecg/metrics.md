# Judge model on PTB-XL (test fold 10, 2,158 ECGs)

AUROC: 0.5 = guessing, 1.0 = perfect. F1: balance of hits and false alarms. Average of the 5 groups and 5 training runs.
95% ranges: test patients resampled 2,000 times. The main comparison, fixed before testing, is judge minus ECG expert.

| Model | AUROC | 95% range | F1 | 95% range |
|---|---|---|---|---|
| ECG expert alone (the starting answer) | 0.930 | 0.923 to 0.936 | 0.752 | 0.737 to 0.765 |
| older model: ECG + details, trained all together | 0.933 | 0.926 to 0.939 | 0.757 | 0.743 to 0.770 |
| judge: ECG + details + measurements | 0.933 | 0.926 to 0.940 | 0.756 | 0.742 to 0.770 |
| judge: ECG + details | 0.931 | 0.924 to 0.938 | 0.755 | 0.741 to 0.768 |
| judge: ECG + measurements | 0.931 | 0.924 to 0.938 | 0.755 | 0.740 to 0.769 |
| control: judge with nothing to add | 0.931 | 0.924 to 0.938 | 0.755 | 0.741 to 0.768 |
| details alone | 0.706 | 0.692 to 0.721 | 0.477 | 0.463 to 0.491 |
| measurements alone | 0.903 | 0.893 to 0.911 | 0.708 | 0.692 to 0.723 |
| judge with the ECG answer hidden at test | 0.895 | 0.886 to 0.904 | 0.698 | 0.681 to 0.713 |
| joined encoders: ECG + details + measurements | 0.926 | 0.918 to 0.932 | 0.746 | 0.732 to 0.760 |
| joined encoders, details hidden at test | 0.922 | 0.915 to 0.929 | 0.743 | 0.728 to 0.756 |
| joined encoders, measurements hidden at test | 0.920 | 0.912 to 0.927 | 0.733 | 0.719 to 0.747 |
| joined encoders, ECG hidden at test | 0.888 | 0.879 to 0.896 | 0.694 | 0.678 to 0.708 |

| Comparison | AUROC difference | 95% range | Runs better | F1 difference | 95% range | Runs better |
|---|---|---|---|---|---|---|
| joint minus Asig | -0.0042 | -0.0072 to -0.0010 | 0 of 5 | -0.0054 | -0.0127 to +0.0019 | 1 of 5 |
| joint minus Csig | -0.0071 | -0.0101 to -0.0040 | 0 of 5 | -0.0110 | -0.0181 to -0.0041 | 1 of 5 |
| joint minus joint-noDetails | +0.0034 | +0.0018 to +0.0050 | 5 of 5 | +0.0036 | -0.0011 to +0.0082 | 4 of 5 |
| joint minus joint-noMeasures | +0.0058 | +0.0028 to +0.0090 | 5 of 5 | +0.0128 | +0.0063 to +0.0194 | 5 of 5 |
| judge minus joint | +0.0078 | +0.0055 to +0.0100 | 5 of 5 | +0.0100 | +0.0042 to +0.0157 | 5 of 5 |
| judge-details minus judge-ecgonly | +0.0002 | -0.0009 to +0.0013 | 3 of 5 | +0.0002 | -0.0042 to +0.0044 | 2 of 5 |
| judge-measures minus judge-ecgonly | +0.0004 | -0.0017 to +0.0024 | 3 of 5 | -0.0006 | -0.0066 to +0.0053 | 2 of 5 |
| judge minus Asig | +0.0036 | +0.0013 to +0.0059 | 5 of 5 | +0.0046 | -0.0023 to +0.0117 | 5 of 5 |
| judge minus judge-ecgonly | +0.0022 | +0.0000 to +0.0044 | 5 of 5 | +0.0011 | -0.0055 to +0.0080 | 3 of 5 |
| judge minus Csig | +0.0007 | -0.0021 to +0.0034 | 3 of 5 | -0.0010 | -0.0091 to +0.0066 | 2 of 5 |
| judge-details minus Asig | +0.0016 | +0.0004 to +0.0028 | 5 of 5 | +0.0038 | -0.0008 to +0.0083 | 4 of 5 |
| judge-measures minus Asig | +0.0017 | -0.0004 to +0.0038 | 4 of 5 | +0.0029 | -0.0033 to +0.0092 | 4 of 5 |
| judge minus judge-details | +0.0020 | -0.0002 to +0.0042 | 5 of 5 | +0.0009 | -0.0058 to +0.0081 | 3 of 5 |
| judge minus judge-measures | +0.0019 | +0.0008 to +0.0029 | 5 of 5 | +0.0017 | -0.0023 to +0.0055 | 3 of 5 |
| judge-ecgonly minus Asig | +0.0014 | +0.0008 to +0.0020 | 5 of 5 | +0.0035 | +0.0003 to +0.0067 | 4 of 5 |

| AUROC by group | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| ECG expert alone (the starting answer) | 0.948 | 0.937 | 0.933 | 0.925 | 0.906 |
| older model: ECG + details, trained all together | 0.951 | 0.940 | 0.936 | 0.927 | 0.909 |
| judge: ECG + details + measurements | 0.951 | 0.942 | 0.937 | 0.923 | 0.913 |
| joined encoders: ECG + details + measurements | 0.946 | 0.934 | 0.930 | 0.916 | 0.902 |
