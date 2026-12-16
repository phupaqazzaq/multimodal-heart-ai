# EMIDEC: heart MRI + ECG finding + patient details (same 100 patients)

5 repeats of 5-fold cross-validation; AUROC averaged over repeats; 95% ranges resample patients and repeats.

| Version | AUROC | 95% range | Sensitivity | Specificity | Right of 100 |
|---|---|---|---|---|---|
| ecg | 0.709 | 0.596 to 0.816 | 0.84 | 0.67 | 78.0 |
| lr_ecg | 0.704 | 0.590 to 0.812 | 0.84 | 0.67 | 78.0 |
| bed | 0.796 | 0.689 to 0.885 | 0.88 | 0.65 | 80.2 |
| lr_bed | 0.867 | 0.779 to 0.938 | 0.88 | 0.70 | 82.0 |
| all | 0.935 | 0.886 to 0.973 | 0.91 | 0.78 | 86.8 |
| lr_all | 0.934 | 0.884 to 0.975 | 0.92 | 0.77 | 87.2 |
| mri | 0.902 | 0.844 to 0.950 | 0.92 | 0.65 | 83.0 |
| mri_ecg | 0.940 | 0.898 to 0.973 | 0.95 | 0.73 | 87.6 |
| mri_bed | 0.909 | 0.857 to 0.954 | 0.92 | 0.73 | 85.6 |
| mri_all | 0.938 | 0.893 to 0.974 | 0.93 | 0.75 | 87.0 |
| scar_mri | 0.951 | 0.908 to 0.983 | | | |
| avg_mri_bed | 0.924 | 0.864 to 0.968 | 0.94 | 0.70 | 86.0 |
| avg_mri_all | 0.950 | 0.906 to 0.982 | 0.94 | 0.78 | 88.8 |

| Difference | AUROC | 95% range | Repeats better |
|---|---|---|---|
| mri_bed minus mri | +0.007 | -0.025 to +0.040 | 2 of 5 |
| mri_all minus mri | +0.036 | -0.001 to +0.077 | 5 of 5 |
| mri_ecg minus mri | +0.039 | -0.002 to +0.082 | 4 of 5 |
| mri_bed minus lr_bed | +0.042 | -0.032 to +0.123 | 5 of 5 |
| mri_all minus lr_all | +0.004 | -0.038 to +0.048 | 3 of 5 |
| lr_bed minus lr_ecg | +0.163 | +0.071 to +0.254 | 5 of 5 |
| avg_mri_bed minus mri | +0.022 | -0.021 to +0.064 | 5 of 5 |
| avg_mri_all minus mri | +0.048 | +0.012 to +0.088 | 5 of 5 |

Heart finder, held-out patients: centre off by median 5.5 mm, worst 52.1 mm.
Decoder drawings on held-out patients (Dice, mri): heart 0.939, damage 0.452 (P cases).
50 unlabelled contest cases (official counts: 33 pathological, 17 normal; which is which is not published): called abnormal mri 26, mri_ecg 26, mri_bed 27, mri_all 29.
Mixed-up-label check (mri_all, should be about 0.5): 0.491.
