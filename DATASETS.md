# Datasets: links, licences and where to put them

The full datasets are not in this repository. Please download them from these official pages.
It holds the PTB-XL ECGs shown in the demo, and the table of patient details and labels for all 21,388 PTB-XL ECGs we used (CC BY 4.0).

| Dataset | Official page | Licence | Sign-up? | Put it in | Used for |
|---|---|---|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | CC BY 4.0 | No | `data/ptbxl/raw/ptb-xl-1.0.3/` (rename the unzipped folder, so that `records100/` is directly inside) | Main multimodal model (ECG + details) |
| PTB-XL+ 1.0.1 | https://physionet.org/content/ptb-xl-plus/1.0.1/ | CC BY 4.0 | No | `data/ptbxl/plus/12sl_features.csv` (one file from its `features/` folder) | Extra ECG measurements |
| EMIDEC 1.0.1 | https://emidec.com/dataset | CC BY-NC-SA 4.0, non-commercial research only | No, but you must agree to the terms | `data/emidec/train/` and `data/emidec/test/` (unzip each file there) | Heart MRI + ECG finding + details |
| Wuhan heart dataset ("A Multi-Pathology Ballistocardiogram Dataset") | https://doi.org/10.6084/m9.figshare.28416896 | CC BY 4.0 | No | Its code is not in this repository | Heart ultrasound + ECG recording + details |

Used only in earlier or side work, not in this repository:

| Dataset | Official page | Licence |
|---|---|---|
| ACDC (heart MRI) | https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html | CC BY-NC-SA 4.0 |
| MUSIC 1.0.1 (heart failure) | https://physionet.org/content/music-sudden-cardiac-death/1.0.1/ | Open Database License |
| MIMIC-IV demo 2.2 | https://physionet.org/content/mimic-iv-demo/2.2/ | Open Database License |
| MIMIC-IV-ECG 1.0 | https://physionet.org/content/mimic-iv-ecg/1.0/ | Open Database License |

Please cite each dataset you use. The full citations, known faults and papers that used each dataset are in the project report.
