# Multimodal heart AI

Student research by Natdanai Chuwong-apichat. Two models that each combine several kinds of heart data from the same patient.

**This is not a medical device.** Most of the code was made with an AI assistant (Claude), and no doctor has checked the results.

| Model | Data | Score (AUROC) | Without the extra data |
|---|---|---|---|
| ECG recording + patient details (main) | PTB-XL, 21,388 ECGs | 0.933 | 0.930, ECG only |
| Heart MRI + ECG finding, blood tests and details | EMIDEC, 100 labelled patients | 0.938 | 0.902, MRI only |

AUROC: 0.5 is guessing and 1.0 is perfect. The first gain is small but appeared in 5 of 5 training runs. The second is not proven, because there are only 100 patients.

**Try it in your browser:** https://huggingface.co/spaces/phupaqazzaq/multimodal-heart-ai

## What is here

| Folder | What |
|---|---|
| `demo/` | The demo. It runs in the browser: the main model with 42 test ECGs |
| `demo/model-flow.html` | Every step of both models, from input to answer |
| `notebooks/` | The training process with code and results |
| `code/research_ecg/` | Main model: ECG recording + patient details |
| `code/emidec/` | Heart MRI model |
| `code/multimodal_demo/` | Data preparation for PTB-XL |
| `runs/` | Scores |
| `DATASETS.md` | Where to get the data, and the licences |

## Open the demo on your computer

    cd demo
    python -m http.server 8000

Then open http://localhost:8000.

## Data and method

- PTB-XL: Wagner et al. 2020, https://doi.org/10.1038/s41597-020-0495-6 (CC BY 4.0). The demo holds 42 ECGs from its test set.
- EMIDEC: Lalande et al. 2020, https://doi.org/10.3390/data5040089 (CC BY-NC-SA 4.0, research only). No images, model files or per-patient results are shared here.
- The ECG encoder follows resnet1d_wang in Strodthoff et al. 2021, https://doi.org/10.1109/JBHI.2020.3022989. It is our own code.
