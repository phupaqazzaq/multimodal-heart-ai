# Multimodal heart AI

Student research by Natdanai Chuwong-apichat. Two browser prediction demos and a Wuhan study comparing six combinations of inputs. Each study uses a separate group of people.

**This is not a medical device.** Most of the code was made with an AI assistant (Claude), and no doctor has checked the results.

| Model | Data | Score (AUROC) | Without the extra data |
|---|---|---|---|
| ECG recording + patient details (main) | PTB-XL, 21,388 ECGs | 0.933 | 0.930, ECG only |
| Heart MRI + ECG finding, blood tests and details | EMIDEC, 100 labelled patients | 0.938 | 0.902, MRI only |

AUROC: 0.5 is guessing and 1.0 is perfect. Both models sort patients into known groups; they do not forecast future illness.

**What the scores do and do not show**

- **ECG model:** in a fair test with the same training, the details themselves add about 0.002 (95% range +0.0004 to +0.0041, 4 of 5 runs). That is only just above zero. The ECG does almost all the work, because doctors defined the five groups from the ECG.
- **MRI model:** the gain is uncertain with 100 patients. The other inputs without any MRI score 0.934, and the amount of damage drawn from the MRI alone scores 0.951 (an unplanned check). No joined model beat that.
- Each model was tested only on patients from its own dataset, never on patients from another hospital or country.

**Try both models in your browser:** https://huggingface.co/spaces/phupaqazzaq/multimodal-heart-ai

## Wuhan study · electrocardiogram, ultrasound and details

[Explore all six input combinations](https://phupaqazzaq-multimodal-heart-ai.static.hf.space/wuhan.html). Compare **Details** with **All three** to see how the same person's recordings enter the model. The page uses a schematic illustration. The ten-person software check provides no performance estimate for the full cohort.

The [Wuhan dataset paper](https://doi.org/10.1038/s41597-025-05287-z) describes 85 participants. We matched 77 people with a mitral-valve recording, an electrical trace and a spreadsheet row. The optional local viewer reads a Wuhan meeting file in the browser.

## What is here

| Folder | What |
|---|---|
| `demo/` | The demo of the main model, with 42 test ECGs. It runs in the browser. Its heart MRI tab opens the online demo |
| `demo/model-flow.html` | Every step of both models, from input to answer |
| `figures/` | Flow diagrams of both models |
| `notebooks/` | The training process with code and results (`demo/training.html` is the same as a web page) |
| `code/research_ecg/` | Main model: ECG recording + patient details |
| `code/emidec/` | Heart MRI model |
| `code/multimodal_demo/` | Data preparation and shared functions for PTB-XL |
| `data/ptbxl/prepared/` | Patient details and labels of the 21,388 PTB-XL ECGs we used, ready for training |
| `runs/` | Scores, and the ECG model's answers for the test ECGs |
| `DATASETS.md` | Where to get the data, and the licences |

## Open the demo on your computer

    cd demo
    python -m http.server 8000

Then open http://localhost:8000.

## Train the models again

Use Python 3.11 and an NVIDIA graphics card. Download the data first (see `DATASETS.md`), then run from this folder:

    pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
    python code/research_ecg/build_signal_cache.py
    python code/research_ecg/train_signal.py --version Csig --seed 0      # ECG + details; repeat for seeds 1 to 4
    python code/research_ecg/train_signal.py --version Asig --seed 0      # ECG only
    python code/research_ecg/train_signal.py --version C0sig --seed 0     # fair control: details always hidden
    python code/research_ecg/evaluate_signal.py
    python code/emidec/mri_fusion.py train                                # heart MRI model
    python code/emidec/mri_fusion.py evaluate

Not included: the full datasets, the trained PyTorch files, and the older models that read the ECG as a picture. The trained ECG model is in `demo/` in ONNX format.

## Data and method

- PTB-XL: Wagner et al. 2020, https://doi.org/10.1038/s41597-020-0495-6 (CC BY 4.0). The demo holds 42 ECGs from its test set.
- EMIDEC: Lalande et al. 2020, https://doi.org/10.3390/data5040089 (CC BY-NC-SA 4.0, research only). No images, model files or per-patient results are in this repository. The online demo shows them under the same licence.
- The ECG encoder follows resnet1d_wang in Strodthoff et al. 2021, https://doi.org/10.1109/JBHI.2020.3022989. It is our own code.
- Licence: MIT for the code. The PTB-XL data keep their CC BY 4.0 licence. See `LICENSE`.
