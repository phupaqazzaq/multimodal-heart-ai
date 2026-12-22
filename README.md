# Multimodal heart AI

Student research by Natdanai Chuwong-apichat. Three separate studies that use different people and are not connected. Inside each study, all inputs of one example come from the same person.

**This is not a medical device.** Most of the code was made with AI assistants (Claude and ChatGPT), and no doctor has checked the results.

| Model | Data | Score (AUROC) | Without the extra data |
|---|---|---|---|
| ECG recording + patient details (main) | PTB-XL, 21,388 ECGs | 0.933 | 0.930, ECG only |
| Heart MRI + ECG finding, blood tests and details | EMIDEC, 100 labelled patients | 0.938 | 0.902, MRI only |
| Heart ultrasound images + ECG recording + details (new) | Wuhan, 77 people | 0.859 | 0.750, details only |

AUROC: 0.5 is guessing and 1.0 is perfect. The models sort patients into known groups; they do not forecast future illness.

**What the scores do and do not show**

- **ECG model:** in a fair test with the same training, the details themselves add about 0.002 (95% range +0.0004 to +0.0041, 4 of 5 runs). That is only just above zero. The ECG does almost all the work, because doctors defined the five groups from the ECG.
- **MRI model:** the gain is uncertain with 100 patients. The other inputs without any MRI score 0.934, and the amount of damage drawn from the MRI alone scores 0.951 (an unplanned check). No joined model beat that.
- **Ultrasound model:** the gain is not proven with 17 ill people, and the contribution of the images is uncertain (details below).
- Each model was tested only on patients from its own dataset, never on patients from another hospital or country.

**Try the demos in your browser:** https://huggingface.co/spaces/phupaqazzaq/multimodal-heart-ai

## Heart ultrasound + ECG recording + details (Wuhan)

One model reads heart ultrasound images, a single-lead ECG recording and the age, sex, height and weight of the same person. It gives one score: does this person belong to the ill or the normal group? 77 people, 17 of them ill, 5-fold cross-validation repeated 5 times.

| Inputs | Score (AUROC) | 95% range |
|---|---|---|
| Age only | 0.809 | 0.689 to 0.910 |
| Details | 0.750 | 0.598 to 0.880 |
| ECG | 0.797 | 0.620 to 0.949 |
| Ultrasound images | 0.582 | 0.441 to 0.722 |
| ECG + ultrasound images | 0.806 | 0.644 to 0.941 |
| All three | 0.859 | 0.740 to 0.957 |

- All three scored 0.109 higher than the details alone (95% range -0.033 to +0.271). The range includes zero, so **the gain is not proven**.
- **What the images add is uncertain.** The main comparison adds both ECG and ultrasound, so it cannot isolate the contribution of the images.
- **Age is a weakness.** The ill people are 20 years older on average, so the model may partly detect age.
- The image network (ResNet-18, trained on everyday photos) stays fixed. Only the last step, logistic regression, learns to separate ill from normal.
- [Explore the 77 people and compare the six planned models](https://phupaqazzaq-multimodal-heart-ai.static.hf.space/wuhan.html#compare). Choose a person to see both recordings. Change a detail or an ECG measure to see how the two answers respond. The model uses heart rate, unevenness of beat spacing and the share of early beats from the electrical signal.
- Data: [Zhan et al. 2025, Scientific Data](https://doi.org/10.1038/s41597-025-05287-z), CC BY 4.0, [download](https://doi.org/10.6084/m9.figshare.28416896). We cropped the ultrasound images and plotted the first five seconds of each ECG. "Normal" means a normal heart rhythm in the dataset, which does not prove good health.

## What is here

| Folder | What |
|---|---|
| `demo/` | The demo of the main model, with 42 test ECGs. It runs in the browser. Its heart MRI tab opens the online demo. `wuhan.html` shows the ultrasound study |
| `demo/model-flow.html` | Every step of the ECG and MRI models, from input to answer |
| `figures/` | Flow diagrams of the ECG and MRI models, and one ultrasound and ECG example from the Wuhan study |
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

Not included: the full datasets, the code of the ultrasound study, the trained PyTorch files, and the older models that read the ECG as a picture. The trained ECG model is in `demo/` in ONNX format.

## Data and method

- PTB-XL: Wagner et al. 2020, https://doi.org/10.1038/s41597-020-0495-6 (CC BY 4.0). The demo holds 42 ECGs from its test set.
- EMIDEC: Lalande et al. 2020, https://doi.org/10.3390/data5040089 (CC BY-NC-SA 4.0, research only). No images, model files or per-patient results are in this repository. The online demo shows them under the same licence.
- The ECG encoder follows resnet1d_wang in Strodthoff et al. 2021, https://doi.org/10.1109/JBHI.2020.3022989. It is our own code.
- Licence: MIT for the code. The PTB-XL and Wuhan data keep their CC BY 4.0 licence. See `LICENSE`.
