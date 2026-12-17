"""Build the online demo of the main multimodal model (ECG recording + patient details) as a static page.

    envs/stage1/Scripts/python.exe code/multimodal_demo/space/online/build_online.py hf_upload/online_space

The models run in the visitor's browser (ONNX Runtime Web), so it needs no server. Each ONNX file holds all 5 training
runs and does the same steps as train_signal.predict: standardise, cut 7 pieces of 2.5 s, take the highest probability,
average the 5 runs. The answers are checked against the laptop demo for every patient. Data: PTB-XL test ECGs only
(CC BY 4.0). Written by Claude (AI), 2026-12-17.
"""
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["DEMO_EXTRA_MODES"] = "0"
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[4]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code/multimodal_demo/demo"))
import app  # noqa: E402  the laptop demo: patients, thresholds and reference answers

C = app.C


class Online(torch.nn.Module):
    """sig (1, 1000, 12) in millivolts, tab (1, 14), em (1,) -> prob (1, 5)"""

    def __init__(self, runs):
        super().__init__()
        self.nets = torch.nn.ModuleList([m.float().eval() for m, _, _ in runs])
        self.register_buffer("mu", torch.tensor(np.stack([a for _, a, _ in runs]), dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(np.stack([b for _, _, b in runs]), dtype=torch.float32))

    def forward(self, sig, tab, em):
        out = []
        for i, net in enumerate(self.nets):
            x = ((sig - self.mu[i]) / self.sd[i]).transpose(1, 2)
            w = torch.cat([x[:, :, s:s + 250] for s in range(0, 751, 125)], 0)
            p = torch.sigmoid(net(w, tab.expand(7, -1), em.expand(7)) if net.has_ecg_flag else net(w))
            out.append(p.amax(0, keepdim=True))
        return torch.stack(out).mean(0)


def main(out):
    out = Path(out); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); torch.set_num_threads(4)
    SM = app.load_signal_models(); pts = [p for p in app.load_patients() if p["id"].startswith("ptbxl:")]
    S = np.stack([np.asarray(app.SIG[app.SIG_ROW[p["ecg_id"]]], dtype=np.float32) for p in pts])
    uv = np.round(S * 1000); assert np.abs(uv).max() < 32767 and np.abs(uv / 1000 - S).max() < 1e-5
    uv.astype("<i2").tofile(out / "signals.bin")
    sc = {k: [v["mean"], v["std"]] for k, v in C.load_scaler().items() if isinstance(v, dict)}

    def tab(p):
        x = np.zeros((1, 14), np.float32); x[0, 12:] = 1
        for j, v in enumerate(["age", "sex", "height", "weight", "hr"]):
            if p.get(v) is None: x[0, 7 + j] = 1
            else: x[0, j] = (p[v] - sc[v][0]) / sc[v][1]
        return x

    sess = {}
    for v in "AC":
        ex = (torch.zeros(1, 1000, 12), torch.zeros(1, 14), torch.zeros(1)); f = out / f"model_{v}.onnx"
        torch.onnx.export(Online(SM["models"][v]), ex, str(f), input_names=["sig", "tab", "em"], output_names=["prob"], opset_version=17, dynamo=False)
        sess[v] = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    worst = 0.0; answers = {}
    for p, u in zip(pts, uv):
        for use in (True, False):
            ref = app.signal_predict(SM, p["ecg_id"], tab(p), use)
            for v in "AC":
                if ref[v] is None: continue
                names = {i.name for i in sess[v].get_inputs()}
                feed = {"sig": (u / 1000).astype(np.float32)[None], "tab": tab(p), "em": np.array([0 if use else 1], np.float32)}
                got = sess[v].run(None, {k: a for k, a in feed.items() if k in names})[0][0]
                worst = max(worst, max(abs(float(got[j]) - ref[v][g]) for j, g in enumerate(C.GROUPS)))
                if use: answers.setdefault(p["id"], {})[v] = [round(ref[v][g], 4) for g in C.GROUPS]
    assert worst < 1e-3, worst
    print(len(pts), "patients; biggest difference from the laptop demo:", f"{worst:.1e}", "; MB:", [round((out / f"model_{v}.onnx").stat().st_size / 1e6, 1) for v in "AC"])
    rows = [{"id": p["ecg_id"], "label": p["label"], **{k: p[k] for k in ("age", "sex", "height", "weight", "hr")}, "true": [p["true"][g] for g in C.GROUPS]} for p in pts]
    data = {"patients": rows, "scaler": sc, "thr": {v: [float(SM["thr"][v][g]) for g in C.GROUPS] for v in "AC"}}
    (out / "data.json").write_text(json.dumps(data), encoding="utf-8")
    (out.parent / "online_answers.json").write_text(json.dumps(answers))    # for the browser test, not uploaded
    shutil.copyfile(HERE / "index.html", out / "index.html"); shutil.copyfile(HERE / "README.md", out / "README.md")
    shutil.copyfile(ROOT / "docs/model-flow.html", out / "model-flow.html"); shutil.copyfile(ROOT / "notebooks/training_pipeline.html", out / "training.html")
    for f in out.glob("*.html"):
        t = f.read_text(encoding="utf-8").lower(); assert not any(w in t for w in ("phupa", "gmail.com", "\\users\\", "aj. pat")), f
    print({f.name: f.stat().st_size for f in sorted(out.iterdir())})


if __name__ == "__main__":
    main(sys.argv[1])
