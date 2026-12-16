"""Heart MRI mode for the demo page (app.py adds it when the EMIDEC data and the trained models are on this computer).

Every patient is answered by the models of the fold that held them out (repeat 0), so no model has seen its patient.
Runs on the processor, so it leaves the graphics card alone. The MRI part is computed once per patient and kept;
changing a detail only re-runs the details encoder and the joined network.
EMIDEC: CC BY-NC-SA 4.0, research only, and each user must accept its terms. So this mode stays on this laptop.

    envs/stage1/Scripts/python.exe code/emidec/demo_mode.py     checks all 100 patients against the saved test answers
Written by Claude (AI), 2026-12-17.
"""
import base64
import io
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import mri_fusion as M  # noqa: E402

ANSWERS = M.OUT / "demo_answers.json"; CPU = torch.device("cpu"); CKPT = M.OUT / "ckpt"; VERS = {"C": "mri_all", "A": "mri"}; LOCK = threading.Lock(); CACHE = {}
FIELDS = ["ecg_st", "age", "sex", "tobacco", "overweight", "hypertension", "diabetes", "family", "troponin", "ntprobnp", "killip", "lvef"]


def available():
    return D.TRAIN.exists() and all((CKPT / f"{v}_rep0_fold{k}.pt").exists() for v in VERS.values() for k in range(5))


def load():
    M.DEV = CPU; M.resnet18 = lambda weights=None: resnet18(weights=None)     # our trained weights replace the ImageNet ones
    t = D.table().set_index("id", drop=False)
    r = pd.concat([pd.read_csv(M.PRED / f"rep0_fold{k}.csv") for k in range(5)]).set_index("id"); t["fold"] = r.fold
    if ANSWERS.exists():                       # what this page itself answers (processor), so counts and labels match the page
        r.update(pd.DataFrame(json.loads(ANSWERS.read_text())).T)
    a, c = (r.mri >= .5) == r.y, (r.mri_all >= .5) == r.y
    first = [(r.index[m & (r.y == y)][0], why) for m, y, why in
             [(a & c, 1, "both models right"), (a & c, 0, "both models right"), (~a & c, 1, "MRI alone misses it"),
              (a & ~c, 1, "the details make it worse"), (~a & ~c, 1, "both models miss it")] if (m & (r.y == y)).any()]
    why = {i: (n + 1, w) for n, (i, w) in enumerate(first)}; pts = []
    for i in [i for i, _ in first] + [i for i in t.index if i not in why]:
        p = t.loc[i]; truth = "heart attack damage" if p.y else "normal heart"
        label = f"Example {why[i][0]}: MRI patient {i} ({truth}; {why[i][1]})" if i in why else f"MRI patient {i} ({truth})"
        pts.append({"id": f"emidec:{i}", "label": label, "true": {"MI": int(p.y)}, **{k: float(p[k]) for k in FIELDS}})
    return {"t": t, "patients": pts, "right": {"C": int(c.sum()), "A": int(a.sum())}, "n": len(r)}


def _nets(k):
    if k not in CACHE:
        out = {}
        for v, name in VERS.items():
            s = torch.load(CKPT / f"{name}_rep0_fold{k}.pt", map_location="cpu", weights_only=False)
            n = M.Net(len(s["cols"])); n.load_state_dict(s["net"]); out[v] = (n.eval(), s)
        f = M.Finder(); f.load_state_dict(s["finder"]); CACHE[k] = (out, f.eval())
    return CACHE[k]


@torch.no_grad()
def _mri(S, pid):
    """The MRI half for one patient: 128 numbers per model and mirror image, the crop, and what the decoder drew."""
    if ("p", pid) not in CACHE:
        p = S["t"].loc[pid]; nets, finder = _nets(int(p.fold)); assert all(pid in s["test_ids"] for _, s in nets.values())
        v, z = D.volume(p.img); v = v.reshape(v.shape[:3]); z = z[:2]
        vol = torch.from_numpy((v - v.mean()) / (v.std() + 1e-6)).permute(2, 0, 1); cen = M.find(finder, vol, z); emb = {"C": [], "A": []}
        for fl in (1.0, -1.0):
            x = M.sample(vol, z, cen, M.N, M.MM, (0.0, 1.0, fl))
            for k, (net, _) in nets.items():
                keep = []; h = net.mri.register_forward_hook(lambda m, i, o: keep.append(o))
                _, seg = net(x[:, None], torch.zeros(len(x), dtype=torch.long), 1, torch.zeros(1, net.n_det)); h.remove()
                emb[k].append(torch.cat([keep[0].mean(0), keep[0].amax(0)])[None])
                if fl == 1.0 and k == "C":
                    crop, drew = x, seg.argmax(1)
        m = D.volume(p.msk)[0].reshape(v.shape); m = torch.from_numpy(np.where(m == 4, 3, m)).permute(2, 0, 1)
        CACHE["p", pid] = emb, crop, drew, M.sample(m, z, cen, M.N, M.MM, None, True)
    return CACHE["p", pid]


@torch.no_grad()
def predict(S, q):
    pid = q.get("id", [""])[0].split(":")[-1]
    if pid not in S["t"].index:
        return {"error": "Unknown patient."}
    try:
        x = {k: float(q[k][0]) for k in FIELDS}
    except (KeyError, ValueError):
        return {"error": "Fill in every box with a number: this model was never trained with missing values."}
    if not all(np.isfinite(v) for v in x.values()) or min(x["troponin"], x["ntprobnp"]) <= 0:
        return {"error": "The two blood tests must be above 0."}
    for k in ("troponin", "ntprobnp"):
        x[k] = np.log10(x[k])
    for k in (1, 2, 3):
        x[f"tob{k}"] = float(x["tobacco"] == k)
    with LOCK:
        emb = _mri(S, pid)[0]; nets = _nets(int(S["t"].loc[pid].fold))[0]
    out = {"thr": {k: {"MI": 0.5} for k in VERS}}
    for k, (net, s) in nets.items():
        d = net.det(torch.tensor([[(x[c] - m) / sd for c, m, sd in zip(s["cols"], s["mu"], s["sd"])]], dtype=torch.float32)) if net.n_det else None
        out[k] = {"MI": float(np.mean([net.head(e if d is None else torch.cat([e, d], 1))[0, 0].sigmoid().item() for e in emb[k]]))}
        if d is not None:
            out["enc"] = {"mri": [round(float(v), 3) for v in emb[k][0][0]], "details": [round(float(v), 3) for v in d[0]]}
    return out


def _strip(crop, lab=None):
    """All slices side by side as one picture. lab: 2 = heart muscle (green), 3 = damage (orange)."""
    lo, hi = np.percentile(crop.numpy(), [1, 99.5]); g = np.clip((crop.numpy() - lo) / (hi - lo + 1e-6), 0, 1); rgb = np.repeat(g[..., None], 3, -1)
    if lab is not None:
        for c, col, w in ((2, (.36, .75, .48), .35), (3, (1., .42, .05), .75)):
            m = (lab.numpy() == c)[..., None]; rgb = np.where(m, (1 - w) * rgb + w * np.array(col), rgb)
    rgb = np.concatenate([np.pad(s.transpose(1, 0, 2), ((0, 0), (0, 3), (0, 0))) for s in rgb], 1)
    im = Image.fromarray((rgb * 255).astype(np.uint8)); im = im.resize((im.width * 2, im.height * 2), Image.BICUBIC); b = io.BytesIO(); im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def pictures(S, pid):
    pid = pid.split(":")[-1]
    if pid not in S["t"].index:
        return {"error": "Unknown patient."}
    with LOCK:
        _, crop, drew, doc = _mri(S, pid)
    share = lambda m: round(100 * float((m == 3).sum()) / max(1, float(((m == 2) | (m == 3)).sum())))  # noqa: E731
    return {"slices": len(crop), "read": _strip(crop), "ai": _strip(crop, drew), "doctors": _strip(crop, doc), "ai_damage": share(drew), "doctor_damage": share(doc)}


# ---------- the page ----------
OPTION = '  <option value="mri">Multimodal: heart MRI + ECG finding + patient details (EMIDEC)</option>\n'
YN = '<option value="1">yes</option><option value="0">no</option>'
INPUTS = f"""<div id="mriin" class="hide"><div class="inputs">
  <div><label for="m_ecg_st">ECG finding: raised ST segment</label><select id="m_ecg_st">{YN}</select></div>
  <div><label for="m_age">Age (years)</label><input id="m_age" inputmode="decimal"></div>
  <div><label for="m_sex">Sex</label><select id="m_sex"><option value="1">male</option><option value="0">female</option></select></div>
  <div><label for="m_tobacco">Smoking</label><select id="m_tobacco"><option value="1">yes</option><option value="2">no</option><option value="3">former smoker</option></select></div>
  <div><label for="m_overweight">Overweight (BMI over 25)</label><select id="m_overweight">{YN}</select></div>
  <div><label for="m_hypertension">High blood pressure</label><select id="m_hypertension">{YN}</select></div>
  <div><label for="m_diabetes">Diabetes</label><select id="m_diabetes">{YN}</select></div>
  <div><label for="m_family">Family history of heart disease</label><select id="m_family">{YN}</select></div>
  <div><label for="m_troponin">Blood test: troponin (ng/mL)</label><input id="m_troponin" inputmode="decimal"></div>
  <div><label for="m_ntprobnp">Blood test: NT-proBNP</label><input id="m_ntprobnp" inputmode="decimal"></div>
  <div><label for="m_killip">Killip score, 1 to 4</label><select id="m_killip"><option>1</option><option>2</option><option>3</option><option>4</option></select></div>
  <div><label for="m_lvef">Ejection fraction, % (ultrasound)</label><input id="m_lvef" inputmode="decimal"></div></div>
 <p class="muted" style="font-size:13px;margin-top:12px">Change any value and the answer updates by itself; the MRI stays the same. Raised ST segment: an ECG sign of a blocked heart artery. Troponin: leaks into the blood when heart muscle is damaged. NT-proBNP and Killip score: signs of heart failure (1 is best). Ejection fraction: how much blood the heart pumps out per beat. Smoking codes follow the order in the dataset paper.</p></div>
"""
STRIP = '<p style="margin-top:14px"><b>{0}</b></p><div style="overflow-x:auto;background:#000;border-radius:6px"><img id="{1}" alt="{0}" style="display:block;height:190px;max-width:none"></div>'
SECTION = f"""<div id="mrisec" class="hide">
<h2>2. The heart MRI</h2>
<p class="muted">Slices through the heart, taken after a contrast dye that makes damaged muscle bright. A small network first finds the heart and cuts it out. Swipe or scroll sideways to see every slice.</p>
{STRIP.format("What the model reads", "mri_read")}
{STRIP.format("What the model's decoder drew", "mri_ai")}
{STRIP.format("What the doctors drew (the correct outline)", "mri_doctors")}
<p class="muted" style="font-size:13px"><span style="color:#5BC07A">Green</span>: heart muscle. <span style="color:#FF8A3D">Orange</span>: damaged muscle. <span id="mrishare"></span> The decoder is good at the heart outline (overlap with the doctors 0.94 out of 1) but poor at the damage (0.45). It never sees the doctors' drawing for this patient.</p>
<h2>3. Inside the model: two encoders, one network</h2>
<p class="muted">Each kind of data has its own encoder, which turns it into a short list of numbers. One network then joins both lists and gives the chance above. Brighter orange means a larger number.</p>
<div class="encrow">
 <div class="card"><b>MRI encoder</b><p class="muted" style="font-size:13px">All slices &rarr; 128 numbers</p><div id="encmri" class="cells" style="grid-template-columns:repeat(32,1fr)"></div></div>
 <div class="card"><b>Details encoder</b><p class="muted" style="font-size:13px">ECG finding, details, blood tests &rarr; 32 numbers</p><div id="encmd" class="cells" style="grid-template-columns:repeat(8,1fr)"></div></div>
</div></div>
"""
SCRIPT = r"""
// ---- Heart MRI mode (code/emidec/demo_mode.py) ----
MODE.mri={names:{MI:"heart attack damage in the heart muscle"},cols:["MRI + ECG finding + details","MRI only"],
 line:"<b>Multimodal model with a medical image.</b> Heart MRI, an ECG finding and the details of the <b>same patient</b> go into <b>one</b> model. Data: <b>EMIDEC</b>, 100 labelled patients from Dijon, France. Score (AUROC: 0.5 is guessing, 1.0 is perfect): <b>0.938</b> with everything, <b>0.902</b> with the MRI only. With only 100 patients this gain is <b>not proven</b>, and the details without any MRI score 0.934. The ECG here is one yes or no finding, not a recording.",
 bp:"",pred:"Heart attack damage is predicted when the probability reaches 0.50. On this page the models are right for @C@ of @N@ patients with everything, and @A@ with the MRI only.",
 res:"Each patient is answered by a model that never saw them while learning. True label: the hospital's diagnosis, which was made partly from the same MRI. Data: Lalande et al. 2020, CC BY-NC-SA 4.0, research only.",sig:"",seen:"",grid:[]};
let PMRI=[],mriPic=null;const MF=@FIELDS@,isMri=()=>mode()==="mri",baseSet=setMode,basePick=pick,baseGo=go;
setMode=function(){const m=isMri(),std=$("age").closest(".inputs");$("mriin").classList.toggle("hide",!m);$("mrisec").classList.toggle("hide",!m);
 std.classList.toggle("hide",m);std.nextElementSibling.classList.toggle("hide",m);if(!m)return baseSet();
 for(const i of ["checkbox","ecgsec","upbox"])$(i).classList.add("hide");for(const i of ["ptbox","rand"])$(i).classList.remove("hide");
 setTexts();P=PMRI;$("pt").innerHTML=P.map(p=>`<option value="${p.id}">${p.label}</option>`).join("");pick();};
pick=function(){if(!isMri())return basePick();const p=current();for(const k of MF)$("m_"+k).value=String(p[k]);mriPics(p);go();};
async function mriPics(p){mriPic=null;$("mrishare").textContent="";for(const k of ["read","ai","doctors"])$("mri_"+k).removeAttribute("src");
 const d=await (await fetch("/api/mri/pictures?id="+p.id)).json();if(!isMri()||current()?.id!==p.id||d.error)return;mriPic=d;
 for(const k of ["read","ai","doctors"])$("mri_"+k).src="data:image/png;base64,"+d[k];
 $("mrishare").textContent=`Damaged share of the muscle: ${d.ai_damage}% drawn by the model, ${d.doctor_damage}% by the doctors.`;}
go=async function(){if(!isMri())return baseGo();const my=++seq,p=current();if(!p)return;$("status").textContent="Running…";
 const q=new URLSearchParams({id:p.id});for(const k of MF)q.set(k,$("m_"+k).value.trim());
 const r=await (await fetch("/api/mri/predict?"+q)).json();if(my!==seq||!isMri())return;
 if(r.error){$("status").textContent=r.error;$("res").innerHTML="";$("report").textContent="";$("facts").textContent="";return;}
 table(r,p);cells("encmri",r.enc.mri);cells("encmd",r.enc.details);
 const txt=k=>{const e=$("m_"+k);return e.tagName==="SELECT"?e.selectedOptions[0].text:Number(e.value);},c=r.C.MI,a=r.A.MI,t=r.thr.C.MI,changed=MF.filter(k=>Number($("m_"+k).value)!==p[k]);
 const f={patient:p.id.replace("emidec:","MRI patient "),mode:"multimodal: heart MRI + ECG finding + patient details (EMIDEC)",patient_values:Object.fromEntries(MF.map(k=>[{ecg_st:"raised_st_segment",tobacco:"smoking",family:"family_history",lvef:"ejection_fraction"}[k]||k,txt(k)])),
  changed_by_you:changed.length?changed:"nothing",mri_plus_everything:{probability:+c.toFixed(2),threshold:t,predicted:c>=t},mri_only:{probability:+a.toFixed(2),threshold:t,predicted:a>=t},true_label:p.true.MI?"heart attack damage":"normal heart"};
 $("facts").textContent=JSON.stringify(f,null,2);const pc=x=>Math.round(x*100)+"%",says=x=>x>=t?"so it predicts damage":"so it predicts a normal heart",ok=(c>=t)===!!p.true.MI;
 $("report").textContent=`For this ${txt("age")}-year-old ${txt("sex")} patient, the model that reads the heart MRI, the ECG finding and the details puts the chance of heart attack damage at ${pc(c)}, ${says(c)}. The model that reads only the MRI puts it at ${pc(a)}, ${says(a)}. `+
  (changed.length?"You changed some values, so this is no longer the real patient and cannot be checked against the diagnosis. ":`The hospital's diagnosis was ${f.true_label}, so the combined model is ${ok?"right":"wrong"}. `)+"This is an AI research prototype, not a medical diagnosis.";
 $("status").textContent=`Done at ${new Date().toLocaleTimeString()}.`;};
for(const k of MF){const e=$("m_"+k);e.addEventListener(e.tagName==="SELECT"?"change":"input",()=>e.tagName==="SELECT"?go():later());}
"""


def add_to_page(page, S, after):
    """Insert the mode into the demo page. `after`: the option it follows (or the start of the list)."""
    js = SCRIPT.replace("@FIELDS@", json.dumps(FIELDS)).replace("@C@", str(S["right"]["C"])).replace("@A@", str(S["right"]["A"])).replace("@N@", str(S["n"]))
    start = "(async()=>{PV1=await"
    for mark, new in ((after, after + OPTION), (' <p id="status"></p>', INPUTS + ' <p id="status"></p>'), ("<h2>4. Plain-language report</h2>", SECTION + "<h2>4. Plain-language report</h2>"),
                      (start, js + "(async()=>{PMRI=await (await fetch(\"/api/mri/patients\")).json();PV1=await")):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, new)
    return page


if __name__ == "__main__":
    torch.set_num_threads(4); S = load(); saved = pd.concat([pd.read_csv(M.PRED / f"rep0_fold{k}.csv") for k in range(5)]).set_index("id"); d = {"C": [], "A": []}; flips = []; mine = {}
    for p in S["patients"]:
        i = p["id"].split(":")[1]; o = predict(S, {"id": [p["id"]], **{k: [str(p[k])] for k in FIELDS}})
        mine[i] = {v: round(o[k]["MI"], 6) for k, v in VERS.items()}
        for k, v in VERS.items():
            d[k].append(abs(o[k]["MI"] - saved.loc[i, v]))
            if (o[k]["MI"] >= .5) != (saved.loc[i, v] >= .5):
                flips.append((i, v))
        CACHE.pop(("p", i))
    ANSWERS.write_text(json.dumps(mine, indent=0)); S = load()
    print(len(S["patients"]), "patients; biggest difference from the saved test answers:", {VERS[k]: round(max(v), 4) for k, v in d.items()}, "; changed answers:", flips, "; right:", S["right"])
