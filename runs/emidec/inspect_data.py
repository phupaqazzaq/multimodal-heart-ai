import sys; sys.path.insert(0,"code/emidec")
import numpy as np, pandas as pd, data as D
from sklearn.metrics import roc_auc_score as auc
pd.set_option("display.width",200,"display.max_columns",40)
for sp in ["train","test"]:
    t=D.table(sp); sh=[];z=[]
    ext=[]
    for p in t.img:
        v,zz=D.volume(p); sh.append(v.shape); z.append(zz); ext.append((v.min(),v.max(),v.mean()))
    t["nx"],t["ny"],t["nz"]=zip(*[s[:3] for s in sh]); t["dx"]=[round(float(a[0]),3) for a in z]; t["dz"]=[round(float(a[2]),2) for a in z]
    t["imin"],t["imax"],t["imean"]=zip(*ext)
    print(sp,len(t)); print({k:[r for r in t[k+"_raw"].unique() if not str(r).replace('.','').isdigit()][:12] for k in D.KEYS.values()})
    num=["sex","age","tobacco","overweight","hypertension","diabetes","family","ecg_st","troponin","killip","lvef","ntprobnp","gap_mm","nx","ny","nz","dx","dz","imin","imax","imean"]
    print("missing",t[num].isna().sum()[lambda s:s>0].to_dict())
    if sp=="train":
        print("AUROC alone"); 
        for c in num:
            x=t[c].fillna(t[c].median()); print(f"  {c:13s} {auc(t.y,x):.3f}  N {t[c][t.y==0].mean():9.2f}  P {t[c][t.y==1].mean():9.2f}")
        print("labels in masks", {k:np.mean([ (D.volume(m)[0]==k).any() for m in t.msk[t.y==k2]]) for k2 in (0,1) for k in (3,4)} )
        for k2 in (0,1): print("y",k2,{k:float(np.mean([(D.volume(m)[0]==k).any() for m in t.msk[t.y==k2]])) for k in range(5)})
    print(t.groupby(["nx","ny"]).size().to_dict(), t.nz.value_counts().to_dict(), t.gap_mm.value_counts().to_dict())
    print(t[num].describe().loc[["min","50%","max"]].round(2).to_string())
