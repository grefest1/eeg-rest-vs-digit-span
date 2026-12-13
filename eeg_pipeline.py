"""Condition decoding for OpenNeuro ds003838, not a memory detector."""
import csv, json, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import welch
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from remote_h5 import RangeFile

S3="https://s3.amazonaws.com/openneuro.org/ds003838/"
TAG="1.0.6"
TREE=f"https://api.github.com/repos/OpenNeuroDatasets/ds003838/git/trees/{TAG}?recursive=1"
BANDS={"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
CHANNELS=("Fz","Cz","Pz","O1","O2")
LABELS=("eyes-closed rest","digit-span task recording")

def fetch(url):
    with urlopen(url,timeout=35) as f: return f.read()

def paired_ids():
    meta=json.loads(fetch(S3+"dataset_description.json"))
    if not meta["DatasetDOI"].endswith("v"+TAG):
        raise ValueError("The public bucket version changed; verify the revision before proceeding.")
    tree=json.loads(fetch(TREE))
    if tree.get("truncated"): raise ValueError("Incomplete file inventory.")
    pairs={}
    for d in tree["tree"]:
        m=re.fullmatch(r"(sub-\d+)/eeg/\1_task-(rest|memory)_eeg\.set",d["path"])
        if m:pairs.setdefault(m[1],set()).add(m[2])
    return sorted(k for k,v in pairs.items() if v=={"rest","memory"})

def features(windows, fs):
    """Relative Welch bandpower by channel. Input: windows × channels × samples."""
    f,p=welch(windows,fs=fs,nperseg=int(fs*2),axis=-1)
    total=p[..., (f>=4)&(f<35)].sum(axis=-1)
    ratios=[]
    for lo,hi in BANDS.values():
        use=(f>=lo)&(f<hi)
        ratios.append(np.log(np.maximum(p[...,use].sum(axis=-1)/np.maximum(total,1e-24),1e-12)))
    return np.stack(ratios,axis=-1).reshape(len(windows),-1)

def recording(pid,condition,n_windows=12):
    import h5py
    prefix=f"{S3}{pid}/eeg/{pid}_task-{condition}"
    rows=list(csv.DictReader(io.StringIO(fetch(prefix+"_channels.tsv").decode()),delimiter="\t"))
    names=[d["name"] for d in rows]
    if any(rows[names.index(name)]["type"].upper()!="EEG" for name in CHANNELS):
        raise ValueError("Expected scalp EEG channels.")
    idx=[names.index(name) for name in CHANNELS]
    remote=RangeFile(prefix+"_eeg.set")
    with h5py.File(remote,'r') as h:
        root=h["EEG"] if "EEG" in h else h
        data=root["data"]; fs=float(np.asarray(root["srate"]).reshape(-1)[0])
        if data.ndim!=2 or sum(n==len(names) for n in data.shape)!=1:
            raise ValueError(f"Unexpected channel layout: {data.shape}")
        n=int(fs*4); start=int(fs*10); stop=start+n*(n_windows+4)
        axis=data.shape.index(len(names))
        signal=np.asarray(data[start:stop,:] if axis==1 else data[:,start:stop].T,dtype=float)
    signal=signal[:,idx].T
    count=signal.shape[-1]//n
    w=signal[:,:count*n].reshape(len(CHANNELS),count,n).transpose(1,0,2)
    keep=np.isfinite(w).all(axis=(1,2)) & (np.ptp(w,axis=2)>0).all(axis=1)
    if keep.sum()<n_windows: raise ValueError(f"Fewer than {n_windows} valid windows")
    return features(w[keep][:n_windows],fs),remote.bytes_read

def participant(pid):
    rest,b0=recording(pid,"rest"); memory,b1=recording(pid,"memory")
    return rest,memory,b0+b1

def real_pilot(n=8, workers=4):
    out=[]; failures={}; transferred=0
    chosen=paired_ids()[:n]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={ex.submit(participant,p):p for p in chosen}
        for job in as_completed(jobs):
            seq=jobs[job]
            try:
                rest,memory,volume=job.result()
                out.extend((seq,i,v) for i,v in enumerate((rest,memory)));transferred+=volume
            except Exception as err: failures[seq]=f"{type(err).__name__}: {err}"
    out.sort(key=lambda z:(z[0],z[1]))
    if len(out)<8: raise ValueError(f"Need 4 complete paired participants; errors: {failures}")
    return rows_to_arrays(out),{"requested":chosen,"excluded":failures,"eeg_range_mib":round(transferred/1024**2,1)}

def rows_to_arrays(out):
    return (np.concatenate([x for _,_,x in out]),
            np.concatenate([np.full(len(x),y) for _,y,x in out]),
            np.concatenate([np.full(len(x),p) for p,_,x in out]))

def synthetic(seed=42):
    """Artificial signals for smoke tests only. Never report as study results."""
    rng=np.random.default_rng(seed);fs=250;t=np.arange(1000)/fs;out=[]
    for i in range(12):
        for y in (0,1):
            amp=(1.5 if y==0 else .45)+rng.uniform(0,.3)
            w=rng.normal(size=(12,len(CHANNELS),len(t)))
            w+=amp*np.sin(2*np.pi*10*t+rng.uniform(0,6,(12,len(CHANNELS),1)))
            out.append((f"synthetic-{i:02}",y,features(w,fs)))
    return rows_to_arrays(out)

def evaluate(x,y,groups):
    if len(set(groups))<4: raise ValueError("At least four paired participants are required.")
    if any(set(y[groups==p])!={0,1} for p in set(groups)):
        raise ValueError("Every participant must have both recordings.")
    band=np.tile(list(BANDS),len(CHANNELS))
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=0))
    configs={"Prior baseline":(DummyClassifier(strategy="prior"),np.ones(x.shape[1],bool)),
             "All bands":(lr,np.ones(x.shape[1],bool)),
             "Alpha only":(lr,band=="alpha"),
             "Without alpha":(lr,band!="alpha")}
    splits=list(GroupKFold(n_splits=min(4,len(set(groups)))).split(x,y,groups))
    results={}
    for name,(model,mask) in configs.items():
        pred=[]; truth=[]; fs=[]
        for tr,te in splits:
            assert not set(groups[tr])&set(groups[te])
            fit=clone(model).fit(x[tr][:,mask],y[tr])
            prob=fit.predict_proba(x[te][:,mask])[:,1]
            pp=[]; tt=[]
            for p in sorted(set(groups[te])):
                for label in (0,1):
                    q=(groups[te]==p)&(y[te]==label)
                    pp.append(int(prob[q].mean()>.5));tt.append(label)
            pred+=pp;truth+=tt;fs.append(float(balanced_accuracy_score(tt,pp)))
        results[name]={"balanced_accuracy":float(balanced_accuracy_score(truth,pred)),
                       "fold_scores":fs,"confusion_matrix":confusion_matrix(truth,pred,labels=[0,1]).tolist()}
    return results

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--real",action="store_true")
    p.add_argument("--participants",type=int,default=8)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    arrays,audit=real_pilot(a.participants) if a.real else (synthetic(),{})
    payload={"mode":"OpenNeuro pilot" if a.real else "synthetic smoke test",
             "participants":len(set(arrays[2])),"audit":audit,"scores":evaluate(*arrays)}
    txt=json.dumps(payload,indent=2)
    if a.output:a.output.write_text(txt+"\n")
    print(txt)
