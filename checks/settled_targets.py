"""Check 1: settled-window targets from the 884 FE time histories (README Section 6.2).
Baseline = 데이터셋 1/ML_DATA_Extract_Row_0(비교용).csv, selected design = JH/ML_DATA_Extract_JH.csv.

Run from the repository root (needs numpy, pandas, scipy, scikit-learn):
    python checks/settled_targets.py
"""
import os
os.makedirs('checks/out', exist_ok=True)
import zipfile, re, io, sys, pickle
import pandas as pd, numpy as np
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding='utf-8')
R = ""  # paths are relative to the repository root
H = {}
for z in ['데이터셋 1.zip','데이터셋 2.zip']:
    zf = zipfile.ZipFile(R+z)
    for n in zf.namelist():
        m = re.search(r'Row_(\d+)(\(비교용\))?\.csv', n)
        if not m: continue
        df = pd.read_csv(io.BytesIO(zf.read(n))); df.columns = [c.strip() for c in df.columns]
        H[int(m.group(1)) if not m.group(2) else 'base'] = df
doe = pd.read_csv(R+'Master_DOE_1200.csv'); doe.columns=[c.strip() for c in doe.columns]
pickle.dump((H, doe), open('checks/out/hist.pkl','wb'))

# ---- metrics ----

jh = pd.read_csv('JH/ML_DATA_Extract_JH.csv'); jh.columns=[c.strip() for c in jh.columns]
CH = ['WarpMax','T_Tip_Peel','Die_SY_Max','B_Avg_Peel','B_Tip_SEQV','T_Tip_Strain','T_Tip_SEQV']
def feats(d):
    t = d.Time.values; o = {}
    hot = (t>=150)&(t<=200); cold = (t>=250)&(t<=300); sett = hot|cold
    for c in CH:
        v = d[c].values
        o[c+'|peak'] = v[np.argmax(abs(v))]          # original definition (signed value at max |.|)
        o[c+'|settled'] = v[sett][np.argmax(abs(v[sett]))]
        o[c+'|hot'] = v[hot].mean(); o[c+'|cold'] = v[cold].mean()
    return o
rows = []
for k, d in H.items():
    if k == 'base': continue
    o = feats(d); o['row'] = k; o.update(dict(zip(['P1','P2','P3','P4','P5','P6'], doe.iloc[k-1].values))); rows.append(o)
F = pd.DataFrame(rows).sort_values('row'); F.to_pickle('checks/out/feats.pkl')
B, S = feats(H['base']), feats(jh)
print('n cases', len(F))
print('\n== baseline vs selected (FE), reduction of |value| ==')
for c in CH:
    line = c.ljust(13)
    for m in ['peak','settled','hot','cold']:
        b, s = B[c+'|'+m], S[c+'|'+m]
        line += f' {m}: {b:8.4g}->{s:8.4g} ({(1-abs(s)/abs(b))*100:+6.1f}%)'
    print(line)
print('\n== Spearman rank corr across 884 cases: peak vs settled ==')
for c in CH: print(c.ljust(13), round(spearmanr(F[c+'|peak'], F[c+'|settled'])[0],3))
print('\n== percentile of selected design within DOE (share of DOE cases with smaller |value|) ==')
for c in CH:
    for m in ['peak','settled']:
        print(c.ljust(13), m.ljust(8), f"{(F[c+'|'+m].abs() < abs(S[c+'|'+m])).mean()*100:5.1f}%")
pickle.dump((B,S), open('checks/out/bs.pkl','wb'))
