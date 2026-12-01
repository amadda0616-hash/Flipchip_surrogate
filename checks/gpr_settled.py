"""Check 1b: GPR on peak vs settled vs end-of-cooling targets. Run settled_targets.py first.

Run from the repository root (needs numpy, pandas, scipy, scikit-learn):
    python checks/gpr_settled.py
"""
import pickle, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
sys.stdout.reconfigure(encoding='utf-8')
F = pd.read_pickle('checks/out/feats.pkl'); B, S = pickle.load(open('checks/out/bs.pkl','rb'))
P = ['P1','P2','P3','P4','P5','P6']; X = F[P].values
xs = StandardScaler().fit(X)
sel = np.array([[0.8005,0.0899,0.7133,0.2944,1.7997,0.08]])  # design solved in ML_DATA_Extract_JH.csv
def gp():
    k = C(1.0)*Matern(length_scale=np.ones(6), nu=2.5) + WhiteKernel(1e-3)
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
out = []
for c in ['WarpMax','T_Tip_Peel','Die_SY_Max']:
    for m in ['peak','settled','cold']:
        y = F[f'{c}|{m}'].values
        Xtr, Xte, ytr, yte = train_test_split(xs.transform(X), y, test_size=0.15, random_state=42)
        cv = []
        for tr, va in KFold(5, shuffle=True, random_state=0).split(Xtr):
            g = gp().fit(Xtr[tr], ytr[tr]); cv.append(r2_score(ytr[va], g.predict(Xtr[va])))
        g = gp().fit(Xtr, ytr); te = r2_score(yte, g.predict(Xte))
        mu, sd = g.predict(xs.transform(sel), return_std=True)
        fe = S[f'{c}|{m}']
        out.append((c, m, np.mean(cv), te, fe, mu[0], sd[0], abs(mu[0]-fe)/abs(fe)*100))
        print(f'{c:11s} {m:8s} CV R2 {np.mean(cv):6.3f}  test R2 {te:6.3f}  | selected: FE {fe:9.4g} GPR {mu[0]:9.4g} ±{sd[0]:.3g}  err {out[-1][-1]:5.1f}%', flush=True)
pd.DataFrame(out, columns=['ch','metric','cvR2','testR2','FE','GPR','sd','err%']).to_csv('checks/out/gpr_results.csv', index=False)
