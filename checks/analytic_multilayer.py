"""Check 2: analytic multilayer thermal bending of the central stack, with the lid reference at 22 C (as in the FE model) and corrected to 120 C. Run settled_targets.py first.

Run from the repository root (needs numpy, pandas, scipy, scikit-learn):
    python checks/analytic_multilayer.py
"""
# Multilayer (perfectly bonded, plane-stress beam) thermal bending of the central stack.
# Layers bottom->top: substrate P1, underfill P2, die P3, TIM P6, lid top P5. Adhesive P4 sits at the lid feet -> not in this stack.
import pickle, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
sys.stdout.reconfigure(encoding='utf-8')
F = pd.read_pickle('checks/out/feats.pkl'); B, S = pickle.load(open('checks/out/bs.pkl','rb'))
def kappa(P1,P2,P3,P6,P5, lid_dT, E_uf=4357., E_tim=10600.):
    E = np.array([22000., E_uf, 162000., E_tim, 115000.])
    a = np.array([15e-6, 30e-6, 2.6e-6, 32.1e-6, 17e-6])
    dT = np.array([-98., -98., -98., -98., lid_dT])
    t = np.array([P1,P2,P3,P6,P5]); z = np.concatenate([[0], np.cumsum(t)])
    A = (E*t).sum(); Bc = (E*(z[1:]**2-z[:-1]**2)/2).sum(); D = (E*(z[1:]**3-z[:-1]**3)/3).sum()
    eps = a*dT; NT = (E*eps*t).sum(); MT = (E*eps*(z[1:]**2-z[:-1]**2)/2).sum()
    e0, k = np.linalg.solve([[A,Bc],[Bc,D]], [NT,MT]); return k
sel = dict(P1=0.8005,P2=0.0899,P3=0.7133,P4=0.2944,P5=1.7997,P6=0.08)
fe = F['WarpMax|cold'].values
for label, kw in [('E_uf relaxed, TIM elastic', {}), ('E_uf 9 GPa, TIM elastic', dict(E_uf=9000.)), ('E_uf relaxed, TIM ~0 (fully crept)', dict(E_tim=10.))]:
    kb = np.array([kappa(r.P1,r.P2,r.P3,r.P6,r.P5,0.,**kw) for r in F.itertuples()])
    kf = np.array([kappa(r.P1,r.P2,r.P3,r.P6,r.P5,-98.,**kw) for r in F.itertuples()])
    ksb = kappa(sel['P1'],sel['P2'],sel['P3'],sel['P6'],sel['P5'],0.,**kw)
    ksf = kappa(sel['P1'],sel['P2'],sel['P3'],sel['P6'],sel['P5'],-98.,**kw)
    print(f'== {label}')
    print(f'  as-built (lid ref 22C): Spearman vs FE cold warpage {spearmanr(kb, fe)[0]:.3f}, Pearson {pearsonr(kb, fe)[0]:.3f}')
    print(f'  selected design rank (share of DOE with smaller |kappa|): as-built {(abs(kb)<abs(ksb)).mean()*100:.1f}%  fixed (lid ref 120C) {(abs(kf)<abs(ksf)).mean()*100:.1f}%')
    print(f'  Spearman as-built vs fixed ranking across DOE: {spearmanr(abs(kb), abs(kf))[0]:.3f}')
    print(f'  |kappa| selected / DOE median: as-built {abs(ksb)/np.median(abs(kb)):.2f}  fixed {abs(ksf)/np.median(abs(kf)):.2f}')
    print(f'  sign of kappa (median) as-built {np.sign(np.median(kb)):+.0f}, fixed {np.sign(np.median(kf)):+.0f}; magnitude ratio fixed/as-built median {np.median(abs(kf))/np.median(abs(kb)):.2f}')
