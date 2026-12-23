"""P1-c check: separate plain-Python versions of the rule (free blocks, tiers, depth) and of the open-data store, against p1c_model."""
import sys, json, math, numpy as np, pandas as pd
from common import RES
import p1c_model as M
r = np.random.default_rng(99); rd = lambda x: math.floor(x)+(r.random() < x-math.floor(x))
def one(n, B, T, d, s, m, p, c, cells=None, held=None):
    held = held if held is not None else [set(r.choice(T, min(T, rd(c)), False).tolist()) for _ in range(B)]; fill = cells if cells is not None else {}; lanes = []; pk = 1; b = int(r.integers(B)); i = 0; first = True
    while i < n:
        if not first and B > 1 and r.random() < p: b = int(r.choice([x for x in range(B) if x != b]))
        first = False; hit = []
        for _ in range(rd(m)):
            opt = [t for t in held[b] if t not in hit] or [t for t in range(T) if t not in hit]; t = int(r.choice(opt)); hit.append(t); held[b].add(t)
        for t, k in [(t, rd(s/m)) for t in hit]:
            for _ in range(k):
                if i == n: break
                i += 1
                if (b, t) not in fill: fill[(b, t)] = [0, (b, t)]; lanes.append(fill[(b, t)])
                fill[(b, t)][0] += 1
                if fill[(b, t)][0] == d: del fill[(b, t)]
                pk = max(pk, len(fill))
    return len(lanes)*d-n, len(lanes), pk, lanes
P = json.load(open(RES/'pn_params.json'))['p']; Z = 0
for n, B, T, d, s, m, c in ((60,1,9,10,4,3,6), (300,6,9,30,2,1,3), (45,3,9,5,4,4,9), (116,2,13,20,4,2,6), (900,3,9,20,3.9258,3.258,5.75), (50,2,13,20,1,1,1)):
    a = np.array([one(n, B, T, d, s, m, P, c)[:3] for _ in range(1500)], float); b = M.sim_g([n], s, m, P, c, B=B, T=T, d=d, R=20000, seed=3)[0,:,:3]; z = (a.mean(0)-b.mean(0))/np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)+1e-12); Z = max(Z, np.abs(z).max()); print((n,B,T,d,s,m,c), 'W, L, peak K: python', a.mean(0).round(2), 'numba', b.mean(0).round(2), 'z', z.round(1))
print('max |z| of 18:', round(Z, 2))
D = sys.argv[1]; q = pd.read_csv(D+'/Q.csv'); d = pd.read_csv(D+'/D.csv'); O = pd.read_csv(RES/'p1c_open.csv')
for s, m, c, B, case in ((1,1,1,1,'one open lane per lot'), (4,2,6,2,'grid')):
    v = []
    for rep in range(3):
        S = {}; f = []
        for t in range(131):
            for x in q[q['T'] == t].itertuples(): S[x.item_BATCH] = one(x.Q, B, 13, 20, s, m, P, c)[3]
            for x in d[d['T'] == t].itertuples():
                k = x.item_WEEK
                while k:
                    l = min((y for y in S[x.item_SKU] if y[0]), key=lambda y: y[0]); g = min(k, l[0]); l[0] -= g; k -= g
            if t: u = [y[0] for z in S.values() for y in z if y[0]]; f.append(sum(u)/20/len(u))
        v.append(np.mean(f))
    o = O[(O.case == case)&(O.s == s)&(O.m == m)&(O.c == c)].AFD_batch_least_full_first.iloc[0]; print('filling degree', (s, m, c, B), 'python', np.round(np.mean(v), 4), 'numba', o)
