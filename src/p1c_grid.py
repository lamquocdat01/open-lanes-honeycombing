"""P1-c (i) SIMULATION, EXPLORATORY: locked rule on synthetic stores. d x (s, m) x c x blocks x lot-size distribution; p locked, 9 tiers per block. Out: results/p1c_grid.csv, p1c_monotone.csv, p1c_reversals.csv"""
import json, itertools, numpy as np, pandas as pd, numba as nb
from common import RES
import p1c_model as M
nb.set_num_threads(4); M.selftest(); p = json.load(open(RES/'pn_params.json'))['p']; G = json.load(open(RES/'pg_params.json')); N = 8000; NBATCH = 20
DI = {'small': (np.log(40), .5), 'mixed': (np.log(G['mix_median']), G['mix_sigma']), 'large': (np.log(800), .5)}; z = np.random.default_rng(5).standard_normal(N); SZ = {k: np.clip(np.exp(a+b*z).astype(int), 4, 4000) for k, (a, b) in DI.items()}
O = []; B_ = {}
for d, s, c, b, k in itertools.product((5,10,20,30), (1,2,4), (1,3,6,9), (1,3,6), DI):
    for m in range(1, s+1):
        n = SZ[k]; o = M.sim_g(n, s, m, p, c, B=b, T=9, d=d, seed=17)[:,0]; mn = np.ceil(n/d); f = lambda j: (o[j,0].sum()/o[j,4].sum(), o[j,1].sum()/mn[j].sum(), o[j,2].mean(), o[j,3].mean()); a = f(slice(None)); y = np.array([f(slice(i, None, NBATCH)) for i in range(NBATCH)]); B_[(d,s,m,c,b,k)] = y
        O.append(dict(d=d, s=s, m=m, c=c, blocks=b, sizes=k, c_binding=c >= m, void_share=a[0], lane_ratio=a[1], K_peak=a[2], K_median=a[3], void_per_lot=o[:,0].mean(), **{q+'_se': v for q, v in zip(('void_share','lane_ratio','K_peak','K_median'), y.std(0, ddof=1)/np.sqrt(NBATCH))}))
r = pd.DataFrame(O); r.round(5).to_csv(RES/'p1c_grid.csv', index=False); print('cells', len(r), 'with c >= m', int(r.c_binding.sum())); r = r[r.c_binding]; MET = ('void_share','lane_ratio','K_peak'); F = ['d','s','m','c','blocks','sizes']; ORD = {'small':0,'mixed':1,'large':2}; J = []
for x in ('d','s','m','c','blocks','sizes'):
    for key, g in r.groupby([q for q in F if q != x]):
        g = g.sort_values(x, key=(lambda v: v.map(ORD)) if x == 'sizes' else None).to_dict('records')
        for u, v in zip(g[:-1], g[1:]):
            yu, yv = B_[tuple(u[q] for q in F)], B_[tuple(v[q] for q in F)]
            for i, q in enumerate(MET): e = (yv[:,i]-yu[:,i]); se = e.std(ddof=1)/np.sqrt(NBATCH); J.append(dict(factor=x, metric=q, **{w: u[w] for w in F}, to=v[x], frm=u[x], delta=v[q]-u[q], z=(v[q]-u[q])/max(se, 1e-12)))
J = pd.DataFrame(J); J['sign'] = np.where(J.z.abs() < 3, 0, np.sign(J.delta)); T = J.groupby(['factor','metric']).agg(pairs=('sign','size'), up=('sign', lambda v: (v > 0).mean()), flat=('sign', lambda v: (v == 0).mean()), down=('sign', lambda v: (v < 0).mean()), median_change=('delta','median')).reset_index()
T.round(4).to_csv(RES/'p1c_monotone.csv', index=False); print(T.round(3).to_string()); mj = J.groupby(['factor','metric']).sign.transform(lambda v: 1 if (v > 0).sum() >= (v < 0).sum() else -1); V = J[J.sign == -mj]; V.round(4).to_csv(RES/'p1c_reversals.csv', index=False)
for (x, q), g in V.groupby(['factor','metric']):
    if q != 'K_peak' or len(g) > 0: print('\nreversals', x, q, len(g), 'max |delta|', round(g.delta.abs().max(), 4)); print({w: g[w].value_counts().sort_index().to_dict() for w in F+['to'] if w != x or w == 'to'})
print(r.groupby('sizes')[['void_share','lane_ratio','K_peak']].agg(['min','median','max']).round(3).to_string())
