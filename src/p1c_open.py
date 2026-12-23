"""P1-c (ii) SIMULATION, EXPLORATORY: locked rule on the open lot stream of Sirri et al. (doi 10.5281/zenodo.18229758, CC BY 4.0), their layout: 13 tiers, 2 blocks per tier, 20 positions per single-access lane.
(s, m, c) swept, p locked: that store has no placement log. In table D the quantity sits in column item_WEEK (sum 25,686 = the paper); column Q repeats the SKU code in all rows, and the item columns are shifted by one. Usage: p1c_open.py <folder with CSV exports of DB.accdb>"""
import sys, json, pathlib, numpy as np, pandas as pd, numba as nb
from common import RES
import p1c_model as M
nb.set_num_threads(2); Z = pathlib.Path(sys.argv[1]); P = json.load(open(RES/'pn_params.json')); q = pd.read_csv(Z/'Q.csv'); d = pd.read_csv(Z/'D.csv'); u = d.item_WEEK.astype(int)
assert (d.Q == d.item_SKU.str.split('_').str[0].astype(int)).all() and u.sum() == 25686 and q.Q[q['T'] > 0].sum() == 25901 and q.Q[q['T'] == 0].sum() == 10709
def events(level):
    a, b = {'batch': (q.item_BATCH, d.item_SKU), 'month': (q.item_MONTH, d.item_BATCH), 'sku': (q.item_SKU.astype(str), d.item_SKU.str.split('_').str[0])}[level]; k = {v: i for i, v in enumerate(sorted(set(a)))}
    e = np.r_[np.c_[q['T'], np.zeros(len(q)), a.map(k), q.Q], np.c_[d['T'], np.ones(len(d)), b.map(k), u]].astype(np.int64); return e[np.lexsort((e[:,1], e[:,0]))], len(k)
EV = {l: events(l) for l in ('batch','month','sku')}; print({l: v[1] for l, v in EV.items()}, 'days', q['T'].max()); n = q.Q.values; mn = np.ceil(n/20); print('lots', len(n), 'size quantiles', np.quantile(n, [0,.25,.5,.75,1]))
def dyn(level, s, m, p, c, B, order, refill, reps=10):
    A = []
    for r in range(reps):
        afd = np.zeros((131, 2)); res = np.zeros((len(q), 4)); assert M.store(EV[level][0], EV[level][1], B, 13, 20, float(s), float(m), p, float(c), order, refill, 130, 100+r, afd, res); A.append((afd[1:,0].mean(), afd[:,1].max()))
    return np.array(A)
C = [(s, m, c, 2, 'grid') for s in (1,2,4) for m in range(1, s+1) for c in (1,3,6,9)]+[(1, 1, 1, 1, 'one open lane per lot'), (P['s'], P['m'], P['c'], 2, 'locked s, m, c of the main store')]; O = []
for s, m, c, B, tag in C:
    o = M.sim_g(n, s, m, P['p'], c, B=B, T=13, d=20, R=400, seed=5); x = dict(case=tag, s=round(s,3), m=round(m,3), c=c, blocks=B, c_binding=c >= m, void_share=o[:,:,0].sum()/o[:,:,4].sum(), lane_ratio=o[:,:,1].mean(1).sum()/mn.sum(), K_peak=o[:,:,2].mean(), K_median=o[:,:,3].mean())
    for l, order, ref in (('batch',0,False), ('batch',1,False), ('month',0,True)):
        a = dyn(l, s, m, P['p'], c, B, order, ref); t = l+('_least_full_first' if order == 0 else '_random_lane'); x['AFD_'+t] = a[:,0].mean(); x['AFDsd_'+t] = a[:,0].std(ddof=1); x['peak_lanes_'+t] = a[:,1].mean()
    O.append(x)
r = pd.DataFrame(O); r.round(4).to_csv(RES/'p1c_open.csv', index=False); pd.set_option('display.width', 260, 'display.max_columns', 30); print(r.round(3).to_string())
a = dyn('sku', 1, 1, P['p'], 1, 1, 0, True); print('one open lane, SKU items', a.mean(0).round(3)); g = r[(r.case == 'grid')&r.c_binding]; print('grid range void', g.void_share.min(), g.void_share.max(), 'lane ratio', g.lane_ratio.min(), g.lane_ratio.max(), 'AFD batch', g.AFD_batch_least_full_first.min(), g.AFD_batch_least_full_first.max())
