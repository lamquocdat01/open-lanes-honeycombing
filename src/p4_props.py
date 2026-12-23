"""P4 (SIMULATION and CALCULATION, no warehouse data): numerical check of the three propositions of Section 3 with the simulator p1c_model.sim_g, and the scale-free profile of the trapped share.
Usage: p4_props.py -> results/p4_prop_growth.csv, p4_prop_loss.csv, p4_scalefree.csv, p4_scalefree_dev.csv"""
import numpy as np, pandas as pd, numba as nb
from math import gcd, floor
from common import RES
from pn_model import rs
import p1c_model as M
@nb.njit(cache=True)
def slots(R, tm, B, T, m, p, c, seed):
    """number of (block, tier) slots visited after 1..tm trips, mean over R draws"""
    np.random.seed(seed); u = np.zeros((R, tm))
    for r in range(R):
        S = np.zeros((B, T), np.bool_); k = np.zeros(B, np.int64)
        for b in range(B): k[b] = max(rs(c), 1)
        b = np.random.randint(B); q = 0
        for t in range(tm):
            if t and np.random.random() < p and B > 1: b = (b+1+np.random.randint(B-1)) % B
            h = rs(m); a = np.random.permutation(k[b])[:h]
            for j in a:
                if not S[b, j]: S[b, j] = True; q += 1
            u[r, t] = q
    return u
def exact(t, B, m, p, c):
    """E[U_t] = B c (1 - E[q^N_t]), q = 1 - m/c, N_t = visits to a given block; two-state chain (in the block or not)"""
    if B == 1: return c*(1-(1-m/c)**t)
    q = 1-m/c; P = np.array([[1-p, p], [p/(B-1), 1-p/(B-1)]]); v = np.array([1/B*q, 1-1/B])
    for _ in range(t-1): v = v@P; v[0] *= q
    return B*c*(1-v.sum())
if __name__ == '__main__':
    O = []; R = 40000
    for B, T, m, p, c in ((3,9,3,.8319,6),(3,9,3.258,.8319,6),(1,9,2,0.,5),(6,9,1,5/6,3),(3,9,3,2/3,6),(2,12,4,1.,10),(4,9,2,.5,9)):
        u = slots(R, 60, B, T, float(m), float(p), float(c), 7)
        for t in (1,2,3,5,8,12,20,40,60):
            e = exact(t, B, m, p, c); O.append(dict(B=B, T=T, m=m, p=round(p,4), c=c, trips=t, simulated=u[:,t-1].mean(), se=u[:,t-1].std()/R**.5, exact=e, bound=B*c*(1-(1-m/c)**(t/B)), uniform_blocks=B*c*(1-(1-m/(B*c))**t)))
    o = pd.DataFrame(O); o['z'] = (o.simulated-o.exact)/o.se.clip(lower=1e-9); o.loc[o.se < 1e-9, 'z'] = 0; o.round(5).to_csv(RES/'p4_prop_growth.csv', index=False); print('growth: rows', len(o), 'max |sim-exact|', (o.simulated-o.exact).abs().max(), 'max |z|', o.z.abs().max(), 'bound violated', (o.exact > o.bound+1e-9).sum(), 'gap at p=1-1/B', (o.exact-o.uniform_blocks)[np.isclose(o.p, 1-1/o.B, atol=1e-3)].abs().max())
    # loss of a large lot: B c (d - g)/2, g = gcd of the drops and d; ceiling B c (d - 1)
    L = []; N = np.arange(6000, 6400, 4)
    for B, T, d, s, m, p, c in ((3,9,20,4,3,.8319,6),(3,9,20,4,1,.8319,6),(3,9,20,4,2,.8319,6),(1,9,10,1,1,0.,4),(6,9,30,4,2,5/6,9),(3,9,21,4,4,.8319,8),(2,9,5,2,1,1.,3)):
        q = s/m; st = [int(q)] if q == int(q) else [floor(q), floor(q)+1]; g = gcd(d, *st); n = N; x = M.sim_g(n, s, m, p, c, B=B, T=T, d=d, R=400, seed=5); w = x[:,:,0]; th = B*c*(d-g)/2
        L.append(dict(B=B, T=T, d=d, s=s, m=m, p=round(p,4), c=c, drop=' or '.join(map(str, st)), g=g, n='6000-6396', simulated=w.mean(), se=w.std()/w.size**.5, limit=th, rel=w.mean()/th-1, max_K=x[:,:,2].max(), ceiling_K=B*c, max_W=w.max(), ceiling_W=B*c*(d-1)))
    l = pd.DataFrame(L); l.round(4).to_csv(RES/'p4_prop_loss.csv', index=False); print(l.round(4).to_string()); assert (l.max_K <= l.ceiling_K).all() and (l.max_W <= l.ceiling_W).all()
    # scale-free profile: trapped share W/(n+W) against nu = n/(B c d)
    V = np.array([.02,.04,.07,.1,.15,.2,.3,.4,.5,.7,1,1.5,2,3,4,6,8,12,16]); Z = []
    for k, (nm, B, T, d, s, m, p, c) in enumerate((('case-like',3,9,20,4,3.258,.8319,5.75),('one block',1,9,20,4,3.258,0.,5.75),('six blocks',6,9,20,4,3.258,5/6,5.75),('shallow lanes',3,9,8,4,3.258,.8319,5.75),('deep lanes',3,9,40,4,3.258,.8319,5.75),('few tiers',3,9,20,4,2,.8319,2),('all tiers',3,9,20,4,3.258,.8319,9),('single pallets',3,9,20,1,1,.8319,5.75),('large trips',3,9,20,8,4,.8319,5.75))):
        c_ = max(c, m); n = np.maximum(1, np.rint(V*B*c_*d)).astype(int); x = M.sim_g(n, s, m, p, c, B=B, T=T, d=d, R=4000, seed=11)[:,:,0].mean(1)
        for v, a, w in zip(V, n, x): Z.append(dict(config=nm, B=B, T=T, d=d, s=s, m=m, p=round(p,4), c=c, nu=v, n=a, W=w, share=w/(a+w), limit=1/(1+2*v)))
    z = pd.DataFrame(Z); z.round(5).to_csv(RES/'p4_scalefree.csv', index=False); D = []
    for v in (.5, .7, 1, 1.5, 2, 4): g = z[z.nu >= v]; D.append(dict(nu_from=v, max_abs_gap=(g.share-g.limit).abs().max(), max_abs_gap_drop1=(g.share-g.limit)[~g.config.isin(['few tiers','large trips'])].abs().max()))
    D = pd.DataFrame(D); D.round(4).to_csv(RES/'p4_scalefree_dev.csv', index=False); print(D.round(4).to_string()); print(z.pivot(index='nu', columns='config', values='share').round(3).to_string())
