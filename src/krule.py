"""P0-b: K(n) and L(n) from the trip mechanism. No parameter is fitted to a measured K, L or W.
Exact distribution of the pallets X that one (block x tier) slot has received after T trips of one lot."""
import numpy as np, pandas as pd
from common import RES
_a = pd.read_csv(RES/'p0a_mechanism.csv').set_index('quantity').value
S = _a['pallets per trip']; M = _a['tiers per trip (all)']; PSW = _a['P(next trip of lot in another block)']      # P0-a frequencies
TIERS, BLOCKS = 9, 3; LMAX = TIERS*BLOCKS; D = 18.388                                                          # layout
DEPTH = {1: ((10, .5), (20, .5)), 2: ((21, 1.),), 3: ((20, 1.),)}   # lane depths per block, with their shares; a few shorter lanes are ignored
def table(nmax=6000):
    """rows T = 0..: n = S*T, L = lanes opened, O = lanes open (0 < fill < depth), expected over the 27 slots"""
    t = int(np.ceil(nmax/S))+1; v = M/TIERS; two = S/M-1        # P(slot hit | block visited); a hit drops 1 pallet, or 2 with prob. S/M-1
    xm = 2*t//3+80; f = np.zeros((3, xm)); f[:, 0] = 1/3        # f[b, x] = P(current block b, slot of block 0 has x pallets)
    x = np.arange(xm); out = [(0., 0., 0.)]
    ce = {d: np.ceil(x/d) for d in (10, 20, 21)}; op = {d: (x % d != 0).astype(float) for d in (10, 20, 21)}
    for k in range(1, t+1):
        if k > 1: s = f.sum(0); f = (1-PSW)*f+PSW/2*(s-f)
        g = f[0]; h1 = np.r_[0, g[:-1]]; h2 = np.r_[0, 0, g[:-2]]; f[0] = (1-v)*g+v*((1-two)*h1+two*h2)
        p = f.sum(0); L = O = 0.
        for b in DEPTH:
            for d, w in DEPTH[b]: L += TIERS*w*(p@ce[d]); O += TIERS*w*(p@op[d])
        out.append((k*S, L, O))
    a = np.array(out); return pd.DataFrame(dict(n=a[:, 0], L=a[:, 1], O=a[:, 2], Kpk=np.maximum.accumulate(a[:, 2])))
_t = table(); _med = np.array([np.median(_t.O.values[1:i+1]) if i else 0 for i in range(len(_t))])
def L(n): return np.interp(n, _t.n, _t.L)
def K(n): return np.interp(n, _t.n, _t.Kpk)            # lanes filled in parallel -> the K of W_K
def Kmed(n): return np.interp(n, _t.n, _med)           # comparable to the measured per-lot median K
def alt(n): return np.minimum(n, LMAX)
if __name__ == '__main__':
    n = np.array([4, 8, 20, 30, 50, 80, 150, 300, 500, 1000, 3000]); o = pd.DataFrame(dict(n=n, K=K(n), Kmed=Kmed(n), L=L(n), alt=alt(n))).round(2)
    o.to_csv(RES/'p0b_rule_table.csv', index=False); print(dict(S=S, M=M, PSW=PSW, D=round(D, 3))); print(o.to_string(index=False)); print('mass', 1)
    # check vs brute-force Monte Carlo of the same assumptions
    r = np.random.default_rng(1)
    for T in (5, 20, 130):
        A = []
        for _ in range(1500):
            X = np.zeros((3, 9)); b = r.integers(3)
            for k in range(T):
                if k and r.random() < PSW: b = (b+r.integers(1, 3)) % 3
                m = 3+(r.random() < M-3); c = r.choice(9, m, False); X[b, c] += 1+(r.random(m) < S/M-1)
            de = np.array([np.where(r.random(9) < .5, 10, 20), np.full(9, 21), np.full(9, 20)]); A.append((np.ceil(X/de).sum(), (X % de != 0).sum()))
        print('check T', T, 'MC L,O', np.mean(A, 0).round(2), 'exact', _t.loc[T, ['L', 'O']].round(2).tolist())
