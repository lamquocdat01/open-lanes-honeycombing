"""P1-c (SIMULATION, EXPLORATORY): the locked PN rule for line lots with free number of blocks B, tiers T and lane depth d. Same steps and same random-number order as pn_model.lot
(checked for exact equality at the locked point by selftest()). No parameter is fitted here. Note: with c < m a trip needs more tiers than the set holds, so the set grows to m: effective c = max(c, m)."""
import numpy as np, numba as nb
from pn_model import rs
@nb.njit(cache=True)
def lot_g(n, B, T, d, s, m, p, c, out):
    """d > 0: uniform depth; d = 0: main store (block 1: 10 or 20 at random, block 2: 21, block 3: 20). out: W, lanes opened L, peak K, median K, positions opened"""
    x = np.zeros((B, T), np.int64); D = np.full((B, T), d)
    if d == 0:
        D[1] = 21; D[2] = 20
        for t in range(T): D[0, t] = 10 if np.random.random() < .5 else 20
    S = np.zeros((B, T), np.bool_)
    for b in range(B):
        k = min(T, rs(c)); a = np.random.permutation(T)
        for t in a[:k]: S[b, t] = True
    hist = np.zeros(B*T+2, np.int64); L = O = pk = i = W = tot = 0; b = np.random.randint(B); first = True; ts = np.zeros(T, np.int64); dr = np.zeros(T, np.int64); ch = np.zeros(T, np.bool_)
    while i < n:
        if not first and np.random.random() < p and B > 1: b = (b+1+np.random.randint(B-1)) % B
        first = False; h = rs(m); ch[:] = False
        for j in range(h):
            inn = 0; ou = 0
            for t in range(T):
                if not ch[t]:
                    if S[b, t]: inn += 1
                    else: ou += 1
            leave = ou > 0 and inn == 0; k = np.random.randint(ou if leave else inn)
            for t in range(T):
                if not ch[t] and S[b, t] != leave:
                    if k == 0: ts[j] = t; break
                    k -= 1
            ch[ts[j]] = True; S[b, ts[j]] = True; dr[j] = rs(s/m)
        for j in range(h):
            t = ts[j]; q = D[b, t]
            for _ in range(dr[j]):
                if i >= n: break
                hist[O] += 1; i += 1
                if x[b, t] == 0: L += 1; O += 1; W += q; tot += q
                x[b, t] += 1; W -= 1
                if x[b, t] == q: x[b, t] = 0; O -= 1
                if O > pk: pk = O
    a = 0; lo = hi = -1
    for k in range(len(hist)):
        a += hist[k]
        if lo < 0 and a >= (n+1)//2: lo = k
        if a >= n//2+1: hi = k; break
    out[0] = W; out[1] = L; out[2] = max(pk, 1); out[3] = (lo+hi)/2; out[4] = tot
@nb.njit(parallel=True, cache=True)
def _sim(n, R, B, T, d, s, m, p, c, seed):
    o = np.zeros((len(n), R, 5))
    for j in nb.prange(len(n)):
        np.random.seed(seed*100003+j)
        for r in range(R): lot_g(n[j], B, T, d, s, m, p, c, o[j, r])
    return o
def sim_g(n, s, m, p, c, B=3, T=9, d=0, R=1, seed=1): return _sim(np.asarray(n, np.int64), R, B, T, d, float(s), float(m), float(p), float(c), seed)
@nb.njit(cache=True)
def store(ev, NI, B, T, d, s, m, p, c, order, refill, ndays, seed, afd, res):
    """Open data set: standing stock per day. ev rows (day, kind 0 in / 1 out, item, quantity), sorted. Infeed by the rule, one tier set per item; outfeed empties one lane before the next: order 0 = least filled lane first, 1 = random lane.
    refill = True: a lane opened by outfeed can take pallets of the same item again (minimum-opening rule of the literature). Out: filling degree of used lanes at the end of each day; void and lanes per infeed lot at its closure in res."""
    np.random.seed(seed); ML = 20000; q = np.zeros(ML, np.int64); it = np.full(ML, -1); sl = np.zeros(ML, np.int64); x = np.full((NI, B, T), -1); S = np.zeros((NI, B, T), np.bool_); nl = 0; ts = np.zeros(T, np.int64); dr = np.zeros(T, np.int64); ch = np.zeros(T, np.bool_)
    for g in range(NI):
        for b in range(B):
            k = min(T, rs(c)); a = np.random.permutation(T)
            for t in a[:k]: S[g, b, t] = True
    e = 0; z = 0
    for day in range(ndays+1):
        while e < len(ev) and ev[e, 0] == day:
            g = ev[e, 2]; n = ev[e, 3]
            if ev[e, 1] == 0:
                b = np.random.randint(B); first = True; i = 0; n0 = nl
                while i < n:
                    if not first and np.random.random() < p and B > 1: b = (b+1+np.random.randint(B-1)) % B
                    first = False; h = rs(m); ch[:] = False
                    for j in range(h):
                        inn = 0; ou = 0
                        for t in range(T):
                            if not ch[t]:
                                if S[g, b, t]: inn += 1
                                else: ou += 1
                        leave = ou > 0 and inn == 0; k = np.random.randint(ou if leave else inn)
                        for t in range(T):
                            if not ch[t] and S[g, b, t] != leave:
                                if k == 0: ts[j] = t; break
                                k -= 1
                        ch[ts[j]] = True; S[g, b, ts[j]] = True; dr[j] = rs(s/m)
                    for j in range(h):
                        for _ in range(dr[j]):
                            if i >= n: break
                            i += 1; y = x[g, b, ts[j]]
                            if y < 0: y = nl; nl += 1; it[y] = g; sl[y] = b*T+ts[j]; x[g, b, ts[j]] = y
                            q[y] += 1
                            if q[y] == d: x[g, b, ts[j]] = -1
                w = 0
                for y in range(n0, nl): w += d-q[y]
                res[z, 0] = n; res[z, 1] = w; res[z, 2] = nl-n0; res[z, 3] = day; z += 1
            else:
                while n > 0:
                    y = -1; k = 0
                    for l in range(nl):
                        if it[l] == g and q[l] > 0:
                            k += 1
                            if y < 0 or (order == 0 and q[l] < q[y]) or (order == 1 and np.random.random() < 1/k): y = l
                    if y < 0: return False
                    b = sl[y]//T; t = sl[y] % T
                    while n > 0 and q[y] > 0: q[y] -= 1; n -= 1
                    if q[y] == 0:
                        if x[g, b, t] == y: x[g, b, t] = -1
                    elif refill and x[g, b, t] < 0: x[g, b, t] = y; S[g, b, t] = True
            e += 1
        u = 0; st = 0
        for l in range(nl):
            if q[l] > 0: u += 1; st += q[l]
        afd[day, 0] = st/(u*d); afd[day, 1] = u
    return True
def selftest():
    import json, pn_model as g
    from common import RES
    P = json.load(open(RES/'pn_params.json')); n = np.r_[20:200:7, 200:3000:111]; a = g.sim(n, n, np.zeros(len(n), bool), {**P, 'e':0., 'r1':P['r'], 'r2':P['r']}, 50, 3); b = sim_g(n, P['s'], P['m'], P['p'], P['c'], R=50, seed=3)
    assert np.array_equal(a[:,:,0], b[:,:,0]) and np.array_equal(a[:,:,1], b[:,:,1]) and np.array_equal(a[:,:,3], b[:,:,2]) and np.array_equal(a[:,:,4], b[:,:,3]); assert (b[:,:,4] == b[:,:,0]+n[:,None]).all()
    print('selftest: exact match with pn_model on', a.shape[0]*a.shape[1], 'draws')
if __name__ == '__main__': selftest()
