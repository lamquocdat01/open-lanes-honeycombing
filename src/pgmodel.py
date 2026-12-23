"""PG-1a: general model of a one-lot-per-lane store with multi-pallet infeed trips. Monte Carlo (numba). See registration PG section 1.
Slot = block x tier (9 tiers, S/9 blocks). A lot has at most one open lane per slot. qv[u] = P(a tier pick is a tier the lot already used in this
block), u = tiers used there before the trip; qv < 0 = uniform pick. A trip hits m tiers (floor/ceil, mean m); each hit drops s/m pallets (floor/ceil)."""
import numpy as np, numba as nb
TIERS = 9
@nb.njit(cache=True)
def rs(x):
    f = int(np.floor(x)); return f+(1 if np.random.random() < x-f else 0)
@nb.njit(cache=True)
def pick_tier(b, used0, chosen, qv):
    """used0: tiers used before this trip; chosen: tiers already hit in this trip"""
    r = u = f = 0
    for t in range(TIERS):
        if used0[b, t]: u += 1
        if chosen[t]: continue
        if used0[b, t]: r += 1
        else: f += 1
    q = qv[u]
    if q < 0: mode = 2; k = np.random.randint(r+f)
    elif f == 0 or (r > 0 and np.random.random() < q): mode = 1; k = np.random.randint(r)
    else: mode = 0; k = np.random.randint(f)
    for t in range(TIERS):
        if chosen[t] or (mode == 1 and not used0[b, t]) or (mode == 0 and used0[b, t]): continue
        if k == 0: return t
        k -= 1
    return -1
@nb.njit(cache=True)
def lot(n, nc, phi, s, m, p, qv, nbk, dep, dalt, r1, r2, out):
    """one lot. dep[b] lane depth, dalt[b] alternative depth (prob 1/2 per slot). out: W(nc), L(n), O(n), peak O, median K before each pallet"""
    used = np.zeros((nbk, TIERS), np.bool_); used0 = np.zeros((nbk, TIERS), np.bool_); x = np.zeros((nbk, TIERS), np.int64); D = np.zeros((nbk, TIERS), np.int64)
    for b in range(nbk):
        for t in range(TIERS): D[b, t] = dep[b] if np.random.random() < .5 else dalt[b]
    hist = np.zeros(nbk*TIERS+2, np.int64); L = O = pk = i = W = 0; Wc = 0; b = np.random.randint(nbk); first = True
    w = (1-phi)*s/((1-phi)*s+phi) if phi < 1 else 0.
    ts = np.zeros(TIERS, np.int64); dr = np.zeros(TIERS, np.int64); chosen = np.zeros(TIERS, np.bool_)
    while i < n:
        if w > 0 and np.random.random() < w:                       # single pallet
            go = O > 0 and (O == nbk*TIERS or np.random.random() < (r1 if O == 1 else r2)); k = np.random.randint(O if go else nbk*TIERS-O); bb = tt = -1
            for c in range(nbk):
                for t in range(TIERS):
                    if (x[c, t] > 0) == go:
                        if k == 0: bb = c; tt = t
                        k -= 1
            h = 1; ts[0] = tt; dr[0] = 1
        else:                                                       # line trip
            if not first and nbk > 1 and np.random.random() < p: b = (b+1+np.random.randint(nbk-1)) % nbk
            first = False; bb = b; h = rs(m); chosen[:] = False; used0[:] = used
            for j in range(h): t = pick_tier(b, used0, chosen, qv); chosen[t] = True; ts[j] = t; dr[j] = rs(s/m)
        for j in range(h):
            t = ts[j]; used[bb, t] = True
            for _ in range(dr[j]):
                if i >= n: break
                hist[O] += 1; i += 1; d = D[bb, t]
                if x[bb, t] == 0: L += 1; O += 1; W += d
                x[bb, t] += 1; W -= 1
                if x[bb, t] == d: x[bb, t] = 0; O -= 1
                pk = max(pk, O if O > 0 else 1)
                if i == nc: Wc = W
    c = 0; lo = hi = -1
    for k in range(len(hist)):
        c += hist[k]
        if lo < 0 and c >= (n+1)//2: lo = k
        if hi < 0 and c >= n//2+1: hi = k; break
    out[0] = Wc; out[1] = L; out[2] = O; out[3] = pk; out[4] = (lo+hi)/2
@nb.njit(parallel=True, cache=True)
def sim(ns, ncs, phis, s, m, p, qv, nbk, dep, dalt, r1, r2, seed):
    """ns, ncs, phis: one entry per simulated lot -> array (lots, 5)"""
    R = len(ns); o = np.zeros((R, 5)); C = 64
    for c in nb.prange(C):
        np.random.seed(seed*1000+c)
        for r in range(c, R, C): lot(ns[r], ncs[r], phis[r], s, m, p, qv, nbk, dep, dalt, r1, r2, o[r])
    return o
def qconst(q): return np.full(TIERS+1, -1. if q is None else float(q))
REAL = dict(nbk=3, dep=np.array([10, 21, 20]), dalt=np.array([20, 21, 20]))
def one(n, R, s, m, p, q, S=27, d=None, phi=1., seed=1, r1=1., r2=1.):
    g = REAL if d is None else dict(nbk=S//TIERS, dep=np.full(S//TIERS, d), dalt=np.full(S//TIERS, d)); n = np.broadcast_to(np.asarray(n), R).astype(np.int64)
    return sim(n, n, np.full(R, float(phi)), float(s), float(m), float(p), q if isinstance(q, np.ndarray) else qconst(q), g['nbk'], g['dep'], g['dalt'], r1, r2, seed)
