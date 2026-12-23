"""PG-2: synthetic store, finite lanes, FIFO by lot; simulated trapped share vs A*Kbar*(d-1)/2/C. Gate GG2. registration PG section 4.
Usage: pg2_grid.py d   (one depth per process) | pg2_grid.py merge"""
import sys, json, itertools, numpy as np, numba as nb, pandas as pd, pgmodel as g
from pgmodel import rs, pick_tier, TIERS
from common import RES, CACHE
CAP, NLINE, NSKU, ORDER = 40000, 5, 50, 20
@nb.njit(cache=True)
def store(N, d, nbk, s, m, p, qv, mu, sg, fill, turn0, turn1, seed):
    """N lanes in total; fill = target share of lanes in use. Returns trapped share, active lots, pallet fill, lanes-in-use share, fallback share"""
    np.random.seed(seed); S = nbk*TIERS; F = np.full(S, N//S); NL = (N//S)*S; free = NL
    ML = 60000; size = np.zeros(ML, np.int64); left = np.zeros(ML, np.int64); sku = np.zeros(ML, np.int64); st = np.zeros(ML, np.int64); head = np.full(ML, -1); cur = np.full(ML, -1)
    nxt = np.full(NL, -1); cnt = np.zeros(NL, np.int64); pslot = np.zeros(NL, np.int64); stack = np.arange(NL); sp = NL
    act = np.zeros(ML, np.int64); na = 0; nl = 0; line = np.full(NLINE, -1); blk = np.zeros(NLINE, np.int64); x = np.full((NLINE, nbk, TIERS), -1); used = np.zeros((NLINE, nbk, TIERS), np.bool_); chosen = np.zeros(TIERS, np.bool_)
    W = 0; stock = 0; inn = 0; base = -1; T = 0.; sW = sA = sF = sU = 0.; fb = op = 0
    while True:
        # outbound: orders of ORDER pallets, SKU of a random complete lot in stock, oldest lot of that SKU first
        guard = 0
        while NL-free > fill*NL and guard < 200:
            guard += 1; c = -1
            for _ in range(30):
                j = act[np.random.randint(na)]
                if st[j] == 1: c = j; break
            if c < 0: break
            k = sku[c]; need = ORDER
            while need > 0:
                o = -1; oi = -1
                for a in range(na):
                    if st[act[a]] == 1 and sku[act[a]] == k and (o < 0 or act[a] < o): o = act[a]; oi = a
                if o < 0: break
                while need > 0 and left[o] > 0:
                    if cur[o] < 0:                                # next lane: uniform among the lot's lanes, emptied completely before another
                        r = 0; y = head[o]
                        while y >= 0: r += 1; y = nxt[y]
                        r = np.random.randint(r); y = head[o]
                        for _ in range(r): y = nxt[y]
                        cur[o] = y
                    y = cur[o]; t = min(need, cnt[y]); cnt[y] -= t; left[o] -= t; need -= t; stock -= t; W += t
                    if cnt[y] == 0:
                        W -= d; F[pslot[y]] += 1; free += 1; stack[sp] = y; sp += 1; cur[o] = -1
                        if head[o] == y: head[o] = nxt[y]
                        else:
                            v = head[o]
                            while nxt[v] != y: v = nxt[v]
                            nxt[v] = nxt[y]
                if left[o] == 0: na -= 1; act[oi] = act[na]
        # one inbound trip on a random line
        i = np.random.randint(NLINE)
        if line[i] < 0:
            if nl >= ML: break
            l = nl; nl += 1; size[l] = min(4000, max(4, int(np.exp(mu+sg*np.random.randn())))); sku[l] = np.random.randint(NSKU); line[i] = l; blk[i] = np.random.randint(nbk); x[i] = -1; used[i] = False; act[na] = l; na += 1
        elif nbk > 1 and np.random.random() < p: blk[i] = (blk[i]+1+np.random.randint(nbk-1)) % nbk
        l = line[i]; b = blk[i]; h = rs(m); chosen[:] = False; u0 = used[i].copy()
        for _ in range(h):
            t = pick_tier(b, u0, chosen, qv); chosen[t] = True; used[i, b, t] = True
            for _ in range(rs(s/m)):
                if left[l] >= size[l]: break
                y = x[i, b, t]
                if y < 0:
                    if free == 0: return -1., 0., 0., 0., 0., 0.
                    op += 1; z = b*TIERS+t
                    if F[z] == 0:                                 # slot has no empty lane: take a random slot that has one
                        fb += 1
                        while F[z] == 0: z = np.random.randint(S)
                    F[z] -= 1; free -= 1; sp -= 1; y = stack[sp]; pslot[y] = z; cnt[y] = 0; nxt[y] = head[l]; head[l] = y; x[i, b, t] = y; W += d
                cnt[y] += 1; W -= 1; left[l] += 1; stock += 1; inn += 1
                if cnt[y] == d: x[i, b, t] = -1
        if left[l] >= size[l]: st[l] = 1; line[i] = -1
        if base < 0 and NL-free >= fill*NL*.98: base = inn; ref = stock
        if base >= 0 and inn-base > turn0*ref: T += 1; sW += W; sA += na; sF += stock; sU += NL-free
        if base >= 0 and inn-base > (turn0+turn1)*ref: break
    C = NL*d; return sW/T/C, sA/T, sF/T/C, sU/T/NL, fb/op, T
@nb.njit(parallel=True, cache=True)
def many(A, Q, seeds):
    o = np.zeros((len(A), 6))
    for i in nb.prange(len(A)):
        a = A[i]; o[i] = np.array(store(int(a[0]), int(a[1]), int(a[2]), a[3], a[4], a[5], Q[i], a[6], a[7], a[8], 2., 3., seeds[i]))
    return o
P = json.load(open(RES/'pg_params.json')); DIST = {'small': (np.log(40), .5), 'mixed': (np.log(P['mix_median']), P['mix_sigma']), 'large': (np.log(800), .5)}; QS = {'random': None, '0.5': .5, '0.92': .92, '1': 1.}; FILL = (.5, .65, .8)
SM = [(s, m) for s in (1, 2, 4) for m in range(1, s+1)]
def cells(d, SMs=SM):
    return [dict(d=d, s=s, m=m, S=S, q=q, sizes=z, fill=f) for (s, m), S, q, z, f in itertools.product(SMs, (9, 27, 54), QS, DIST, FILL)]
def go(X, seed):
    A = np.array([[CAP//c['d'], c['d'], c['S']//9, c['s'], c['m'], P['p'], *DIST[c['sizes']], c['fill']] for c in X], float); Q = np.array([g.qconst(QS[c['q']]) for c in X]); o = many(A, Q, seed+np.arange(len(X)))
    r = pd.DataFrame(X); r[['sim','active','pallet_fill','lane_use','fallback','T']] = o; K = {}
    for c in X:
        k = (c['d'], c['s'], c['m'], c['S'], c['q'], c['sizes'])
        if k not in K:
            mu, sg = DIST[c['sizes']]; n = np.clip(np.exp(mu+sg*np.random.default_rng(5).standard_normal(10000)).astype(int), 4, 4000); v = g.one(n, 10000, c['s'], c['m'], P['p'], g.qconst(QS[c['q']]), S=c['S'], d=c['d'], seed=11)
            K[k] = v[:,3].mean(), v[:,0].mean(), (v[:,3]*n).sum()/n.sum()
    r[['Kbar','Wclose','Kbar_w']] = [K[(c['d'], c['s'], c['m'], c['S'], c['q'], c['sizes'])] for c in X]; C = (CAP//r.d//r.S)*r.S*r.d
    r['pred'] = r.active*r.Kbar*(r.d-1)/2/C; r['rel'] = r.pred/r.sim-1; r['sec_exact'] = r.active*r.Wclose/C/r.sim-1; return r
if __name__ == '__main__':
    if sys.argv[1] != 'merge':
        d = int(sys.argv[1]); nb.set_num_threads(2); go(cells(d), 100000*d).to_parquet(CACHE/f'pg2_{d}.parquet'); print('done', d)
    else:
        r = pd.concat([pd.read_parquet(CACHE/f'pg2_{d}.parquet') for d in (5,10,20,30)]); assert len(r) == 3024 and (r.sim > 0).all(); r.round(5).to_csv(RES/'pg2_grid.csv', index=False); r['ok'] = r.rel.abs()<=.15; r['ok_sec'] = r.sec_exact.abs()<=.15
        print('cells', len(r), 'share within 15%', round(r.ok.mean(), 4), 'GG2', 'PASS' if r.ok.mean()>=.85 else 'FAIL', '| secondary exact-void', round(r.ok_sec.mean(), 4), '| rel quantiles', r.rel.quantile([.05,.25,.5,.75,.95]).round(3).tolist())
        print('pallet fill range', r.pallet_fill.quantile([0,.1,.5,.9,1]).round(2).tolist(), 'lane use error max', (r.lane_use-r.fill).abs().max().round(3), 'fallback max', r.fallback.max().round(3)); M = []
        for c in ('d','s','m','S','q','sizes','fill'): t = r.groupby(c).agg(cells=('ok','size'), ok=('ok','mean'), med_rel=('rel','median'), ok_sec=('ok_sec','mean')).reset_index().rename(columns={c:'level'}); t.insert(0, 'factor', c); M.append(t)
        M = pd.concat(M); M.round(3).to_csv(RES/'pg2_margins.csv', index=False); print(M.round(3).to_string(index=False)); print(r.groupby(['sizes','d']).agg(ok=('ok','mean'), med=('rel','median'), sec=('sec_exact','median')).round(2).to_string())
