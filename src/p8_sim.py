"""P8 (SIMULATION): scenario bank. One synthetic store = lot stream x layout (B, T, d) x target fill x placement policy x trip size x mean storage time x seed. Plan: SIM_PLAN_P8 (hashed before the run).
Usage: p8_sim.py selftest | time | run [case]      Results: cache/p8/<stream>_<policy>_s<s>.npz
Policies: P1 one open lane per lot, nearest empty lane next; P2 at most Kcap open lanes per lot, pallets in rotation over them; P3 nearest part-filled lane of the lot in the block where the trip arrives, else nearest empty lane there; P4 spread evenly over tiers; P5 trip rule of the article."""
import sys, json, time, itertools, numpy as np, numba as nb, pandas as pd
from common import RES, CACHE
from pn_model import rs
OUT = CACHE/'p8'; NLINE, NPROD, REPS, NDUMP = 3, 20, 20, 100; EDGE = np.array([30,50,80,140,240,500,1000,10**9]); TT = np.array([1,2,5,10,20,40])
NAMES = ['trapped','fill','lane_use','blocked','fallback','lots','m_hat','p_hat','overK','overW','lots_fb','overK_fb']; NF = 7; NB = len(EDGE); NOUT = NB*NF+len(NAMES)+10+2*len(TT)
@nb.njit(cache=True)
def find(z, off, busy, low):
    j = low[z]
    while busy[off[z]+j]: j += 1
    low[z] = j; return j
@nb.njit(cache=True)
def nearest(z0, z1, T, off, busy, low, nf):
    """slot whose nearest empty lane is closest to the entry point: lane position + tier; -1 if none"""
    bz = -1; bv = 10**9
    for z in range(z0, z1):
        if nf[z] > 0:
            v = find(z, off, busy, low)+z % T
            if v < bv: bv = v; bz = z
    return bz
@nb.njit(cache=True)
def store(N, B, T, d, pol, kcap, s, m, p, c, sizes, tau, seed, res, dump):
    np.random.seed(seed); S = B*T; cap = np.full(S, N//S); a = np.random.permutation(S)
    for k in range(N % S): cap[a[k]] += 1
    off = np.zeros(S, np.int64)
    for z in range(1, S): off[z] = off[z-1]+cap[z-1]
    slot = np.zeros(N, np.int64)
    for z in range(S): slot[off[z]:off[z]+cap[z]] = z
    busy = np.zeros(N+1, np.bool_); cnt = np.zeros(N, np.int64); nxt = np.full(N, -1); low = np.zeros(S, np.int64); nf = cap.copy(); free = N
    ML = int(8*tau/sizes.mean())+500; size = np.zeros(ML, np.int64); left = np.zeros(ML, np.int64); prod = np.zeros(ML, np.int64); head = np.full(ML, -1); cur = np.full(ML, -1); nl = 0
    wait = np.zeros(ML, np.int64); nw = 0; out = np.zeros(ML, np.int64); no = 0
    line = np.full(NLINE, -1); blk = np.zeros(NLINE, np.int64); ol = np.full((NLINE, S+64), -1); non = np.zeros(NLINE, np.int64); x = np.full((NLINE, S), -1); st = np.zeros((NLINE, S), np.bool_); us = np.zeros((NLINE, S), np.bool_); ps = np.zeros((NLINE, S), np.int64)
    got = np.zeros(NLINE, np.int64); trips = np.zeros(NLINE, np.int64); pk = np.zeros(NLINE, np.int64); L = np.zeros(NLINE, np.int64); fbl = np.zeros(NLINE, np.bool_); cmax = np.zeros(NLINE, np.int64); rr = np.zeros(NLINE, np.int64); pb = np.zeros(NLINE, np.int64)
    tz = np.zeros(T, np.int64); td = np.zeros(T, np.int64); ch = np.zeros(T, np.bool_); seen = np.zeros(S, np.int64); nt = 0
    W = 0; stock = 0; load = True; step = 0; warm = int(.5*tau/s); meas = int(1.5*tau/s); sW = sF = sL = 0.; att = blkd = 0; pal = fbp = 0; mt = mtn = pc = pcn = 0; nd = 0; I = NB*NF; tw = np.zeros(10); tn = np.zeros(10)
    while True:
        rec = (not load) and step >= warm
        if not load:
            step += 1
            if step > warm+meas: break
            if nw > 0 and np.random.random() < nw*s/tau:                       # a random waiting lot is due; FIFO: the oldest waiting lot of its product leaves
                g = prod[wait[np.random.randint(nw)]]; o = -1; oi = -1
                for k in range(nw):
                    if prod[wait[k]] == g and (o < 0 or wait[k] < o): o = wait[k]; oi = k
                nw -= 1; wait[oi] = wait[nw]; out[no] = o; no += 1
            k = 0
            while k < no:
                o = out[k]
                if np.random.random() < 1/NLINE:                              # a lot leaves at the mean rate at which one line stores
                    need = min(s, left[o])
                    while need > 0:
                        if cur[o] < 0:                                         # next lane: random among the lanes of the lot, emptied before another is touched
                            r = 0; y = head[o]
                            while y >= 0: r += 1; y = nxt[y]
                            r = np.random.randint(r); y = head[o]
                            for _ in range(r): y = nxt[y]
                            cur[o] = y
                        y = cur[o]; t = min(need, cnt[y]); cnt[y] -= t; left[o] -= t; need -= t; stock -= t; W += t
                        if cnt[y] == 0:
                            W -= d; z = slot[y]; busy[y] = False; nf[z] += 1; free += 1; low[z] = min(low[z], y-off[z]); cur[o] = -1
                            if head[o] == y: head[o] = nxt[y]
                            else:
                                v = head[o]
                                while nxt[v] != y: v = nxt[v]
                                nxt[v] = nxt[y]
                if left[o] == 0: no -= 1; out[k] = out[no]
                else: k += 1
        i = np.random.randint(NLINE)
        if line[i] < 0:
            if nl >= ML: res[:] = -1; return
            l = nl; nl += 1; size[l] = sizes[l % len(sizes)]; prod[l] = np.random.randint(NPROD); line[i] = l; non[i] = got[i] = trips[i] = pk[i] = L[i] = rr[i] = 0; x[i] = -1; st[i] = False; us[i] = False; ps[i] = 0; fbl[i] = False; blk[i] = np.random.randint(B)
            if pol == 5:
                cmax[i] = 0
                for b in range(B):
                    k = min(T, rs(c)); cmax[i] += k; a = np.random.permutation(T)
                    for t in a[:k]: st[i, b*T+t] = True
            else: cmax[i] = 1 if pol == 1 else kcap if pol == 2 else B if pol == 3 else S
        elif B > 1:
            if pol == 5:
                if np.random.random() < p: blk[i] = (blk[i]+1+np.random.randint(B-1)) % B
            else: blk[i] = np.random.randint(B)
        l = line[i]; b = blk[i]; stuck = False; g0 = got[i]; q = 0; bt = -1; nt += 1
        if pol == 5:                                                          # same steps as p1c_model.lot_g
            h = min(T, rs(m)); ch[:] = False
            for j in range(h):
                inn = 0; ou = 0
                for t in range(T):
                    if not ch[t]:
                        if st[i, b*T+t]: inn += 1
                        else: ou += 1
                lv = ou > 0 and inn == 0; k = np.random.randint(ou if lv else inn)
                for t in range(T):
                    if not ch[t] and st[i, b*T+t] != lv:
                        if k == 0: tz[j] = t; break
                        k -= 1
                ch[tz[j]] = True; st[i, b*T+tz[j]] = True; td[j] = rs(s/m)
        else: h = s
        for j in range(h):
            for _ in range(td[j] if pol == 5 else 1):
                if got[i] >= size[l] or stuck: break
                y = -1; z = -1; fb = False
                if pol <= 2:
                    if non[i] < (1 if pol == 1 else kcap): z = nearest(0, S, T, off, busy, low, nf)
                    if z < 0:
                        if non[i] > 0: y = ol[i, rr[i]]; rr[i] = (rr[i]+1) % non[i]; fb = non[i] < (1 if pol == 1 else kcap)
                        else: stuck = True; break
                else:
                    if pol == 3:
                        bv = 10**9
                        for t in range(T):                                     # nearest part-filled lane of the lot in this block
                            v = x[i, b*T+t]
                            if v >= 0 and v-off[b*T+t]+t < bv: bv = v-off[b*T+t]+t; y = v
                        if y < 0: z = nearest(b*T, b*T+T, T, off, busy, low, nf)
                    elif pol == 4:
                        bv = 10**9; r = 0
                        for t in range(T):                                     # tier with the fewest pallets of the lot in this block, ties at random
                            v = ps[i, b*T+t]
                            if v < bv: bv = v; r = 1; z = b*T+t
                            elif v == bv:
                                r += 1
                                if np.random.randint(r) == 0: z = b*T+t
                    else: z = b*T+tz[j]
                    if y < 0 and z >= 0 and x[i, z] >= 0: y = x[i, z]
                    if y < 0 and (z < 0 or nf[z] == 0):                        # no empty lane where the policy wants one
                        fb = True; z = -1; r = 0
                        if free > 0:
                            if pol == 3: z = nearest(0, S, T, off, busy, low, nf)
                            else:
                                for v in range(b*T, b*T+T):
                                    if nf[v] > 0:
                                        r += 1
                                        if np.random.randint(r) == 0: z = v
                                if z < 0:
                                    for v in range(S):
                                        if nf[v] > 0:
                                            r += 1
                                            if np.random.randint(r) == 0: z = v
                            if x[i, z] >= 0: y = x[i, z]
                        elif non[i] > 0: y = ol[i, np.random.randint(non[i])]
                        else: stuck = True; break
                if y < 0:
                    v = find(z, off, busy, low); y = off[z]+v; busy[y] = True; nf[z] -= 1; free -= 1; cnt[y] = 0; nxt[y] = head[l]; head[l] = y; ol[i, non[i]] = y; non[i] += 1; L[i] += 1; W += d
                    if pol > 2: x[i, z] = y
                z = slot[y]; us[i, z] = True; ps[i, z] += 1; cnt[y] += 1; W -= 1; stock += 1; left[l] += 1; got[i] += 1
                if fb: fbl[i] = True
                if seen[z] != nt: seen[z] = nt; q += 1
                if bt < 0: bt = z//T
                if rec:
                    pal += 1; fbp += fb
                if non[i] > pk[i]: pk[i] = non[i]
                if cnt[y] == d:
                    for k in range(non[i]):
                        if ol[i, k] == y:
                            for r in range(k, non[i]-1): ol[i, r] = ol[i, r+1]
                            break
                    if k < rr[i]: rr[i] -= 1
                    non[i] -= 1
                    if rr[i] >= non[i]: rr[i] = 0
                    if pol > 2: x[i, z] = -1
        if rec: att += 1; blkd += stuck
        if got[i] > g0:
            trips[i] += 1; pv = pb[i]; pb[i] = bt
            if rec:
                mt += q; mtn += 1
                if trips[i] > 1:
                    pcn += 1; pc += bt != pv
            if rec and got[i] < size[l] and not fbl[i]:
                for k in range(len(TT)):
                    if trips[i] == TT[k]: res[I+22+k] += us[i].sum(); res[I+22+len(TT)+k] += 1
        if got[i] >= size[l]:
            n = size[l]; w = 0
            for k in range(non[i]): w += d-cnt[ol[i, k]]
            if rec:
                k = 0
                while n > EDGE[k]: k += 1
                k *= NF; res[k] += 1; res[k+1] += n; res[k+2] += non[i]; res[k+3] += pk[i]; res[k+4] += w; res[k+5] += L[i]; res[k+6] += (n+d-1)//d
                if fbl[i]: res[I+10] += 1; res[I+11] += pk[i] > cmax[i]
                else: res[I+8] += pk[i] > cmax[i]; res[I+9] += w > cmax[i]*(d-1)
                res[I+5] += 1
                if nd < len(dump): dump[nd, 0] = n; dump[nd, 1] = w; dump[nd, 2] = non[i]; dump[nd, 3] = fbl[i]; nd += 1
            wait[nw] = l; nw += 1; line[i] = -1
        if load and (stock >= tau or stuck): load = False
        if rec: sW += W; sF += stock; sL += N-free; k = min(9, (step-1-warm)*10//meas); tw[k] += W; tn[k] += 1
    C = N*d; res[I] = sW/meas/C; res[I+1] = sF/meas/C; res[I+2] = sL/meas/N; res[I+3] = blkd/max(att, 1); res[I+4] = fbp/max(pal, 1); res[I+6] = mt/max(mtn, 1); res[I+7] = pc/max(pcn, 1); res[I+12:I+22] = tw/np.maximum(tn, 1)/C
@nb.njit(parallel=True, cache=True)
def many(A, Z, seeds, dumprow, ndump):
    o = np.zeros((len(A), NOUT)); D = np.full((max(1, ndump), NDUMP, 4), -1, np.int32)
    for i in nb.prange(len(A)):
        a = A[i]; tmp = np.full((NDUMP, 4), -1, np.int32); store(int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7], a[8], a[9], Z[int(a[11])], a[10], seeds[i], o[i], tmp)
        if dumprow[i] >= 0: D[dumprow[i]] = tmp
    return o, D
PN = json.load(open(RES/'pn_params.json')); BS, TS, DS, FILL, TAU = (1,2,3,4), (3,6,9,12), (5,10,20,30), (.60,.75,.90), (10000.,30000.); POL = [('P1',1,0),('P2-2',2,2),('P2-4',2,4),('P2-8',2,8),('P3',3,0),('P4',4,0),('P5',5,0)]; TRIP = {1:1., 2:2., 4:PN['m']}
SYN = {f'LN{a}-{b}': (a, b) for a in (40,150,500) for b in (.5,1.)}
def sizes(stream, rep, k=20000):
    r = np.random.default_rng([80, sorted(SYN).index(stream) if stream in SYN else 90 if stream == 'bologna' else 91, rep])
    if stream in SYN: a, b = SYN[stream]; return np.clip(np.rint(np.exp(np.log(a)+b*r.standard_normal(k))), 1, 5000).astype(np.int64)
    return r.choice(np.load(OUT/f'sizes_{stream}.npy'), k)
def design(pol, kc, s, streams_mean):
    m = TRIP[s]; X = pd.DataFrame(list(itertools.product(BS, TS, DS, FILL, TAU, range(REPS))), columns=['B','T','d','fill','tau','rep']); e1, e2 = streams_mean; X['N'] = np.ceil((X.tau+NLINE*e2/e1)/(X.fill*X.d)).astype(int)
    X['m'] = np.minimum(m, X['T']); X['c'] = np.minimum(PN['c'], X['T']); return X
def moments(stream): z = np.concatenate([sizes(stream, r) for r in range(REPS)]).astype(float); return z.mean(), (z**2).mean()
def run(stream, pol, kc, s, base, X=None):
    nm = f'P{pol}'+(f'-{kc}' if pol == 2 else ''); f = OUT/f'{stream}_{nm}_s{s}.npz'
    if X is None: X = design(pol, kc, s, moments(stream))
    A = np.c_[X.N, X.B, X['T'], X.d, np.full(len(X), pol), np.full(len(X), kc), np.full(len(X), s), X.m, np.full(len(X), PN['p']), X.c, X.tau, X.rep].astype(float); Z = np.stack([sizes(stream, r) for r in range(REPS)]); w = ((X.fill == .75)&(X.tau == TAU[0])).values; dr = np.where(w, np.cumsum(w)-1, -1)
    o, D = many(A, Z, base+np.arange(len(X)), dr, int(w.sum())); return f, X, o, D
def save(f, X, o, D):
    k = o[:, :NB*NF].reshape(len(X), NB, NF); np.savez_compressed(f, design=X[['B','T','d','fill','tau','rep','N']].values.astype(np.float32), bins=k.astype(np.float32), scal=o[:, NB*NF:].astype(np.float32), dump=D.astype(np.int16 if D.max() < 32000 else np.int32))
def selftest():
    import p1c_model as M
    n = sizes('LN150-1.0', 0); big = 400000; bad = []
    def one(pol, kc, s, B, T, d, m=1., c=1., seed=1):
        D = np.full((3000, 4), -1, np.int32); r = np.zeros(NOUT); store(big, B, T, d, pol, kc, s, m, PN['p'], c, n, 30000., seed, r, D); return r, D[D[:,0] > 0]
    r, D = one(1,0,4,3,9,20); assert (D[:,1] == -D[:,0] % 20).all() and (D[:,2] == (D[:,0] % 20 > 0)).all(); print('P1: W = -n mod d and K = 0 or 1 for', len(D), 'lots')
    r, D = one(4,0,4,1,9,20); q, e = D[:,0]//9, D[:,0] % 9; w = e*(-(q+1) % 20)+(9-e)*(-q % 20); assert (D[:,1] == w).all(); print('P4, one block: W equals the round-robin formula for', len(D), 'lots')
    for kc in (2, 4, 8):
        r, D = one(2,kc,2,3,9,20); u = D[D[:,0] > 3*kc*20]; assert (D[:,2] <= kc).all() and D[:,2].max() == kc; print(f'P2-{kc}: K never above the cap; mean K of large lots', u[:,2].mean().round(2), 'mean W/K', (u[:,1].sum()/u[:,2].sum()).round(2))
    r, D = one(3,0,4,1,9,20); assert (D[:,1] == -D[:,0] % 20).all(); r, D = one(3,0,4,4,9,20); assert D[:,2].max() <= 4; print('P3: equals P1 with one block; K <= B with four blocks')
    for s, B, T, d in ((4,3,9,20),(1,2,6,10),(2,4,12,30),(4,3,3,5)):
        m, c = min(TRIP[s], T), min(PN['c'], T); E = [one(5,0,s,B,T,d,m,c,seed)[1] for seed in range(1, 41)]; E = np.concatenate(E); w = M.sim_g(E[:,0], s, m, PN['p'], c, B=B, T=T, d=d, R=20, seed=9); x = E[:,1]-w[:,:,0].mean(1); z = x.mean()/(x.std()/len(x)**.5); print(f'P5 s={s} B={B} T={T} d={d}: mean W {E[:,1].mean():.2f}, p1c_model {w[:,:,0].mean():.2f}, z {z:.2f}, lots {len(E)}'); assert abs(z) < 3.5
    r = one(5,0,4,3,9,20,PN['m'],PN['c'])[0]; I = NB*NF; print('counted m, p:', r[I+6].round(3), r[I+7].round(3), 'locked', PN['m'], PN['p']); assert abs(r[I+6]-PN['m']) < .1 and abs(r[I+7]-PN['p']) < .02
def runs(case):
    ST = ['case'] if case else ['bologna', *SYN]
    J = [(t, pol, kc, s) for t in ST for (_, pol, kc) in POL for s in (1,2,4)]; ALL = [(t, pol, kc, s) for t in ['bologna', *SYN, 'case'] for (_, pol, kc) in POL for s in (1,2,4)]; t0 = time.time()
    for j in J:
        f, X, o, D = run(*j, 10_000_000+100_000*ALL.index(j)); assert (o[:, 0] >= 0).all(); save(f, X, o, D); print(f.name, len(X), f'{time.time()-t0:.0f} s', flush=True)
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); nb.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    if sys.argv[1] == 'selftest': selftest()
    elif sys.argv[1] == 'time':                                            # speed only: seeds outside the range of the plan
        for j in (('LN40-0.5',4,0,1),('LN150-1.0',5,0,4),('LN500-1.0',1,0,1)):
            X = design(*j[1:], moments(j[0])).sample(256, random_state=1).reset_index(drop=True); run(*j, 1, X.iloc[:8].reset_index(drop=True)); t = time.time(); r = run(*j, 1, X); print(j, 'ms per store and thread pool', round((time.time()-t)/256*1000, 2), '| failed', (r[2][:,0] < 0).sum())
    else: runs(len(sys.argv) > 2 and sys.argv[2] == 'case')
