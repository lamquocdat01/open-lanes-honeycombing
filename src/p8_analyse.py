"""P8 (SIMULATION): tables from the scenario bank, by the criteria of SIM_PLAN_P8 (fixed before the run). Usage: p8_analyse.py cells | questions | transfer [stream ...] | merge   -> results/p8_*.csv"""
import sys, json, itertools, numpy as np, pandas as pd, numba as nb
from math import gcd
from scipy.stats import t as tq
from common import RES
import p8_sim as S, p1c_model as M
from p4_props import exact
OPEN = ['bologna', *S.SYN]; PL = [n for n, *_ in S.POL]; LAB = ['1-30','31-50','51-80','81-140','141-240','241-500','501-1000','>1000']; I = {n: k for k, n in enumerate(S.NAMES)}; Q = tq.ppf(.975, S.REPS-1); C5 = S.PN['c']; REF = [(3,9,20), (2,6,10)]
KEY = ['B','T','d','fill','tau']; AMPLE = False; OUT = S.OUT; TAG = ''
def ample():
    """read the bank with ample lanes instead; its tables carry the suffix _ample"""
    global AMPLE, OUT, TAG; AMPLE, OUT, TAG = True, S.OUT/'ample', '_ample'
def slots(pol, B, T): return {'P1': 1, 'P3': B, 'P4': B*T, 'P5': B*np.minimum(C5, T)}.get(pol, int(pol[3:]) if pol[:2] == 'P2' else 0)
def load(st, pol, s):
    z = np.load(OUT/f'{st}_{pol}_s{s}.npz'); X = pd.DataFrame(z['design'], columns=[*KEY,'rep','N']); X[['B','T','d','tau','rep','N']] = X[['B','T','d','tau','rep','N']].astype(int); X['fill'] = X.fill.astype(float).round(2); R = S.REPS; n = len(X)//R
    assert (X.rep.values.reshape(n, R) == np.arange(R)).all(); return X.iloc[::R].drop(columns='rep').reset_index(drop=True), z['bins'].astype(float).reshape(n, R, S.NB, S.NF), z['scal'].astype(float).reshape(n, R, -1), z['dump'].astype(int).reshape(-1, R, S.NDUMP, 4)
def ci(x): m = np.nanmean(x, 1); h = Q*np.nanstd(x, 1, ddof=1)/S.REPS**.5; return m, m-h, m+h
def cells():
    A = []; Bn = []
    for st, pol, s in itertools.product(OPEN+['case'], PL, (1,2,4)):
        if not (OUT/f'{st}_{pol}_s{s}.npz').exists(): continue
        X, b, c, _ = load(st, pol, s); X.insert(0, 'stream', st); X.insert(1, 'policy', pol); X.insert(2, 's', s); g = b[:, :, 3:, :].sum(2); tot = b.sum(2)
        with np.errstate(all='ignore'):
            for nm, v in (('trapped', c[:, :, 0]), ('lane_ratio', tot[:, :, 5]/tot[:, :, 6]), ('K_above80', g[:, :, 2]/g[:, :, 0]), ('W_above80', g[:, :, 4]/g[:, :, 0])): X[nm], X[nm+'_lo'], X[nm+'_hi'] = ci(v)
        for nm in ('fill','blocked','fallback','m_hat','p_hat'): X[nm if nm != 'fill' else 'fill_reached'] = c[:, :, I[nm]].mean(1)
        X['feasible'] = X.blocked <= .01; h = c[:, :, 12:22].mean(1); X['trapped_first_half'], X['trapped_second_half'] = h[:, :5].mean(1), h[:, 5:].mean(1); A.append(X); k = b.sum(1)
        for j in range(S.NB):
            y = X[['stream','policy','s',*KEY,'feasible','fallback']].copy(); y['bin'] = LAB[j]; y[['lots','n','K','Kpk','W','L','Lmin']] = k[:, j]; Bn.append(y[y.lots > 0])
    A = pd.concat(A, ignore_index=True); A.to_parquet(OUT/'cells.parquet'); pd.concat(Bn, ignore_index=True).to_parquet(OUT/'bins.parquet'); print('cells', len(A), 'feasible', A.feasible.mean().round(3))
    a = A[A.stream != 'case'].drop(columns=['m_hat','p_hat']); a.round(5).to_csv(RES/f'p8_cells{TAG}.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    O = []
    for z, lab in ((A[A.stream != 'case'], 'open streams'), (A[A.stream == 'case'], 'lot sizes of the case')):
        for pol, q in z.groupby('policy'):
            r = dict(streams=lab, policy=pol, cells=len(q), **{f'feasible_{int(f*100)}': q[q.fill == f].feasible.mean() for f in (S.FILL if not AMPLE else ())}); f = q[q.feasible]
            for nm in ('trapped','lane_ratio','K_above80','W_above80'): r |= {nm: f[nm].median(), nm+'_q05': f[nm].quantile(.05), nm+'_q95': f[nm].quantile(.95)}
            r |= dict(halfwidth_trapped_q95=((f.trapped_hi-f.trapped_lo)/2).quantile(.95), drift=(f.trapped_second_half-f.trapped_first_half).abs().quantile(.95), fallback=f.fallback.median()); v = f[(f.B == 3)&(f['T'] == 9)&(f.d == 20)&((f.fill == .75)|AMPLE)]; r |= dict(ref_trapped=v.trapped.mean(), ref_K=v.K_above80.mean(), ref_W=v.W_above80.mean(), ref_ratio=v.lane_ratio.mean()); O.append(r)
    o = pd.DataFrame(O); o['status'] = 'simulation'; o.round(4).to_csv(RES/f'p8_policies{TAG}.csv', index=False); print(o.round(3).T.to_string())
def questions():
    b = pd.read_parquet(OUT/'bins.parquet'); L = b[b.stream.str.startswith('LN')&b.feasible]; O = []
    # (i) plateau
    def flat(z, tag):
        z = z[z.bin.isin(LAB[3:])].groupby(['policy','s','B','T','d','bin'], sort=False)[['lots','n','W','K']].sum().reset_index(); z = z[z.lots >= 100]; z['Wm'] = z.W/z.lots; g = z.groupby(['policy','s','B','T','d']).Wm.agg(['max','min','size']).reset_index(); g['ratio'] = g['max']/g['min']; g['C'] = [slots(p, B, T) for p, B, T in zip(g.policy, g.B, g['T'])]; g['Cd'] = g.C*g.d; g['set'] = tag; return g
    F = flat(L[L.fill < .9], 'log-normal'); F.round(4).to_csv(RES/f'p8_plateau_layouts{TAG}.csv', index=False); by = pd.cut(F.Cd, [0,60,120,240,480,1e9], labels=['<=60','61-120','121-240','241-480','>480'])
    for nm, k in [('all', F.Cd > 0)]+[(l, by == l) for l in by.cat.categories]:
        for pol, g in [('all policies', F[k])]+list(F[k].groupby('policy')):
            if len(g): O.append(dict(policy=pol, slots_times_depth=nm, layouts=len(g), flat=(g.ratio <= 1.5).mean(), flat_strict=(g.ratio <= 1.25).mean(), ratio_median=g.ratio.median(), ratio_max=g.ratio.max()))
    o = pd.DataFrame(O); o['status'] = 'simulation'; o.round(4).to_csv(RES/f'p8_plateau{TAG}.csv', index=False); print(o.round(3).to_string()); c = flat(b[(b.stream == 'case')&b.feasible&(b.fill < .9)], 'case') if (b.stream == 'case').any() else None
    if c is not None: v = c[(c.B == 3)&(c['T'] == 9)&(c.d == 20)]; print('case lot sizes, layout 3-9-20\n', v[['policy','s','ratio']].round(2).to_string()); v.drop(columns='set').round(4).to_csv(RES/f'p8_plateau_case{TAG}.csv', index=False)
    # W by size at the reference layout, for the figure
    w = L[(L.B == 3)&(L['T'] == 9)&(L.d == 20)&(L.fill < .9)].groupby(['policy','s','bin'], sort=False)[['lots','n','K','W']].sum().reset_index(); w = w[w.lots >= 100]; w['n_mean'] = w.n/w.lots; w['W_mean'] = w.W/w.lots; w['K_mean'] = w.K/w.lots; w.drop(columns=['n','K','W']).round(3).to_csv(RES/f'p8_size_profile{TAG}.csv', index=False)
    # (ii) propositions
    P = []; G = []
    for pol in PL:
        a = np.zeros(6)
        for st, s in itertools.product(OPEN, (1,2,4)):
            f = OUT/f'{st}_{pol}_s{s}.npz'
            if not f.exists(): continue
            X, _, c, _ = load(st, pol, s); u = c.sum(1); a += [u[:, I['lots']].sum(), u[:, I['lots_fb']].sum(), u[:, I['overK']].sum(), u[:, I['overW']].sum(), u[:, I['overK_fb']].sum(), 0]
            if pol == 'P5':
                for (B, T), k in X.groupby(['B','T']).groups.items():
                    for j, t in enumerate(S.TT):
                        cnt = u[k, 28+j].sum()
                        if cnt >= 100: G.append(dict(stream=st, s=s, B=B, T=T, trips=t, lots=cnt, sim=u[k, 22+j].sum()/cnt, exact=sum(q*exact(t, B, min(S.TRIP[s], T), S.PN['p'], cc) for cc, q in ((5, .25), (6, .75))) if T > 5.75 else exact(t, B, min(S.TRIP[s], T), S.PN['p'], float(T))))
        P.append(dict(policy=pol, lots=a[0], lots_with_fallback=a[1], above_ceiling_K=a[2], above_ceiling_W=a[3], above_ceiling_K_with_fallback=a[4]))
    z = b[(b.stream != 'case')&b.feasible].copy(); z['C'] = [slots(p, B, T) for p, B, T in zip(z.policy, z.B, z['T'])]; z['g'] = [gcd(int(d), int(s)) if p == 'P3' else 1 for p, d, s in zip(z.policy, z.d, z.s)]; z['nu'] = z.n/z.lots/(z.C*z.d); z['lim'] = z.C*(z.d-z.g)/2
    def limit(q): h = q.groupby(['policy','s','B','T','d']).agg(lots=('lots','sum'), W=('W','sum'), lim=('lim','first')).reset_index(); h = h[h.lots >= 100]; h['rel'] = h.W/h.lots/h.lim-1; return h
    for r in P:
        for nm, q in (('nu3', z[z.nu >= 3]), ('nu1.5_3', z[(z.nu >= 1.5)&(z.nu < 3)]), ('nu3_nofallback', z[(z.nu >= 3)&(z.fallback < .001)])): h = limit(q[q.policy == r['policy']]); r |= {f'layouts_{nm}': len(h), f'rel_{nm}_median': h.rel.median(), f'rel_{nm}_q05': h.rel.quantile(.05), f'rel_{nm}_q95': h.rel.quantile(.95), f'rel_{nm}_absmax': h.rel.abs().max()}
    p = pd.DataFrame(P); p['status'] = 'simulation'; p.round(5).to_csv(RES/f'p8_propositions{TAG}.csv', index=False); print(p.round(3).T.to_string()); g = pd.DataFrame(G); g['gap'] = g.sim-g.exact; g['rel'] = g.gap/g.exact; g['status'] = 'simulation'; g.round(4).to_csv(RES/f'p8_growth{TAG}.csv', index=False); print('growth: rows', len(g), 'max |gap| slots', g.gap.abs().max().round(3), 'max |rel|', g.rel.abs().max().round(4), g.groupby('trips').gap.agg(['median','min','max']).round(3).to_string())
    # (iv) scale-free forms, nu curve
    z['Km'] = z.K/z.lots; z['Wm'] = z.W/z.lots; z['share'] = z.W/(z.W+z.n); z['nm'] = z.n/z.lots; v = z[z.lots >= 50].copy(); v['void'] = v.Wm/(v.Km*v.d); v['x_sd'] = v.nm/(v.s*v.d); v['nu575'] = v.nm/(v.B*C5*v.d); v['pred'] = 1/(1+2*v.nu); v['dev'] = v.share-v.pred; v['dev575'] = v.share-1/(1+2*v.nu575); D = []
    def r2(y, x): e = pd.qcut(np.log(x), 20, duplicates='drop'); return 1-((y-y.groupby(e, observed=True).transform('mean'))**2).sum()/((y-y.mean())**2).sum()
    for pol, q in [('all', v)]+list(v.groupby('policy')):
        h = q[q.nu >= 1.5]; h5 = q[q.nu575 >= 1.5]; k = q[q.Km > 0]; D.append(dict(policy=pol, points=len(q), void_median=q.void.median(), void_q05=q.void.quantile(.05), void_q95=q.void.quantile(.95), R2_logK_on_n_over_sd=r2(np.log(k.Km), k.x_sd), R2_KoverC_on_nu=r2(k.Km/k.C, k.nu), R2_logK_on_nu=r2(np.log(k.Km), k.nu), points_nu15=len(h), within5=(h.dev.abs() <= .05).mean(), dev_median=h.dev.median(), dev_q05=h.dev.quantile(.05), dev_q95=h.dev.quantile(.95), dev_low_nu_median=q[q.nu < .5].dev.median(), points_nu575=len(h5), within5_c575=(h5.dev575.abs() <= .05).mean(), dev575_median=h5.dev575.median(), dev575_q05=h5.dev575.quantile(.05), dev575_q95=h5.dev575.quantile(.95)))
    d = pd.DataFrame(D); d['follows'] = d.within5 >= .95; d['status'] = 'simulation'; d.round(4).to_csv(RES/f'p8_scaling{TAG}.csv', index=False); print(d.round(3).T.to_string()); e = np.array([0,.05,.1,.2,.35,.5,.75,1,1.5,2,3,5,8,15,30,60,1e9]); v['cls'] = pd.cut(v.nu, e, labels=False); y = v.groupby(['policy','cls']).agg(points=('share','size'), nu=('nu','median'), share=('share','median'), q05=('share', lambda x: x.quantile(.05)), q95=('share', lambda x: x.quantile(.95))).reset_index(); y[y.points >= 20].round(4).to_csv(RES/f'p8_nu_curve{TAG}.csv', index=False)
GRID = np.unique(np.rint(np.geomspace(1, 5000, 44)).astype(int)); MEMO = {}
def curve(s, m, p, c, B, T, d):
    """mean W of the trip model by lot size, 200 lots per size; beyond n = 12 B c d the curve is flat (Proposition 3) and the mean of the last three sizes is kept"""
    k = (s, m, p if B > 1 else 0., c, B, T, d)
    if k not in MEMO: g = GRID[GRID <= max(60, 12*B*max(c, m)*d)]; w = M.sim_g(g, s, m, p, c, B=B, T=T, d=d, R=200, seed=3)[:, :, 0].mean(1); w[-1] = w[-3:].mean() if len(g) < len(GRID) else w[-1]; MEMO[k] = g, w
    return lambda n: np.interp(n, *MEMO[k])
grp = lambda n: np.digitize(n, [20.5, 80.5, 500.5])
def transfer(streams):
    nb.set_num_threads(int(__import__('os').environ.get('P8T', 8)))
    for st in streams:
        O = []
        for pol, s, ref in itertools.product(PL, (1,2,4), REF):
            X, _, c, D = load(st, pol, s); k = np.ones(len(X), bool) if AMPLE else ((X.fill == .75)&(X.tau == int(S.TAU[0]))).values; X = X[k].reset_index(drop=True); c = c[k]; r = int(X.index[(X.B == ref[0])&(X['T'] == ref[1])&(X.d == ref[2])][0]); B0, T0, d0 = ref; ok = D[:, :, :, 0] > 0; n0, w0, k0 = D[r][ok[r]][:, :3].T; m = round(float(c[r, :, I['m_hat']].mean())*20)/20; p = round(float(c[r, :, I['p_hat']].mean())*50)/50; g0 = grp(n0)
            def table(v, f): a = np.array([f(v[g0 == g]) if (g0 == g).sum() >= 5 else np.nan for g in range(4)]); return pd.Series(a).ffill().bfill().values
            tk, tw = table(k0, np.median), table(w0, np.mean); cs = np.arange(max(1., np.ceil(m*4)/4), T0+.01, .25); fit = [np.abs(curve(s, m, p, x, B0, T0, d0)(n0)-w0).sum() for x in cs]; ch = float(cs[int(np.argmin(fit))])
            for j, (B, T, d) in enumerate(X[['B','T','d']].values):
                mm = min(m, T); cc = max(min(ch, T), mm); cp = max(min(round(ch*T/T0*4)/4, T), mm); f1, f2 = curve(s, mm, p, cc, B, T, d), curve(s, mm, p, cp, B, T, d); E = {q: [] for q in ('tabK','tabW','model','modelT')}; tot = {q: 0. for q in E}; w_ = 0.
                for q in range(S.REPS):
                    a = D[j, q][ok[j, q]]; n, w = a[:, 0], a[:, 1]; g = grp(n); w_ += w.sum()
                    for nm, y in (('tabK', tk[g]*(d-1)/2), ('tabW', tw[g]), ('model', f1(n)), ('modelT', f2(n))): E[nm].append(np.abs(y-w).sum()/w.sum()); tot[nm] += y.sum()
                e = {q: np.array(v) for q, v in E.items()}; h = lambda x: Q*x.std(ddof=1)/S.REPS**.5; dl = e['model']-e['tabK']; O.append(dict(stream=st, policy=pol, s=s, ref='-'.join(map(str, ref)), B=B, T=T, d=d, is_ref=j == r, blocked=c[j, :, I['blocked']].mean(), m=m, p=p, c_fit=ch, **{f'wmape_{q}': v.mean() for q, v in e.items()}, **{f'total_{q}': tot[q]/w_-1 for q in e}, diff=dl.mean(), diff_lo=dl.mean()-h(dl), diff_hi=dl.mean()+h(dl), diffT=(e['modelT']-e['tabK']).mean()))
        pd.DataFrame(O).to_parquet(OUT/f'transfer_{st}.parquet'); print(st, len(O), 'curves', len(MEMO), flush=True)
def merge():
    r = pd.concat([pd.read_parquet(OUT/f'transfer_{s}.parquet') for s in OPEN if (OUT/f'transfer_{s}.parquet').exists()], ignore_index=True); r['feasible'] = r.blocked <= .01; home = r[r.is_ref].set_index(['stream','policy','s','ref']).feasible; r['home_feasible'] = home.reindex(pd.MultiIndex.from_frame(r[['stream','policy','s','ref']])).values; print('home layouts not feasible', (~home).groupby('policy').sum().to_dict(), 'of', home.groupby('policy').size().iloc[0]); r.drop(columns='blocked').round(4).to_csv(RES/f'p8_transfer_layouts{TAG}.csv.gz', index=False, compression={'method':'gzip','mtime':0}); O = []; z = r[~r.is_ref&r.feasible&r.home_feasible]
    def ch(q, B0, T0, d0): f = [(q.B != B0, 'blocks'), (q['T'] != T0, 'tiers'), (q.d != d0, 'depth')]; return {'depth only': (q.B == B0)&(q['T'] == T0)&(q.d != d0), 'blocks only': (q.B != B0)&(q['T'] == T0)&(q.d == d0), 'tiers only': (q.B == B0)&(q['T'] != T0)&(q.d == d0)}
    for ref, y in z.groupby('ref'):
        B0, T0, d0 = map(int, ref.split('-'))
        for pol, q in [('P1-P4', y[y.policy != 'P5'])]+list(y.groupby('policy')):
            for nm, k in [('all layouts', q.B > 0)]+list(ch(q, B0, T0, d0).items()):
                a = q[k]; O.append(dict(ref=ref, policy=pol, change=nm, cases=len(a), **{f'{v}_median': a[f'wmape_{v}'].median() for v in ('tabK','tabW','model','modelT')}, **{f'{v}_q90': a[f'wmape_{v}'].quantile(.9) for v in ('tabK','model')}, **{f'total_{v}_median': a[f'total_{v}'].median() for v in ('tabK','model')}, model_better=(a.diff_hi < 0).mean(), table_better=(a.diff_lo > 0).mean(), diff_median=a['diff'].median(), c_fit_median=a.c_fit.median()))
    b = r[r.is_ref&r.feasible].groupby(['ref','policy'])[['wmape_tabK','wmape_model','c_fit']].median().reset_index(); print(b.round(3).to_string()); b.round(4).to_csv(RES/f'p8_transfer_home{TAG}.csv', index=False); o = pd.DataFrame(O); o['status'] = 'simulation'; o.round(4).to_csv(RES/f'p8_transfer{TAG}.csv', index=False); print(o[o.change == 'all layouts'].round(3).to_string()); print(o[(o.change != 'all layouts')&(o.ref == '3-9-20')].round(3).drop(columns=['status','ref']).to_string())
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != 'ample']; ample() if 'ample' in sys.argv else None; transfer(a[1:] or OPEN) if a[0] == 'transfer' else globals()[a[0]]()
