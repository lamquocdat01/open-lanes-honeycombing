"""P8 (SIMULATION): the scenario bank once more with so many lanes that no lot runs short, for the questions about lots at closing (see DEVIATIONS_P8, item 1). -> cache/p8/ample/. Usage: p8_ample.py [threads]"""
import sys, time, numpy as np, pandas as pd, itertools, numba as nb
import p8_sim as S
if __name__ == '__main__':
    out = S.OUT/'ample'; out.mkdir(exist_ok=True); nb.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6); ST = ['bologna', *S.SYN]+(['case'] if (S.OUT/'sizes_case.npy').exists() else []); t0 = time.time()
    for k, (st, (_, pol, kc), s) in enumerate(itertools.product(ST, S.POL, (1,2,4))):
        e1 = S.moments(st)[0]; tau = S.TAU[0]; X = pd.DataFrame(list(itertools.product(S.BS, S.TS, S.DS, range(S.REPS))), columns=['B','T','d','rep']); X['fill'] = .75; X['tau'] = tau; q = X.B*X['T']
        if (out/f'{st}_{S.POL[[p[:3] for p in S.POL].index((_, pol, kc))][0]}_s{s}.npz').exists(): continue
        X['m'] = np.minimum(S.TRIP[s], X['T']); X['c'] = np.minimum(S.PN['c'], X['T']); i = S.NB*S.NF
        for q_ in (3, 6, 12, 24):                       # lanes doubled until no pallet has to leave its slot
            X['N'] = np.ceil(q_*(tau/X.d+q*(tau/e1+6))).astype(int); f, X, o, D = S.run(st, pol, kc, s, 30_000_000+10_000*k, X)
            if (o[:, i+3] == 0).all() and o[:, i+4].max() < 1e-3: break
        else: raise SystemExit(f'{f.name}: still short of lanes')
        X['fill'] = 0.; S.save(out/f.name, X, o, D); print(f.name, 'factor', q_, f'{time.time()-t0:.0f} s', flush=True)
