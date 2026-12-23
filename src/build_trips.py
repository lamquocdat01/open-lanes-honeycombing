"""Build infeed trips from a mission log and estimate s, m and p of the trip rule.
Input CSV, one row per infeed mission: start (time stamp), bay (source bay), block, tier, lane, lot (may be empty).
Trip = missions of the same bay with the identical start stamp. s = pallets per trip, m = tiers per trip, p = P(next trip of the lot goes to another block).
The other two parameters need daily stock snapshots: c is fitted on the void of closed lots, r is counted.
Usage: python build_trips.py log.csv | python build_trips.py --demo   (demo: synthetic log with known s, m, p)"""
import sys, numpy as np, pandas as pd
def trips(d):
    d = d.copy(); t = d.groupby(['bay','start'], sort=True).agg(size=('lane','size'), lanes=('lane','nunique'), tiers=('tier','nunique'), blocks=('block','nunique'), block=('block','first'), lot=('lot', lambda x: x.value_counts().index[0] if x.notna().any() else None)).reset_index()
    return t
def estimate(t):
    q = t[t.lot.notna()].sort_values(['lot','start']); prev = q.groupby('lot').block.shift(); z = q[prev.notna()]
    return dict(trips=len(t), s=t['size'].mean(), m=t.tiers.mean(), p=float((z.block != prev[prev.notna()]).mean()), one_block=float((t.blocks == 1).mean()), exactly_4=float((t['size'] == 4).mean()))
def demo(s=4, m=3, p=.8, lots=60, trips_per_lot=50, B=3, T=9, c=6, seed=1):
    r = np.random.default_rng(seed); O = []; clock = 0
    for l in range(lots):
        held = [r.permutation(T)[:c] for _ in range(B)]; b = r.integers(B)
        for k in range(trips_per_lot):
            if k and r.random() < p: b = (b+1+r.integers(B-1)) % B
            ts = r.choice(held[b], m, replace=False); clock += 60; ts = np.r_[ts, r.choice(ts, s-m)]
            for t in ts: O.append((clock, l % 5, b, t, b*T+t, f'lot{l}'))
    return pd.DataFrame(O, columns=['start','bay','block','tier','lane','lot'])
if __name__ == '__main__':
    d = demo() if sys.argv[1] == '--demo' else pd.read_csv(sys.argv[1]); print({k: round(v, 4) for k, v in estimate(trips(d)).items()})
