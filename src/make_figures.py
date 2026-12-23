"""Figures of the article and of its online supplement, drawn from the summary tables in results/.
Usage: python make_figures.py [output folder]     (default: ../figures)
Not included: Figure 6 and panel (b) of Figure 8, which plot single lots; the per-lot data are not released. Figure numbers in the file names are those of the source files, not of the printed article."""
import sys, pathlib, numpy as np, pandas as pd, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
RES = pathlib.Path(__file__).resolve().parent.parent/'results'; OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else RES.parent/'figures'; OUT.mkdir(parents=True, exist_ok=True)
DEPTH = 18.388                  # mean lane depth (positions)
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'; INK, SUB, GRID = '#191919', '#666666', '#e4e4e4'; RAMP = ['#84b9f3','#338ced','#1b64be','#0e3d7e']; rd = lambda f: pd.read_csv(RES/f'{f}.csv')
STYLE = {'font.family':'Arial','font.size':8.5,'axes.edgecolor':'#b0b0b0','axes.labelcolor':INK,'text.color':INK,'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'axes.titlesize':8.8,'axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42}
def save(f, n): f.savefig(OUT/f'{n}.pdf', bbox_inches='tight', metadata={'Creator': None, 'Producer': None, 'CreationDate': None}); plt.close(f); print(n)

def schematic():
    f, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(width_ratios=(1.25, 1))); LOT, OTH, TR, EMP = C1, '#b9b9b9', '#fbd3bd', '#ffffff'
    a.axis('off'); a.set_xlim(-2.6, 12.4); a.set_ylim(-1.3, 7.6); rows = [('L',10),('L',3),('O',10),('O',7),('E',0),('M',6)]      # one tier from above: lanes of 10 positions, entry on the left, deepest position filled before the others
    for i, (k, n) in enumerate(rows):
        y = 5.7-i
        for j in range(10):
            occ = j >= 10-n; c = (LOT if k == 'L' else OTH if k == 'O' else '#7d8590') if occ else (TR if k != 'E' else EMP); a.add_patch(Rectangle((j, y), .94, .74, fc=c, ec='#8a8a8a', lw=.5, hatch='////' if not occ and k != 'E' else None))
        a.text(10.2, y+.37, {'L':'lot 1','O':'lot 2','M':'lot 3','E':'empty'}[k], va='center', fontsize=7.8, color=INK)
    a.annotate('', xy=(-.15, 2.2+.9), xytext=(-1.3, 2.2+.9), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1)); a.text(-1.4, 3.1, 'shuttle\naisle', ha='right', va='center', fontsize=7.8)
    a.text(0, 6.75, '(a) One tier seen from above: six lanes, d = 10', weight='bold', fontsize=8.6); a.text(0, .1, 'Hatched positions may be used only by the lot already in the lane.\nLot 1 has one open lane here and traps 7 positions; lots 2 and 3 trap 3 and 4.', fontsize=7.8, va='top')
    b.axis('off'); b.set_xlim(-1.2, 12.2); b.set_ylim(-1.3, 10.6); held = [{1,2,4,5,7,8},{0,1,3,4,6},{0,2,3,5,6,8}]
    for k in range(3):
        b.text(k*4+1.8, 9.2, f'Block {"ABC"[k]}', ha='center', fontsize=8)
        for t in range(9): b.add_patch(Rectangle((k*4, t), 3.6, .82, fc=LOT if t in held[k] else EMP, ec='#8a8a8a', lw=.5)); b.text(k*4+1.8, t+.41, '1 open lane' if t in held[k] else '', ha='center', va='center', fontsize=6.6, color='white')
    for t in (0, 4, 8): b.text(-.2, t+.41, f'{t+1}', ha='right', va='center', fontsize=7.8, color=SUB)
    b.text(-1.05, 4.4, 'Tier', rotation=90, va='center', fontsize=8); b.text(-.2, 10.1, '(b) Slots of lot 1 in the store: B = 3, T = 9', weight='bold', fontsize=8.6); b.text(0, -.25, f'Open lanes of the lot: K = {sum(map(len, held))}, in {sum(map(len, held))} of 27 slots.', fontsize=7.8, va='top')
    f.legend(handles=[Patch(fc=LOT, ec='#8a8a8a', label='Pallets or open lanes of lot 1'), Patch(fc=OTH, ec='#8a8a8a', label='Pallets of other lots'), Patch(fc=TR, ec='#8a8a8a', hatch='////', label='Trapped positions'), Patch(fc=EMP, ec='#8a8a8a', label='Free for any lot')], ncol=4, loc='lower center', fontsize=7.8, handlelength=1.5); f.tight_layout(rect=(0,.06,1,1), w_pad=.5); save(f, 'fig1_schematic')

def size_profile():
    t = rd('p4_size_profile'); B = ['20-30','31-50','51-80','81-140','141-240','241-500','501-1000','>1000']; f, A = plt.subplots(2, 2, figsize=(7.4, 4.7), sharex=True, sharey='row')
    for j, (z, nm) in enumerate((('development','(a) Development lots, days 1 to 134'),('test','(b) Test lots, windows A and B'))):
        for i, (v, lab) in enumerate((('K','Open lanes K per lot (median)'),('W','Trapped positions W\nat closing (mean)'))):
            a = A[i, j]; a.axhline(1 if v == 'K' else (DEPTH-1)/2, color=INK, lw=1.1, ls=':')
            for s, c, m, l in (('line', C1, 'o', 'Lots from line trips'), ('other', C3, '^', 'Other lots')):
                g = t[(t.zone == z)&(t.source == s)]; x = g.bin.map(B.index).values; a.fill_between(x, g[v+'_lo'], g[v+'_hi'], color=c, alpha=.2, lw=0); a.plot(x, g[v], m+'-', color=c, ms=5, lw=1.6, mec='white', mew=.6, label=f'{l}, 95% interval')
                if s == 'line': a.plot(x, g[v+'_model'], 's--', color=C2, ms=3.8, lw=1.3, label='Trip model, lots from line trips')
            a.set_ylim(0, 27 if v == 'K' else 270); a.grid(axis='x', visible=False)
            if j == 0: a.set_ylabel(lab)
        A[0,j].set_title(nm); A[1,j].set_xticks(range(8), [b.replace('1000','1,000') for b in B], rotation=35, ha='right'); A[1,j].set_xlabel('Pallets in the lot at closing')
    h, l = A[0,0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=INK, lw=1.1, ls=':')); l.append('One open lane (reference)'); f.tight_layout(rect=(0,0,1,.92)); f.legend(h, l, ncol=2, loc='upper center', fontsize=8); save(f, 'fig2_size_profile')

def periods():
    t = rd('table5_five_quantities'); u = rd('p4_periods').set_index('period'); P = list(u.index); N = [p.replace('window ', '').replace(' (intermediate)', '') for p in P]; f, A = plt.subplots(1, 5, figsize=(7.6, 2.7), sharey=True); y = np.arange(8)[::-1]
    for a, (k, nm, m, xl) in zip(A, (('K median','Median open\nlanes K',1,(0,22)),('lanes used / minimum','Lanes used /\nminimum',1,(1,2.45)),('fill','Occupied positions\n(% of all)',100,(0,75)),('relocated_per_day','Pallets relocated\nper day',1,(0,410)),('trapped share of all positions','Trapped positions\n(% of all)',100,(0,40)))):
        if k in u: v = u[k].reindex(P).values*m; lo = hi = v
        else: g = t[t.quantity == k].set_index('period').loc[P]; v, lo, hi = g.value.values*m, g.lo.values*m, g.hi.values*m
        a.hlines(y, lo, hi, color=C1, lw=1.5); a.plot(v, y, 'o', color=C1, ms=5, mec='white', mew=.5); a.set_title(nm, fontsize=8, weight='normal'); a.set_yticks(y, N, color=INK); a.grid(axis='y', visible=False); a.set_ylim(-.6, 7.6); a.set_xlim(*xl)
    A[3].text(12, 1, 'not computed', va='center', fontsize=7, color=SUB); f.tight_layout(w_pad=.6); save(f, 'fig6_periods')

def scalefree():
    t = rd('p4_scalefree'); m = rd('p4_size_profile'); f, A = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True); S = {'case-like':(INK,'-','Case values'),'one block':(C1,'-','B = 1'),'six blocks':(C1,'--','B = 6'),'shallow lanes':(C2,'-','d = 8'),'deep lanes':(C2,'--','d = 40'),'few tiers':(C3,'-','c = 2, m = 2'),'all tiers':(C3,'--','c = 9'),'single pallets':(SUB,'-','s = m = 1'),'large trips':(SUB,'--','s = 8, m = 4')}
    a = A[0]
    for k, (c, l, nm) in S.items(): g = t[t.config == k]; a.plot(g.nu, g.share*100, color=c, ls=l, lw=1.3, label=nm)
    x = np.geomspace(.02, 16, 200); a.set_title('(a) Nine configurations of the model'); a.legend(fontsize=7.3, loc='lower left', ncol=1)
    b = A[1]; g = t[t.config == 'case-like']; b.plot(g.nu, g.share*100, color=INK, lw=1.3, label='Trip model, case values'); cap = 3*5.75*DEPTH
    for z, c, k, l in (('development',C1,'o','Measured, development lots'),('test',C2,'s','Measured, test lots')): h = m[(m.zone == z)&(m.source == 'line')]; b.plot(h.n_median/cap, h.share*100, k, color=c, ms=5, mec='white', mew=.6, label=l)
    b.set_title('(b) Lots from line trips, by size group')
    for q_ in A: q_.plot(x, 100/(1+2*x), color='#d0006f', lw=1.1, ls=':', label='Limit 1/(1 + 2ν)' if q_ is b else None); q_.set_xscale('log'); q_.set_xticks((.03,.1,.3,1,3,10), ('0.03','0.1','0.3','1','3','10')); q_.minorticks_off(); q_.set_xlabel('Scaled lot size ν = n/(Bcd)'); q_.set_ylim(0, 100)
    A[0].set_ylabel('Trapped share of the lot\'s lanes at closing (%)'); b.legend(fontsize=7.3, loc='lower left'); f.tight_layout(); save(f, 'fig8_scalefree')

def persistence():
    f, A = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=(1.15, 1, .95))); a = A[0]; t = rd('p3a_'+'A2_slots_by_trips'); a.fill_between(t.trips, t.lo, t.hi, color=C1, alpha=.18, lw=0); a.plot(t.trips, t.slots_log, color=C1, lw=2); a.plot(t.trips, t.slots_rule, color=C2, lw=1.6, ls='--'); a.plot(t.trips, t.slots_random, color=SUB, lw=1.4, ls=':'); a.set_ylim(0, 28); a.set_xlim(0, 60)
    a.text(59, 19.9, 'Log (95% band)', ha='right', va='bottom'); a.text(59, 14.4, 'Trip model, c = 5.75', ha='right'); a.text(59, 25.2, 'Random tiers', ha='right'); a.set_xlabel('Line trips of the lot'); a.set_ylabel('Slots used (of 27)'); a.set_title('(a) Slots used')
    a = A[1]; g = rd('p3a_'+'A6_tiers_by_visit_large'); x = np.arange(len(g)); a.vlines(x, g.lo, g.hi, color=C1, lw=1.6); a.plot(x, g.tiers_log, 'o-', color=C1, ms=5, lw=1.2, label='Log, 95% interval'); a.plot(x, g.tiers_rule, 's--', color=C2, ms=4, lw=1.2, label='Trip model'); a.set_ylim(0, 9.6); a.set_xticks(x, [v.replace('1-1','1').replace('2-2','2') for v in g.visits], rotation=40, ha='right'); a.set_xlabel('Visit to the block'); a.set_ylabel('Tiers used per block (of 9)'); a.set_title('(b) Lots of > 500 pallets'); a.legend(loc='lower right', fontsize=7)
    a = A[2]; m = rd('p3a_'+'A_mechanism'); q = m[m.item.str.startswith('A3b')&(m.subset == 'all line lots')].set_index(m[m.item.str.startswith('A3b')&(m.subset == 'all line lots')].item.str.split(': ').str[1]); k = rd('p3a_'+'A7_match'); k = k[(k.pallets_of == 'line')&(k.placement == 'all (block visited before)')&k.rule.str.startswith('i ')].iloc[0]
    v = [('Pallets that join\na part-filled lane\nof the lot', k.raw_hit, None, None, C1)]; L = [('used-tier share', 'Openings on a\nused tier: log', C1), ('random level', 'the same picks\nat random', SUB)]; a.barh(2, k.raw_hit*100, color=C1, height=.5)
    for y, (nm, _, c) in zip((1, 0), L): a.barh(y, q.value[nm]*100, color=c, height=.5); a.plot([q.lo[nm]*100, q.hi[nm]*100], [y, y], color=INK, lw=1)
    for y, z in zip((2,1,0), (k.raw_hit, q.hi['used-tier share'], q.hi['random level'])): a.text(z*100+2, y, f"{[k.raw_hit, q.value['used-tier share'], q.value['random level']][2-y]*100:.0f}%", va='center')
    a.set_yticks([2,1,0], ['Pallets put on a tier\nwith a part-filled\nlane of the lot','New lanes opened\non a used tier','The same openings\nat random'], color=INK); a.set_xlim(0, 112); a.set_xlabel('Share (%)'); a.grid(axis='y', visible=False); a.set_title('(c) Where pallets go', loc='left'); f.tight_layout(w_pad=1.2); save(f, 'fig3_persistence')

def comparators():
    t = rd('p3a_'+'B3_comparators'); n = rd('p3a_'+'B4_noise_floor').set_index('set'); M = [('rule (locked)','Trip model'),('E1 mean W per bin','Mean of W by size'),('E2 isotonic W on n','Isotonic curve of W'),('E3e K per bin, expected','K by size, expected form'),('E4e K by size and source, expected','K by size and source, expected form'),('H5 median W per bin and source','Median W by size and source'),('S0e K 3/17/20, expected','Fixed K (H3), expected form'),('E3x K per bin, exact','K by size, exact form'),('E4x K by size and source, exact','K by size and source, exact form'),('S0x K 3/17/20, exact','Fixed K (H3), exact form')]
    f, A = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True, sharex=True)
    for a, (s, nm) in zip(A, (('all','All lots (302)'),('line','From line trips (184)'),('off-line','Other lots (118)'))):
        g = t[t.set == s].set_index('method'); r = g.wmape['rule (locked)']; a.axvline(r, color=C2, lw=1, ls='--'); a.axvspan(n.lo[s], n.hi[s], color='#dddddd', lw=0)
        for i, (k, _) in enumerate(M):
            y = len(M)-1-i
            if i: a.plot([r-g.diff_lo[k], r-g.diff_hi[k]], [y, y], color=C1, lw=1.5)
            a.plot(g.wmape[k], y, 's' if i == 0 else 'o', color=C2 if i == 0 else C1, ms=5.5, mec='white', mew=.6)
        a.set_title(nm); a.set_xlim(0, 1.95); a.set_xlabel('Weighted error of W'); a.set_yticks(range(len(M)), [m[1] for m in M][::-1], color=INK); a.grid(axis='y', visible=False)
    f.tight_layout(w_pad=.8, rect=(0,.06,1,1)); f.text(.01, .01, 'Bars: 95% interval of the paired difference to the trip model (dashed). Grey: error of the trip model on data drawn from itself.', color=SUB, fontsize=7.5); save(f, 'fig4_comparators')

def match():
    k = rd('p3a_'+'A7_match'); k = k[k.pallets_of == 'line']; R = k.rule.unique(); f, A = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True, sharex=True); N = ['i  Own part-filled lane','ii  Nearest empty lane','iii-a  Previous trip, same block','iii-b  Previous trip, any block','iv  Most empty lanes','v  Random']
    for a, (p, t) in zip(A, (('a into part-filled lane','Into a part-filled lane'),('b forced opening','No part-filled lane in block'),('c opening, part-filled lanes elsewhere in block','Opening, others part-filled'))):
        g = k[k.placement == p].set_index('rule').loc[R]; y = np.arange(6)[::-1]; a.hlines(y, g.lo*100, g.hi*100, color=C1, lw=1.6); a.plot(g.match*100, y, 'o', color=C1, ms=5.5, mec='white', mew=.6); a.axvline(g.match.iloc[-1]*100, color=SUB, lw=1, ls=':'); a.set_yticks(y, N, color=INK); a.set_title(f'{t}\n({g.pallets.iloc[0]:,} pallets)'); a.set_xlim(0, 100); a.grid(axis='y', visible=False); a.set_xlabel('Match rate (%)')
    f.tight_layout(w_pad=.8); save(f, 'figS4_tier_rules')

def four_sources():
    t = rd('table6_four_sources'); t = t[t.period != 'From day 135']; nm = {p: p.replace('Days ', 'Days\n').replace(' (window ', '\n(window ') for p in t.period}; x = np.arange(len(t)); f, ax = plt.subplots(figsize=(6.4, 3.3)); b = np.zeros(len(t))
    for c, k, l in (('IN',C1,'Spread at infeed'),('OUT',C2,'Emptied by outfeed'),('MIS',C3,'Lot size does not fill lanes')): v = t[c].values*100; ax.bar(x, v, .56, bottom=b, color=k, label=l, ec='white', lw=1.2); b += v
    ax.bar(x, -t.HK*100, .56, color=C4, label='Relocation term (HK)', ec='white', lw=1.2); ax.plot(x, t.trapped*100, 'D', color=INK, ms=5, mec='white', mew=.8, label='Trapped (sum)'); ax.axhline(0, color=SUB, lw=.9)
    for u, v, c, h in zip(x, t.trapped*100, t.censored*100, b): ax.text(u+.33, v, f'{v:.0f}', va='center', fontsize=8); ax.text(u, 48.5, f'{c:.0f}%', ha='center', fontsize=7.5, color=SUB)
    ax.text(-.5, 52, 'Share of trapped positions in lots with an unknown start (left-censored):', fontsize=7.5, color=SUB); ax.set_ylim(-26, 55); ax.set_yticks(range(-20, 41, 10)); ax.set_xticks(x, [nm.get(p, p) for p in t.period], color=INK); ax.set_ylabel('% of all positions'); ax.grid(axis='x', visible=False); ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.24), fontsize=8); save(f, 'fig7_four_sources')

def two_logs():
    t = rd('table2_mechanism_two_logs').iloc[:4]; lab = ['Trips with exactly 4 pallets','Trips of 3+ pallets that use 3+ lanes','Trips that stay in one block','Choices of a tier the lot already used']; f, ax = plt.subplots(figsize=(6.2, 2.3))
    for i, r in enumerate(t.itertuples()):
        for k, c, o in (('day23',C2,.14),('days122_133',C1,-.14)):
            v, l, h = [getattr(r, f'{q}_{k}')*100 for q in ('value','lo','hi')]; ax.plot([l, h], [3-i+o]*2, color=c, lw=1.6); ax.plot(v, 3-i+o, 'o', color=c, ms=6, mec='white', mew=.8, label={'day23':'Log 1, day 23','days122_133':'Log 2, days 122-133'}[k] if i == 0 else None); ax.text(101.2, 3-i+o, f'{v:.1f}', va='center', fontsize=7.5, color=INK)
        ax.plot([r.threshold_day23*100]*2, [3-i-.3, 3-i+.3], color=SUB, lw=1.2, ls=(0,(2,1.5)), label='Threshold fixed in advance' if i == 0 else None)
    x = rd('table2_mechanism_two_logs').iloc[4]; ax.set_yticks([3,2,1,0], lab, color=INK); ax.set_xlim(60, 100.8); ax.set_xlabel('Share (%), 95% interval'); ax.grid(axis='y', visible=False); ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(-.35, 1.0), fontsize=8); save(f, 'figS1_two_logs')

def K_L():
    t = rd('table3_K_L_by_size'); f, A = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, sharey='row')
    for j, (z, nm) in enumerate((('development','Development lots (1,017 lots; model fitted here)'),('test A+B','Test lots, windows A and B (302 lots)'))):
        g = t[t.zone == z]; x = np.arange(8)
        for i, q in enumerate('KL'):
            a = A[i, j]; a.plot(x, g[q+'_meas'], 'o-', color=C1, ms=5, label='Measured'); a.plot(x, g[q+'_rule'], 's--', color=C2, ms=4.5, label='Trip model'); a.grid(axis='x', visible=False); a.set_ylim(0, (23, 95)[i])
            if i == 0: a.set_title(nm)
            if i == 1:
                a.set_xticks(x, g.bin, rotation=35, ha='right'); a.set_xlabel('Pallets in the lot')
    A[0,0].set_ylabel('Open lanes K (median)'); A[1,0].set_ylabel('Lanes per lot L (mean)'); A[0,0].legend(loc='lower right'); f.tight_layout(); save(f, 'figS2_K_L_by_size')

def W_errors():
    t = rd('table4_W_errors'); t = t[t.group == 'all']; M = ['rule','own K per lot','S0 locked K','sequential K=1','P0 rule']; NM = ['Trip model','Measured K of each lot','Fixed K by size group','One open lane (K = 1)','Earlier model (failed)']; f, A = plt.subplots(2, 3, figsize=(7.4, 4.2), sharey=True); W = (('A+B','o',C1,.24),('A','s',C2,0),('B','^',C3,-.24))
    for j, (s, nm) in enumerate((('all','All lots (302)'),('line','From line trips (184)*'),('off-line','Not from line (118)*'))):
        for w, mk, c, o in W:
            g = t[(t.window == w)&(t.source == s)].set_index('method').loc[M]
            for i, r in enumerate(g.itertuples()):
                y = 4-i+o; v, l, h = r.error*100, r.lo*100, r.hi*100; X = 210
                if v > X: A[0,j].plot(X-4, y, '>', color=c, ms=5)
                else: A[0,j].plot([l, min(h, X)], [y, y], color=c, lw=1.4); A[0,j].plot(v, y, mk, color=c, ms=5, mec='white', mew=.6, label={'A+B':'Windows A + B','A':'Window A','B':'Window B'}[w] if i == 0 else None)
                q = r.wmape
                if q > 2.1: A[1,j].plot(2.08, y, '>', color=c, ms=5)
                else: A[1,j].plot(q, y, mk, color=c, ms=5, mec='white', mew=.6)
        if s == 'off-line': z = t[(t.source == s)&(t.method == 'P0 rule')].set_index('window').loc[['A+B','A','B']]; A[0,j].text(190, 0, '\n'.join(f'{k}: +{v*100:,.0f}' for k, v in z.error.items()), ha='right', va='center', fontsize=7.2, linespacing=1.0); A[1,j].text(1.98, 0, '\n'.join(f'{k}: {v:.1f}' for k, v in z.wmape.items()), ha='right', va='center', fontsize=7.2, linespacing=1.0)
        A[0,j].axvline(0, color=SUB, lw=.9); A[0,j].set_xlim(-105, 215); A[1,j].set_xlim(0, 2.15); A[0,j].set_title(nm); A[0,j].set_xlabel('Total error in W (%), 95% interval'); A[1,j].set_xlabel('Weighted absolute error per lot')
        for a in A[:,j]: a.set_yticks([4,3,2,1,0], NM, color=INK); a.grid(axis='y', visible=False); a.set_ylim(-.6, 4.6)
    h, l = A[0,0].get_legend_handles_labels(); f.tight_layout(rect=(0,.04,1,.95)); f.legend(h, l, ncol=3, loc='upper center'); f.text(.01, .005, '* Exploratory split, made after the test data had been used. Arrowheads: value beyond the axis, printed beside it.', fontsize=7.5, color=SUB); save(f, 'figS3_W_errors')

def grid():
    t = rd('p1c_grid'); t = t[(t.s == 4)&(t.m == 1)]; f, A = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey='row')
    for j, b in enumerate((1, 3, 6)):
        for i, z in enumerate(('small','large')):
            a = A[i, j]
            for d, c, mk in zip((5,10,20,30), RAMP, 'osD^'): g = t[(t.blocks == b)&(t.sizes == z)&(t.d == d)]; a.plot(g.c, g.void_share*100, mk+'-', color=c, ms=4.5, label=f'{d} positions'); 
            a.set_xticks((1,3,6,9)); a.set_ylim(0, (100, 50)[i])
            if i == 0: a.set_title(f'{b} block'+('s' if b > 1 else ''))
            else: a.set_xlabel('Tiers per block in the model, c')
    A[0,0].set_ylabel('Small lots (median 40)\ntrapped at closing (%)'); A[1,0].set_ylabel('Large lots (median 800)\ntrapped at closing (%)'); h, l = A[0,0].get_legend_handles_labels(); f.tight_layout(rect=(0,.04,1,.94)); f.legend(h, l, ncol=4, loc='upper center', title=None); f.text(.01, .005, 'Simulation, not evidence from other warehouses. s = 4 pallets per trip, m = 1 tier per trip, 9 tiers. Lane depth by line shade.', fontsize=7.5, color=SUB); save(f, 'figS5_grid')

def open_lots():
    r = rd('p1c_open'); g = r[(r.case == 'grid')&r.c_binding]; o = r[r.case.str.startswith('one open')].iloc[0]; f, A = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for a, l, nm, ref in ((A[0],'batch','Items = production batches',[(88.86,'Lupi et al., scenario 5, single access')]),(A[1],'month','Items = SKU and month',[(91.46,'Lupi et al., scenario 2, single access')])):
        y = g[f'AFD_{l}_least_full_first']*100
        for (s, c, mk) in ((1,C1,'o'),(2,C2,'s'),(4,C3,'^')): j = g.s == s; a.plot(g.c[j]+{1:-.18,2:0,4:.18}[s], y[j], mk, color=c, ms=5, mec='white', mew=.6, label=f's = {s}')
        a.plot(.45, o[f'AFD_{l}_least_full_first']*100, 'D', color=INK, ms=6, label='One open lane per lot')
        for v, t in ref: a.axhline(v, color=SUB, lw=1, ls=(0,(4,2))); a.text(9.5, v+(1 if v != 91.46 else -1), t, ha='right', va='bottom' if v != 91.46 else 'top', fontsize=7.3, color=SUB)
        a.set_title(nm); a.set_xlabel('Tiers per block in the model, c'); a.set_xticks((1,3,6,9)); a.set_xlim(0, 9.7); a.set_ylim(0, 102)
    A[0].set_ylabel('Filling degree of used lanes (%)'); A[0].legend(loc='lower left', fontsize=8); f.tight_layout(rect=(0,.05,1,1)); f.text(.01, .005, 'Simulation on the open lot stream (368 batches, 130 days), lanes of 20. Several points per s: different m.', fontsize=7.5, color=SUB); save(f, 'figS7_open_lots')

# scenario bank
POLICY = {'P1':(SUB,'-','P1 one lane at a time'),'P2-2':(RAMP[0],'-','P2 at most 2 lanes'),'P2-4':(RAMP[1],'-','P2 at most 4 lanes'),'P2-8':(RAMP[3],'-','P2 at most 8 lanes'),'P3':(C3,'-','P3 nearest lane in block'),'P4':(C2,'-','P4 even over tiers'),'P5':(INK,'-','P5 trip model')}
def bank():
    f, A = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'width_ratios':[1.25, 1]}); t = rd('p8_size_profile_ample'); a = A[0]
    for k, (c, l, nm) in POLICY.items(): g = t[(t.policy == k)&(t.s == 4)].sort_values('n_mean'); a.plot(g.n_mean, g.W_mean, color=c, ls=l, lw=2 if k == 'P5' else 1.4, marker='o', ms=3, label=nm)
    a.set_xscale('log'); a.set_xticks((20,50,100,200,500,1000,2000), ('20','50','100','200','500','1,000','2,000')); a.minorticks_off(); a.set_xlabel('Pallets in the lot (mean of size group)'); a.set_ylabel('Mean trapped positions at closing'); a.set_ylim(0, 640); a.set_title('(a) Simulated stores, 3 blocks, 9 tiers, depth 20'); a.legend(fontsize=6.9, loc='upper right', ncol=2, columnspacing=1, handlelength=1.5)
    b = A[1]; q = rd('p8_transfer_ample'); q = q[(q.ref == '3-9-20')&(q.change == 'all layouts')].set_index('policy'); N = list(POLICY)[::-1]
    for i, k in enumerate(N): r = q.loc[k]; b.plot([r.tabK_median, r.model_median], [i, i], color='#c8c8c8', lw=2, zorder=1); b.plot(r.tabK_median, i, 's', color=C1, ms=6.5, mec='white', mew=.6, label='Look-up table' if i == 0 else None); b.plot(r.model_median, i, 'o', color=C2, ms=6.5, mec='white', mew=.6, label='Trip model' if i == 0 else None)
    b.set_yticks(range(len(N)), N); b.set_ylim(-.6, len(N)+.5); b.set_xlim(0); b.grid(axis='y', visible=False); b.set_xlabel('Weighted absolute error of W (median)'); b.set_title('(b) Carried over to 63 other layouts'); b.legend(fontsize=7.3, loc='upper right', ncol=2, columnspacing=1); f.tight_layout(); save(f, 'fig9_bank')
def nu_policies(a):
    t = rd('p8_nu_curve_ample'); x = np.geomspace(.03, 60, 300); g = t[t.policy == 'P5']; 
    for k, (c, l, nm) in POLICY.items(): g = t[t.policy == k]; a.plot(g.nu, g.share*100, 'o', color=c, ms=4, mec='white', mew=.4, label=nm)
    a.plot(x, 100/(1+2*x), color='#d0006f', lw=1.2, ls=':', label='1/(1 + 2ν)', zorder=1); a.set_xscale('log'); a.set_xticks((.1,.3,1,3,10,30), ('0.1','0.3','1','3','10','30')); a.minorticks_off(); a.set_xlim(.05, 60); a.set_ylim(0, 100); a.set_xlabel('ν = n/(Cd), C = slots or lanes the rule can hold open'); a.set_ylabel("Trapped share of the lot's lanes at closing (%)"); a.set_title('(a) Simulated placement rules, all layouts'); a.legend(fontsize=6.7, loc='upper right')
def bank_more():
    f, A = plt.subplots(1, 2, figsize=(7.4, 3.2)); t = rd('p8_size_profile_ample'); a = A[0]
    for k, (c, l, nm) in POLICY.items(): g = t[(t.policy == k)&(t.s == 4)].sort_values('n_mean'); a.plot(g.n_mean, g.K_mean, color=c, ls=l, lw=2 if k == 'P5' else 1.4, marker='o', ms=3, label=nm)
    a.set_xscale('log'); a.set_xticks((20,50,100,200,500,1000,2000), ('20','50','100','200','500','1,000','2,000')); a.minorticks_off(); a.set_ylim(0, 39); a.set_xlabel('Pallets in the lot (mean of size group)'); a.set_ylabel('Mean open lanes at closing'); a.set_title('(a) Open lanes by lot size'); a.legend(fontsize=6.7, loc='upper left', ncol=2, columnspacing=1, handlelength=1.5)
    b = A[1]; t = pd.read_csv(RES/'p8_cells.csv.gz'); t = t[(t.stream == 'LN500-1.0')&(t.s == 4)&(t.B == 3)&(t['T'] == 9)&(t.fill == .6)&(t.tau == 30000)&t.feasible]
    for i, (k, (c, l, nm)) in enumerate(POLICY.items()): g = t[t.policy == k].sort_values('d'); b.errorbar(g.d+(i-3)*.28, g.trapped*100, yerr=[(g.trapped-g.trapped_lo)*100, (g.trapped_hi-g.trapped)*100], color=c, lw=2 if k == 'P5' else 1.4, marker='o', ms=3, elinewidth=.9)
    b.set_xticks((5,10,20,30)); b.set_ylim(0); b.set_xlabel('Positions per lane, d'); b.set_ylabel('Trapped share of all positions (%)'); b.set_title('(b) Trapped share of the store'); f.tight_layout(); save(f, 'figS8_bank')
def scaling_a():
    f, a = plt.subplots(figsize=(4, 3.4)); nu_policies(a); f.tight_layout(); save(f, 'fig8_scaling_panel_a')

if __name__ == '__main__':
    mpl.rcParams.update(STYLE); [k() for k in (schematic, size_profile, periods, scalefree, persistence, comparators, match, bank, scaling_a)]
    mpl.rcParams.update({'axes.titlesize': 9, 'lines.linewidth': 1.8}); [k() for k in (four_sources, two_logs, K_L, W_errors, grid, open_lots)]
