#!/usr/bin/env python3
"""
figures.py -- Regenerates Figures 3-6 of the manuscript (English labels).

Run from the repository root:
    python figures.py
Outputs PDF and PNG into figures/. Observed data are read from data/.
All model equations and parameters come from model.py.
"""
import os
import csv as _csv
import numpy as np
import openpyxl
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from model import P, OMEGA, rhs, xi_c, gF, KF, Fstar, Fstar_init, ReR_of_F, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
    'figure.dpi': 150, 'savefig.dpi': 200, 'axes.grid': True,
    'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False,
    'font.family': 'serif',
})
C = dict(habitat='#2c7fb8', reservoir='#d95f0e', env='#31a354',
         beta='#756bb1', human='#c51b8a', thr='#e6550d', ok='#3182bd',
         crit='#cb181d')


# ----------------------------------------------------------------------
# Observed data (Maule)
# ----------------------------------------------------------------------
def load_torres_seroprev():
    wb = openpyxl.load_workbook(os.path.join(DATA, "abundancia_O_longicaudatus_junio_2026.xlsx"),
                                data_only=True)
    ws = wb['Hoja1']
    sero = []
    for row in ws.iter_rows(min_row=4, values_only=True):
        if row and row[0] == 'Maule' and row[5] is not None:
            sero.append(float(row[5]))
    return np.array(sero)


def load_torres_counts():
    wb = openpyxl.load_workbook(os.path.join(DATA, "abundancia_O_longicaudatus_junio_2026.xlsx"),
                                data_only=True)
    ws = wb['Hoja1']
    counts = []
    for row in ws.iter_rows(min_row=4, values_only=True):
        if row and row[0] == 'Maule' and row[4] is not None:
            counts.append(float(row[4]))
    return np.array(counts)


def load_cases():
    yrs, cs = [], []
    with open(os.path.join(DATA, "human_cases_annual_maule_v4.csv")) as f:
        for r in _csv.DictReader(f):
            yrs.append(int(r['year']))
            cs.append(float(r['cases_annual_sheet']))
    return np.array(yrs), np.array(cs)


# ----------------------------------------------------------------------
# Operating point and threshold
# ----------------------------------------------------------------------
s = simulate(P, years=90)
F, Ms, Mi, Mc, W, beta, HE, Hi = s.y
NM = Ms + Mi + Mc
prev = (Mi + Mc) / NM * 100
JH = beta * HE
ty = s.t / OMEGA
m = ty >= 80
print(f"Operating point: F*={np.mean(F[m]):.3f}  N_M={np.mean(NM[m]):.1f}  "
      f"prev={np.mean(prev[m]):.2f}%  inc={np.mean(JH[m])*OMEGA:.2f}")
Fcrit = brentq(lambda F: ReR_of_F(F, P) - 1.0, 0.01, 0.999)
print(f"Reservoir threshold F_crit (R_eR=1): {Fcrit:.4f}")

sero_obs = load_torres_seroprev()
yrs_obs, cases_obs = load_cases()
sero_counts = load_torres_counts()


# ======================================================================
# FIGURE 3 -- degradation-shock dynamics
# ======================================================================
def deg_run(years_post=26, factor=1.4, burn_in=80):
    p = dict(P)
    Tb = int(burn_in * OMEGA)
    W0 = (p['rhoW'] * 10) / (p['deltaW'] + p['rhoW'] * 10)
    y0 = [Fstar_init(p), 500, 10, 5, W0, 0.005, p['LamE'] / p['muE'], 0]
    ssb = solve_ivp(lambda t, y: rhs(t, y, p), [0, Tb], y0, method='LSODA', rtol=1e-10, atol=1e-12)
    y_eq = ssb.y[:, -1]
    t_eq = 4.0
    t_shock = t_eq
    years = t_eq + years_post

    def rhs2(t, y):
        p2 = dict(p)
        p2['qF'] = p['qF'] * (1.0 if t < t_shock * OMEGA else factor)
        return rhs(t, y, p2)

    T = int(years * OMEGA)
    tt = np.linspace(0, T, 8000)
    ss = solve_ivp(rhs2, [0, T], y_eq, t_eval=tt, method='LSODA', rtol=1e-9, atol=1e-11)
    return ss, t_eq, t_shock


ssd, t_eq, t_shock = deg_run()
Fd, Msd, Mid, Mcd, Wd, bd, HEd, Hid = ssd.y
NMd = Msd + Mid + Mcd
prevd = (Mid + Mcd) / NMd * 100
JHd = bd * HEd * OMEGA
tyd = ssd.t / OMEGA
ReRd = np.array([ReR_of_F(max(f, 1e-3), P) for f in Fd])
shock_rel = t_shock
prev_pre = np.mean(prevd[tyd < shock_rel])
JH_pre = np.mean(JHd[tyd < shock_rel])

# long-run post-degradation equilibrium
p_post = dict(P); p_post['qF'] = P['qF'] * 1.4
Tb2 = int(80 * OMEGA)
W0 = (P['rhoW'] * 10) / (P['deltaW'] + P['rhoW'] * 10)
y0b = [Fstar_init(p_post), 500, 10, 5, W0, 0.005, P['LamE'] / P['muE'], 0]
ssb2 = solve_ivp(lambda t, y: rhs(t, y, p_post), [0, Tb2], y0b, method='LSODA', rtol=1e-10, atol=1e-12)
F_LP, Ms_LP, Mi_LP, Mc_LP, W_LP, b_LP, HE_LP, Hi_LP = ssb2.y[:, -1]
prev_LP = (Mi_LP + Mc_LP) / (Ms_LP + Mi_LP + Mc_LP) * 100
JH_LP = b_LP * HE_LP * OMEGA

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
# (a) habitat response
axa = ax[0, 0]
axa.plot(tyd, Fd, color=C['habitat'], lw=1.6)
axa.axvspan(0, shock_rel, color=C['ok'], alpha=0.10)
axa.axvspan(shock_rel, tyd.max(), color=C['thr'], alpha=0.10)
axa.axhline(Fcrit, color=C['crit'], ls='--', lw=1.1)
axa.text(0.2, Fcrit + 0.015, f'$F_{{crit}}^R={Fcrit:.2f}$ (viral threshold)', fontsize=7.5, color=C['crit'])
axa.text(shock_rel * 0.5, 0.93, 'conserved\nhabitat', fontsize=8, ha='center', color=C['ok'])
axa.text((shock_rel + tyd.max()) / 2, 0.93, 'after degradation', fontsize=8, ha='center', color=C['thr'])
axa.axvline(shock_rel, color='k', ls=':', lw=1)
axa.set_xlabel('Time (years)'); axa.set_ylabel('Habitat integrity $F$')
axa.set_title('(a) Habitat response to degradation'); axa.set_ylim(0.4, 1.0)
# (b) R_eR(t)
axb = ax[0, 1]
axb.plot(tyd, ReRd, color=C['reservoir'], lw=1.6)
axb.axhline(1.0, color='k', ls='--', lw=1.0); axb.text(0.2, 1.02, '$\\mathcal{R}_{e,R}=1$', fontsize=8)
axb.axvspan(0, shock_rel, color=C['ok'], alpha=0.10); axb.axvspan(shock_rel, tyd.max(), color=C['thr'], alpha=0.10)
axb.axvline(shock_rel, color='k', ls=':', lw=1)
axb.fill_between(tyd, 1, ReRd, where=ReRd >= 1, color=C['thr'], alpha=0.18)
axb.set_xlabel('Time (years)'); axb.set_ylabel('Reservoir $\\mathcal{R}_{e,R}(t)$')
axb.set_title('(b) Reservoir reproduction number')
axb.set_ylim(0.85, max(1.3, ReRd.max() * 1.05))
# (c) reservoir seroprevalence vs Torres 2019
axc = ax[1, 0]
axc.plot(tyd, prevd, color=C['reservoir'], lw=1.3, label='Model', zorder=3)
axc.axhline(prev_pre, color='k', ls='--', lw=0.8, label=f'Pre-shock model mean {prev_pre:.1f}%')
axc.axhline(prev_LP, color=C['crit'], ls=':', lw=1.1, label=f'Long-run equilibrium {prev_LP:.1f}%')
sero_nac = 6.5
axc.axhspan(sero_nac - 0.3, sero_nac + 0.3, color=C['ok'], alpha=0.10, zorder=1)
axc.axhline(sero_nac, color=C['ok'], lw=1.6, zorder=2,
            label=f'Torres 2019: {sero_nac}% intraspecific (national)')
axc.text(shock_rel + 1.7, sero_nac - 1.3, 'Maule: highest relative seropositivity in Chile',
         fontsize=7, color=C['ok'], ha='left')
axc.axvspan(0, shock_rel, color=C['ok'], alpha=0.05)
axc.axvspan(shock_rel, tyd.max(), color=C['thr'], alpha=0.05)
axc.axvline(shock_rel, color='k', ls=':', lw=1)
axc.set_xlabel('Time (years)'); axc.set_ylabel('Reservoir seroprevalence (%)')
axc.set_title('(c) Reservoir prevalence'); axc.set_ylim(0, max(9, prevd.max() * 1.1, prev_LP * 1.15))
axc2 = axc.twinx()
rng = np.random.default_rng(11)
xj = rng.uniform(0.25, shock_rel - 0.25, size=len(sero_counts))
site_cols = plt.cm.tab20(np.linspace(0, 1, len(sero_counts)))
for x, yv, col in zip(xj, sero_counts, site_cols):
    axc2.scatter([x], [yv], s=40, color=col, edgecolor='white', linewidth=0.6, zorder=6)
axc2.set_ylabel('Seropositives per site (Torres 2019, Maule)', fontsize=8, color='0.35')
axc2.set_ylim(-0.3, max(sero_counts.max() * 1.3, 3))
axc2.tick_params(axis='y', labelsize=7, colors='0.35')
axc2.text(shock_rel + 0.4, sero_counts.max() * 1.20, f'{len(sero_counts)} sampling sites\n(raw counts)',
          fontsize=6.5, color='0.35', ha='left', style='italic')
axc.legend(fontsize=6.8, loc='lower right')
# (d) human cases
axd = ax[1, 1]
xb = np.linspace(0.4, shock_rel - 0.4, len(yrs_obs))
wbar = (xb[1] - xb[0]) * 0.85
axd.bar(xb, cases_obs, width=wbar, color=C['ok'], alpha=0.55, edgecolor=C['ok'], label='Maule cases 2010-19')
axd.plot(tyd, JHd, color=C['human'], lw=1.5, label='Model $J_H$', zorder=3)
axd.axhline(JH_LP, color=C['crit'], ls=':', lw=1.1, label=f'Long-run equilibrium {JH_LP:.1f}/yr')
axd.axhline(cases_obs.mean(), color=C['ok'], ls='--', lw=0.8, label=f'Obs. mean {cases_obs.mean():.1f}/yr')
axd.axvspan(shock_rel, tyd.max(), color=C['thr'], alpha=0.07)
axd.axvline(shock_rel, color='k', ls=':', lw=1)
axd.set_xlabel('Time (years)'); axd.set_ylabel('Incidence (cases/year)')
axd.set_title('(d) Human spillover flow')
axd.set_ylim(0, max(JHd.max() * 1.1, cases_obs.max() * 1.15, JH_LP * 1.15))
axd.legend(fontsize=7, loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig3_dinamica.pdf')); plt.savefig(os.path.join(OUT, 'fig3_dinamica.png'), dpi=200); plt.close()
print(f"  Fig 3 done (pre-shock prev {prev_pre:.2f}%, JH {JH_pre:.2f}; long-run prev={prev_LP:.2f}% JH={JH_LP:.2f})")


# ======================================================================
# FIGURE 4 -- equilibrium spillover gradient J_H vs F*
# ======================================================================
qF_grid = np.linspace(1e-5, 9e-4, 26)
pts = []
for qFv in qF_grid:
    p = dict(P); p['qF'] = qFv
    Fst = Fstar(qFv, p['alpha'], p['rF'])
    ss = simulate(p, years=80); tys = ss.t / OMEGA; mm = tys >= 70
    jh = np.mean((ss.y[5] * ss.y[6])[mm]) * OMEGA
    pts.append((Fst, jh))
pts.sort()
Fs_arr = np.array([q[0] for q in pts]); JH_arr = np.array([q[1] for q in pts])

fig, ax = plt.subplots(figsize=(7, 4.8))
ax.plot(Fs_arr, JH_arr, '-o', color=C['human'], lw=1.8, ms=4, zorder=3)
realista = (Fs_arr >= 0.60) & (Fs_arr <= 0.95)
ax.fill_between(Fs_arr, 0, JH_arr, where=realista, color=C['ok'], alpha=0.12,
                label='Realistic Maule range ($F^*\\in[0.6,0.95]$)')
ax.axvspan(Fs_arr.min(), 0.60, color='gray', alpha=0.10)
ax.text(0.45, JH_arr.max() * 0.55, 'outside the domain of\nMaule cases observed\nthrough 2019',
        fontsize=8, ha='center', color='gray')
ax.axvline(Fcrit, color=C['crit'], ls='--', lw=1.1)
ax.text(Fcrit + 0.025, JH_arr.max() * 0.42, f'$F_{{crit}}^R={Fcrit:.2f}$',
        fontsize=8, color=C['crit'], rotation=90, va='center', ha='right')
ax.axhline(5.24, color='k', ls=':', lw=0.9)
ax.text(0.69, 7.5, 'calibrated incidence\n($\\sim$5 cases/year)', fontsize=7.5, ha='center')
ax.invert_xaxis()
ax.set_xlabel('Equilibrium habitat integrity $F^*$  (degradation $\\rightarrow$)')
ax.set_ylabel('Equilibrium annual incidence $J_H$ (cases/year)')
ax.set_title('Human spillover along the degradation gradient')
ax.legend(fontsize=8, loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig4_gradiente.pdf')); plt.savefig(os.path.join(OUT, 'fig4_gradiente.png'), dpi=200); plt.close()
print(f"  Fig 4 done (monotone: {np.all(np.diff(JH_arr) <= 1e-2)})")


# ======================================================================
# FIGURE 5 -- reservoir threshold: dynamic and equilibrium views
# ======================================================================
scen_qF = [1.0e-5, 1.4e-4, 2.6e-4, 4.2e-4, 7.0e-4]
scen_cols = plt.cm.viridis(np.linspace(0.12, 0.88, len(scen_qF)))
Tb5 = int(60 * OMEGA)
W0b = (P['rhoW'] * 10) / (P['deltaW'] + P['rhoW'] * 10)
y0b5 = [Fstar_init(P), 500, 10, 5, W0b, 0.005, P['LamE'] / P['muE'], 0]
ssb5 = solve_ivp(lambda t, y: rhs(t, y, P), [0, Tb5], y0b5, method='LSODA', rtol=1e-10, atol=1e-12)
y_eq5 = ssb5.y[:, -1]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.8))
end_pts = []
t_shock5 = 5.0; years_post5 = 45
for qFv, col in zip(scen_qF, scen_cols):
    p = dict(P)

    def rhs2(t, y, p=p, qFv=qFv):
        p2 = dict(p); p2['qF'] = (P['qF'] if t < t_shock5 * OMEGA else qFv)
        return rhs(t, y, p2)

    T = int((t_shock5 + years_post5) * OMEGA); tt = np.linspace(0, T, 6000)
    ss = solve_ivp(rhs2, [0, T], y_eq5, t_eval=tt, method='LSODA', rtol=1e-9, atol=1e-11)
    Fs = ss.y[0]; tys = ss.t / OMEGA
    ReRs = np.array([ReR_of_F(max(f, 1e-3), P) for f in Fs])
    Fend = np.mean(Fs[tys >= (t_shock5 + years_post5 - 5)])
    axL.plot(tys, ReRs, color=col, lw=1.8, label=f'$F^*={Fend:.2f}$')
    end_pts.append((Fend, ReR_of_F(Fend, P), col))
axL.axhline(1.0, color='k', ls='--', lw=1.1); axL.text(0.5, 1.02, '$\\mathcal{R}_{e,R}=1$', fontsize=8.5)
axL.axvline(t_shock5, color='gray', ls=':', lw=1)
axL.text(t_shock5 + 0.5, 0.72, 'degradation\nonset', fontsize=7.5, color='gray')
axL.set_xlabel('Time (years)'); axL.set_ylabel('Reservoir $\\mathcal{R}_{e,R}(t)$')
axL.set_title('(a) Dynamics: the virus persists if $\\mathcal{R}_{e,R}>1$')
axL.set_ylim(0.7, None); axL.legend(fontsize=8, title='Final habitat', loc='upper left')
Fgrid = np.linspace(0.35, 1.0, 260)
ReRgrid = np.array([ReR_of_F(f, P) for f in Fgrid])
axR.plot(Fgrid, ReRgrid, color='0.35', lw=2, zorder=2)
axR.axhline(1.0, color='k', ls='--', lw=1.1); axR.text(0.55, 1.03, '$\\mathcal{R}_{e,R}=1$', fontsize=8.5)
axR.axvline(Fcrit, color=C['crit'], ls='--', lw=1.2)
axR.text(Fcrit + 0.03, 1.92, f'$F_{{crit}}^R={Fcrit:.2f}$', color=C['crit'], fontsize=8.5, rotation=90, va='bottom', ha='center')
axR.fill_between(Fgrid, 1, ReRgrid, where=ReRgrid >= 1, color=C['thr'], alpha=0.12)
axR.fill_between(Fgrid, ReRgrid, 1, where=ReRgrid < 1, color=C['ok'], alpha=0.12)
for Fend, ReRend, col in end_pts:
    axR.scatter([Fend], [ReRend], s=70, color=col, edgecolor='white', linewidth=1.0, zorder=5)
axR.text(0.55, 1.3, 'persistence', color=C['thr'], fontsize=9.5, ha='center', weight='bold')
axR.text(0.93, 0.95, 'no persistence', color=C['ok'], fontsize=9.5, ha='center', weight='bold')
axR.invert_xaxis()
axR.set_xlabel('Equilibrium habitat integrity $F^*$  (degradation $\\rightarrow$)')
axR.set_ylabel('Stationary $\\mathcal{R}_{e,R}^{*}$')
axR.set_title('(b) Equilibrium: critical carrying-capacity threshold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig5_umbral.pdf')); plt.savefig(os.path.join(OUT, 'fig5_umbral.png'), dpi=200); plt.close()
print("  Fig 5 done")


# ======================================================================
# FIGURE 6 -- sensitivity to kappa (beta_M recalibrated to 6.5% seroprevalence)
# ======================================================================
def prev_at_kappa(betaM, kappa, years=30):
    p = dict(P); p['betaM'] = betaM; p['kappa'] = kappa
    ss = simulate(p, years=years)
    F, Ms, Mi, Mc, W, b, HE, Hi = ss.y
    ty = ss.t / OMEGA; m = ty >= (years - 6)
    NM = Ms + Mi + Mc
    return np.mean(((Mi + Mc) / NM * 100)[m])


kappas = [0.0, 1.5, 4.0]
target_prev = 6.5
betaM_kappa, Fcrit_kappa = {}, {}
for kappa in kappas:
    f = lambda bm: prev_at_kappa(bm, kappa) - target_prev
    bms = np.linspace(0.001, 0.2, 40); vals = [f(b) for b in bms]
    bracket = None
    for ii in range(len(bms) - 1):
        if vals[ii] * vals[ii + 1] < 0:
            bracket = (bms[ii], bms[ii + 1]); break
    bm_cal = brentq(f, *bracket, xtol=1e-7)
    p_check = dict(P); p_check['betaM'] = bm_cal; p_check['kappa'] = kappa
    Fc = brentq(lambda F: ReR_of_F(F, p_check) - 1, 0.001, 0.999)
    betaM_kappa[kappa] = bm_cal; Fcrit_kappa[kappa] = Fc
    print(f"  kappa={kappa}: betaM_cal={bm_cal:.5f}  prev={prev_at_kappa(bm_cal, kappa):.3f}%  F_crit={Fc:.4f}")

grad_results = {}
for kappa in kappas:
    p_k = dict(P); p_k['kappa'] = kappa; p_k['betaM'] = betaM_kappa[kappa]
    rows = []
    for qFv in np.linspace(1e-5, 9e-4, 16):
        p = dict(p_k); p['qF'] = qFv
        Fst = Fstar(qFv, p['alpha'], p['rF'])
        ss = simulate(p, years=80); tys = ss.t / OMEGA; mm = tys >= 70
        jh = np.mean((ss.y[5] * ss.y[6])[mm]) * OMEGA
        NMv = np.mean((ss.y[1] + ss.y[2] + ss.y[3])[mm])
        rows.append((Fst, jh, NMv))
    rows.sort(); grad_results[kappa] = rows

# Colorblind-safe palette (Okabe-Ito) + distinct markers / line styles,
# so the three kappa curves remain legible in color and in grayscale print.
cols = {0.0: '#0072B2', 1.5: '#E69F00', 4.0: '#009E73'}   # blue / amber / green
marks = {0.0: 'o', 1.5: 's', 4.0: '^'}
lstyles = {0.0: '-', 1.5: '--', 4.0: ':'}
labels = {0.0: r'$\kappa=0$ (habitat-neutral)',
          1.5: r'$\kappa=1.5$ (baseline)',
          4.0: r'$\kappa=4$ (strong opportunist)'}
Fcrit_avg = np.mean(list(Fcrit_kappa.values()))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5.3))
handles = []
for kappa in kappas:
    rows = grad_results[kappa]
    Fs = np.array([r[0] for r in rows]); JH = np.array([r[1] for r in rows]); NMv = np.array([r[2] for r in rows])
    hl, = axL.plot(Fs, JH, marker=marks[kappa], ls=lstyles[kappa], color=cols[kappa], lw=1.8, ms=4.5)
    axR.plot(Fs, NMv, marker=marks[kappa], ls=lstyles[kappa], color=cols[kappa], lw=1.8, ms=4.5)
    handles.append(hl)
axL.axvline(Fcrit_avg, color='0.3', ls='--', lw=1.1)
axL.text(Fcrit_avg + 0.05, 2, f'$F_{{crit}}^R\\approx{Fcrit_avg:.2f}$\n(same for all three)',
         fontsize=7.5, color='0.3', rotation=90, va='bottom', ha='center')
axL.invert_xaxis()
axL.set_xlabel('Equilibrium habitat integrity $F^*$ (degradation $\\rightarrow$)')
axL.set_ylabel('Equilibrium incidence $J_H^*$ (cases/year)')
axL.set_title('(a) Sensitivity of the spillover gradient to $\\kappa$')
axR.invert_xaxis()
axR.set_xlabel('Equilibrium habitat integrity $F^*$ (degradation $\\rightarrow$)')
axR.set_ylabel('Reservoir abundance $N_M$')
axR.set_title('(b) Reservoir abundance response to $\\kappa$')
axR.text(0.60, 205, 'with $\\kappa=0$, $N_M$ does not\nrespond to habitat', fontsize=7.5, color=cols[0.0], ha='left')
fig.legend(handles, [labels[k] for k in kappas], loc='lower center', ncol=3,
           fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(os.path.join(OUT, 'fig6_sensibilidad_kappa.pdf')); plt.savefig(os.path.join(OUT, 'fig6_sensibilidad_kappa.png'), dpi=200); plt.close()
print("  Fig 6 done")
print("\nAll figures written to figures/")
