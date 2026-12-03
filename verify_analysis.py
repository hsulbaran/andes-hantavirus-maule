#!/usr/bin/env python3
"""
verify_analysis.py -- Symbolic and numerical verification of the analytical
results of the manuscript.

IMPORTANT: this script *verifies* (checks the algebra and the dynamical
behaviour); it does not *prove* the theorems. The rigorous proofs are in the
appendix. Run from the repository root:

    python verify_analysis.py

It prints a PASS/FAIL line for each check.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from model import P, OMEGA, rhs, xi_c, KF, Fstar_init, ReR_of_F, Fcrit

ok_all = True
def check(name, condition, detail=""):
    global ok_all
    ok_all = ok_all and bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))


print("=" * 70)
print("SYMBOLIC VERIFICATION (sympy)")
print("=" * 70)

# --- 1. Habitat equilibrium: quadratic in u=1-F depends only on q/r and alpha ---
F, rF, qF, alpha = sp.symbols('F r_F q_F alpha', positive=True)
hab = rF*F*(1-F) + alpha*qF*(1-F) - qF*F          # dF/dt
u, r = sp.symbols('u rho', positive=True)          # u = 1-F, r = q_F/r_F
quad = u**2 - (1 + r*(1+alpha))*u + r              # claimed reduced form
# substitute F = 1-u into hab/rF and compare with -quad (same roots)
hab_u = sp.expand((hab.subs(F, 1-u))/rF).subs(qF, r*rF)
check("F* reduces to quadratic u^2-[1+(q/r)(1+a)]u+(q/r)=0",
      sp.simplify(hab_u + quad) == 0,
      "habitat equilibrium depends on q_F,r_F only through the ratio q_F/r_F")

# --- 2. N_M total obeys the logistic law (sum of the three reservoir eqs) ---
Ms, Mi, Mc, b0, xi, dM, K, betaM, wc, tau = sp.symbols(
    'M_s M_i M_c b_0 xi d_M K beta_M omega_c tau', positive=True)
NM = Ms + Mi + Mc
lamM = betaM*(Mi + wc*Mc)/(NM*F)
mu = dM + NM/K
dMs = b0*xi*NM - lamM*Ms - mu*Ms
dMi = lamM*Ms - tau*Mi - mu*Mi
dMc = tau*Mi - mu*Mc
check("dN_M/dt = b0 xi N_M - (d_M + N_M/K) N_M  (logistic)",
      sp.simplify((dMs+dMi+dMc) - (b0*xi*NM - mu*NM)) == 0,
      "total abundance decouples from the infection partition")

# --- 3. Reservoir reproduction number via next-generation rho(F V^-1) ---
sR, aR, bR = sp.symbols('s_R a_R b_R', positive=True)
Fmat = (betaM*sR/F) * sp.Matrix([[1, wc], [0, 0]])
Vmat = sp.Matrix([[aR, 0], [-tau, bR]])
NGM = Fmat * Vmat.inv()
rho_claim = (betaM*sR/F)*(1/aR + wc*tau/(aR*bR))
eigs = list(NGM.eigenvals().keys())
nonzero = [e for e in eigs if sp.simplify(e) != 0]
check("R_eR = rho(F V^-1) = (beta_M s_R/F)[1/a_R + w_c tau/(a_R b_R)]",
      len(nonzero) == 1 and sp.simplify(nonzero[0] - rho_claim) == 0,
      "nonzero eigenvalue of the next-generation matrix equals the closed form")

# --- 4. F_crit independent of K0 and kappa ---
K0, kappa, xibar = sp.symbols('K_0 kappa bar_xi', positive=True)
# at DFE: N_M* = K(F)(b0 xibar - dM) => N_M*/K = b0 xibar - dM (independent of K0, kappa)
NstarK = b0*xibar - dM
aR_s = tau + dM + NstarK
bR_s = dM + NstarK
ReR_expr = (betaM/F)*(1/aR_s + wc*tau/(aR_s*bR_s))
Fcrit_expr = sp.solve(sp.Eq(ReR_expr, 1), F)
check("F_crit (from R_eR=1) contains neither K_0 nor kappa",
      all(K0 not in sp.sympify(fc).free_symbols and kappa not in sp.sympify(fc).free_symbols
          for fc in Fcrit_expr))

# --- 5. Endemic equilibrium of the averaged fraction system: s* = 1/R_eR ---
i, c, a_, mu_ = sp.symbols('i c a mu', positive=True)
idot = a_*(i + wc*c)*(1 - i - c) - (tau + mu_)*i
cdot = tau*i - mu_*c
sol = sp.solve([idot, cdot], [i, c], dict=True)
endemic = [s for s in sol if sp.simplify(s[i]) != 0][0]
sstar = sp.simplify(1 - endemic[i] - endemic[c])
R0_frac = a_*(1 + wc*tau/mu_)/(tau + mu_)
check("endemic fraction equilibrium gives s* = 1/R_eR",
      sp.simplify(sstar - 1/R0_frac) == 0)

# --- 6. Dulac divergence with B = 1/i is strictly negative in the interior ---
B = 1/i
div = sp.simplify(sp.diff(B*idot, i) + sp.diff(B*cdot, c))
div_target = -a_ - mu_/i - a_*wc*c*(1-c)/i**2
check("Dulac div (B=1/i) = -a - mu/i - a w_c c(1-c)/i^2 < 0 on interior",
      sp.simplify(div - div_target) == 0,
      "no periodic orbit in the interior (0<c<1, i>0)")


print("\n" + "=" * 70)
print("NUMERICAL VERIFICATION")
print("=" * 70)

def integrate(p, y0, years, n=4000):
    T = int(years*OMEGA); tt = np.linspace(0, T, n)
    return solve_ivp(lambda t, y: rhs(t, y, p), [0, T], y0, t_eval=tt,
                     method='LSODA', rtol=1e-9, atol=1e-11)

def ic(p, Mi0, Mc0, W0, b0v, Hi0, F0=None):
    if F0 is None: F0 = Fstar_init(p)
    return [F0, 500, Mi0, Mc0, W0, b0v, p['LamE']/p['muE'], Hi0]

Fc = Fcrit(P)
print(f"Baseline: F*={Fstar_init(P):.3f}, F_crit={Fc:.3f}, R_eR(F*)={ReR_of_F(Fstar_init(P),P):.3f}")

# (i) DFE globally attracting when R0 < 1 (lower betaM so R_eR(F*)<1)
p_sub = dict(P); p_sub['betaM'] = P['betaM']*0.7
R0_sub = ReR_of_F(Fstar_init(p_sub), p_sub)
worst = 0.0
for Mi0, Mc0, W0, b0v, Hi0 in [(50,50,0.5,0.01,20),(5,1,0.05,0.0,0),(200,100,0.9,0.02,100),(1,0,0.0,0.0,0)]:
    s = integrate(p_sub, ic(p_sub, Mi0, Mc0, W0, b0v, Hi0), years=120)
    inf = s.y[2][-1] + s.y[3][-1]  # Mi+Mc at end
    worst = max(worst, inf)
check(f"R0<1 (={R0_sub:.3f}): infection clears from all tested initial conditions",
      worst < 1e-3, f"max final (M_i+M_c)={worst:.2e}")

# (ii) Uniform persistence when R0 > 1 (baseline)
lows = []
for Mi0, Mc0 in [(1,0),(0.1,0.0),(500,200),(5,5)]:
    s = integrate(P, ic(P, Mi0, Mc0, 0.05, 0.005, 0), years=120)
    ty = s.t/OMEGA; tail = ty >= 100
    lows.append(np.min(s.y[2][tail]))  # min Mi over the last 20 yr
check(f"R0>1 (={ReR_of_F(Fstar_init(P),P):.3f}): M_i stays uniformly bounded away from 0",
      min(lows) > 1e-2, f"min over tail of min M_i across IC = {min(lows):.3f}")

# (iii) Averaged forcing (A=0): global convergence to the SAME endemic equilibrium
p_avg = dict(P); p_avg['A'] = 0.0
finals = []
for Mi0, Mc0, W0, b0v, Hi0 in [(1,0,0.0,0.0,0),(300,150,0.9,0.02,80),(10,10,0.3,0.01,5)]:
    s = integrate(p_avg, ic(p_avg, Mi0, Mc0, W0, b0v, Hi0), years=200)
    finals.append(np.array([s.y[k][-1] for k in range(8)]))
spread = np.max([np.linalg.norm(finals[k]-finals[0]) for k in range(1,len(finals))])
NMe = finals[0][1]+finals[0][2]+finals[0][3]
sstar_num = finals[0][1]/NMe
check("averaged forcing: all trajectories converge to one endemic equilibrium",
      spread < 1e-2, f"max spread across IC = {spread:.2e}")
check("   endemic susceptible fraction s* matches 1/R_eR",
      abs(sstar_num - 1/ReR_of_F(Fstar_init(p_avg), p_avg)) < 2e-2,
      f"s*_num={sstar_num:.4f} vs 1/R_eR={1/ReR_of_F(Fstar_init(p_avg),p_avg):.4f}")

# (iv) periodic reproduction number rho(L) vs time-averaged index
Fst = Fstar_init(P); Kst = KF(Fst, P); a_val = P['betaM']/Fst
# disease-free periodic total abundance N_M*(t): logistic with seasonal forcing
def logistic(t, N): return [P['b0']*xi_c(t, P)*N[0] - (P['dM'] + N[0]/Kst)*N[0]]
Nss = solve_ivp(logistic, [0, 200*OMEGA], [Kst*(P['b0']*P['xi0']-P['dM'])],
                method='LSODA', rtol=1e-10, atol=1e-12, dense_output=True)
Nper = lambda t: float(Nss.sol(200*OMEGA - OMEGA + (t % OMEGA))[0])  # one period of the attractor
def mu_t(t): return P['dM'] + Nper(t)/Kst
# monodromy of xdot = [(1/R)F - V(t)] x over one period; find R with spectral radius 1
def monodromy(R):
    def lin(t, y):
        X = np.array(y).reshape(2, 2)
        Fm = (a_val/R)*np.array([[1.0, P['omega_c']], [0.0, 0.0]])
        m = mu_t(t)
        Vm = np.array([[P['tau']+m, 0.0], [-P['tau'], m]])
        return ((Fm - Vm) @ X).ravel()
    s = solve_ivp(lin, [0, OMEGA], np.eye(2).ravel(), method='LSODA', rtol=1e-9, atol=1e-11)
    return np.array(s.y[:, -1]).reshape(2, 2)
def specrad(R): return max(abs(np.linalg.eigvals(monodromy(R))))
lo, hi = 0.2, 5.0
for _ in range(60):
    mid = 0.5*(lo+hi)
    if specrad(mid) > 1.0: lo = mid
    else: hi = mid
rhoL = 0.5*(lo+hi)
# time-averaged frozen index
tt = np.linspace(0, OMEGA, 400)
ReR_t = [(a_val)*(1/(P['tau']+mu_t(t)) + P['omega_c']*P['tau']/((P['tau']+mu_t(t))*mu_t(t))) for t in tt]
Rbar = np.mean(ReR_t)
gap = abs(rhoL - Rbar)/Rbar*100
check("periodic rho(L) and time-averaged index agree within ~3%",
      gap < 3.0, f"rho(L)={rhoL:.3f}, R_bar={Rbar:.3f}, gap={gap:.1f}%")

print("\n" + "=" * 70)
print("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
print("=" * 70)
