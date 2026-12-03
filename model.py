#!/usr/bin/env python3
"""
model.py -- Single source of truth for the Andes orthohantavirus (ANDV) spillover
model of the Maule region, Chile.

Eight-dimensional, seasonally forced eco-epidemiological ODE system coupling:
habitat integrity F, a susceptible-acute-chronic rodent reservoir (Ms, Mi, Mc),
a normalized environmental viral contamination W, a state-variable spillover
intensity beta, and a one-way human exposure block (Hs, Hi).

Both figures.py and verify_analysis.py import from this module so that the
equations and parameters never drift between figure generation and verification.

Case-fatality split uses p_d = 0.30 (gamma_H = 0.140, delta_H = 0.060); p_d only
feeds the derived outputs H_r, H_d and does not affect any figure.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ----------------------------------------------------------------------
# Baseline parameters (calibrated Maule scenario)
# ----------------------------------------------------------------------
P = dict(
    rF=5e-4, qF=1.16e-4, alpha=0.3,       # habitat: regeneration, degradation, restoration
    b0=1.36e-2, dM=1.39e-3,               # reservoir recruitment, baseline mortality
    betaM=0.017016, omega_c=0.20, tau=1/30,# transmission (calibrated to 6.5% seroprevalence), chronic weight, acute->chronic
    rhoW=1.37e-3, deltaW=0.082,           # environmental contamination, removal
    beta_max=0.02, h=0.05, q=0.05, gmin=0.0075, n=1,   # spillover intensity law
    gammaH=0.140, deltaH=0.060,           # human recovery / disease mortality (p_d = 0.30)
    HE=895,
    xi0=0.4983, A=0.2271, phi=-1.8633,    # seasonal climatic forcing (NASA POWER 2000-2023, extended regression on rootzone soil moisture)
    K0=11100.0, kappa=1.5,                # carrying capacity scale and habitat sensitivity
    muE=1.0/(8*365.25), LamE=0.06217,     # exposed-cohort turnover (~8 yr) and recruitment
)

OMEGA = 365.25  # forcing period (days)


# ----------------------------------------------------------------------
# Functional forms
# ----------------------------------------------------------------------
def xi_c(t, p):
    """Seasonal climatic-ecological forcing xi_c(t), bounded in (0,1)."""
    return p['xi0'] + p['A'] * np.sin(2 * np.pi * t / OMEGA + p['phi'])


def gF(F, p, n=None):
    """Degradation-driven exposure pressure g[F] = q (1-F)^n + g_min."""
    nn = p['n'] if n is None else n
    return p['q'] * (1 - F) ** nn + p['gmin']


def KF(F, p):
    """Habitat-dependent carrying capacity K(F) = K0 [1 + kappa (1-F)]."""
    return p['K0'] * (1.0 + p['kappa'] * (1.0 - F))


def rhs(t, y, p):
    """Right-hand side of the eight-dimensional model, Eq. (full)."""
    F, Ms, Mi, Mc, W, beta, HE, Hi = y
    NM = max(Ms + Mi + Mc, 1e-9)
    comp = NM / KF(F, p)                       # density-regulation loss N_M/K(F)
    lamM = p['betaM'] * (Mi + p['omega_c'] * Mc) / (NM * F)   # force of infection
    dF = p['rF'] * F * (1 - F) + p['alpha'] * p['qF'] * (1 - F) - p['qF'] * F
    dMs = p['b0'] * xi_c(t, p) * NM - lamM * Ms - (p['dM'] + comp) * Ms
    dMi = lamM * Ms - p['tau'] * Mi - (p['dM'] + comp) * Mi
    dMc = p['tau'] * Mi - (p['dM'] + comp) * Mc
    dW = p['rhoW'] * Mi * (1 - W) - p['deltaW'] * W
    dbeta = gF(F, p) * W * (p['beta_max'] - beta) - p['h'] * beta
    dHE = p['LamE'] - beta * HE - p['muE'] * HE
    dHi = beta * HE - (p['gammaH'] + p['deltaH']) * Hi
    return [dF, dMs, dMi, dMc, dW, dbeta, dHE, dHi]


# ----------------------------------------------------------------------
# Habitat equilibrium and reservoir reproduction number
# ----------------------------------------------------------------------
def Fstar(qF, alpha, rF):
    """Interior habitat equilibrium F* (positive root of the habitat law)."""
    d = (rF - (1 + alpha) * qF) ** 2 + 4 * alpha * rF * qF
    return (rF - (1 + alpha) * qF + np.sqrt(d)) / (2 * rF)


def Fstar_init(p):
    return Fstar(p['qF'], p['alpha'], p['rF'])


def ReR_of_F(F, p):
    """Averaged reservoir reproduction number R_{e,R}(F) at the disease-free state."""
    xim = p['xi0']
    Nstar = KF(F, p) * (p['b0'] * xim - p['dM'])
    if Nstar <= 0:
        return 0.0
    comp = Nstar / KF(F, p)
    aR = p['tau'] + p['dM'] + comp
    bR = p['dM'] + comp
    return (p['betaM'] / F) * (1.0 / aR + p['omega_c'] * p['tau'] / (aR * bR))


def Fcrit(p):
    """Habitat persistence threshold F_crit^R, where R_{e,R}(F)=1."""
    return brentq(lambda F: ReR_of_F(F, p) - 1.0, 0.01, 0.999)


# ----------------------------------------------------------------------
# Integration helper
# ----------------------------------------------------------------------
def simulate(p, years=14, F0=None, n_eval=5000):
    """Integrate the model from a standard initial condition."""
    if F0 is None:
        F0 = Fstar_init(p)
    T = int(years * OMEGA)
    tt = np.linspace(0, T, n_eval)
    W0 = (p['rhoW'] * 10) / (p['deltaW'] + p['rhoW'] * 10)
    y0 = [F0, 500, 10, 5, W0, 0.005, p['LamE'] / p['muE'], 0]
    return solve_ivp(lambda t, y: rhs(t, y, p), [0, T], y0, t_eval=tt,
                     method='LSODA', rtol=1e-9, atol=1e-11)
