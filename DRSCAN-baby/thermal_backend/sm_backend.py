"""Selected SM EOS and width routines extracted from PQSCAN-lite 0.35.5b4 _static_impl.py."""

from __future__ import annotations

import numpy as np

import math

from functools import lru_cache

from typing import Dict, Iterable, Optional, Tuple

from scipy.special import kv as besselk

MPL_GEV = 1.220890e19

_SS_RHO_A = np.array([
    1.0, 1.117240, 3.12672e-1, -4.68049e-2, -2.65004e-2, -1.19760e-3,
    1.82812e-4, 1.36436e-4, 8.55051e-5, 1.22840e-5, 3.82259e-7,
    -6.87035e-9,
], dtype=float)

_SS_RHO_B = np.array([
    1.43382e-2, 1.37559e-2, 2.92108e-3, -5.38533e-4, -1.62496e-4,
    -2.87906e-5, -3.84278e-6, 2.78776e-6, 7.40342e-7, 1.17210e-7,
    3.72499e-9, -6.74107e-11,
], dtype=float)

_SS_RATIO_A = np.array([
    1.0, 6.07869e-1, -1.54485e-1, -2.24034e-1, -2.82147e-2,
    2.90620e-2, 6.86778e-3, -1.05e-3, -1.69104e-4, 1.06301e-5,
    1.69528e-6, -9.33311e-8,
], dtype=float)

_SS_RATIO_B = np.array([
    7.07388e1, 9.18011e1, 3.31892e1, -1.39779, -1.52558,
    -1.97857e-2, -1.60146e-1, 8.22615e-5, 2.02651e-2,
    -1.82134e-5, 7.83943e-5, 7.13518e-5,
], dtype=float)

def _poly_ascending(coeffs: np.ndarray, x):
    """Evaluate sum_i coeffs[i] x**i using Horner's rule."""
    result = np.zeros_like(np.asarray(x, dtype=float), dtype=float)
    for c in coeffs[::-1]:
        result = result * x + c
    return result

def _ss_fr(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-1.04855 * x) * (1.0 + 1.03757*x + 0.508630*x*x + 0.0893988*x**3)

def _ss_br(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-1.03149 * x) * (1.0 + 1.03317*x + 0.398264*x*x + 0.0648056*x**3)

def _ss_fs(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-1.04190 * x) * (1.0 + 1.03400*x + 0.456426*x*x + 0.0595248*x**3)

def _ss_bs(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-1.03365 * x) * (1.0 + 1.03397*x + 0.342548*x*x + 0.0506182*x**3)

def _ss_Sfit(x):
    x = np.asarray(x, dtype=float)
    return 1.0 + 1.75 * np.exp(-1.0419*x) * (
        1.0 + 1.034*x + 0.456426*x*x + 0.0595249*x**3
    )

def gstar_sm(T):
    """Return (g_*rho, g_*s) for the Standard Model at temperature T [GeV].

    This is a vectorized Python transcription of the public fitting functions
    accompanying Saikawa & Shirai, JCAP 05 (2018) 035.  The fit is used in the
    same piecewise form as the authors: the low-temperature expression below
    0.12 GeV and the high-temperature rational fit above it.
    """
    Tarr = np.asarray(T, dtype=float)
    if np.any(~np.isfinite(Tarr)) or np.any(Tarr <= 0.0):
        raise ValueError("Temperature must be finite and positive")

    flat = Tarr.reshape(-1)
    grho = np.empty_like(flat)
    gs = np.empty_like(flat)
    low = flat < 0.12

    if np.any(low):
        tl = flat[low]
        me, mmu, mpi0, mpip = 511.0e-6, 0.1056, 0.135, 0.140
        m1, m2, m3, m4 = 0.5, 0.77, 1.2, 2.0
        grho[low] = (
            2.030
            + 1.353 * _ss_Sfit(me/tl)**(4.0/3.0)
            + 3.495 * _ss_fr(me/tl)
            + 3.446 * _ss_fr(mmu/tl)
            + 1.05 * _ss_br(mpi0/tl)
            + 2.08 * _ss_br(mpip/tl)
            + 4.165 * _ss_br(m1/tl)
            + 30.55 * _ss_br(m2/tl)
            + 89.4 * _ss_br(m3/tl)
            + 8209.0 * _ss_br(m4/tl)
        )
        gs[low] = (
            2.008
            + 1.923 * _ss_Sfit(me/tl)
            + 3.442 * _ss_fs(me/tl)
            + 3.468 * _ss_fs(mmu/tl)
            + 1.034 * _ss_bs(mpi0/tl)
            + 2.068 * _ss_bs(mpip/tl)
            + 4.160 * _ss_bs(m1/tl)
            + 30.55 * _ss_bs(m2/tl)
            + 90.0 * _ss_bs(m3/tl)
            + 6209.0 * _ss_br(m4/tl)
        )

    if np.any(~low):
        th = flat[~low]
        logt = np.log(th)
        gr = _poly_ascending(_SS_RHO_A, logt) / _poly_ascending(_SS_RHO_B, logt)
        ratio = 1.0 + _poly_ascending(_SS_RATIO_A, logt) / _poly_ascending(_SS_RATIO_B, logt)
        grho[~low] = gr
        gs[~low] = gr / ratio

    grho = grho.reshape(Tarr.shape)
    gs = gs.reshape(Tarr.shape)
    if Tarr.ndim == 0:
        return float(grho), float(gs)
    return grho, gs

_BOSON_X_MIN = 1.0e-4

_BOSON_X_MAX = 60.0

_BOSON_X_GRID = np.logspace(np.log10(_BOSON_X_MIN), np.log10(_BOSON_X_MAX), 2400)

_BOSON_GRHO_GRID = None

_BOSON_GS_GRID = None

def _build_boson_kernel_table():
    global _BOSON_GRHO_GRID, _BOSON_GS_GRID
    if _BOSON_GRHO_GRID is not None:
        return

    x = _BOSON_X_GRID
    srho = np.zeros_like(x)
    ss = np.zeros_like(x)
    # The BE expansion converges rapidly except at x << 1, where we simply use
    # the exact relativistic limit below _BOSON_X_MIN.  n=400 gives sub-permil
    # accuracy at the lower edge of the numerical grid.
    for n in range(1, 401):
        z = n*x
        k1 = besselk(1, z)
        k2 = besselk(2, z)
        invn2 = 1.0/(n*n)
        srho += 3.0*k2*invn2 + x*k1/n
        ss += 4.0*k2*invn2 + x*k1/n

    _BOSON_GRHO_GRID = (15.0/np.pi**4) * x*x * srho
    _BOSON_GS_GRID = (45.0/(4.0*np.pi**4)) * x*x * ss

def boson_gstar_per_dof(m_over_T):
    """Return (g_*rho, g_*s) for one equilibrium real bosonic degree of freedom."""
    xarr = np.asarray(m_over_T, dtype=float)
    if np.any(~np.isfinite(xarr)) or np.any(xarr < 0.0):
        raise ValueError("m/T must be finite and non-negative")
    _build_boson_kernel_table()

    flat = xarr.reshape(-1)
    grho = np.empty_like(flat)
    gs = np.empty_like(flat)
    relativistic = flat <= _BOSON_X_MIN
    decoupled = flat >= _BOSON_X_MAX
    middle = ~(relativistic | decoupled)
    grho[relativistic] = 1.0
    gs[relativistic] = 1.0
    grho[decoupled] = 0.0
    gs[decoupled] = 0.0
    if np.any(middle):
        lx = np.log(flat[middle])
        lgrid = np.log(_BOSON_X_GRID)
        grho[middle] = np.interp(lx, lgrid, _BOSON_GRHO_GRID)
        gs[middle] = np.interp(lx, lgrid, _BOSON_GS_GRID)

    grho = grho.reshape(xarr.shape)
    gs = gs.reshape(xarr.shape)
    if xarr.ndim == 0:
        return float(grho), float(gs)
    return grho, gs

def extra_boson_gstar(T, extra_bosons=()):
    """Return the equilibrium BSM bosonic contribution to (g_*rho, g_*s).

    ``extra_bosons`` is an iterable of ``(name, mass_GeV, dof)``.  The mass can
    be the zero-temperature mass at this stage; the later thermal module can
    call this function with a temperature-dependent quasiparticle mass.
    """
    Tarr = np.asarray(T, dtype=float)
    if np.any(Tarr <= 0.0):
        raise ValueError("Temperature must be positive")
    grho = np.zeros_like(Tarr, dtype=float)
    gs = np.zeros_like(Tarr, dtype=float)
    for name, mass, dof in extra_bosons:
        mass = float(mass)
        dof = float(dof)
        if not np.isfinite(mass) or mass < 0.0 or dof < 0.0:
            raise ValueError(f"Invalid extra boson specification for {name!r}")
        brho, bs = boson_gstar_per_dof(mass/Tarr)
        grho += dof*brho
        gs += dof*bs
    if Tarr.ndim == 0:
        return float(grho), float(gs)
    return grho, gs

def gstar_bath(T, extra_bosons=()):
    """Return bath (g_*rho, g_*s) = SM + specified equilibrium BSM bosons."""
    sm_rho, sm_s = gstar_sm(T)
    ex_rho, ex_s = extra_boson_gstar(T, extra_bosons)
    return np.asarray(sm_rho) + np.asarray(ex_rho), np.asarray(sm_s) + np.asarray(ex_s)

def hubble_radiation(T, gstar_rho=None, extra_bosons=()):
    """Radiation-dominated Hubble rate in GeV for bath temperature T [GeV]."""
    Tarr = np.asarray(T, dtype=float)
    if gstar_rho is None:
        gstar_rho, _ = gstar_bath(Tarr, extra_bosons)
    H = np.sqrt(4.0*np.pi**3*np.asarray(gstar_rho)/45.0) * Tarr*Tarr / MPL_GEV
    return float(H) if Tarr.ndim == 0 else H

GF = 1.1663787e-5

MT = 172.76

MB = 4.18

MC = 1.27

MS = 0.093

MU = 0.00216

MD = 0.00467

MTAU = 1.77686

MMU = 0.1056583755

ME = 0.00051099895

MT_MSBAR = 162.5

ALPHA_S_MZ = 0.1179

ALPHA_EM = 1.0 / 127.95

MW = 80.379

MZ = 91.1876

def gamma_scalar_VV(m: float, mV: float, deltaV: float, kappa: float) -> float:
    if m <= 2.0 * mV:
        return 0.0
    x = mV**2 / m**2
    return float(
        deltaV * GF * m**3 / (16.0 * np.pi * np.sqrt(2.0))
        * kappa**2 * np.sqrt(1.0 - 4.0 * x)
        * (1.0 - 4.0 * x + 12.0 * x**2)
    )

def beta_factor(m: float, mf: float) -> float:
    if m <= 2.0 * mf:
        return 0.0
    return float(np.sqrt(1.0 - 4.0 * mf**2 / m**2))

def gamma_scalar_ff(m: float, mf: float, Nc: float, kappa: float) -> float:
    b = beta_factor(m, mf)
    if b <= 0.0:
        return 0.0
    return float(Nc * GF * m * mf**2 / (4.0 * np.pi * np.sqrt(2.0)) * kappa**2 * b**3)

def _evolve_alpha_s(alpha0: float, mu0: float, mu1: float, nf: int) -> float:
    """One-loop QCD evolution over an interval with fixed active flavor count."""
    beta0 = 11.0 - 2.0 * nf / 3.0
    denominator = 1.0 + alpha0 * beta0 * np.log(mu1 / mu0) / (2.0 * np.pi)
    return float(alpha0 / denominator)

def alpha_s_qcd(scale: float) -> float:
    """One-loop alpha_s with continuous matching at b, c, and t thresholds."""
    mu = max(float(scale), 1.0)
    if mu >= MT_MSBAR:
        alpha_mt = _evolve_alpha_s(ALPHA_S_MZ, MZ, MT_MSBAR, 5)
        return _evolve_alpha_s(alpha_mt, MT_MSBAR, mu, 6)
    if mu >= MB:
        return _evolve_alpha_s(ALPHA_S_MZ, MZ, mu, 5)
    alpha_mb = _evolve_alpha_s(ALPHA_S_MZ, MZ, MB, 5)
    if mu >= MC:
        return _evolve_alpha_s(alpha_mb, MB, mu, 4)
    alpha_mc = _evolve_alpha_s(alpha_mb, MB, MC, 4)
    return _evolve_alpha_s(alpha_mc, MC, mu, 3)

def _active_flavors(scale: float) -> int:
    if scale >= MT_MSBAR:
        return 6
    if scale >= MB:
        return 5
    if scale >= MC:
        return 4
    return 3

QUARK_MSBAR_INPUT = {
    "u": (MU, 2.0),
    "d": (MD, 2.0),
    "s": (MS, 2.0),
    "c": (MC, MC),
    "b": (MB, MB),
    "t": (MT_MSBAR, MT_MSBAR),
}

QUARK_KINEMATIC_MASS = {
    "u": MU,
    "d": MD,
    "s": MS,
    "c": 1.67,
    "b": 4.78,
    "t": MT,
}

def running_quark_mass(flavor: str, scale: float) -> float:
    """Leading-log MSbar quark mass at ``scale`` with threshold matching."""
    mass, mu0 = QUARK_MSBAR_INPUT[flavor]
    target = max(float(scale), mu0)
    if target == mu0:
        return float(mass)

    endpoints = [x for x in (MC, MB, MT_MSBAR) if mu0 < x < target]
    endpoints.append(target)
    current = mu0
    result = float(mass)
    for endpoint in endpoints:
        midpoint = np.sqrt(current * endpoint) * (1.0 + 1.0e-12)
        nf = _active_flavors(midpoint)
        exponent = 12.0 / (33.0 - 2.0 * nf)
        result *= (alpha_s_qcd(endpoint) / alpha_s_qcd(current)) ** exponent
        current = endpoint
    return float(result)

def qcd_fermion_factor(scale: float) -> float:
    """Inclusive NLO QCD factor for a neutral scalar/pseudoscalar to quarks."""
    return float(1.0 + 5.667 * alpha_s_qcd(scale) / np.pi)

def gamma_scalar_quark(m: float, flavor: str, kappa: float) -> float:
    mq_kin = QUARK_KINEMATIC_MASS[flavor]
    b = beta_factor(m, mq_kin)
    if b <= 0.0:
        return 0.0
    mq_run = running_quark_mass(flavor, m)
    return float(
        3.0 * GF * m * mq_run**2 / (4.0 * np.pi * np.sqrt(2.0))
        * kappa**2 * b**3 * qcd_fermion_factor(m)
    )

def _loop_f(tau: float) -> complex:
    tau = float(tau)
    if tau >= 1.0:
        return complex(np.arcsin(1.0 / np.sqrt(tau)) ** 2)
    root = np.sqrt(max(1.0 - tau, 0.0))
    logterm = np.log((1.0 + root) / max(1.0 - root, 1.0e-300))
    return -0.25 * complex(logterm, -np.pi) ** 2

def _loop_g(tau: float) -> complex:
    tau = float(tau)
    if tau >= 1.0:
        return complex(np.sqrt(tau - 1.0) * np.arcsin(1.0 / np.sqrt(tau)))
    root = np.sqrt(max(1.0 - tau, 0.0))
    logterm = np.log((1.0 + root) / max(1.0 - root, 1.0e-300))
    return 0.5 * root * complex(logterm, -np.pi)

def _A_half_scalar(tau: float) -> complex:
    return 2.0 * tau * (1.0 + (1.0 - tau) * _loop_f(tau))

def _A_one_scalar(tau: float) -> complex:
    return -(2.0 + 3.0 * tau + 3.0 * tau * (2.0 - tau) * _loop_f(tau))

def _I1(tau: float, lam: float) -> complex:
    denominator = tau - lam
    if abs(denominator) < 1.0e-12 * max(abs(tau), abs(lam), 1.0):
        denominator = np.copysign(1.0e-12 * max(abs(tau), 1.0), denominator or 1.0)
    return (
        tau * lam / (2.0 * denominator)
        + tau**2 * lam**2 * (_loop_f(tau) - _loop_f(lam)) / (2.0 * denominator**2)
        + tau**2 * lam * (_loop_g(tau) - _loop_g(lam)) / denominator**2
    )

def _I2(tau: float, lam: float) -> complex:
    denominator = tau - lam
    if abs(denominator) < 1.0e-12 * max(abs(tau), abs(lam), 1.0):
        denominator = np.copysign(1.0e-12 * max(abs(tau), 1.0), denominator or 1.0)
    return -tau * lam * (_loop_f(tau) - _loop_f(lam)) / (2.0 * denominator)

def cp_even_zgamma_amplitude(m: float, kV: float, ku: float, kd: float) -> complex:
    """One-loop CP-even Z-gamma amplitude in standard Djouadi conventions."""
    if m <= MZ:
        return 0.0j
    sw2 = 1.0 - MW**2 / MZ**2
    cw = MW / MZ
    tw2 = sw2 / cw**2

    def fermion(mf: float, nc: float, charge: float, isospin: float, kappa: float) -> complex:
        tau = 4.0 * mf**2 / m**2
        lam = 4.0 * mf**2 / MZ**2
        prefactor = 2.0 * nc * charge * (isospin - 2.0 * charge * sw2) / cw
        return kappa * prefactor * (_I1(tau, lam) - _I2(tau, lam))

    amp_f = (
        fermion(MT, 3.0, 2.0 / 3.0, 0.5, ku)
        + fermion(QUARK_KINEMATIC_MASS["b"], 3.0, -1.0 / 3.0, -0.5, kd)
        + fermion(QUARK_KINEMATIC_MASS["c"], 3.0, 2.0 / 3.0, 0.5, ku)
        + fermion(MTAU, 1.0, -1.0, -0.5, kd)
    )
    tau_w = 4.0 * MW**2 / m**2
    lam_w = 4.0 * MW**2 / MZ**2
    amp_w = kV * cw * (
        4.0 * (3.0 - tw2) * _I2(tau_w, lam_w)
        + ((1.0 + 2.0 / tau_w) * tw2 - (5.0 + 2.0 / tau_w))
        * _I1(tau_w, lam_w)
    )
    return amp_f + amp_w

def gamma_scalar_gg(m: float, ku: float, kd: float) -> float:
    alpha_s = alpha_s_qcd(m)
    amplitude = (
        ku * _A_half_scalar(4.0 * MT**2 / m**2)
        + kd * _A_half_scalar(4.0 * QUARK_KINEMATIC_MASS["b"]**2 / m**2)
        + ku * _A_half_scalar(4.0 * QUARK_KINEMATIC_MASS["c"]**2 / m**2)
    )
    nf = _active_flavors(m)
    k_qcd = 1.0 + (95.0 / 4.0 - 7.0 * nf / 6.0) * alpha_s / np.pi
    return float(GF * alpha_s**2 * m**3 / (64.0 * np.sqrt(2.0) * np.pi**3) * abs(amplitude)**2 * k_qcd)

def gamma_scalar_gamgam(m: float, kV: float, ku: float, kd: float) -> float:
    amplitude = kV * _A_one_scalar(4.0 * MW**2 / m**2)
    amplitude += 3.0 * (2.0 / 3.0)**2 * ku * _A_half_scalar(4.0 * MT**2 / m**2)
    amplitude += 3.0 * (-1.0 / 3.0)**2 * kd * _A_half_scalar(4.0 * QUARK_KINEMATIC_MASS["b"]**2 / m**2)
    amplitude += 3.0 * (2.0 / 3.0)**2 * ku * _A_half_scalar(4.0 * QUARK_KINEMATIC_MASS["c"]**2 / m**2)
    amplitude += kd * _A_half_scalar(4.0 * MTAU**2 / m**2)
    return float(GF * ALPHA_EM**2 * m**3 / (128.0 * np.sqrt(2.0) * np.pi**3) * abs(amplitude)**2)

def gamma_scalar_zgam(m: float, kV: float, ku: float, kd: float) -> float:
    if m <= MZ:
        return 0.0
    amplitude = cp_even_zgamma_amplitude(m, kV, ku, kd)
    phase = (1.0 - MZ**2 / m**2) ** 3
    return float(GF**2 * MW**2 * ALPHA_EM * m**3 / (64.0 * np.pi**4) * phase * abs(amplitude)**2)

def gamma_scalar_VV_offshell(m: float, mV: float, deltaV: float, kappa: float) -> float:
    """Inclusive H -> VV* width for mV < m < 2mV.

    For masses in the HiggsTools table this fallback is not used; HiggsTools
    supplies its tabulated off-shell WW/ZZ widths.  The expression here covers
    the single-off-shell interval needed by the analytic fallback.
    """
    if not (mV < m < 2.0 * mV):
        return 0.0
    x = mV**2 / m**2
    root = np.sqrt(max(4.0 * x - 1.0, 0.0))
    argument = np.clip((3.0 * x - 1.0) / (2.0 * x**1.5), -1.0, 1.0)
    R = (
        3.0 * (1.0 - 8.0 * x + 20.0 * x**2) / root * np.arccos(argument)
        - (1.0 - x) * (2.0 - 13.0 * x + 47.0 * x**2) / (2.0 * x)
        - 1.5 * (1.0 - 6.0 * x + 4.0 * x**2) * np.log(x)
    )
    return float(max(3.0 * GF**2 * mV**4 * m * deltaV * kappa**2 * R / (16.0 * np.pi**3), 0.0))

def gamma_scalar_VV_complete(m: float, mV: float, delta_on: float, kappa: float, *, is_Z: bool) -> float:
    on_shell = gamma_scalar_VV(m, mV, delta_on, kappa)
    if on_shell > 0.0:
        return on_shell
    sw2 = 1.0 - MW**2 / MZ**2
    delta_off = 1.0 if not is_Z else (7.0 / 12.0 - 10.0 * sw2 / 9.0 + 40.0 * sw2**2 / 27.0)
    return gamma_scalar_VV_offshell(m, mV, delta_off, kappa)

SM_NEUTRAL_DECAYS = (
    "uu", "dd", "cc", "ss", "tt", "bb", "ee", "mumu", "tautau",
    "WW", "ZZ", "Zgam", "gamgam", "gg",
)

def analytic_cp_even_sm_widths(m: float, kV: float, ku: float, kd: float) -> Dict[str, float]:
    """Complete analytic CP-even SM-channel fallback outside the HT tables."""
    widths = {
        "uu": gamma_scalar_quark(m, "u", ku),
        "dd": gamma_scalar_quark(m, "d", kd),
        "cc": gamma_scalar_quark(m, "c", ku),
        "ss": gamma_scalar_quark(m, "s", kd),
        "tt": gamma_scalar_quark(m, "t", ku),
        "bb": gamma_scalar_quark(m, "b", kd),
        "ee": gamma_scalar_ff(m, ME, 1.0, kd),
        "mumu": gamma_scalar_ff(m, MMU, 1.0, kd),
        "tautau": gamma_scalar_ff(m, MTAU, 1.0, kd),
        "WW": gamma_scalar_VV_complete(m, MW, 2.0, kV, is_Z=False),
        "ZZ": gamma_scalar_VV_complete(m, MZ, 1.0, kV, is_Z=True),
        "Zgam": gamma_scalar_zgam(m, kV, ku, kd),
        "gamgam": gamma_scalar_gamgam(m, kV, ku, kd),
        "gg": gamma_scalar_gg(m, ku, kd),
    }
    return {name: float(max(widths[name], 0.0)) for name in SM_NEUTRAL_DECAYS}
