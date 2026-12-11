"""Selectable portal backgrounds: frozen T^2, corrected T^2, or CW/CT/RG/ring.

The loop backend in radiative.py is a fixed-gauge systematic comparator.
The default preserves the historical T^2 reference for explicit comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from .model import PortalPoint, PortalCouplings

# Reference weak-scale couplings used only in the leading Higgs thermal mass.
G_WEAK = 0.653
GP_HYPERCHARGE = 0.358
Y_TOP = 0.995


@dataclass(frozen=True)
class PortalThermalConfig:
    background: str = "leading_T2"
    rg_improvement: bool = True
    daisy: bool = True
    gs: float = 1.1666
    reference_scale: float = 0.0
    scale_factor: float = 1.0
    goldstone_ir_mass: float = 1.0
    g: float = G_WEAK
    gp: float = GP_HYPERCHARGE
    yt: float = Y_TOP
    require_pq_broken: bool = True
    pq_vev_fraction_floor: float = 1.0e-8
    ew_vev_fraction_threshold: float = 1.0e-5

    def validate(self) -> None:
        if self.background not in {"leading_T2", "leading_T2_corrected", "one_loop"}:
            raise ValueError("Unknown portal thermal background")
        if not all(np.isfinite(x) and x>0 for x in (self.gs,self.scale_factor,self.goldstone_ir_mass)) or self.reference_scale<0:
            raise ValueError("Invalid loop comparator scales")
        if min(self.g, self.gp, self.yt) < 0.0:
            raise ValueError("thermal reference couplings must be nonnegative")
        if not (0.0 <= self.pq_vev_fraction_floor < 1.0):
            raise ValueError("pq_vev_fraction_floor must lie in [0,1)")
        if not (0.0 <= self.ew_vev_fraction_threshold < 1.0):
            raise ValueError("ew_vev_fraction_threshold must lie in [0,1)")


@dataclass(frozen=True)
class PortalThermalHistory:
    T: np.ndarray
    v: np.ndarray
    vS: np.ndarray
    phase: np.ndarray
    mass_h: np.ndarray
    mass_K: np.ndarray
    vectors: np.ndarray  # [node, physical(h,K), weak(h0,s0)]
    h_dof: np.ndarray
    potential: np.ndarray
    pq_restored: np.ndarray
    cH: float
    cS: float
    approximation_flags: Tuple[str, ...]

    running_couplings: np.ndarray | None = None
    renormalization_scale: np.ndarray | None = None
    background_audit: dict | None = None

    def mass_map(self, node: int) -> Dict[str, float]:
        return {
            "h": float(self.mass_h[node]),
            "K": float(self.mass_K[node]),
            "Hbath": float(self.mass_h[node]),
            "a": 0.0,
        }

    @property
    def hcal_light(self):
        return self.mass_h

    @property
    def hcal_heavy(self):
        return self.mass_K


def thermal_coefficients(c: PortalCouplings, cfg: PortalThermalConfig) -> Tuple[float, float]:
    """Leading high-T masses for O(4) Higgs and O(2) complex singlet.

    Correct O(4) x O(2) coefficients are kappa/12 in Pi_H/T^2 and
    kappa/6 in Pi_S/T^2. Only background="leading_T2" retains the
    historical factor-two portal terms for frozen-reference comparisons.
    """
    cH = ((3.0*cfg.g**2 + cfg.gp**2)/16.0 + 0.5*c.lambda_H
          + 0.25*cfg.yt**2 + c.kappa/6.0)
    cS = c.lambda_S/3.0 + c.kappa/3.0
    if cfg.background != "leading_T2":
        cH -= c.kappa/12.0
        cS -= c.kappa/6.0
    return float(cH), float(cS)


def _potential(phi, singlet, T, c, cH, cS):
    ah = -c.mu_H_sq + cH*T*T
    ass = -c.mu_S_sq + cS*T*T
    return float(
        0.5*ah*phi*phi + 0.5*ass*singlet*singlet
        + 0.25*c.lambda_H*phi**4 + 0.25*c.lambda_S*singlet**4
        + 0.25*c.kappa*phi*phi*singlet*singlet
    )


def _minimum_at_temperature(T, c, cH, cS):
    ah = c.mu_H_sq-cH*T*T
    ass = c.mu_S_sq-cS*T*T
    candidates = [(0.0, 0.0, "symmetric")]
    if ah > 0.0:
        candidates.append((np.sqrt(ah/c.lambda_H), 0.0, "ew_only"))
    if ass > 0.0:
        candidates.append((0.0, np.sqrt(ass/c.lambda_S), "pq_only"))
    A = np.array([[c.lambda_H, 0.5*c.kappa], [0.5*c.kappa, c.lambda_S]], float)
    rhs = np.array([ah, ass], float)
    determinant = float(np.linalg.det(A))
    if determinant > 1.0e-14*max(abs(A[0,0]*A[1,1]), abs(A[0,1]*A[1,0]), 1.0e-300):
        sol = np.linalg.solve(A, rhs)
        if np.all(np.isfinite(sol)) and np.all(sol > 0.0):
            candidates.append((np.sqrt(sol[0]), np.sqrt(sol[1]), "mixed"))
    evaluated = [(_potential(h,s,T,c,cH,cS), h, s, tag) for h,s,tag in candidates]
    value, h, s, tag = min(evaluated, key=lambda item: item[0])
    return float(h), float(s), str(tag), float(value)


def _hessian(phi, singlet, T, c, cH, cS):
    ah = -c.mu_H_sq+cH*T*T
    ass = -c.mu_S_sq+cS*T*T
    return np.array([
        [ah+3.0*c.lambda_H*phi*phi+0.5*c.kappa*singlet*singlet,
         c.kappa*phi*singlet],
        [c.kappa*phi*singlet,
         ass+3.0*c.lambda_S*singlet*singlet+0.5*c.kappa*phi*phi],
    ], dtype=float)


def build_thermal_history(T_descending, point: PortalPoint, config: PortalThermalConfig | None = None) -> PortalThermalHistory:
    cfg = PortalThermalConfig() if config is None else config
    cfg.validate(); point.validate(); c = point.couplings(); c.validate()
    T = np.asarray(T_descending, dtype=float)
    if T.ndim != 1 or T.size < 2 or np.any(~np.isfinite(T)) or np.any(T <= 0.0) or np.any(np.diff(T) >= 0.0):
        raise ValueError("T must be a finite positive descending grid")
    if cfg.background == "one_loop":
        from .radiative import build_radiative_history
        return build_radiative_history(T,point,cfg)
    cH, cS = thermal_coefficients(c, cfg)

    # Track physical identities from low T upward, where h/K are defined by the input point.
    order = np.arange(T.size-1, -1, -1)
    v = np.zeros_like(T); vs = np.zeros_like(T); pot = np.zeros_like(T)
    mh = np.zeros_like(T); mk = np.zeros_like(T); phase = np.empty(T.size, dtype="U32")
    vectors = np.zeros((T.size,2,2), dtype=float); hdof = np.ones_like(T)
    restored = np.zeros(T.size, dtype=bool)
    previous = np.array([[point.cos_theta, point.sin_theta],[-point.sin_theta, point.cos_theta]], float)

    for idx in order:
        temp = float(T[idx])
        phi, singlet, tag, value = _minimum_at_temperature(temp, c, cH, cS)
        H = _hessian(phi, singlet, temp, c, cH, cS)
        vals, vec_cols = np.linalg.eigh(H)
        vals = np.maximum(vals, 0.0)
        candidates = vec_cols.T  # each physical candidate in weak basis
        # Choose the permutation maximizing continuity of both states.
        score_direct = abs(float(np.dot(previous[0], candidates[0]))) + abs(float(np.dot(previous[1], candidates[1])))
        score_swap = abs(float(np.dot(previous[0], candidates[1]))) + abs(float(np.dot(previous[1], candidates[0])))
        perm = (0,1) if score_direct >= score_swap else (1,0)
        chosen = candidates[list(perm)].copy(); masses = np.sqrt(vals[list(perm)])
        for j in range(2):
            if np.dot(previous[j], chosen[j]) < 0.0:
                chosen[j] *= -1.0
        previous = chosen
        v[idx]=phi; vs[idx]=singlet; pot[idx]=value; vectors[idx]=chosen
        mh[idx]=masses[0]; mk[idx]=masses[1]
        restored[idx] = bool(singlet <= cfg.pq_vev_fraction_floor*point.vS)
        broken = phi > cfg.ew_vev_fraction_threshold*point.v
        phase[idx] = "ew_broken_pq_broken" if broken and not restored[idx] else (
            "ew_symmetric_pq_broken" if not restored[idx] else "pq_restored"
        )
        hdof[idx] = 1.0 if broken else 4.0

    if cfg.require_pq_broken and np.any(restored):
        first = int(np.flatnonzero(restored)[0])
        raise RuntimeError(
            f"portal thermal history restores U(1) at T={T[first]:.6e} GeV; "
            "lower Tmax or disable require_pq_broken for a non-Goldstone treatment"
        )
    flags = (
        "portal_leading_T2_thermal_potential",
        "portal_no_full_one_loop_daisy_effective_potential",
        "portal_SM_gstar_background",
    )
    return PortalThermalHistory(T,v,vs,phase,mh,mk,vectors,hdof,pot,restored,cH,cS,flags)
