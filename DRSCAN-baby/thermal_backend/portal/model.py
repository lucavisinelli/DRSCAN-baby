"""Minimal complex-singlet Higgs-portal Goldstone/radial benchmark.

The standalone portal backend uses the minimal complex-singlet model.
The zero-temperature input is
parameterised by physical quantities (m_K, v_S, sin(theta)); the Lagrangian
couplings are reconstructed exactly at tree level.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Mapping
import numpy as np

V_EW = 246.0
M_H_SM = 125.25


@dataclass(frozen=True)
class PortalPoint:
    """Physical zero-temperature parameters of the minimal portal model.

    Convention
    ----------
      h =  cos(theta) h0 + sin(theta) s0
      K = -sin(theta) h0 + cos(theta) s0

    where h0 is the neutral Higgs radial fluctuation and s0 is the radial
    fluctuation of the complex U(1)-breaking singlet.
    """

    mK: float
    vS: float
    sin_theta: float
    mh: float = M_H_SM
    v: float = V_EW

    def validate(self) -> None:
        if not np.isfinite(self.mK) or self.mK <= 0.0:
            raise ValueError("mK must be finite and positive")
        if not np.isfinite(self.vS) or self.vS <= 0.0:
            raise ValueError("vS must be finite and positive")
        if not np.isfinite(self.mh) or self.mh <= 0.0:
            raise ValueError("mh must be finite and positive")
        if not np.isfinite(self.v) or self.v <= 0.0:
            raise ValueError("v must be finite and positive")
        if not np.isfinite(self.sin_theta) or abs(self.sin_theta) >= 1.0:
            raise ValueError("sin_theta must be finite with |sin_theta|<1")

    @property
    def cos_theta(self) -> float:
        self.validate()
        return float(np.sqrt(max(1.0-self.sin_theta**2, 0.0)))

    @property
    def theta(self) -> float:
        return float(np.arcsin(self.sin_theta))

    def couplings(self) -> "PortalCouplings":
        self.validate()
        s = float(self.sin_theta); c = self.cos_theta
        mh2 = float(self.mh*self.mh); mk2 = float(self.mK*self.mK)
        lamH = (mh2*c*c + mk2*s*s)/(2.0*self.v*self.v)
        lamS = (mh2*s*s + mk2*c*c)/(2.0*self.vS*self.vS)
        kappa = (mh2-mk2)*s*c/(self.v*self.vS)
        # With the convention above M_hK = kappa v vS = (mh^2-mK^2) s c.
        mH2 = lamH*self.v*self.v + 0.5*kappa*self.vS*self.vS
        mS2 = lamS*self.vS*self.vS + 0.5*kappa*self.v*self.v
        return PortalCouplings(lamH, lamS, kappa, mH2, mS2)

    def as_dict(self) -> Dict[str, float]:
        result = asdict(self)
        result.update(asdict(self.couplings()))
        result["cos_theta"] = self.cos_theta
        return {key: float(value) for key, value in result.items()}


@dataclass(frozen=True)
class PortalCouplings:
    lambda_H: float
    lambda_S: float
    kappa: float
    mu_H_sq: float
    mu_S_sq: float

    def validate(self, *, perturbative_limit: float = 4.0*np.pi) -> None:
        if not all(np.isfinite(value) for value in asdict(self).values()):
            raise ValueError("portal couplings must be finite")
        if self.lambda_H <= 0.0 or self.lambda_S <= 0.0:
            raise ValueError("lambda_H and lambda_S must be positive")
        if self.kappa <= -2.0*np.sqrt(self.lambda_H*self.lambda_S):
            raise ValueError("tree-level BFB condition is violated")
        if max(abs(self.lambda_H), abs(self.lambda_S), abs(self.kappa)) >= perturbative_limit:
            raise ValueError("portal couplings exceed perturbative_limit")


@dataclass(frozen=True)
class PortalVacuumAudit:
    desired_potential: float
    lowest_competitor_potential: float
    competitor: str
    desired_is_global: bool
    gap: float


def potential(phi: float, singlet: float, couplings: PortalCouplings) -> float:
    """Tree-level neutral radial potential in real background magnitudes."""
    h = float(phi); s = float(singlet); c = couplings
    return float(
        -0.5*c.mu_H_sq*h*h - 0.5*c.mu_S_sq*s*s
        + 0.25*c.lambda_H*h**4 + 0.25*c.lambda_S*s**4
        + 0.25*c.kappa*h*h*s*s
    )


def audit_tree_level_vacuum(point: PortalPoint) -> PortalVacuumAudit:
    """Exact two-field axis/origin audit for the desired (v,vS) vacuum."""
    point.validate(); c = point.couplings(); c.validate()
    desired = potential(point.v, point.vS, c)
    candidates = [("origin", 0.0)]
    if c.mu_H_sq > 0.0:
        h2 = c.mu_H_sq/c.lambda_H
        candidates.append(("H_axis", potential(np.sqrt(h2), 0.0, c)))
    if c.mu_S_sq > 0.0:
        s2 = c.mu_S_sq/c.lambda_S
        candidates.append(("S_axis", potential(0.0, np.sqrt(s2), c)))
    name, value = min(candidates, key=lambda item: item[1])
    scale = max(abs(desired), abs(value), 1.0)
    gap = float(value-desired)
    return PortalVacuumAudit(
        desired_potential=float(desired),
        lowest_competitor_potential=float(value),
        competitor=str(name),
        desired_is_global=bool(gap >= -1.0e-12*scale),
        gap=gap,
    )


def reconstruct_mass_matrix(point: PortalPoint) -> np.ndarray:
    cpl = point.couplings()
    return np.array([
        [2.0*cpl.lambda_H*point.v**2, cpl.kappa*point.v*point.vS],
        [cpl.kappa*point.v*point.vS, 2.0*cpl.lambda_S*point.vS**2],
    ], dtype=float)


def zero_temperature_diagnostics(point: PortalPoint) -> Mapping[str, object]:
    cpl = point.couplings(); cpl.validate()
    matrix = reconstruct_mass_matrix(point)
    s = point.sin_theta; c = point.cos_theta
    R = np.array([[c, s], [-s, c]], dtype=float)  # physical rows, weak columns
    diag = R @ matrix @ R.T
    audit = audit_tree_level_vacuum(point)
    return {
        "point": point.as_dict(),
        "mass_matrix": matrix.tolist(),
        "rotated_mass_matrix": diag.tolist(),
        "target_masses": [float(point.mh), float(point.mK)],
        "bfb": True,
        "vacuum": asdict(audit),
    }
