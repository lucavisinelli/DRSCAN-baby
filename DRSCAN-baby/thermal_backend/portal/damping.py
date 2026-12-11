"""Bath-frame Higgs damping for the mixing-only visible radial channel.

The real thermal eigenvectors remain untouched. Beta3 supplies a separate
weak-sigma collision shell and scalar cut closure in collision_basis.py;
the legacy shell remains available for explicit beta2 comparisons. This is
a small-mixing, curvature-mass approximation, not a precision SM spectral
calculation. See Fradette et al., arXiv:1812.07585, Eqs. (14)--(16).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

REVISION = "portal_beta4_same_basis_vacuum_control_retarded_input_v1"
REACTION_NAME = "portal:K<->SM"
BROKEN_PHASE = "ew_broken_pq_broken"


@dataclass(frozen=True)
class HiggsDampingConfig:
    mode: str = "none"
    fractional_T: float = 0.05
    turn_on_start_GeV: float = 40.0
    turn_on_end_GeV: float = 80.0
    moment_nodes: int = 96
    maximum_mixing_amplitude: float = 0.1
    self_energy_table: str | None = None

    def validate(self):
        if self.mode not in ("none", "fractional_T", "tabulated"):
            raise ValueError("Higgs damping mode must be none, fractional_T or tabulated")
        values = (self.fractional_T, self.turn_on_start_GeV,
                  self.turn_on_end_GeV, self.maximum_mixing_amplitude)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Higgs damping parameters must be finite")
        if self.fractional_T < 0:
            raise ValueError("fractional_T requires a nonnegative damping coefficient")
        if self.mode=="tabulated" and not self.self_energy_table:
            raise ValueError("tabulated mode requires a retarded self-energy table")
        if self.mode!="tabulated" and self.self_energy_table is not None:
            raise ValueError("self-energy table requires tabulated mode")
        if not 0 <= self.turn_on_start_GeV < self.turn_on_end_GeV:
            raise ValueError("need 0 <= damping turn-on start < end")
        if not 0 < self.maximum_mixing_amplitude <= 0.1:
            raise ValueError("small-mixing amplitude bound must lie in (0,0.1]")
        if int(self.moment_nodes) != self.moment_nodes or not 32 <= self.moment_nodes <= 512:
            raise ValueError("damping moment nodes must be an integer in [32,512]")

    @property
    def enabled(self):
        return self.mode != "none"


def thermal_weight(T, config):
    """C1 smooth matching; exactly zero/one outside the recorded interval."""
    z = np.clip((np.asarray(T, float)-config.turn_on_start_GeV)
                /(config.turn_on_end_GeV-config.turn_on_start_GeV), 0., 1.)
    return z*z*(3.-2.*z)


def higgs_self_energy(T, E, phase, model=None, *, vacuum_rest_width=0., mass=0.):
    """Positive net damping in the bath frame, in GeV.

    Active model: Gamma_h = (m/E) Gamma_SM^unit(m) + c_h T w(T).
    The vacuum contribution is evaluated on the radial shell.  The m/E factor
    appears here once; callers must not time-dilate the returned relaxation.
    ``none`` switches off this replacement and callers use the legacy kernel.
    """
    cfg = HiggsDampingConfig() if model is None else model
    cfg.validate()
    E = np.asarray(E, float)
    if not np.isfinite(T) or T <= 0 or np.any(~np.isfinite(E)) or np.any(E <= 0):
        raise ValueError("damping requires positive finite temperature and energy")
    if not np.isfinite(vacuum_rest_width) or vacuum_rest_width < 0 or not np.isfinite(mass) or mass < 0:
        raise ValueError("vacuum matching mass/width must be finite and nonnegative")
    if not cfg.enabled or phase != BROKEN_PHASE:
        return np.zeros_like(E),np.zeros_like(E)
    vacuum=mass/E*vacuum_rest_width;weight=thermal_weight(T,cfg)
    if cfg.mode=="tabulated" and weight>0:
        from .self_energy import load_self_energy
        gamma,delta=load_self_energy(cfg.self_energy_table).sample(T,E,mass)
        return (1-weight)*vacuum+weight*gamma,weight*delta
    return (vacuum+cfg.fractional_T*T*weight if cfg.mode=="fractional_T" else vacuum),np.zeros_like(E)


def higgs_damping_rate(T,E,phase,model=None,*,vacuum_rest_width=0.,mass=0.):
    return higgs_self_energy(T,E,phase,model,vacuum_rest_width=vacuum_rest_width,mass=mass)[0]


def mixing_relaxation_rate(E, delta_mass_squared, off_diagonal_mass_squared,
                          gamma_h, *, maximum_mixing_amplitude=0.1):
    """B^2 Gamma_h / [Delta^2+(E Gamma_h)^2], already in bath time.

    Reject an unsupported small-mixing extrapolation; never clip it into a
    physical rate.  A zero mixing numerator is an exactly inactive channel.
    """
    E,g,gap=np.broadcast_arrays(np.asarray(E,float),np.asarray(gamma_h,float),np.asarray(delta_mass_squared,float))
    if (np.any(~np.isfinite(E)) or np.any(E <= 0) or np.any(~np.isfinite(g))
            or np.any(g < 0) or np.any(~np.isfinite(gap))
            or not np.isfinite(off_diagonal_mass_squared)):
        raise ValueError("nonfinite or negative mixing-kernel input")
    B = float(off_diagonal_mass_squared)
    if B == 0:
        return np.zeros_like(E)
    denominator = np.hypot(gap, E*g)
    if np.any(denominator <= 0):
        raise ValueError("unregulated zero-width mixing resonance")
    amplitude = abs(B)/denominator
    if np.any(amplitude > maximum_mixing_amplitude):
        raise ValueError("Higgs damping small-mixing validity bound exceeded")
    return amplitude*amplitude*g


@lru_cache(maxsize=16)
def _quadrature(nodes):
    x, w = leggauss(nodes)
    return .5*(x+1.), .5*w


def _occupancy(z, statistics):
    e = np.exp(-np.asarray(z, float))
    if statistics == "MB":
        return e
    if statistics == "BE":
        return e/(-np.expm1(-np.asarray(z, float)))
    raise ValueError("damping moments support MB or BE")


class PortalMixingBath:
    """Serializable kernel using the unchanged real thermal-history samples.

    Interpolate the signed weak-basis gap, not its square and not sin(theta).
    Rates can be queried at the actual bath temperature and physical momentum.
    """
    reaction_name = REACTION_NAME

    def __init__(self, history, unit_vacuum_width, config, *, collision_mass=None):
        config.validate()
        self.config = config
        self._self_energy_sha256=None
        if config.mode=="tabulated":
            from .self_energy import load_self_energy
            self._self_energy_sha256=load_self_energy(config.self_energy_table).sha256
        self.T = np.array(history.T, float, copy=True)
        self.mass = np.array(history.mass_K, float, copy=True)
        self.collision_mass_convention="real_curvature_eigenvalue"
        if collision_mass is not None:
            self.mass=np.array(collision_mass,float,copy=True)
            if self.mass.shape!=self.T.shape or np.any(~np.isfinite(self.mass)) or np.any(self.mass<=0):
                raise ValueError("collision mass must be finite, positive and aligned")
            self.collision_mass_convention="weak_sigma_diagonal_curvature"
        self.phase = np.array(history.phase, copy=True)
        R = np.asarray(history.vectors, float)
        masses_sq = np.stack((history.mass_h**2, history.mass_K**2), axis=1)
        matrix = np.einsum("nai,na,naj->nij", R, masses_sq, R)
        self.gap = matrix[:, 0, 0]-matrix[:, 1, 1]
        self.off_diagonal = matrix[:, 0, 1]
        self.unit_vacuum_width = np.asarray(unit_vacuum_width, float).copy()
        if not np.all(np.diff(self.T) < 0) or self.unit_vacuum_width.shape != self.T.shape:
            raise ValueError("damping table must be descending and aligned")

    def sample(self, T):
        if not np.isfinite(T) or T <= 0:
            raise ValueError("damping sample temperature must be positive and finite")
        interp = lambda values: float(np.interp(T, self.T[::-1], values[::-1]))
        node = int(np.argmin(abs(np.log(self.T/T))))
        return (interp(self.gap), interp(self.off_diagonal), interp(self.mass),
                interp(self.unit_vacuum_width), str(self.phase[node]))

    def relaxation(self, T, E):
        if self.config.mode=="tabulated":
            from .self_energy import load_self_energy
            if load_self_energy(self.config.self_energy_table).sha256!=self._self_energy_sha256:
                raise ValueError("Higgs self-energy input changed during transport")
        gap, B, m, vacuum, phase = self.sample(T)
        gamma,shift = higgs_self_energy(T, E, phase, self.config,
                                  vacuum_rest_width=vacuum, mass=m)
        if phase != BROKEN_PHASE or not self.config.enabled:
            return np.zeros_like(np.asarray(E, float))
        return mixing_relaxation_rate(E, gap+shift, B, gamma,
            maximum_mixing_amplitude=self.config.maximum_mixing_amplitude)

    def equilibrium_flux(self, T, statistics="MB", *, stimulated=False, nodes=None):
        """Integral d^3p/(2pi)^3 Gamma_rel f_eq, in GeV^4.

        ``stimulated=True`` returns the equilibrium forward event flux,
        Gamma_rel f_BE(1+f_BE); it is not an additional relaxation rate.
        """
        _, _, m, _, phase = self.sample(T)
        if phase != BROKEN_PHASE or m/T > 745:
            return 0.
        x, w = _quadrature(self.config.moment_nodes if nodes is None else int(nodes))
        mass_ratio = m/T
        ymax = max(50., math.sqrt(90.*mass_ratio+2025.))
        y = ymax*x
        z = np.hypot(y, mass_ratio)
        f = _occupancy(z, statistics)
        if stimulated:
            if statistics != "BE":
                raise ValueError("stimulated damping flux requires BE statistics")
            f = f*(1.+f)
        return float(T**3/(2*np.pi**2)*ymax*np.dot(w, y*y*f*self.relaxation(T, T*z)))


    def metadata(self):
        table=None
        if self.config.mode=="tabulated":
            from .self_energy import load_self_energy
            table=load_self_energy(self.config.self_energy_table).metadata()
        return dict(revision=REVISION, configuration=asdict(self.config),
            input_self_energy=table,
            model_label="vacuum-width control; no thermal damping" if self.config.mode=="fractional_T" and self.config.fractional_T==0 else "supplied retarded input" if table else "illustrative thermal damping",
            equation="B^2 Gamma_h / ((Delta+delta_Re_Pi)^2 + (E Gamma_h)^2)",
            frame="bath", units="GeV", precise_SM_self_energy=False,
            source="Fradette et al., arXiv:1812.07585, Eqs. 14--16",
            replacement_channel=self.reaction_name, added_on_top_of_old_channel=False,
            real_background_and_vertices_changed=False,
            collision_mass_convention=self.collision_mass_convention,
            thermal_matching="C1 smoothstep from start to end; full c_h T above end",
            vacuum_matching="Gamma_SM^unit(m_K) m_K/E; evaluated on radial shell",
            integrated_closure="MB reaction-density adapter with inherited integrated equilibrium convention",
            limitations=["phenomenological c_h envelope, not a precision Higgs damping calculation",
                "real curvature masses retained, not finite-momentum pole masses",
                "scalar vertices and off-shell/RIS spectral widths retain the beta1 prescription",
                "no full interacting spectral thermodynamics or electroweak crossover self-energy"])


def add_damping_arguments(parser):
    parser.add_argument("--scalar-collision-scheme",choices=("auto","weak_irreducible","real_eigenstates"),default="auto",
        help="Beta3 auto uses weak-field irreducible cuts with damping; real_eigenstates reproduces the beta2 comparison")
    parser.add_argument("--higgs-damping-mode", choices=("none", "fractional_T", "tabulated"), default="fractional_T",
        help="Beta3 CLI reference is fractional_T; none explicitly reproduces the historical calculation")
    parser.add_argument("--higgs-damping-fraction", type=float, default=.05,
        help="Illustrative c_h; use .02/.05/.10 as a model envelope")
    parser.add_argument("--higgs-self-energy-table",default=None,help="Total net damping/static-subtracted real input NPZ; no extrapolation")
    parser.add_argument("--higgs-damping-turn-on-start", type=float, default=40.)
    parser.add_argument("--higgs-damping-turn-on-end", type=float, default=80.)
    parser.add_argument("--higgs-damping-moment-nodes", type=int, default=96)


def damping_config_from_args(args):
    cfg = HiggsDampingConfig(mode=args.higgs_damping_mode, fractional_T=args.higgs_damping_fraction,
        self_energy_table=getattr(args,"higgs_self_energy_table",None),
        turn_on_start_GeV=args.higgs_damping_turn_on_start, turn_on_end_GeV=args.higgs_damping_turn_on_end,
        moment_nodes=args.higgs_damping_moment_nodes)
    cfg.validate()
    return cfg
