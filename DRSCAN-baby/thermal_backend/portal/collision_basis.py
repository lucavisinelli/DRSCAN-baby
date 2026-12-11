"""Weak-field, irreducible-cut collision closure for the damped portal.

This is a specified small-portal self-energy truncation, not a complex
rotation of the thermal potential.  The bilinear B h sigma is assigned to
B^2 D_h^R.  Direct vertices kappa vS sigma h^2 / 2 and
kappa h^2 sigma^2 / 4 belong to the irreducible scalar collision block.
Connected bath vertex corrections/interference beyond this truncation are
not inferred from a phenomenological Higgs width.  See PHYSICS_BETA3.md.
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np

from .damping import BROKEN_PHASE, higgs_self_energy

REVISION = "portal_beta3_weak_field_irreducible_cuts_v1"
SCHEMES = ("auto", "weak_irreducible", "real_eigenstates")


def collision_scheme(config):
    scheme = config.scalar_collision_scheme
    if scheme not in SCHEMES:
        raise ValueError("unknown portal scalar collision scheme")
    if scheme == "auto":
        return "weak_irreducible" if config.higgs_damping.enabled else "real_eigenstates"
    if scheme == "weak_irreducible" and not config.higgs_damping.enabled:
        raise ValueError("weak_irreducible requires an explicit Higgs damping model")
    return scheme


def weak_curvature(history):
    R = np.asarray(history.vectors, float)
    m2 = np.stack((history.mass_h**2, history.mass_K**2), axis=1)
    return np.einsum("nai,na,naj->nij", R, m2, R)


def weak_collision_history(history):
    """Return a separate kinetic mass convention; leave real history intact.

    In the small-mixing self-energy expansion the tracked shell is sigma,
    m_sigma^2=M_SS^2; the equilibrated scalar bath has m_h^2=M_HH^2.
    Off-diagonal insertions are represented by the mixing self-energy only.
    The identity vectors describe collision species, not thermal eigenvectors.
    """
    matrix = weak_curvature(history)
    diagonal = np.diagonal(matrix, axis1=1, axis2=2)
    if not np.all(np.isfinite(matrix)) or np.any(diagonal < 0):
        raise ValueError("weak-field collision shells require finite nonnegative curvature")
    flags = tuple(history.approximation_flags) + (
        "portal_collision_species_are_weak_h_and_sigma",
        "portal_collision_shells_diagonal_curvature_not_complex_poles",
    )
    return replace(history, mass_h=np.sqrt(diagonal[:, 0]),
                   mass_K=np.sqrt(diagonal[:, 1]),
                   vectors=np.repeat(np.eye(2)[None], len(history.T), axis=0),
                   approximation_flags=flags)


def spectral_aa_bath_cross_section(s, *, temperature, mh, mK, B, vS,
                                   width_K, damping, unit_sm_width, ris_window=0.):
    """Positive inclusive aa/bath cut of B D_h^R D_sigma^R.

    The derivative aa-sigma vertex is s/vS.  D_sigma contains the same
    on-shell total width used by the explicit K reactions, including mixing.
    The weak h propagator contains the Higgs damping width on the virtual
    shell sqrt(s).  There is no second determinant insertion of B^2, which
    would count the induced sigma width twice.  The tracked sigma pole alone
    is cut out; the broad/untracked h contribution stays in this channel.

    Thermal invariant-mass averaging uses E=sqrt(s), a recorded rest-frame
    spectral closure.  It is not a full momentum-dependent plasma correlator.
    """
    vals = (s, temperature, mh, mK, B, vS, width_K, ris_window)
    if not all(math.isfinite(float(x)) for x in vals):
        raise ValueError("nonfinite beta3 spectral input")
    if s <= 0 or temperature <= 0 or vS <= 0 or mh < 0 or mK <= 0 or width_K < 0 or ris_window < 0:
        raise ValueError("invalid beta3 spectral input")
    if B == 0:
        return 0.
    if ris_window and abs(s-mK*mK) < ris_window:
        return 0.
    root = math.sqrt(s)
    gamma_h,delta=higgs_self_energy(temperature,root,BROKEN_PHASE,damping,
                    vacuum_rest_width=float(unit_sm_width(root)),mass=root)
    gamma_h=float(gamma_h);delta=float(delta)
    if gamma_h == 0:
        return 0.
    dh = complex(s-mh*mh-delta, root*gamma_h)
    ds = complex(s-mK*mK, mK*width_K)
    if abs(ds) == 0:
        raise ValueError("unregulated tracked sigma pole")
    amplitude = (s/vS)*B/(dh*ds)
    result = abs(amplitude)**2*gamma_h/root
    if not math.isfinite(result) or result < 0:
        raise ValueError("nonfinite beta3 spectral cross section")
    return result


def spectral_panel_breakpoints(T, mh, width_h, mK, window_K, *, z_max, shoulders):
    """Resolve the retained h peak and both sides of the removed sigma pole."""
    points = []
    # The h pole is integrated, not RIS-removed: include its center and shoulders.
    if mh > 0 and width_h > 0:
        points.append(mh/T)
        for k in range(int(shoulders)+1):
            offset = mh*width_h*2.**k
            for q2 in (mh*mh-offset, mh*mh+offset):
                if q2 > 0:
                    points.append(math.sqrt(q2)/T)
    if window_K > 0:
        for k in range(int(shoulders)+1):
            offset = window_K*2.**k
            for q2 in (mK*mK-offset, mK*mK+offset):
                if q2 > 0:
                    points.append(math.sqrt(q2)/T)
    return tuple(sorted(set(float(z) for z in points if 0 < z < z_max)))


def closure_metadata():
    return dict(revision=REVISION, scheme="weak_irreducible",
        thermal_background_changed=False,
        complex_rotation_of_vertices=False,
        scalar_collision_vertices="unrotated weak-field cubic/quartic tensors",
        tracked_shell="m_sigma^2=M_SS^2; bath m_h^2=M_HH^2",
        visible_mixing="B^2 D_h^R; inclusive Higgs bath relaxation",
        direct_scalar_cuts="irreducible weak-field portal vertices; no external bilinear insertions",
        explicit_h_to_aa="replaced by the inclusive spectral aa/bath cut, not deleted from production",
        spectral_amplitude="(s/vS) B D_h^R D_sigma^R; sigma width includes on-shell mixing",
        ris="positive cut on tracked sigma only; retained broad Higgs peak integrated explicitly",
        precise_SM_spectral_physics=False,
        truncation="leading small-portal self-energy with diagonal bath-operator correlator truncation",
        limitations=[
            "fractional_T is a phenomenological Higgs damping envelope",
            "connected mixed h/h^2 bath correlators and vertex interference beyond the selected cut truncation are omitted",
            "two external mixing insertions in pair production are beyond the selected irreducible cut truncation",
            "invariant-mass spectral integration approximates bath-frame virtual energy by sqrt(s)",
            "diagonal curvature shells omit dispersive O(B^2) pole shifts and spectral thermodynamics",
            "scalar 2to2 cuts retain inherited MB and isotropic daughter closures",
        ])
