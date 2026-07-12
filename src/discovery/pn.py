"""GENERATED from pulsarterm_physics 0.0.0.dev0 -- DO NOT HAND-EDIT.

source-digest: d8bfc75e469ef4cf

Post-Newtonian pulsar-term kernel for the discovery CW models
(Zheng, Becsy & Mingarelli 2026, arXiv:2604.21010): TaylorT2 coefficients
through 2PN and the fixed-count Newton inversion of the TaylorT2 time
equation (retarded pulsar-term frequency). Pure jnp, no data-dependent
control flow: jit/vmap/grad-safe. Function sources are extracted verbatim
from the pulsarterm_physics package by ``dev/export_discovery_pn.py`` there;
regenerate with that script and diff -- both repos run a staleness test.

Requires float64 (discovery enables jax x64 at import): the TaylorT2 phase
accumulates ~1e9 rad, which float32 cannot represent.
"""

from typing import NamedTuple

import jax.numpy as jnp

# The vendored kernel is jnp-only. The extracted functions carry their
# original ``xp=np`` signatures verbatim; this alias binds them to jax.
np = jnp


class PNCoefficients(NamedTuple):
    """Dimensionless PN coefficients through 2PN.

    Naming: ``tau_*`` are TaylorT2 time-equation coefficients, ``phi_*`` are
    TaylorT2 phase (GW-cycle) coefficients, ``psi_*`` are TaylorF2 SPA per-order
    cycle coefficients. ``tau_3``/``phi_3`` bundle tail+SO; ``tau_4``/``phi_4``
    bundle mass+SS. The split pieces are kept for per-order decomposition.
    """

    eta: float
    beta_so: float
    sigma_ss: float
    # TaylorT2 time  t(v) = (5 M_s/256 eta) v^-8 (1 + tau_2 v^2 + tau_3 v^3 + tau_4 v^4)
    tau_2: float
    tau_3: float          # tail + spin-orbit
    tau_4: float          # mass + spin-spin
    tau_3_tail: float
    tau_3_so: float
    tau_4_mass: float
    tau_4_ss: float
    # TaylorT2 phase  N(v) = (1/32 pi eta) v^-5 (1 + phi_2 v^2 + phi_3 v^3 + phi_4 v^4)
    phi_2: float
    phi_3: float
    phi_4: float
    # TaylorF2 SPA per-order cycle coefficients
    psi_2: float
    psi_3_tail: float     # = -16 pi
    psi_3_so: float       # = 4 beta_so
    psi_4: float          # = phi_4 (mass + SS; SPA identity, matches LAL)


def spin_couplings(m1, m2, chi1=0.0, chi2=0.0, kappa1=0.0, kappa2=0.0, xp=np):
    """Spin-orbit ``beta_SO`` and spin-spin ``sigma_SS``.

    Dimensionless; ``m1, m2`` may be in any consistent mass unit (only ratios
    enter). Aligned spins correspond to ``kappa1 = kappa2 = 0``.
    """
    M = m1 + m2
    eta = m1 * m2 / M ** 2
    ck1, ck2 = xp.cos(kappa1), xp.cos(kappa2)
    sk1, sk2 = xp.sin(kappa1), xp.sin(kappa2)

    beta_so = (1.0 / 12) * (
        (113 * (m1 / M) ** 2 + 75 * eta) * chi1 * ck1
        + (113 * (m2 / M) ** 2 + 75 * eta) * chi2 * ck2
    )
    cos12 = ck1 * ck2 + sk1 * sk2  # cos(kappa1 - kappa2)
    sigma_ss = (eta / 48.0) * (
        -247 * chi1 * chi2 * cos12 + 721 * chi1 * ck1 * chi2 * ck2
    )
    return beta_so, sigma_ss


def pn_coefficients(m1, m2, chi1=0.0, chi2=0.0, kappa1=0.0, kappa2=0.0, xp=np):
    """Full PN coefficient set through 2PN (Blanchet 2006 Eqs. 232/234).

    ``m1, m2`` in any consistent mass unit (only ratios and eta enter).
    """
    M = m1 + m2
    eta = m1 * m2 / M ** 2
    beta_so, sigma_ss = spin_couplings(m1, m2, chi1, chi2, kappa1, kappa2, xp)
    return pn_coefficients_from_eta(eta, beta_so, sigma_ss, xp)


def pn_coefficients_from_eta(eta, beta_so=0.0, sigma_ss=0.0, xp=np):
    """PN coefficient set from the symmetric mass ratio and spin couplings
    directly (rather than from component masses).

    This is the entry point the framework adapters use: enterprise/discovery
    sample ``eta`` (via a mass ratio) and an effective ``beta_so``, not
    individual masses. ``sigma_ss`` defaults to 0 (the v1 adapter scope; the
    2PN spin-spin term needs individual spin products).
    """
    pi = xp.pi

    # TaylorT2 time coefficients
    tau_2 = 743.0 / 252 + 11.0 * eta / 3
    tau_3_tail = -(32.0 / 5) * pi
    tau_3_so = beta_so * 8.0 / 5.0
    tau_4_mass = 3058673.0 / 508032 + 5429.0 * eta / 504 + 617.0 * eta ** 2 / 72
    tau_4_ss = -2.0 * sigma_ss
    tau_3 = tau_3_tail + tau_3_so
    tau_4 = tau_4_mass + tau_4_ss

    # TaylorT2 phase coefficients (GW cycles; prefactor 1/(32 eta))
    phi_2 = 3715.0 / 1008 + 55.0 * eta / 12
    phi_3_tail = -10.0 * pi
    phi_3_so = (5.0 / 2) * beta_so
    phi_4_mass = 15293365.0 / 508032 + 27145.0 * eta / 504 + 3085.0 * eta ** 2 / 72
    phi_4_ss = -10.0 * sigma_ss
    phi_3 = phi_3_tail + phi_3_so
    phi_4 = phi_4_mass + phi_4_ss

    # TaylorF2 SPA per-order coefficients
    #   psi_n = (8 phi_n - 5 tau_n)/3 at 1pN & 1.5pN;
    #   psi_4 = phi_4 (mass+SS) at 2pN by the SPA identity (matches LAL).
    psi_2 = (8 * phi_2 - 5 * tau_2) / 3.0
    psi_3_tail = (8 * phi_3_tail - 5 * tau_3_tail) / 3.0   # = -16 pi
    psi_3_so = (8 * phi_3_so - 5 * tau_3_so) / 3.0         # = 4 beta_so
    psi_4 = phi_4                                          # = phi_4_mass + phi_4_ss

    return PNCoefficients(
        eta=eta, beta_so=beta_so, sigma_ss=sigma_ss,
        tau_2=tau_2, tau_3=tau_3, tau_4=tau_4,
        tau_3_tail=tau_3_tail, tau_3_so=tau_3_so,
        tau_4_mass=tau_4_mass, tau_4_ss=tau_4_ss,
        phi_2=phi_2, phi_3=phi_3, phi_4=phi_4,
        psi_2=psi_2, psi_3_tail=psi_3_tail, psi_3_so=psi_3_so, psi_4=psi_4,
    )


def _t2_time(v, M_s, eta, t2, t3, t4):
    """TaylorT2 elapsed time to coalescence, t(v)."""
    pref = 5.0 * M_s / (256.0 * eta)
    return pref * v ** (-8) * (1.0 + t2 * v ** 2 + t3 * v ** 3 + t4 * v ** 4)


def _t2_dtime_dv(v, M_s, eta, t2, t3, t4):
    """d t(v) / d v (analytic Newton derivative)."""
    pref = 5.0 * M_s / (256.0 * eta)
    return pref * (-8.0 * v ** (-9) - 6.0 * t2 * v ** (-7)
                   - 5.0 * t3 * v ** (-6) - 4.0 * t4 * v ** (-5))


def _newton_v(target_t, v_seed, M_s, eta, t2, t3, t4, xp=np, n_iter=8):
    """Fixed-count Newton solve of ``t2_time(v) = target_t`` from ``v_seed``.
    Pure xp, no data-dependent control flow -> jit/vmap/grad-safe. Vectorizes
    elementwise over array-valued ``target_t``/``v_seed``."""
    v = v_seed
    for _ in range(n_iter):
        g = _t2_time(v, M_s, eta, t2, t3, t4) - target_t
        gp = _t2_dtime_dv(v, M_s, eta, t2, t3, t4)
        v = v - g / gp
    return v


def solve_v_pulsar(v_E, tau_s, M_s, eta, tau_2, tau_3, tau_4,
                   xp=np, n_iter=8):
    """Solve the TaylorT2 time equation ``t(v_P) - t(v_E) = tau_s`` for v_P.

    The pulsar-term retarded velocity: the binary was at ``v_P < v_E`` a
    light-travel time ``tau_s`` before the Earth term. Equivalent to
    ``velocity_at_elapsed(v_E, -tau_s, ...)``.

    Parameters
    ----------
    v_E : Earth-term GW velocity (pi M_s f_E)^(1/3).
    tau_s : light-travel baseline [s].
    M_s : geometrized total mass [s].
    eta, tau_2, tau_3, tau_4 : from :func:`pn_coefficients`.
    n_iter : Newton steps (default 8; 3 already reach ~machine precision on
        Zheng+2026-like binaries, per solver_error_budget.py).
    """
    target = tau_s + _t2_time(v_E, M_s, eta, tau_2, tau_3, tau_4)
    v_seed = (v_E ** (-8) + 256.0 * eta * tau_s / (5.0 * M_s)) ** (-1.0 / 8)
    return _newton_v(target, v_seed, M_s, eta, tau_2, tau_3, tau_4, xp, n_iter)


def velocity_at_elapsed(v_ref, s, M_s, eta, tau_2, tau_3, tau_4,
                        xp=np, n_iter=8):
    """Binary GW velocity after elapsed time ``s`` from the epoch where the
    velocity is ``v_ref``.

    Solves ``t2_time(v) = t2_time(v_ref) - s`` (time-to-coalescence decreases as
    the binary chirps). ``s > 0`` is forward evolution (higher frequency);
    ``s < 0`` is retarded (lower frequency, the pulsar-term direction). ``s`` may
    be an array (e.g. one value per TOA) — the solve vectorizes elementwise.

    This is the primitive the framework adapters use: the Earth term is
    ``velocity_at_elapsed(v_E, toas)`` and the pulsar term is
    ``velocity_at_elapsed(v_E, toas - tau)``.
    """
    pref = 5.0 * M_s / (256.0 * eta)
    target = _t2_time(v_ref, M_s, eta, tau_2, tau_3, tau_4) - s
    v_seed = (target / pref) ** (-1.0 / 8)   # 0PN closed-form seed
    return _newton_v(target, v_seed, M_s, eta, tau_2, tau_3, tau_4, xp, n_iter)


def gw_cycles(v, eta, phi_2, phi_3, phi_4, xp=np):
    """Accumulated GW cycles from coalescence back to velocity ``v`` (TaylorT2
    phase formula). The GW phase advanced between two epochs is
    ``2 pi (gw_cycles(v_later) - gw_cycles(v_earlier))`` with v_later > v_earlier.
    """
    return (1.0 / (32.0 * xp.pi * eta)) * v ** (-5) * (
        1.0 + phi_2 * v ** 2 + phi_3 * v ** 3 + phi_4 * v ** 4)


__all__ = ["PNCoefficients", "spin_couplings", "pn_coefficients",
           "pn_coefficients_from_eta", "solve_v_pulsar",
           "velocity_at_elapsed", "gw_cycles"]
