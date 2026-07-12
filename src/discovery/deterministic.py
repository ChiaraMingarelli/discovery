import functools

import numpy as np
import jax
import jax.numpy as jnp

from . import matrix
from . import const


def fpc_fast(pos, gwtheta, gwphi):
    x, y, z = pos

    sin_phi = jnp.sin(gwphi)
    cos_phi = jnp.cos(gwphi)
    sin_theta = jnp.sin(gwtheta)
    cos_theta = jnp.cos(gwtheta)

    m_dot_pos = sin_phi * x - cos_phi * y
    n_dot_pos = -cos_theta * cos_phi * x - cos_theta * sin_phi * y + sin_theta * z
    omhat_dot_pos = -sin_theta * cos_phi * x - sin_theta * sin_phi * y - cos_theta * z

    denom = 1.0 + omhat_dot_pos

    fplus = 0.5 * (m_dot_pos**2 - n_dot_pos**2) / denom
    fcross = (m_dot_pos * n_dot_pos) / denom

    return fplus, fcross


def fpc_cosmu_fast(pos, gwtheta, gwphi):
    """Like fpc_fast, but also return Omega_hat . p_hat (the GW propagation
    direction dotted with the pulsar direction), which fpc_fast computes
    internally and discards. The pulsar-term retardation is
    tau = L_p (1 + Omega_hat . p_hat)."""
    x, y, z = pos

    sin_phi = jnp.sin(gwphi)
    cos_phi = jnp.cos(gwphi)
    sin_theta = jnp.sin(gwtheta)
    cos_theta = jnp.cos(gwtheta)

    m_dot_pos = sin_phi * x - cos_phi * y
    n_dot_pos = -cos_theta * cos_phi * x - cos_theta * sin_phi * y + sin_theta * z
    omhat_dot_pos = -sin_theta * cos_phi * x - sin_theta * sin_phi * y - cos_theta * z

    denom = 1.0 + omhat_dot_pos

    fplus = 0.5 * (m_dot_pos**2 - n_dot_pos**2) / denom
    fcross = (m_dot_pos * n_dot_pos) / denom

    return fplus, fcross, omhat_dot_pos


def makedelay_binary(pulsarterm=True):
    def delay_binary(toas, pos, log10_h0, log10_f0, ra, sindec, cosinc, psi, phi_earth, phi_psr):
        """BBH residuals from Ellis et. al 2012, 2013"""

        h0 = 10**log10_h0
        f0 = 10**log10_f0

        dec, inc = jnp.arcsin(sindec), jnp.arccos(cosinc)

        # calculate antenna pattern (note: pos is pulsar sky position unit vector)
        fplus, fcross = fpc_fast(pos, 0.5 * jnp.pi - dec, ra)  # careful with dec -> gwtheta conversion

        if pulsarterm:
            phi_avg = 0.5 * (phi_earth + phi_psr)
        else:
            phi_avg = phi_earth

        tref = 86400.0 * 51544.5  # MJD J2000 in seconds

        phase = phi_avg + 2.0 * jnp.pi * f0 * (toas - tref)
        cphase, sphase = jnp.cos(phase), jnp.sin(phase)

        # fix this for no pulsarterm

        if pulsarterm:
            phi_diff = 0.5 * (phi_earth - phi_psr)
            sin_diff = jnp.sin(phi_diff)

            delta_sin =  2.0 * cphase * sin_diff
            delta_cos = -2.0 * sphase * sin_diff
        else:
            delta_sin = sphase
            delta_cos = cphase

        At = -1.0 * (1.0 + jnp.cos(inc)**2) * delta_sin
        Bt =  2.0 * jnp.cos(inc) * delta_cos

        alpha = h0 / (2 * jnp.pi * f0)

        # calculate rplus and rcross
        rplus  = alpha * (-At * jnp.cos(2 * psi) + Bt * jnp.sin(2 * psi))
        rcross = alpha * ( At * jnp.sin(2 * psi) + Bt * jnp.cos(2 * psi))

        # calculate residuals
        res = -fplus * rplus - fcross * rcross

        return res

    if not pulsarterm:
        delay_binary = functools.partial(delay_binary, phi_psr=jnp.nan)

    return delay_binary


def makedelay_binary_phases(pulsarterm=True):
    """Factory for computing cphase and sphase vectors from binary parameters."""
    def delay_binary_phases(toas, log10_f0):
        """Compute cosine and sine phase vectors.

        Returns:
            cphase: cosine phase vector (toas,)
            sphase: sine phase vector (toas,)
        """
        f0 = 10**log10_f0
        tref = 86400.0 * 51544.5  # MJD J2000 in seconds

        # Compute base phase vectors from frequency evolution only
        phase_base = 2.0 * jnp.pi * f0 * (toas - tref)
        cphase = jnp.cos(phase_base)
        sphase = jnp.sin(phase_base)

        return jnp.array([cphase, sphase])

    return delay_binary_phases


def makedelay_binary_coefficients(pulsarterm=True):
    """Factory for computing coefficients to multiply phase vectors."""
    def delay_binary_coefficients(pos, log10_h0, log10_f0, ra, sindec, cosinc, psi, phi_earth, phi_psr):
        """Compute antenna pattern factors and phase coefficients.

        Returns:
            coeffs: dictionary with keys:
                - 'fplus', 'fcross': antenna pattern factors
                - 'rplus_coeff_c', 'rplus_coeff_s': coefficients for cphase/sphase in rplus
                - 'rcross_coeff_c', 'rcross_coeff_s': coefficients for cphase/sphase in rcross

            Full response is reconstructed as:
            res = -fplus * (rplus_coeff_c * cphase + rplus_coeff_s * sphase)
                  -fcross * (rcross_coeff_c * cphase + rcross_coeff_s * sphase)
        """
        h0 = 10**log10_h0
        f0 = 10**log10_f0

        dec, inc = jnp.arcsin(sindec), jnp.arccos(cosinc)

        # calculate antenna pattern (note: pos is pulsar sky position unit vector)
        fplus, fcross = fpc_fast(pos, 0.5 * jnp.pi - dec, ra)  # careful with dec -> gwtheta conversion

        # Calculate coefficients that multiply cphase and sphase
        # Apply addition theorem: cos(phi_avg + phase_base) = cos(phi_avg)*cos(phase_base) - sin(phi_avg)*sin(phase_base)
        # Original cphase_orig = cos(phi_avg + phase_base)
        # Original sphase_orig = sin(phi_avg + phase_base)
        if pulsarterm:
            phi_avg = 0.5 * (phi_earth + phi_psr)
            phi_diff = 0.5 * (phi_earth - phi_psr)

            cos_avg = jnp.cos(phi_avg)
            sin_avg = jnp.sin(phi_avg)
            sin_diff = jnp.sin(phi_diff)

            # cphase_orig = cos_avg * cphase - sin_avg * sphase
            # sphase_orig = sin_avg * cphase + cos_avg * sphase
            # delta_sin =  2.0 * cphase_orig * sin_diff
            # delta_cos = -2.0 * sphase_orig * sin_diff

            c_coeff_sin = 2.0 * cos_avg * sin_diff    # coefficient for cphase in delta_sin
            s_coeff_sin = -2.0 * sin_avg * sin_diff   # coefficient for sphase in delta_sin
            c_coeff_cos = -2.0 * sin_avg * sin_diff   # coefficient for cphase in delta_cos
            s_coeff_cos = -2.0 * cos_avg * sin_diff   # coefficient for sphase in delta_cos
        else:
            # cphase_orig = cos(phi_earth + phase_base) = cos(phi_earth)*cphase - sin(phi_earth)*sphase
            # sphase_orig = sin(phi_earth + phase_base) = sin(phi_earth)*cphase + cos(phi_earth)*sphase
            # delta_sin = sphase_orig
            # delta_cos = cphase_orig
            cos_earth = jnp.cos(phi_earth)
            sin_earth = jnp.sin(phi_earth)

            c_coeff_sin = sin_earth    # coefficient for cphase in delta_sin
            s_coeff_sin = cos_earth    # coefficient for sphase in delta_sin
            c_coeff_cos = cos_earth    # coefficient for cphase in delta_cos
            s_coeff_cos = -sin_earth   # coefficient for sphase in delta_cos

        # At = -1.0 * (1.0 + cos(inc)^2) * delta_sin
        # Bt = 2.0 * cos(inc) * delta_cos
        cos_inc = jnp.cos(inc)
        At_coeff_c = -1.0 * (1.0 + cos_inc**2) * c_coeff_sin
        At_coeff_s = -1.0 * (1.0 + cos_inc**2) * s_coeff_sin
        Bt_coeff_c = 2.0 * cos_inc * c_coeff_cos
        Bt_coeff_s = 2.0 * cos_inc * s_coeff_cos

        alpha = h0 / (2 * jnp.pi * f0)
        cos_2psi = jnp.cos(2 * psi)
        sin_2psi = jnp.sin(2 * psi)

        # rplus = alpha * (-At * cos(2*psi) + Bt * sin(2*psi))
        # rcross = alpha * (At * sin(2*psi) + Bt * cos(2*psi))

        # Coefficient for cphase in rplus: alpha * (-At_coeff_c * cos(2*psi) + Bt_coeff_c * sin(2*psi))
        rplus_coeff_c = alpha * (-At_coeff_c * cos_2psi + Bt_coeff_c * sin_2psi)
        # Coefficient for sphase in rplus: alpha * (-At_coeff_s * cos(2*psi) + Bt_coeff_s * sin(2*psi))
        rplus_coeff_s = alpha * (-At_coeff_s * cos_2psi + Bt_coeff_s * sin_2psi)

        # Coefficient for cphase in rcross: alpha * (At_coeff_c * sin(2*psi) + Bt_coeff_c * cos(2*psi))
        rcross_coeff_c = alpha * (At_coeff_c * sin_2psi + Bt_coeff_c * cos_2psi)
        # Coefficient for sphase in rcross: alpha * (At_coeff_s * sin(2*psi) + Bt_coeff_s * cos(2*psi))
        rcross_coeff_s = alpha * (At_coeff_s * sin_2psi + Bt_coeff_s * cos_2psi)

        Ac = -fplus * rplus_coeff_c - fcross * rcross_coeff_c
        As = -fplus * rplus_coeff_s - fcross * rcross_coeff_s

        return jnp.array([Ac, As])

    if not pulsarterm:
        delay_binary_coefficients = functools.partial(delay_binary_coefficients, phi_psr=jnp.nan)

    return delay_binary_coefficients



def cos2comp(f, df, A, f0, phi, t0):
    """Project signal A * cos(2pi f t + phi) onto Fourier basis
    cos(2pi k t/T), sin(2pi k t/T) for t in [t0, t0+T]."""

    T = 1.0 / df[0]

    Delta_omega = 2.0 * jnp.pi * (f0 - f[::2])
    Sigma_omega = 2.0 * jnp.pi * (f0 + f[::2])

    phase_Delta_start = phi + Delta_omega * t0
    phase_Delta_end   = phi + Delta_omega * (t0 + T)

    phase_Sigma_start = phi + Sigma_omega * t0
    phase_Sigma_end   = phi + Sigma_omega * (t0 + T)

    ck = (A / T) * (
        (jnp.sin(phase_Delta_end) - jnp.sin(phase_Delta_start)) / Delta_omega +
        (jnp.sin(phase_Sigma_end) - jnp.sin(phase_Sigma_start)) / Sigma_omega
    )

    sk = (A / T) * (
        (jnp.cos(phase_Delta_end) - jnp.cos(phase_Delta_start)) / Delta_omega -
        (jnp.cos(phase_Sigma_end) - jnp.cos(phase_Sigma_start)) / Sigma_omega
    )

    return jnp.stack((sk, ck), axis=1).reshape(-1)


def makefourier_binary(pulsarterm=True):
    def fourier_binary(f, df, mintoa, pos, log10_h0, log10_f0, ra, sindec, cosinc, psi, phi_earth, phi_psr):
        """BBH residuals from Ellis et. al 2012, 2013"""

        h0 = 10**log10_h0
        f0 = 10**log10_f0

        dec, inc = jnp.arcsin(sindec), jnp.arccos(cosinc)

        # calculate antenna pattern (note: pos is pulsar sky position unit vector)
        fplus, fcross = fpc_fast(pos, 0.5 * jnp.pi - dec, ra)  # careful with dec -> gwtheta conversion

        if pulsarterm:
            phi_avg  = 0.5 * (phi_earth + phi_psr)
        else:
            phi_avg = phi_earth

        tref = 86400.0 * 51544.5  # MJD J2000 in seconds

        cphase = cos2comp(f, df, 1.0, f0, phi_avg - 2.0 * jnp.pi * f0 * tref, mintoa)
        sphase = cos2comp(f, df, 1.0, f0, phi_avg - 2.0 * jnp.pi * f0 * tref - 0.5*jnp.pi, mintoa)

        # fix this for no pulsarterm

        if pulsarterm:
            phi_diff = 0.5 * (phi_earth - phi_psr)
            sin_diff = jnp.sin(phi_diff)

            delta_sin =  2.0 * cphase * sin_diff
            delta_cos = -2.0 * sphase * sin_diff
        else:
            delta_sin = sphase
            delta_cos = cphase

        At = -1.0 * (1.0 + jnp.cos(inc)**2) * delta_sin
        Bt =  2.0 * jnp.cos(inc) * delta_cos

        alpha = h0 / (2 * jnp.pi * f0)

        # calculate rplus and rcross
        rplus  = alpha * (-At * jnp.cos(2 * psi) + Bt * jnp.sin(2 * psi))
        rcross = alpha * ( At * jnp.sin(2 * psi) + Bt * jnp.cos(2 * psi))

        # calculate residuals
        res = -fplus * rplus - fcross * rcross

        return res

    if not pulsarterm:
        fourier_binary = functools.partial(fourier_binary, phi_psr=jnp.nan)

    return fourier_binary


def makedelay_binary_pn(pulsarterm='phase', pn_order=4, spin=False,
                        q_search=False, amplitude='h0', niter=3,
                        tref=86400.0 * 51544.5):
    """Factory for a post-Newtonian CW delay: a PN-accurate sibling of
    makedelay_binary (Zheng, Becsy & Mingarelli 2026, arXiv:2604.21010).

    The binary's frequency/phase evolution is modelled through 2PN (TaylorT2,
    vendored kernel in ``discovery.pn``), so the pulsar term is retarded by
    tau = L_p (1 + Omega_hat . p_hat) and carries the accumulated PN phase --
    this is the first model in discovery to use ``psr.pdist``. Options are
    frozen at build time; the closure's free arguments become sampled
    parameters via ``signals.makedelay``:

    ==============  =====================================================
    always          ``log10_mc`` [Msun], ``log10_f0`` [Hz, GW, at tref],
                    ``ra``, ``sindec``, ``cosinc``, ``psi``, ``phi_earth``
    amplitude       ``log10_h0`` ('h0') or ``log10_dl`` [Mpc] ('dl')
    q_search=True   ``q`` = m2/m1 in (0, 1]  (else frozen 1.0)
    spin=True       ``beta_so`` (effective 1.5PN spin-orbit; else 0.0)
    pulsarterm      'phase': ``p_dist`` + ``phi_psr``; 'coherent':
                    ``p_dist``; False: neither
    ==============  =====================================================

    Pulsar-term modes: ``'phase'`` (default) samples a free per-pulsar GW
    phase ``phi_psr`` plus the distance offset ``p_dist`` ~ N(0,1) against the
    catalog ``pdist = [mean, sigma]`` kpc (smooth, NUTS-friendly; the distance
    still sets the retarded frequency f_P). ``'coherent'`` derives the phase
    from the distance -- for anchor pulsars (sigma_d < c/(2 pi f)) this makes
    the accumulated PN cycles observable; for non-anchors it makes p_dist
    multimodal, so prefer 'phase' there. At ``pn_order=0`` the model reduces
    to enterprise_extensions cw_delay(evolve=True) exactly (cross-code tests
    in pulsarterm_physics). Phases are GW phases in [0, 2pi); missing or
    non-positive ``pdist`` entries fall back to [1.0, 0.2] kpc.
    """
    from . import pn

    if pulsarterm not in (False, 'phase', 'coherent'):
        raise ValueError("pulsarterm must be False, 'phase', or 'coherent'")
    if amplitude not in ('h0', 'dl'):
        raise ValueError("amplitude must be 'h0' or 'dl'")
    if pn_order not in (0, 2, 3, 4):
        raise ValueError("pn_order must be 0, 2, 3, or 4")

    kpc_s = const.kpc / const.c
    mpc_s = const.Mpc / const.c

    def delay_binary_pn(toas, pos, pdist,
                        log10_mc, q, beta_so, log10_f0,
                        log10_h0, log10_dl,
                        ra, sindec, cosinc, psi, phi_earth,
                        p_dist, phi_psr):
        # geometry (house convention: gwtheta = pi/2 - dec, gwphi = ra)
        gwtheta = 0.5 * jnp.pi - jnp.arcsin(sindec)
        fplus, fcross, omhat_dot_p = fpc_cosmu_fast(pos, gwtheta, ra)

        # source
        mc = 10.0 ** log10_mc * const.Tsun
        fgw = 10.0 ** log10_f0
        eta = q / (1.0 + q) ** 2
        M_s = mc / eta ** 0.6
        coeffs = pn.pn_coefficients_from_eta(eta, beta_so, 0.0)
        t2 = coeffs.tau_2 if pn_order >= 2 else 0.0
        t3 = coeffs.tau_3 if pn_order >= 3 else 0.0
        t4 = coeffs.tau_4 if pn_order >= 4 else 0.0
        p2 = coeffs.phi_2 if pn_order >= 2 else 0.0
        p3 = coeffs.phi_3 if pn_order >= 3 else 0.0
        p4 = coeffs.phi_4 if pn_order >= 4 else 0.0

        inc = jnp.arccos(cosinc)
        if amplitude == 'h0':
            dist = (2.0 * mc ** (5.0 / 3.0) * (jnp.pi * fgw) ** (2.0 / 3.0)
                    / 10.0 ** log10_h0)
        else:
            dist = 10.0 ** log10_dl * mpc_s

        w0 = jnp.pi * fgw
        v_E = (M_s * w0) ** (1.0 / 3.0)

        def phase_from(v_ref, v):
            # accumulated ORBITAL phase between epochs: pi (N(v_ref) - N(v))
            return jnp.pi * (pn.gw_cycles(v_ref, eta, p2, p3, p4)
                             - pn.gw_cycles(v, eta, p2, p3, p4))

        ts = toas - tref

        # Earth term
        v_e = pn.velocity_at_elapsed(v_E, ts, M_s, eta, t2, t3, t4,
                                     n_iter=niter)
        omega = v_e ** 3 / M_s
        phase = 0.5 * phi_earth + phase_from(v_E, v_e)   # orbital

        At = -0.5 * jnp.sin(2.0 * phase) * (3.0 + jnp.cos(2.0 * inc))
        Bt = 2.0 * jnp.cos(2.0 * phase) * jnp.cos(inc)
        alpha = mc ** (5.0 / 3.0) / (dist * omega ** (1.0 / 3.0))
        rplus = alpha * (-At * jnp.cos(2.0 * psi) + Bt * jnp.sin(2.0 * psi))
        rcross = alpha * (At * jnp.sin(2.0 * psi) + Bt * jnp.cos(2.0 * psi))

        if pulsarterm is False:
            return -fplus * rplus - fcross * rcross

        # pulsar term, retarded by tau = L_p (1 + Om.p)
        pd = jnp.atleast_1d(pdist)
        # shape is static under jit; a scalar pdist (some fake pulsars) means
        # "mean only" -> default 0.2 kpc sigma
        sig_raw = pd[1] if pd.shape[0] > 1 else 0.2
        L_mean = jnp.where(pd[0] > 0.0, pd[0], 1.0)   # kpc
        L_sig = jnp.where(sig_raw > 0.0, sig_raw, 0.2)  # kpc
        L_p = (L_mean + L_sig * p_dist) * kpc_s
        tau = L_p * (1.0 + omhat_dot_p)

        v_p = pn.velocity_at_elapsed(v_E, ts - tau, M_s, eta, t2, t3, t4,
                                     n_iter=niter)
        omega_p = v_p ** 3 / M_s
        if pulsarterm == 'coherent':
            phase_p = 0.5 * phi_earth + phase_from(v_E, v_p)
        else:  # 'phase': free GW phase referenced to the retarded epoch
            v_p0 = pn.velocity_at_elapsed(v_E, -tau, M_s, eta, t2, t3, t4,
                                          n_iter=niter)
            phase_p = 0.5 * phi_psr + phase_from(v_p0, v_p)

        At_p = -0.5 * jnp.sin(2.0 * phase_p) * (3.0 + jnp.cos(2.0 * inc))
        Bt_p = 2.0 * jnp.cos(2.0 * phase_p) * jnp.cos(inc)
        alpha_p = mc ** (5.0 / 3.0) / (dist * omega_p ** (1.0 / 3.0))
        rplus_p = alpha_p * (-At_p * jnp.cos(2.0 * psi)
                             + Bt_p * jnp.sin(2.0 * psi))
        rcross_p = alpha_p * (At_p * jnp.sin(2.0 * psi)
                              + Bt_p * jnp.cos(2.0 * psi))

        return fplus * (rplus_p - rplus) + fcross * (rcross_p - rcross)

    # freeze non-sampled arguments (house pattern: keyword-bound partial args
    # land in kwonlydefaults and are excluded by makedelay's argspec scan)
    frozen = {}
    if not q_search:
        frozen['q'] = 1.0
    if not spin:
        frozen['beta_so'] = 0.0
    frozen['log10_dl' if amplitude == 'h0' else 'log10_h0'] = None
    if pulsarterm is False:
        frozen['p_dist'] = 0.0
        frozen['phi_psr'] = 0.0
    elif pulsarterm == 'coherent':
        frozen['phi_psr'] = 0.0
    return functools.partial(delay_binary_pn, **frozen)
