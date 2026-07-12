"""Post-Newtonian continuous-wave model with per-pulsar anchor tiering
(Zheng, Becsy & Mingarelli 2026, arXiv:2604.21010).

``makemodel_cw_pn`` assembles a GlobalLikelihood whose CW delay is the PN
factory ``deterministic.makedelay_binary_pn``, choosing the pulsar-term phase
treatment per pulsar: a pulsar whose catalog distance uncertainty beats the
phase-coherence threshold sigma_d < c / (2 pi f_ref) (an "anchor") gets the
``'coherent'`` mode -- its pulsar-term phase is derived from the sampled
distance, so the accumulated PN cycle budget is observable -- while every
other pulsar gets the ``'phase'`` mode (free phase, distance still sets the
retarded frequency; smooth and NUTS-friendly). Anchor-ness depends on the
searched frequency, so the classification is made at one reference frequency
and exposed on the returned likelihood as ``pn_anchor_info`` (name -> bool);
pass an explicit ``anchors`` list of pulsar names to override.
"""

import numpy as np

from .. import const
from .. import deterministic
from .. import likelihood
from .. import signals


def phase_coherence_threshold_pc(f_ref):
    """Max distance uncertainty [pc] for pulsar-term phase coherence at
    GW frequency ``f_ref``: sigma_d < c / (2 pi f)."""
    return const.c / (2.0 * np.pi * f_ref) / const.pc


def makemodel_cw_pn(psrs, anchors=None, f_ref=1e-8, pn_order=4, spin=False,
                    q_search=False, amplitude='h0', niter=3,
                    tref=86400.0 * 51544.5, name='cw', rn_components=30):
    """PN CW model over ``psrs`` with the per-pulsar anchor decision.

    Source parameters (``cw_log10_mc``, ``cw_log10_f0``, sky, ``cw_beta_so``
    if ``spin``, ``cw_q`` if ``q_search``, ...) are shared across pulsars;
    ``{psr}_cw_p_dist`` (and ``{psr}_cw_phi_psr`` for non-anchors) are
    per-pulsar. White noise uses each pulsar's ``noisedict`` when present,
    else the simple measurement noise; each pulsar also gets a power-law
    red-noise Fourier GP with ``rn_components`` modes (0 disables it) —
    intrinsic red noise or an unmodelled GWB otherwise biases the CW.
    Returns a :class:`likelihood.GlobalLikelihood` with ``pn_anchor_info``
    and ``pn_anchor_f_ref`` attached.
    """
    shared = ['log10_mc', 'q', 'beta_so', 'log10_f0',
              'log10_h0' if amplitude == 'h0' else 'log10_dl',
              'ra', 'sindec', 'cosinc', 'psi', 'phi_earth']
    common = [f'{name}_{arg}' for arg in shared]
    thresh_pc = phase_coherence_threshold_pc(f_ref)

    classification, psls = {}, []
    for psr in psrs:
        if anchors is not None:
            is_anc = psr.name in anchors
        else:
            sigma_pc = float(np.asarray(psr.pdist)[1]) * 1e3   # kpc -> pc
            is_anc = bool(sigma_pc < thresh_pc)
        classification[psr.name] = is_anc

        delay = deterministic.makedelay_binary_pn(
            pulsarterm='coherent' if is_anc else 'phase',
            pn_order=pn_order, spin=spin, q_search=q_search,
            amplitude=amplitude, niter=niter, tref=tref)

        noisedict = getattr(psr, 'noisedict', None)
        noise = (signals.makenoise_measurement(psr, noisedict) if noisedict
                 else signals.makenoise_measurement_simple(psr))

        parts = [
            psr.residuals,
            noise,
            signals.makegp_timing(psr, svd=True),
            signals.makedelay(psr, delay, common=common, name=name),
        ]
        if rn_components:
            parts.append(signals.makegp_fourier(psr, signals.powerlaw,
                                                rn_components,
                                                name='rednoise'))
        psls.append(likelihood.PulsarLikelihood(parts))

    gl = likelihood.GlobalLikelihood(psls)
    gl.pn_anchor_info = classification
    gl.pn_anchor_f_ref = f_ref
    return gl
