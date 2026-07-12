"""Tests for the post-Newtonian continuous-wave model
(deterministic.makedelay_binary_pn, the vendored discovery.pn kernel, the
normal-prior extension, and models.cw_pn.makemodel_cw_pn).

Follows the solar-delay suite pattern (test_matrix.py): real NG15yr feather
pulsars, PulsarLikelihood assembly, finite log-likelihoods — plus the
jit/grad checks the JAX CW model owes, and a regenerate-and-diff staleness
check against the pulsarterm_physics source of truth (skipped when that
package is absent).
"""

import glob
import inspect
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import discovery as ds
from discovery import deterministic, prior
from discovery.models.cw_pn import makemodel_cw_pn, phase_coherence_threshold_pc

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CW_SHARED = ('log10_mc', 'q', 'beta_so', 'log10_f0', 'log10_h0',
             'ra', 'sindec', 'cosinc', 'psi', 'phi_earth')
P = dict(log10_mc=9.0, q=0.8, beta_so=5.0, log10_f0=-8.0, log10_h0=-14.0,
         ra=1.5, sindec=0.3, cosinc=0.4, psi=0.7, phi_earth=2.2,
         p_dist=0.5, phi_psr=1.3)


@pytest.fixture(scope="module")
def psr():
    f = sorted(glob.glob(str(DATA_DIR / "*-B1855+09.feather")))[0]
    return ds.Pulsar.read_feather(f)


@pytest.fixture(scope="module")
def psr2():
    f = sorted(glob.glob(str(DATA_DIR / "*-B1937+21.feather")))[0]
    return ds.Pulsar.read_feather(f)


def sampled_args(delay):
    spec = inspect.getfullargspec(delay)
    args = spec.args + [a for a in spec.kwonlyargs
                        if a not in (spec.kwonlydefaults or {})]
    return {a for a in args if a not in ('toas', 'pos', 'pdist')}


# --------------------------------------------------------------------------- #
# vendored kernel
# --------------------------------------------------------------------------- #

def test_pn_kernel_is_current():
    """Regenerate-and-diff staleness check against pulsarterm_physics."""
    pp = pytest.importorskip("pulsarterm_physics")
    dev = Path(pp.__file__).resolve().parents[2] / "dev"
    if not (dev / "export_discovery_pn.py").exists():
        pytest.skip("pulsarterm_physics exporter not available")
    import sys
    sys.path.insert(0, str(dev))
    try:
        import export_discovery_pn
    finally:
        sys.path.pop(0)
    pn_path = Path(deterministic.__file__).parent / "pn.py"
    assert pn_path.read_text() == export_discovery_pn.build(), (
        "discovery/pn.py is stale — regenerate with pulsarterm_physics's "
        "dev/export_discovery_pn.py")


# --------------------------------------------------------------------------- #
# the factory
# --------------------------------------------------------------------------- #

def test_factory_argument_contract():
    """Frozen options never become sampled parameters."""
    delay = deterministic.makedelay_binary_pn(pulsarterm='phase', spin=True,
                                              q_search=True)
    assert sampled_args(delay) == set(CW_SHARED) | {'p_dist', 'phi_psr'}

    delay = deterministic.makedelay_binary_pn(pulsarterm='coherent',
                                              spin=False, q_search=False,
                                              amplitude='dl')
    assert sampled_args(delay) == ({'log10_mc', 'log10_f0', 'log10_dl', 'ra',
                                    'sindec', 'cosinc', 'psi', 'phi_earth',
                                    'p_dist'})

    delay = deterministic.makedelay_binary_pn(pulsarterm=False)
    assert sampled_args(delay) == {'log10_mc', 'log10_f0', 'log10_h0', 'ra',
                                   'sindec', 'cosinc', 'psi', 'phi_earth'}


@pytest.mark.parametrize("mode", [False, 'phase', 'coherent'])
def test_factory_matches_pulsarterm_adapter(mode, psr):
    """The in-repo factory (vendored pn.py + fpc_cosmu_fast) is numerically
    identical to the pulsarterm_physics adapter it was derived from."""
    pp_disc = pytest.importorskip("pulsarterm_physics.adapters.discovery")

    kw = {k: P[k] for k in CW_SHARED}
    if mode == 'phase':
        kw.update(p_dist=P['p_dist'], phi_psr=P['phi_psr'])
    elif mode == 'coherent':
        kw.update(p_dist=P['p_dist'])
    toas = jnp.asarray(np.sort(np.asarray(psr.toas)))
    pos = jnp.asarray(psr.pos)
    pdist = jnp.asarray(psr.pdist)

    ours = deterministic.makedelay_binary_pn(pulsarterm=mode, pn_order=4,
                                             spin=True, q_search=True)
    theirs = pp_disc.makedelay_binary_pn(pulsarterm=mode, pn_order=4,
                                         spin=True, q_search=True)
    r1 = np.asarray(ours(toas=toas, pos=pos, pdist=pdist, **kw))
    r2 = np.asarray(theirs(toas=toas, pos=pos, pdist=pdist, **kw))
    assert np.max(np.abs(r1 - r2)) < 1e-10 * np.max(np.abs(r2))


# --------------------------------------------------------------------------- #
# likelihood plumbing (solar-suite pattern)
# --------------------------------------------------------------------------- #

def _psl(psr, mode='phase'):
    delay = deterministic.makedelay_binary_pn(pulsarterm=mode, pn_order=4,
                                              spin=True, q_search=True)
    common = [f'cw_{a}' for a in CW_SHARED]
    return ds.PulsarLikelihood([
        psr.residuals,
        ds.makenoise_measurement(psr, psr.noisedict),
        ds.makegp_timing(psr, svd=True),
        ds.makedelay(psr, delay, common=common, name='cw'),
    ])


def test_pulsar_likelihood_finite_and_differentiable(psr):
    psl = _psl(psr)
    names = psl.logL.params
    assert f'{psr.name}_cw_p_dist' in names
    assert f'{psr.name}_cw_phi_psr' in names

    np.random.seed(42)
    p0 = ds.sample_uniform(names)          # draws the N(0,1) p_dist too
    val = psl.logL(p0)
    assert np.isfinite(val)

    # gradient of the full likelihood through the PN delay
    grad = jax.grad(lambda d: psl.logL(d))(
        {k: jnp.asarray(v) for k, v in p0.items()})
    for k, g in grad.items():
        assert np.all(np.isfinite(np.asarray(g))), f"non-finite grad for {k}"

    # jit consistency
    val_jit = jax.jit(psl.logL)(p0)
    assert np.isclose(float(val), float(val_jit), rtol=1e-10)


# --------------------------------------------------------------------------- #
# priors
# --------------------------------------------------------------------------- #

def test_normal_prior_plumbing(psr):
    # p_dist matches the standardized-normal priordict entry
    rng = prior.getprior_uniform(f'{psr.name}_cw_p_dist')
    assert isinstance(rng, dict) and rng["norm"] == (0.0, 1.0)

    # logprior is the correct Gaussian (up to the constant, checked exactly)
    lp = prior.makelogprior_uniform([f'{psr.name}_cw_p_dist'])
    x1 = lp({f'{psr.name}_cw_p_dist': 0.0})
    x2 = lp({f'{psr.name}_cw_p_dist': 2.0})
    assert np.isclose(float(x1 - x2), 2.0)   # -0.5*(0^2 - 2^2) = +2

    # sample_uniform draws from the normal
    np.random.seed(1)
    draws = prior.sample_uniform([f'{psr.name}_cw_p_dist'], n=4000)
    d = draws[f'{psr.name}_cw_p_dist']
    assert abs(np.mean(d)) < 0.1 and abs(np.std(d) - 1.0) < 0.05

    # the uniform logit transform refuses normal-priored params loudly
    class FakeFunc:
        params = [f'{psr.name}_cw_p_dist']
    with pytest.raises(NotImplementedError):
        prior.makelogtransform_uniform(FakeFunc)


# --------------------------------------------------------------------------- #
# the model helper
# --------------------------------------------------------------------------- #

def test_makemodel_cw_pn(psr, psr2):
    psrs = [psr, psr2]

    # automatic classification: neither NG15yr pulsar anchors at 10 nHz
    gl = makemodel_cw_pn(psrs, f_ref=1e-8, spin=True, q_search=True)
    assert gl.pn_anchor_info == {psr.name: False, psr2.name: False}
    assert phase_coherence_threshold_pc(1e-8) < 1.0   # sub-pc threshold
    names = set(gl.logL.params)
    for p in psrs:
        assert f'{p.name}_cw_p_dist' in names
        assert f'{p.name}_cw_phi_psr' in names
        assert f'{p.name}_rednoise_log10_A' in names   # per-psr red noise GP
    for shared in ('cw_log10_mc', 'cw_beta_so', 'cw_q', 'cw_log10_f0'):
        assert shared in names

    # anchor override: coherent pulsar loses its free phase
    gl2 = makemodel_cw_pn(psrs, anchors=[psr.name], spin=True, q_search=True)
    assert gl2.pn_anchor_info[psr.name] is True
    names2 = set(gl2.logL.params)
    assert f'{psr.name}_cw_p_dist' in names2
    assert f'{psr.name}_cw_phi_psr' not in names2
    assert f'{psr2.name}_cw_phi_psr' in names2

    # finite joint likelihood
    np.random.seed(7)
    p0 = ds.sample_uniform(gl.logL.params)
    assert np.isfinite(gl.logL(p0))


# --------------------------------------------------------------------------- #
# NUTS smoke (numpyro)
# --------------------------------------------------------------------------- #

def test_nuts_smoke(psr):
    """The 'phase'-mode model compiles and takes NUTS steps with the normal
    p_dist prior on the direct numpyro path. Tiny run — a plumbing smoke, not
    an inference test."""
    pytest.importorskip("numpyro")
    from discovery.samplers import numpyro as dsn

    psl = _psl(psr)
    model = dsn.makemodel(psl.logL)
    sampler = dsn.makesampler_nuts(model, num_warmup=32, num_samples=32,
                                   num_chains=1)
    sampler.run(jax.random.PRNGKey(0))
    df = sampler.to_df()
    assert len(df) == 32
    assert f'{psr.name}_cw_p_dist' in df.columns
    assert np.all(np.isfinite(df[f'{psr.name}_cw_p_dist']))
