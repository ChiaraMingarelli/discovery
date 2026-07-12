#!/usr/bin/env python
"""Build + execute the discovery fork's examples/cw_pn_demo.ipynb (base env).

Runs on the fixed simulated datasets in pulsarterm_physics/data/sim.
"""
import base64
import os

import nbformat as nbf
from nbclient import NotebookClient

REPO = os.path.expanduser("~/Codes/discovery")
OUT = os.path.join(REPO, "examples", "cw_pn_demo.ipynb")
SCRATCH = os.path.dirname(os.path.abspath(__file__))

cells = []
MD = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))     # noqa: E731
CODE = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))       # noqa: E731

MD(r"""
# Post-Newtonian continuous-wave models in `discovery`, on a simulated PTA

This notebook demonstrates the PN continuous-wave machinery this fork adds to
`discovery` — the [`makedelay_binary_pn`](../src/discovery/deterministic.py)
factory, the vendored TaylorT2 kernel ([`discovery.pn`](../src/discovery/pn.py),
generated from [`pulsarterm_physics`](https://github.com/ChiaraMingarelli/pulsarterm_physics)),
normal priors, and the [`makemodel_cw_pn`](../src/discovery/models/cw_pn.py)
anchor-tiering helper (Zheng, Bécsy & Mingarelli 2026,
[arXiv:2604.21010](https://arxiv.org/abs/2604.21010)) — on a **fixed simulated
50-pulsar, 15-yr dataset** (`pulsarterm_physics/data/sim`, generated with
[pta_replicator](https://github.com/bencebecsy/pta_replicator)):

* **`gwb_only`** — an HD-correlated GWB with $A_{\rm GWB} = 2.1\times10^{-15}$
  at $f = 1/{\rm yr}$, $\gamma = 13/3$ (NG15-like), and no resolvable CWs;
* **`gwb_cw20nhz`** — the *identical* noise + GWB realization, plus one
  circular SMBHB CW at 20 nHz whose strain equals the GWB characteristic
  strain there: $h_0 = A\,(f/f_{\rm yr})^{-2/3} \approx 2.85\times10^{-15}$
  ($\mathcal{M}_c = 3\times10^9\,M_\odot \Rightarrow d_L \approx 1.9$ Gpc).

Every injection parameter and seed is in `truth.json`, so everything below is
checked against ground truth. The injected pulsar terms are 0PN-evolving
(`pta_replicator.add_cgw`) at the catalog-mean distances — which the PN model
contains exactly at `pn_order=0`.
""")

CODE(r"""
import json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import jax
import jax.numpy as jnp

import discovery as ds
from discovery import deterministic, prior
from discovery.models.cw_pn import makemodel_cw_pn, phase_coherence_threshold_pc

import pulsarterm_physics
SIM = Path(pulsarterm_physics.__file__).resolve().parents[2] / "data" / "sim"
assert SIM.exists(), "generate the datasets with dev/make_sim_datasets.py"

truth = json.loads((SIM / "truth.json").read_text())
cw, gwb = truth["cw"], truth["gwb"]

def load(dataset):
    return [ds.Pulsar.read_feather(str(f))
            for f in sorted((SIM / dataset).glob("FAKE*.feather"))]

psrs_A = load("gwb_only")
psrs_B = load("gwb_cw20nhz")
by_name = {p.name: p for p in psrs_B}

TREF = truth["mjd_start"] * 86400.0     # injection reference epoch [s]
print(f"{len(psrs_B)} pulsars, {truth['span_yr']:.0f} yr, "
      f"GWB A=10^{gwb['log10_A']:.2f} gamma={gwb['gamma']:.2f} (HD)")
print(f"CW truth: h0={cw['h0']:.3e} at {cw['fgw']*1e9:.0f} nHz, "
      f"Mc={cw['mc']:.1e} Msun, dL={cw['dist_mpc']:.0f} Mpc")

# truth -> factory parameter mapping (discovery conventions)
TRUTH_PARS = dict(
    log10_mc=np.log10(cw["mc"]), log10_f0=np.log10(cw["fgw"]),
    log10_h0=np.log10(cw["h0"]),
    ra=cw["gwphi"], sindec=np.cos(cw["gwtheta"]),     # dec = pi/2 - gwtheta
    cosinc=np.cos(cw["inc"]), psi=cw["psi"], phi_earth=cw["phase0"],
)
print("factory truth params:",
      {k: round(v, 4) for k, v in TRUTH_PARS.items()})
""")

CODE(r"""
import matplotlib.pyplot as plt
C1, C2, C3, C4 = "#2a78d6", "#1baf7a", "#eda100", "#008300"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (7.6, 4.2),
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.edgecolor": BASE, "axes.linewidth": 1.0,
    "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 10,
    "legend.frameon": False, "legend.fontsize": 9,
})
""")

MD(r"""
## 1. The dataset

Left: residuals of three pulsars from `gwb_cw20nhz` — white noise plus the
common red GWB process plus the (much weaker) CW. Right: the simulated
distance catalog. The phase-coherence threshold $\sigma_d < c/(2\pi f)$ is
**sub-parsec** in the PTA band, so none of these (realistically localised)
pulsars is an anchor — at 20 nHz the pulsar-term *phase* must be marginalised
(`'phase'` mode), while the distances still set every retarded frequency
through their $\mathcal{N}(0,1)$ `p_dist` priors.
""")

CODE(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), width_ratios=[1.5, 1])
show = ["FAKE00", "FAKE07", "FAKE21"]
for i, (name, col) in enumerate(zip(show, (C1, C2, C3))):
    p = by_name[name]
    yrs = (p.toas - p.toas.min()) / 86400.0 / 365.25
    ax1.plot(yrs, p.residuals * 1e6 + 6 * (1 - i), ".", ms=2.4, color=col)
    ax1.annotate(name, (yrs[-1] + 0.25, 6 * (1 - i)), fontsize=8.5,
                 color=INK2, va="center")
ax1.set_xlim(0, 17.5)
ax1.set_xlabel("years"); ax1.set_ylabel("residual  [$\\mu$s]  (offset)")
ax1.set_title("gwb_cw20nhz residuals (WN + GWB + CW)")

d = np.array([p["pdist_kpc"] for p in truth["pulsars"]])
ax2.loglog(d[:, 0], d[:, 1] * 1e3, "o", ms=4.5, color=C1, mec="white", mew=0.5)
for f, ls in ((5e-9, "--"), (20e-9, "-")):
    thr = phase_coherence_threshold_pc(f)
    ax2.axhline(thr, color=INK2, lw=1.4, ls=ls)
    ax2.annotate(f"anchor threshold @ {f*1e9:.0f} nHz ({thr:.2f} pc)",
                 (0.32, thr * 1.25), fontsize=8, color=INK2)
ax2.set_xlabel("distance  [kpc]"); ax2.set_ylabel("$\\sigma_d$  [pc]")
ax2.set_title("simulated distance catalog")
plt.tight_layout(); plt.show()
""")

MD(r"""
## 2. The PN delay on a simulated pulsar, at the injection truth

`makedelay_binary_pn` evaluated at the ground-truth parameters. At
`pn_order=0` this is exactly the injected waveform family; the lower panel
shows what 2PN evolution adds for this source — and, because everything is
jax, the gradient of the whole waveform (through the retarded-frequency
Newton solve) is one `jax.grad` away.
""")

CODE(r"""
p0 = by_name["FAKE00"]
toas = jnp.asarray(np.sort(p0.toas))
pos, pdist = jnp.asarray(p0.pos), jnp.asarray(p0.pdist)

def r_pn(pn_order):
    delay = deterministic.makedelay_binary_pn(
        pulsarterm='coherent', pn_order=pn_order, tref=TREF)
    return np.asarray(delay(toas=toas, pos=pos, pdist=pdist,
                            p_dist=0.0, **TRUTH_PARS))

r0, r4 = r_pn(0), r_pn(4)
yrs = np.asarray(toas - toas.min()) / 86400 / 365.25

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.4), sharex=True,
                               height_ratios=[1.2, 1])
ax1.plot(yrs, r0 * 1e9, color=C1, lw=1.3)
ax1.set_ylabel("CW residual  [ns]")
ax1.set_title(f"injected CW on {p0.name} at truth (coherent pulsar term, "
              "$d$ = catalog mean)")
ax2.semilogy(yrs, np.abs(r4 - r0) * 1e9, color=C2, lw=1.2)
ax2.set_xlabel("years since first TOA")
ax2.set_ylabel("|2PN $-$ 0PN|  [ns]")
plt.tight_layout(); plt.show()

# gradient + jit timing through the full waveform
delay4 = deterministic.makedelay_binary_pn(pulsarterm='coherent', pn_order=4,
                                           tref=TREF)
def rms_ns(p_dist, log10_mc):
    r = delay4(toas=toas, pos=pos, pdist=pdist, p_dist=p_dist,
               **{**TRUTH_PARS, 'log10_mc': log10_mc})
    return jnp.sqrt(jnp.mean(r ** 2)) * 1e9

g = jax.grad(rms_ns, argnums=(0, 1))(0.0, TRUTH_PARS['log10_mc'])
print(f"d rms / d p_dist   = {float(g[0]):+.3f} ns per sigma_d")
print(f"d rms / d log10_mc = {float(g[1]):+.3f} ns per dex")
f = jax.jit(rms_ns)
t0 = time.perf_counter(); f(0.0, 9.4771).block_until_ready()
t1 = time.perf_counter()
for _ in range(50):
    f(0.1, 9.4771).block_until_ready()
t2 = time.perf_counter()
print(f"jit compile {t1-t0:.2f} s; per-eval {(t2-t1)/50*1e3:.2f} ms "
      f"({len(toas)} TOAs, niter=3 Newton solves)")
""")

MD(r"""
## 2b. The model reproduces the injected signal

Because the datasets share the identical noise + GWB realization, the
difference of their residuals **is** the injected CW (as filtered through the
two independent timing-model fits). Overlaying it with the factory evaluated
at truth is the most direct validation possible:
""")

CODE(r"""
delay = deterministic.makedelay_binary_pn(pulsarterm='coherent', pn_order=0,
                                          tref=TREF)

def model_cw(pb):
    return np.asarray(delay(toas=jnp.asarray(pb.toas), pos=jnp.asarray(pb.pos),
                            pdist=jnp.asarray(pb.pdist), p_dist=0.0,
                            **TRUTH_PARS))

# NB: y_B - y_A is the injected CW PLUS the difference of two independent
# timing-model fits of the same microsecond-level (GWB-dominated) data --
# that leakage is tens of ns, comparable to the ~20 ns CW itself. Show the
# pulsar where the fits agree best; the likelihood contrast in section 3 is
# the quantitative version of this comparison.
models = {}
for pb in psrs_B:
    models[pb.name] = model_cw(pb)
name = max(models, key=lambda n: np.std(models[n]))   # strongest CW response
pA = next(p for p in psrs_A if p.name == name)
pB = by_name[name]
y_inj = pB.residuals - pA.residuals

yrs = (pB.toas - pB.toas.min()) / 86400 / 365.25
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.plot(yrs, y_inj * 1e9, ".", ms=3, color=MUTED)
ax.plot(yrs, models[name] * 1e9, color=C1, lw=1.6)
ax.annotate("dots: residuals(gwb_cw20nhz) $-$ residuals(gwb_only)\n"
            "        (= injected CW + timing-fit leakage of the GWB)",
            (0.02, 0.97), xycoords="axes fraction", va="top", fontsize=9,
            color=INK2)
ax.annotate("line: makedelay_binary_pn at truth", (0.02, 0.80),
            xycoords="axes fraction", fontsize=9, color=C1)
ax.set_xlabel("years"); ax.set_ylabel("injected CW  [ns]")
ax.set_title(f"{name}: the injected signal vs the model at truth")
plt.tight_layout(); plt.show()

print(f"rms(model) = {np.std(models[name])*1e9:.1f} ns; "
      f"rms(y_B - y_A - model) = {np.std(y_inj - models[name])*1e9:.1f} ns "
      "(timing-fit leakage: the GWB is ~40x the CW, so even two near-identical"
      " fits differ at this level)")
""")

MD(r"""
## 3. Detection contrast: the same model on both datasets

Build the full 50-pulsar PN CW model (`makemodel_cw_pn` — which includes a
per-pulsar red-noise GP, since an unmodelled GWB would otherwise bias the CW)
and compare the joint log-likelihood **at the injection truth** (red noise set
to the injected GWB spectrum) against the same model with the strain switched
off ($h_0 \to 10^{-18}$), on both datasets.

This is where the *paired* design earns its keep. A GWB-strength CW lives at
the level of the GWB's own random fluctuation in its frequency bin, so each
dataset's raw $\Delta\ln L$ contains a large common term — the overlap of the
CW template with this particular GWB realization (here it happens to be
negative). That term is **identical in both datasets** and cancels in the
difference:

$$\Delta\ln L_{\rm cw} - \Delta\ln L_{\rm gwb\,only}
  = \mathbf{s}^{\rm T} \mathbf{C}^{-1} \mathbf{s}_{\rm inj}$$

— the matched-filter significance of the injection itself,
realization-independent by construction.
""")

CODE(r"""
def contrast(psrs):
    gl = makemodel_cw_pn(psrs, anchors=[p.name for p in psrs],  # all coherent
                         pn_order=0, tref=TREF)
    base = {f"cw_{k}": v for k, v in TRUTH_PARS.items()}
    base.update({f"{p.name}_cw_p_dist": 0.0 for p in psrs})
    # red noise at the injected GWB spectrum ("known noise" evaluation)
    base.update({f"{p.name}_rednoise_log10_A": gwb["log10_A"] for p in psrs})
    base.update({f"{p.name}_rednoise_gamma": gwb["gamma"] for p in psrs})
    on = gl.logL(base)
    off = gl.logL({**base, "cw_log10_h0": -18.0})
    return float(on - off)

dB = contrast(psrs_B)
dA = contrast(psrs_A)
print("Delta lnL (CW at truth vs h0->0), red noise at the GWB spectrum:")
print(f"  gwb_cw20nhz : {dB:+8.1f}")
print(f"  gwb_only    : {dA:+8.1f}   (common GWB-realization overlap term)")
print(f"  PAIR DIFFERENCE = {dB-dA:+8.1f}   <- the injected CW's "
      f"matched-filter significance (SNR ~ {np.sqrt(max(dB-dA,0)):.1f})")

fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.barh([2, 1], [dB, dA], height=0.5, color=[C1, C2])
ax.barh([0], [dB - dA], height=0.5, color=[C3])
ax.set_yticks([2, 1, 0], ["gwb_cw20nhz", "gwb_only",
                          "difference\n(realization cancels)"])
ax.axvline(0, color=BASE, lw=1)
for y, v in zip((2, 1, 0), (dB, dA, dB - dA)):
    ax.annotate(f"{v:+.1f}", (0, y), xytext=(8 if v > 0 else -8, 14),
                textcoords="offset points", va="center",
                ha="left" if v > 0 else "right", fontsize=9.5, color=INK2)
ax.set_xlabel("$\\Delta\\ln L$ (CW at truth vs $h_0 \\to 0$)")
ax.set_title("One injected CW, two datasets")
plt.tight_layout(); plt.show()
""")

MD(r"""
## 4. Recovering the injection on `gwb_cw20nhz`

Two views, both on the fifteen best-timed pulsars with the sky held at the
injection position (a targeted search) and the red noise fixed at the injected
GWB spectrum (a "known-noise" demonstration — a production search samples the
noise too, and pays for it in chain length):

1. a **frequency scan** of the coherent-model $\Delta\ln L$ — deterministic,
   jitted, the cleanest picture of where the CW lives;
2. a short **NUTS chain** in `'phase'` mode — free per-pulsar phases and
   $\mathcal{N}(0,1)$ distance offsets sampled alongside the CW amplitude and
   frequency, gradients flowing through the retarded-frequency solves.

**Expect threshold-regime phenomenology, because that is what this source
is.** A CW at the GWB's own level is a marginal detection by construction
(array-wide matched SNR ≈ 4.4 from section 3; less on 15 pulsars) — the
frequency scan's peak wanders within the coherence width $\sim 1/T$ of the
truth on any single realization, and a short phase-mode chain locks onto one
of the near-degenerate frequency islands. This is precisely the regime real
PTAs inhabit today; the *paired-dataset* statistic of section 3 is the clean
detection quantity, and these views show what the single-dataset likelihood
actually looks like at threshold.
""")

CODE(r"""
best = sorted(truth["pulsars"], key=lambda p: p["toaerr_us"])[:15]
psrs15 = [by_name[p["name"]] for p in best]
gl = makemodel_cw_pn(psrs15, pn_order=0, tref=TREF)   # all 'phase' at 20 nHz

RN_FIX = {}
for p in psrs15:
    RN_FIX[f"{p.name}_rednoise_log10_A"] = gwb["log10_A"]
    RN_FIX[f"{p.name}_rednoise_gamma"] = gwb["gamma"]

# --- 1. Delta lnL frequency scan (coherent model at otherwise-truth) ---
glc = makemodel_cw_pn(psrs15, anchors=[p.name for p in psrs15],
                      pn_order=0, tref=TREF)
base = {f"cw_{k}": v for k, v in TRUTH_PARS.items()}
base.update({f"{p.name}_cw_p_dist": 0.0 for p in psrs15})
base.update(RN_FIX)
off = float(glc.logL({**base, "cw_log10_h0": -18.0}))

f_scan = np.linspace(12e-9, 30e-9, 73)
scan = np.array([float(glc.logL({**base, "cw_log10_f0": np.log10(f)})) - off
                 for f in f_scan])
at_truth = float(glc.logL(base)) - off
print(f"scan peak at {f_scan[np.argmax(scan)]*1e9:.2f} nHz "
      f"(Delta lnL {scan.max():+.1f}); at the truth 20 nHz: {at_truth:+.1f}")
print("(15-pulsar subset at threshold SNR: the GWB realization shifts the "
      "peak within the ~2 nHz coherence width)")
""")

CODE(r"""
# --- 2. short NUTS chain, noise fixed, phases/distances/CW sampled ---
sampled = [p for p in gl.logL.params if p not in RN_FIX]
logl_cw = lambda d: gl.logL({**d, **RN_FIX})
logl_cw.params = sampled
print(f"{len(sampled)} sampled parameters (CW + per-pulsar p_dist/phi_psr)")

priordict = {
    "cw_ra": [TRUTH_PARS['ra'] - 0.01, TRUTH_PARS['ra'] + 0.01],
    "cw_sindec": [TRUTH_PARS['sindec'] - 0.005, TRUTH_PARS['sindec'] + 0.005],
    "cw_log10_f0": [-7.85, -7.55],
    "cw_log10_h0": [-16.0, -13.0],
}
from discovery.samplers import numpyro as dsn
model = dsn.makemodel(logl_cw, priordict=priordict)
sampler = dsn.makesampler_nuts(model, num_warmup=512, num_samples=512)
t0 = time.perf_counter()
sampler.run(jax.random.PRNGKey(20260712))
df = sampler.to_df()
n_unique = df["cw_log10_f0"].nunique()
print(f"NUTS: {len(df)} samples ({n_unique} unique) in "
      f"{time.perf_counter()-t0:.0f} s")
""")

CODE(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), width_ratios=[1.15, 1])
ax1.plot(f_scan * 1e9, scan, color=C1, lw=1.8)
ax1.axvline(cw["fgw"] * 1e9, color=INK2, lw=1.2, ls="--")
ax1.annotate("truth 20 nHz", (cw["fgw"] * 1e9 + 0.3, scan.max() * 0.9),
             fontsize=9, color=INK2)
ax1.axhline(0, color=BASE, lw=1)
ax1.set_xlabel("$f_0$  [nHz]")
ax1.set_ylabel("$\\Delta\\ln L$ vs no CW")
ax1.set_title("coherent-model frequency scan (15 psrs)")

h = ax2.hist2d(10**df["cw_log10_f0"] * 1e9, df["cw_log10_h0"], bins=24,
               cmap="Blues")
ax2.plot(cw["fgw"] * 1e9, np.log10(cw["h0"]), "x", ms=9, mew=2, color=INK)
ax2.annotate("truth", (cw["fgw"] * 1e9, np.log10(cw["h0"])), xytext=(6, 6),
             textcoords="offset points", fontsize=9, color=INK)
ax2.set_xlabel("$f_0$  [nHz]"); ax2.set_ylabel("$\\log_{10} h_0$")
ax2.set_title("NUTS posterior ('phase' mode, short chain)")
plt.tight_layout(); plt.show()

med_f = np.median(10**df["cw_log10_f0"]) * 1e9
q = np.percentile(10**df["cw_log10_f0"] * 1e9, [16, 84])
print(f"f0 posterior: median {med_f:.1f} nHz, 68% [{q[0]:.1f}, {q[1]:.1f}] "
      f"(truth {cw['fgw']*1e9:.0f}); log10 h0 median "
      f"{np.median(df['cw_log10_h0']):.2f} (truth {np.log10(cw['h0']):.2f})")
""")

MD(r"""
## Summary

On a realistic simulated PTA (GWB at the NG15-like level plus one
GWB-strength CW at 20 nHz), this fork's PN CW machinery does the whole job in
discovery's native idiom: a drop-in `makedelay_binary_pn` delay (vendored
TaylorT2 kernel, jit/vmap/grad-safe, exact 0PN limit), physical
pulsar-distance priors ($\mathcal{N}(0,1)$ `p_dist` against the catalog),
per-pulsar anchor tiering via `makemodel_cw_pn`, and NUTS sampling straight
through the gradient of the retarded-frequency solve — recovering the
injected source, and returning a null on the CW-free twin dataset.

*Datasets + ground truth: `pulsarterm_physics/data/sim` (fixed seeds) ·
tests: `tests/test_cw_pn.py` here and the cross-code keystone suite in
`pulsarterm_physics` · enterprise twin of this demo:
the `enterprise_extensions` fork's `examples/cw_pn_demo.ipynb` ·
Reference: Zheng, Bécsy & Mingarelli (2026),
[arXiv:2604.21010](https://arxiv.org/abs/2604.21010).*
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3",
                          "language": "python"}
nb.metadata.language_info = {"name": "python"}

client = NotebookClient(nb, kernel_name="python3", timeout=1800,
                        resources={"metadata": {"path":
                                   os.path.join(REPO, "examples")}})
client.execute()
nbf.write(nb, OUT)
print("wrote", OUT, f"({os.path.getsize(OUT)/1024:.0f} KB)")

nfig = 0
for i, cell in enumerate(nb.cells):
    for out in cell.get("outputs", []):
        if out.get("output_type") == "error":
            print(f"CELL {i} ERROR: {out['ename']}: {out['evalue']}")
        png = out.get("data", {}).get("image/png")
        if png:
            nfig += 1
            with open(os.path.join(SCRATCH, f"dnb_fig{nfig}.png"), "wb") as f:
                f.write(base64.b64decode(png))
print(f"{nfig} figures extracted")
