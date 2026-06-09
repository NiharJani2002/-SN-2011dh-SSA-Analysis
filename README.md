# SN 2011dh SSA Analysis

This script reproduces and extends the synchrotron self-absorption (SSA) analysis of the radio light curves of **SN 2011dh** from Yadav, Ray & Chakraborti (2016).

It includes:

- corrected observational data handling,
- a baseline SSA light-curve fit,
- Bayesian posterior sampling with MCMC,
- physical parameter derivations,
- two research extensions:
  - **TV-SSA**: time-variable shock deceleration index,
  - **SSA + FFA**: SSA with external free-free absorption,
- statistical comparisons,
- publication-style diagnostic plots.

---

## What the script does

### 1) Loads and prepares the observational data
The script defines GMRT radio measurements at:
- **325 MHz**
- **610 MHz**
- **1280 MHz**

It also constructs a **1280 MHz anchor point** using the Krauss et al. SED model.

The observational uncertainties are combined using:

\[
\sigma_{\text{total}} = \sqrt{\sigma_{\text{img}}^2 + (0.1F)^2}
\]

---

### 2) Fits the standard SSA model
The baseline SSA light curve is modeled with:

\[
F(t) = F_{\mathrm{op}} \cdot 1.582 \cdot \left(\frac{t}{t_p}\right)^a
\left[1 - \exp\left(-\left(\frac{t}{t_p}\right)^{-(a+b)}\right)\right]
\]

with:

\[
a = 2m + 0.5,\qquad b = \frac{p + 5 - 6m}{2}
\]

The script fits:
- **peak flux** \(F_{\mathrm{op}}\)
- **time of peak** \(t_p\)

using:
- SciPy `curve_fit`
- PyTorch Adam optimization
- MCMC posterior sampling with `emcee`

---

### 3) Derives physical shock properties
Using the fitted SSA parameters, the script estimates:
- shock radius \(R_p\)
- magnetic field \(B_p\)
- mass-loss parameter \(A^*\)
- mass-loss rate \(\dot{M}\)

These are based on standard SSA / Chevalier-style formulae.

---

### 4) Runs statistical checks
The script performs:
- chi-squared analysis,
- F-test,
- AIC / BIC comparison,
- residual normality checks,
- bootstrap confidence intervals,
- sensitivity tests for \(m\), \(p\), and \(\epsilon_B\).

---

### 5) Implements two extensions

#### Extension 1: TV-SSA
A time-variable deceleration model where the shock index \(m\) transitions from an early value to a late value around a break time.

This is meant to capture possible changes in the shock evolution across the observed time span.

#### Extension 2: SSA + FFA
A combined model where the SSA light curve is attenuated by external free-free absorption:

\[
F(\nu,t) = F_{\mathrm{SSA}}(t)\exp(-\tau_{\mathrm{FFA}})
\]

with frequency- and time-dependent FFA optical depth.

---

### 6) Generates a multi-panel figure
The script saves a publication-style summary plot:

**`sn2011dh_ssa_analysis.png`**

This figure includes:
- 1280 MHz fit,
- 610 MHz fit,
- MCMC posterior,
- radius evolution,
- magnetic field evolution,
- mass-loss parameter evolution,
- \(L_{\mathrm{op}}\) vs \(\nu_p t_p\),
- TV-SSA comparison,
- SSA+FFA comparison,
- residuals,
- loss curves.

---

## Main modules used

- `torch`
- `numpy`
- `scipy.optimize`
- `scipy.stats`
- `emcee`
- `matplotlib`

---

## Script structure

### Classes
- `SSAModel`
- `PhysicalDerivations`
- `TVSSAModel`
- `SSAFFAModel`

### Key functions
- `krauss_sed_at`
- `sigma_total`
- `ssa_np`
- `fit_scipy`
- `fit_pytorch`
- `log_post`
- `run_mcmc`
- `fit_tvsssa`
- `fit_ssa_ffa_joint`
- `abs_chi2`
- `ssa_curve`
- `Lop_nuptp`

---

## Output
When run, the script prints:
- data summary,
- fit results for each band,
- MCMC summary,
- physical parameters,
- statistical comparison results,
- sensitivity analysis,
- final summary table.

It also saves:
- **`sn2011dh_ssa_analysis.png`**

---

## Requirements

Install the dependencies before running:

```bash
pip install torch numpy scipy emcee matplotlib
```

If you are using a GPU-enabled environment, install the matching PyTorch build for your system.

---

## How to run

Save the script as something like:

```bash
sn2011dh_ssa_analysis.py
```

Then run:

```bash
python sn2011dh_ssa_analysis.py
```

---

## Notes

- The script is written to run as a standalone analysis pipeline.
- It uses double precision (`float64`) for the optimization steps.
- Matplotlib is configured with the `Agg` backend so figure generation works in headless environments.
- Random seeds are fixed for reproducibility.

---

## Expected scientific interpretation

The script is designed to compare:
- a standard constant-`m` SSA model,
- a shock-evolution model with variable deceleration,
- and an SSA model with external absorption.

This makes it useful for studying whether the radio data are better explained by:
- pure SSA,
- evolving shock dynamics,
- or additional free-free absorption in the circumstellar medium.

---

## License
MIT LICENSE 
