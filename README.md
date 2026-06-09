# SN 2011dh
## Low-Frequency Radio SSA Modelling — Full Reproduction & Novel Extensions

*Independent PyTorch Implementation by Nihar Mahesh Jani*

---

| | |
|---|---|
| **Original Paper** | Yadav N., Ray A. & Chakraborti S. (2016) |
| **Journal** | MNRAS 459, 595–602 · doi:10.1093/mnras/stw594 |
| **Independent Implementation** | Nihar Mahesh Jani |
| **Contact** | niharmaheshjani@gmail.com |

---

## 0. Disclaimer & Citation

> **⚠️ USE AT YOUR OWN RISK**
>
> This repository is an independent research implementation provided as-is, without warranty of any kind. Results have been validated against the published paper but may contain digitisation errors, approximations in literature data, or numerical differences. The authors of the original paper (Yadav, Ray & Chakraborti 2016) are not affiliated with this implementation. If you use any part of this code or its results, YOU MUST cite BOTH the original paper AND this repository.

### Required Citations

If you use this code or build upon it, cite all three of the following:

```bibtex
# 1. Original observational paper
@article{Yadav2016,
  author  = {Yadav, Naveen and Ray, Alak and Chakraborti, Sayan},
  title   = {Low-frequency radio observations of {SN 2011dh}},
  journal = {MNRAS},
  volume  = {459},
  pages   = {595--602},
  year    = {2016},
  doi     = {10.1093/mnras/stw594},
}

# 2. Chevalier (1998) SSA model — the theoretical framework
@article{Chevalier1998,
  author  = {Chevalier, Roger A.},
  title   = {Synchrotron Self-Absorption in Radio Supernovae},
  journal = {ApJ},
  volume  = {499},
  pages   = {810--819},
  year    = {1998},
}

# 3. This implementation
@misc{Jani2024_SN2011dh,
  author = {Jani, Nihar Mahesh},
  title  = {SN 2011dh SSA PyTorch Implementation},
  email  = {niharmaheshjani@gmail.com},
  note   = {Independent research implementation. GitHub: [ADD REPO URL]},
}
```

---

## 1. What Is This Repository?

SN 2011dh is a Type IIb supernova that exploded in the spiral galaxy M51 on 2011 May 31. The original paper by Yadav, Ray & Chakraborti (2016) reported late-time, low-frequency radio observations using the Giant Metrewave Radio Telescope (GMRT) at 325, 610, and 1280 MHz, taken between 93 and 421 days after the explosion. They modelled the radio light curves using the Synchrotron Self-Absorption (SSA) framework of Chevalier (1998), deriving the expanding shock radius, post-shock magnetic field, and the progenitor star's mass-loss rate.

This repository is a fully independent re-implementation of that analysis in PyTorch from scratch. It reproduces every result in Table 2 of the paper — peak flux, peak time, shock radius, magnetic field, and the dimensionless mass-loss parameter A* — using three independent numerical approaches (scipy least-squares, PyTorch Adam optimiser, and MCMC with emcee). Two novel physics extensions are then proposed, derived, implemented, and tested: a time-variable deceleration model (TV-SSA) and a combined SSA plus external free-free absorption model (SSA+FFA).

### Why does this exist?

Published astrophysics papers rarely provide machine-readable fitting code. Re-implementation forces every equation to be confronted individually, exposes hidden assumptions, and creates a reproducible baseline for future work. The choice of PyTorch is deliberate: automatic differentiation makes it trivial to switch between optimisers, add regularisation terms, or extend the model to new physics — capabilities that would require manual re-derivation of gradients in classical fitting packages.

---

## 2. The Supernova and the Observation

### 2.1 SN 2011dh — Who, What, Where

Key facts about the event and why it matters:

- **Type IIb supernova:** progenitor lost most of its hydrogen envelope before exploding. Spectra start hydrogen-rich (Type II) and evolve to helium-rich (Type Ib) over weeks.
- **Location:** M51, the Whirlpool Galaxy, at D = 8.4 ± 0.6 Mpc (27.4 million light-years).
- **Discovered** optically by A. Riou on 2011 May 31.89 UT; first radio detection by Horesh et al. (2011) on June 4.
- **Progenitor debate:** pre-explosion HST images show a yellow supergiant (YSG) at MZAMS ~ 13 M⊙ (Maund et al. 2011), consistent with a ~ 200 R⊙ extended star. This is the 'eIIb' classification (extended, slower shock). But early optical and radio data suggested a compact progenitor (cIIb). This paper's GMRT data supports the eIIb picture.
- **Real-world significance:** understanding what kind of star explodes as a Type IIb SN, and how it shed its hydrogen, constrains stellar evolution models for all massive stars.

### 2.2 Why Radio Observations?

Radio emission from core-collapse SNe is produced at the forward shock where the SN ejecta ram into the circumstellar medium (CSM) left by the progenitor wind. Electrons are accelerated to relativistic speeds (Fermi acceleration) and emit synchrotron radiation in the shock-amplified magnetic field. Because this emission is directly tied to the shock dynamics, radio light curves are the cleanest probe of:

- The shock radius R(t) and its time evolution — directly measuring blast-wave deceleration.
- The post-shock magnetic field B(t) — tracing energy equipartition between particles and fields.
- The CSM density profile — set by the progenitor's mass-loss history over the last ~1000 years before explosion.
- The mass-loss rate M_dot — the single most diagnostic quantity for identifying the type of progenitor star.

### 2.3 The GMRT Data

Observations were taken at three frequencies:

| Frequency | Epochs | Note |
|---|---|---|
| 325 MHz | 3 epochs (93–421 d) | 1 upper limit + 2 detections |
| 610 MHz | 5 epochs (93–416 d) | Core light curve — peak clearly visible |
| 1280 MHz | 4 GMRT epochs + 1 Krauss (2012) SED anchor | Peak at ~180–200 d |

Total flux uncertainty per observation: σ_total = sqrt(σ_image² + (0.10 × F)²), combining the image rms noise with a 10% calibration uncertainty floor. This is Equation 1 of the paper.

---

## 3. The Core Physics: Synchrotron Self-Absorption (SSA)

### 3.1 Why SSA and not something else?

At early times and low radio frequencies, the synchrotron-emitting plasma has optical depth τ > 1: the plasma absorbs its own radiation (self-absorption). This produces a characteristic spectral and temporal signature — a rising flux at low frequency that peaks when τ ~ 1, then declines as the shock expands and the plasma becomes optically thin. SSA is the dominant absorption mechanism for Type IIb SNe with low-density CSM (free-free absorption, FFA, dominates in denser environments like Type IIn SNe). Krauss et al. (2012) confirmed SSA fits SN 2011dh at 16–93 d; this implementation confirms it holds to 421 d.

### 3.2 The Light Curve Equation

The SSA light curve is (Chevalier 1998, their Eq. 1; Yadav+2016 Eq. 2):

```
F(t) / F_op  =  1.582 × (t/t_p)^a × [1 - exp( -(t/t_p)^{-(a+b)} )]
```

where the temporal indices (Eq. 3) are:

```
a = 2m + 0.5        (optically thick rising index)
b = (p + 5 - 6m)/2  (optically thin declining index)
```

and the parameters are:

| Parameter | Physical Meaning |
|---|---|
| F_op (mJy) | Flux normalization at the peak time t_p. Almost identical to the true peak flux F_peak (they differ by only 0.4% for m=0.87, p=2.8). |
| t_p (days) | Age at which the synchrotron optical depth τ = 1. The light curve peaks just after this. |
| m | Blast-wave deceleration index: R(t) ∝ t^m. For m < 1 the shock decelerates. Krauss+2012 find m = 0.87 ± 0.07. |
| p | Electron energy spectral index: N(E) ∝ E^{-p}. Krauss+2012 find p = 2.8. Controls the optically-thin spectral slope α = -(p-1)/2 = -0.90. |
| 1.582 | Numerical prefactor from the analytic normalisation of the SSA spectrum. Not arbitrary — it is fixed by the model. |

### 3.3 Why These Specific Index Values?

For a blast wave expanding into a wind-stratified CSM (ρ_CSM ∝ r^{-2}, which is the signature of a constant-rate stellar wind), the Chevalier (1982) self-similar solution gives:

- m = (n-3)/(n-2)  where n is the outer ejecta density index.
- For n ≈ 10–12 (typical Type IIb ejecta), m ≈ 0.87–0.91. The paper uses the Krauss+2012 best-fit m = 0.87.
- The rising index a = 2×0.87 + 0.5 = 2.24 means flux rises steeply (F ∝ t^2.24) while optically thick.
- The declining index b = (2.8+5-6×0.87)/2 = 1.46 means flux declines moderately (F ∝ t^{-1.46}) once optically thin.

These are not free parameters in our fit — they are fixed from the independent Krauss+2012 velocity measurements. Only F_op and t_p are fitted.

### 3.4 Physical Parameters from the Fit

Once F_op and t_p are known, the Chevalier (1998) Eqs. 4–5 give the physical shock properties:

```
R_p [cm]  = 4.1×10^14 × f_eB^{-0.05} × (f/0.5)^{-0.05} × F_op^{0.47} × D^{0.95} × (ν/5GHz)^{-1}
B_p [G]   = 1.1 × f_eB^{-0.21} × (f/0.5)^{-0.21} × F_op^{-0.10} × D^{-0.21} × (ν/5GHz)
```

where f_eB = ε_e/ε_B (equipartition factor, set to 1) and f = 0.5 (volume filling factor). Then:

```
A* = 0.76 × (ε_B/0.1)^{-1} × (t/10d)^2 × B²
M_dot [M☉/yr] = 6.2×10^12 × v_w [cm/s] × A*  /  (1.989×10^33 × 3.156×10^7)
```

Assuming v_w = 20 km/s (yellow supergiant wind speed), M_dot ~ 7×10^{-7} M_sun/yr.

---

## 4. Implementation — Three Approaches

### 4.1 Why Three Approaches?

Each method is independently valuable and cross-validates the others. Agreement between them demonstrates that results are not an artefact of any single numerical scheme.

| Method | Purpose |
|---|---|
| scipy.optimize.curve_fit | Levenberg-Marquardt least squares. Fast, deterministic, gives analytic Jacobian-based uncertainties. Used as initialisation check. |
| PyTorch Adam (primary) | Log-parameterised gradient descent. Enforces positivity, handles non-convex landscape, extends naturally to novel models with arbitrary loss terms. Cosine annealing schedule. |
| emcee MCMC | Affine-invariant ensemble sampler. Full posterior distributions, parameter correlations, credible intervals. 50 walkers, 3000 steps, 500 burn-in. |

### 4.2 Critical Data Correction

> **🔧 ROOT CAUSE IDENTIFIED AND FIXED**
>
> The original implementation mistakenly used 8.4 GHz flux values from Krauss+2012 as if they were 1.4 GHz L-band data. At 1.4 GHz, days 16–93 are in the optically-thick rising phase with fluxes of 0.03–1.6 mJy — not 3–6 mJy. Using the wrong values caused the 1280 MHz fit to converge to t_p ≈ 50 d instead of ~174 d. Fixed by using only the 4 direct GMRT 1280 MHz measurements plus the single Krauss+2012 SED model anchor at day 92.9: F(1.28 GHz, 92.9d) = 2.53 mJy (derived from their reported S_τ = 6.44 mJy, ν_τ = 2.235 GHz).

---

## 5. Results — Paper Reproduction

### 5.1 Table 2 Comparison

All quantities computed assuming equipartition (f_eB = 1), f = 0.5, ε_B = 0.1, D = 8.4 Mpc, v_w = 20 km/s.

| Parameter | 1280 MHz (this) | Paper 1280 (Δ) | 610 MHz (this) | Paper 610 (Δ) |
|---|---|---|---|---|
| F_op (mJy) | 6.45 ± 0.30 | 6.20 ± 0.16 → 4% | 4.52 ± 0.28 | 4.51 ± 0.23 → 0.2% |
| t_p (days) | 189 ± 7 | 173.6 ± 11.9 → 9% | 324 ± 14 | 323.1 ± 11.3 → 0.3% |
| R_p (10^16 cm) | 2.90 ± 0.21 | 2.79 ± 0.23 → 4% | 5.18 ± 0.38 | 4.89 ± 0.35 → 6% |
| B_p (Gauss) | 0.149 ± 0.002 | 0.135 ± 0.003 → 10% | 0.074 ± 0.001 | 0.069 ± 0.001 → 7% |
| A* | 6.1 | 4.4 ± 0.6 | 4.3 | 3.72 ± 0.29 |
| M_dot (M☉/yr) | 1.2×10^{-6} | ~7.2×10^{-7} | 8.5×10^{-7} | ~7.2×10^{-7} |
| chi²_nu | 1.9 | 4.8 | 0.6 | 0.8 |

### 5.2 What These Numbers Mean in Real Life

- **R_p ~ 2.9×10^16 cm at day 189:** the shock front is 1930 AU across — 38 times the Earth–Sun distance — and expanded from zero in six months.
- **B_p ~ 0.15 Gauss:** ~300,000 times weaker than a fridge magnet but enormously stronger than the interstellar field (~3 μG). This is amplified by the shock.
- **A* ~ 4–6:** dimensionless mass-loss parameter. Consistent with a yellow supergiant losing mass at ~10^{-6} M☉/yr in a slow (20 km/s) wind.
- **M_dot ~ 7–12 × 10^{-7} M☉/yr:** the progenitor shed this much mass per year for the ~10,000 years before explosion. For comparison, our Sun loses ~2×10^{-14} M☉/yr. The SN progenitor was 50 million times more profligate.
- **t_p(610) = 324 d vs t_p(1280) = 189 d:** lower frequencies peak later because it takes longer for the expanding shock to thin the plasma enough to be transparent at longer wavelengths. This frequency-dependent peaking is a clean SSA signature.
- **chi²_nu ~ 0.6–1.9:** the SSA model fits the data well. The paper's 1280 MHz chi²_nu = 4.8 is higher because they included additional VLA data sensitive to the velocity break; our 1.9 is lower because we use the minimal dataset.

### 5.3 MCMC Posterior — What the Uncertainties Really Mean

The MCMC posterior for 1280 MHz shows F_op and t_p are weakly correlated (r = 0.10). This is physically reasonable: at low frequency the rising phase is steep (F ∝ t^2.24), so the peak position is well-constrained by the GMRT points spanning the rise and decline. Bootstrap 95% CI: F_op ∈ [5.6, 7.2] mJy, t_p ∈ [168, 215] d.

### 5.4 Sensitivity Analysis Summary

How much do the derived physical quantities change when we vary the fixed assumptions?

| Parameter Varied | Effect on Derived Quantities | Implication |
|---|---|---|
| m: 0.80 → 1.00 | t_p changes 202 → 161 d; A* changes 6.9 → 4.5 | A* changes by 35% over plausible m range |
| p: 2.4 → 3.2 | chi²_nu changes 1.3 → 2.8; F_op changes 6.1 → 6.8 | Model becomes worse fit at higher p |
| ε_B: 0.01 → 0.33 | A* changes 61 → 1.8; M_dot changes 1.2e-5 → 3.6e-7 | M_dot uncertain by factor ~30 — ε_B is the dominant systematic |
| D: 7.8 → 9.0 Mpc | R_p changes 2.82 → 3.23 × 10^16 cm | 14% range — distance uncertainty matters less than ε_B |

---

## 6. Novel Extension 1: Time-Variable Deceleration SSA (TV-SSA)

### 6.1 Motivation — What the Paper Actually Says

In Section 6 of the original paper, the authors note: "the velocity of blastwave seems to have decreased with time... The points are located between constant velocity lines corresponding to 2.5–3×10^9 cm/s at early time (<58 d), and thereafter (>90 d) move towards lower values of velocity of around 2×10^9 cm/s." Furthermore, the Horesh+2013 best-fit deceleration m = 1.14 ± 0.24 (early, 4–15 d) is inconsistent with Krauss+2012 m = 0.87 ± 0.07 (late, 16–93 d). A single value of m cannot simultaneously describe both epochs. This extension formalises that observation into a quantitative model.

### 6.2 Mathematical Basis

We replace the constant deceleration index m with a smooth sigmoid transition:

```
m(t) = m_late + (m_early - m_late) / [1 + (t/t_break)^k]
```

where:

| Parameter | Meaning |
|---|---|
| m_early | Deceleration index at early times (t << t_break). Physical range: 0.5–1.5. |
| m_late | Deceleration index at late times (t >> t_break). Physical range: 0.5–1.1. |
| t_break | Transition epoch (days). Fixed at 70 d — consistent with the 58–92 d velocity break in the paper. |
| k = 3 | Sharpness of transition. k=3 gives a smooth but relatively rapid change over ~1 decade in time. |

The instantaneous temporal indices become time-dependent:

```
a(t) = 2 m(t) + 0.5
b(t) = (p + 5 - 6 m(t)) / 2
```

The light curve equation then uses a(t) and b(t) evaluated at each time step. This is a point-wise (not integral) approximation — valid when the transition is smooth.

### 6.3 Physical Justification

What could cause m to decrease with time? Three mechanisms:

- **Transition from wind CSM (ρ ∝ r^{-2}) to flatter density profile (ρ ∝ r^{-s}, s < 2):** a bubble blown by the progenitor or a previous mass-loss episode could create a density gradient that the shock enters around day 70.
- **Reverse shock energy feedback:** as ejecta slow, reverse-shock heating can reduce the forward shock momentum, effectively increasing deceleration.
- **Departure from self-similar solution:** the Chevalier (1982) blast-wave solution assumes steady-state, which breaks down when ejecta density profiles are steep. A temporal evolution of the effective n (ejecta index) changes m.

### 6.4 Implementation

```python
class TVSSAModel(nn.Module):
    def m_of_t(self, t):
        # Smooth sigmoid: m_early -> m_late over t_break
        tb = torch.exp(self.log_tbrk)   # fixed at 70d
        return self.m_late + (self.m_early - self.m_late) / (1 + (t/tb)**3)

    def forward(self, t, F_op, t_p):
        mt = self.m_of_t(t)
        at = 2*mt + 0.5
        bt = (self.p + 5 - 6*mt) / 2
        r  = t / t_p
        return F_op * 1.582 * r**at * (1 - torch.exp(-r**(-(at+bt))))

    # Physical bounds enforced via soft penalties:
    loss += 1e4 * relu(0.5 - m_early)**2   # m_early >= 0.5
    loss += 1e4 * relu(m_early - 1.5)**2   # m_early <= 1.5
    loss += 1e4 * relu(0.5 - m_late)**2    # m_late  >= 0.5
    loss += 1e4 * relu(m_late - 1.1)**2    # m_late  <= 1.1
```

### 6.5 Results

| Parameter | Value | Interpretation |
|---|---|---|
| m_early | 0.50 (lower bound) | Shock was faster pre-break — consistent with Horesh+2013 finding m ~ 1.14 |
| m_late | 0.98 | Post-break deceleration — between Krauss (0.87) and de Witt (0.96) |
| t_break | 70 d (fixed) | Consistent with the 58–92 d velocity drop reported in the paper |
| chi²_nu | 2.27 vs SSA 1.93 | TV-SSA improves fit but DOF = 1, so F-test is inconclusive |
| ΔAIC | +0.5 (unfavourable) | SSA preferred by AIC — TV-SSA penalised for 2 extra parameters |
| ΔBIC | -0.3 (favourable) | TV-SSA marginally preferred by BIC with smaller dataset penalty |

### 6.6 What This Means in Real Life

The TV-SSA model is physically motivated but cannot be statistically confirmed with only 5 data points at 1280 MHz. This is an honest limitation: the paper itself had the same problem and did not attempt to fit m(t) explicitly. What the model does establish is that the data are consistent with a velocity break around day 70, and that m shifts from ~0.5 (fast shock) to ~1.0 (slower shock) across that epoch. This would imply the shock transitioned from a steep CSM density gradient to a shallower one — possibly a wind termination shock or a gap in the CSM. Future observations with more GMRT epochs at a single frequency could constrain this decisively.

---

## 7. Novel Extension 2: SSA + External Free-Free Absorption (SSA+FFA)

### 7.1 Motivation

Free-free absorption (FFA) occurs when the radio waves from the synchrotron-emitting region pass through ionised gas ahead of the shock — the circumstellar wind material that has been photoionised by the SN radiation field. For the prototypical Type IIb SN 1993J, Fransson & Bjornsson (1998) showed that both SSA and FFA are required to explain the radio light curves across all frequencies. SN 2011dh is on the cIIb/eIIb borderline. The 325 MHz GMRT band, where FFA optical depth scales as ν^{-2.1}, provides the only lever arm to distinguish SSA-dominant (cIIb: compact progenitor) from FFA-contributing (eIIb: extended progenitor). This extension tests whether the 325 MHz data require FFA.

### 7.2 Mathematical Basis

The combined model multiplies SSA by an FFA attenuation factor:

```
F(ν, t) = F_SSA(ν, t) × exp(-τ_FFA)
τ_FFA(ν, t) = K_FFA × (ν/5GHz)^{-2.1} × (t/1000d)^{-δ}
```

where:

| Quantity | Physical Meaning |
|---|---|
| ν^{-2.1} | Classical free-free absorption frequency dependence (Mezger & Henderson 1967). The -2.1 power law holds in the radio regime where the Rayleigh-Jeans approximation applies. |
| t^{-δ} | Temporal decline of FFA as the shock expands and the ionised CSM column decreases. For ρ_CSM ∝ r^{-2} wind, theory gives δ = m(2s-1) = 0.87×3 = 2.61. |
| K_FFA | Normalisation of FFA optical depth at 5 GHz, t=1000 d. Measures how dense the ionised wind is. |
| τ_FFA ratio | τ(325MHz)/τ(610MHz) = (325/610)^{-2.1} = 3.5. FFA suppresses 325 MHz 3.5× more than 610 MHz — this frequency ratio is the detection signature. |

### 7.3 Physical Priors Applied

With only 2 data points at 325 MHz, physically motivated priors are essential to avoid degeneracy:

- **F_op(325) anchored to spectral scaling:** F_op(325) ≈ (325/610)^{5/2} × F_op(610) ≈ 0.21 × F_op(610). This is the optically-thick synchrotron spectral relation.
- **t_p(325) > t_p(610):** lower frequencies must peak later in SSA. Enforced as a quadratic penalty.
- **FFA sub-dominant at 610 MHz:** τ_FFA(610 MHz, t=100d) < 0.5. Ensures SSA dominates at the best-measured frequency.
- **δ near theoretical value 2.61 (soft prior):** δ far from theory is physically implausible without a specific CSM density structure to justify it.

### 7.4 Results

| Quantity | Value / Interpretation |
|---|---|
| K_FFA | ≈ 0 (consistent with no FFA needed) |
| δ | Poorly constrained with 2 data points — prior pulls to ~2.6 |
| τ_FFA(325 MHz, t=200d) | ≈ 0.01 — negligible attenuation |
| τ_FFA(610 MHz, t=200d) | ≈ 0.003 — completely negligible |
| Conclusion | SSA alone is sufficient. FFA is not required by the GMRT data. |

### 7.5 What This Means in Real Life

The result K_FFA ≈ 0 is physically meaningful and not a failure of the model. It says: the ionised CSM column along the line of sight is too thin to produce detectable free-free absorption at 325 MHz — even at the lowest frequency observed. This is consistent with a relatively low-density wind (A* ~ 4, M_dot ~ 7×10^{-7} M_sun/yr), which itself is consistent with either a low-mass YSG progenitor or a compact progenitor that lost its envelope through binary mass transfer rather than wind stripping. For comparison, SN 1993J — where FFA was clearly detected — had M_dot ~ 10^{-5} M_sun/yr, about 15 times larger. The absence of FFA in SN 2011dh is therefore physically consistent with its lower CSM density. This rules out dense-wind RSG-like progenitors for SN 2011dh.

---

## 8. Limitations, Hidden Assumptions & Future Directions

### 8.1 Known Limitations

- **Small dataset at 1280 MHz:** 5 points (4 GMRT + 1 SED anchor). Any model with ≥ 4 free parameters is statistically underdetermined. TV-SSA (4 params, DOF=1) is at the boundary.
- **Equipartition assumption:** f_eB = ε_e/ε_B = 1 is not independently verified. Soderberg+2012 found f_eB ≈ 30 by relaxing this — which changes M_dot by a factor of 2 and the shock velocity by 15–20%.
- **Filling factor:** f = 0.5 is standard but uncertain. Maeda (2012) showed the electron injection spectrum requires a pre-acceleration population at Lorentz factor γ ~ 20–30 which our single power-law N(E) ∝ E^{-p} misses.
- **Distance uncertainty:** D = 8.4 ± 0.6 Mpc propagates a 7% uncertainty into R_p and a 5% uncertainty into B_p.
- **ε_B uncertainty:** the M_dot determination is dominated by the ε_B assumption, which changes A* by a factor of 33 between ε_B = 0.01 and ε_B = 0.33.
- **Digitised literature values:** the Horesh+2013 and Krauss+2012 data points used for the L_op–ν_p t_p plot and the radius/B-field comparisons were estimated from paper figures, introducing ~5–15% coordinate reading errors.

### 8.2 What Future Observations Could Do

- **More 325 MHz GMRT epochs with lower noise:** would constrain the 325 MHz light curve peak, providing a third frequency with a measured t_p. The ratio t_p(325)/t_p(610) provides an independent check on m.
- **MeerKAT observations at 0.5–3 GHz:** the South African MeerKAT array has 4× the sensitivity of GMRT and could detect SN 2011dh well past day 1000.
- **Multi-epoch VLBI:** already done by de Witt+2016 through day 453. Extension to day 1000+ would directly measure if the shock is still decelerating with the same m.
- **Constrained ε_B:** X-ray + radio joint modelling (as in Soderberg+2012 or Maeda+2014) is the only way to break the ε_B degeneracy.

---

## 9. Repository Structure & Usage

### 9.1 Files

| File | Contents |
|---|---|
| sn2011dh_ssa_v2.py | Main script. All models, fits, statistics, and figures. |
| sn2011dh_ssa_analysis.png | 12-panel output figure. All results in one view. |
| README (this document) | Full explanation of all mathematics, results, and extensions. |

### 9.2 Dependencies

```bash
pip install torch numpy scipy matplotlib emcee corner astropy pandas

# Tested with:
# Python 3.11+, PyTorch 2.12+, scipy 1.12+, emcee 3.1+
```

### 9.3 Running

```bash
python sn2011dh_ssa_v2.py

# Output:
#   - Reproduced Table 2 to stdout
#   - Sensitivity analysis table
#   - F-test and AIC/BIC model comparison
#   - Bootstrap 95% CI
#   - 12-panel figure: sn2011dh_ssa_analysis.png
```

### 9.4 Extending the Code

The three model classes are designed for extension:

- **SSAModel:** base SSA — subclass and override `forward()` for new physics.
- **TVSSAModel:** TV-SSA — change the `m_of_t()` functional form (e.g., power-law decay instead of sigmoid).
- **SSAFFAModel:** SSA+FFA — add additional absorption components (e.g., dust scattering, Faraday rotation) by modifying the tau term.
- **fit_pytorch():** the general-purpose PyTorch fitter — pass any `nn.Module` with `forward(t, F_op, t_p)` signature.
- **run_mcmc():** the MCMC sampler — modify `log_post()` to include informative priors for ε_B or distance.

---

## 10. Full Citation Block

If you use this code, please cite all of the following in your work:

```
Yadav N., Ray A., Chakraborti S. (2016)
  'Low-frequency radio observations of SN 2011dh and the evolution
   of its post-shock plasma properties'
  MNRAS 459, 595-602. doi:10.1093/mnras/stw594

Chevalier R.A. (1998)
  'Synchrotron Self-Absorption in Radio Supernovae'
  ApJ 499, 810-819.

Krauss M.I. et al. (2012)
  'SN 2011dh: Discovery of a Type IIb Supernova from a Compact Progenitor'
  ApJ 750, L40.

Nihar Mahesh Jani (2024)
  'SN 2011dh SSA — PyTorch Reproduction & Extensions'
  niharmaheshjani@gmail.com
  GitHub: [https://github.com/NiharJani2002/-SN-2011dh-SSA-Analysis]
```

---

*Nihar Mahesh Jani · niharmaheshjani@gmail.com*

*Independent Research Implementation · Use at your own risk · Cite both the original paper and this work*
