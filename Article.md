# A bilayer model predicts persistent Josephson contrast across optimal doping in Bi-2212

**Research Report · Computational condensed matter physics**

## Abstract

Does the Josephson signal in Bi₂Sr₂CaCu₂O₈₊ₓ exchange its preferred structural phase between underdoped and overdoped crystals? We computed the local hole density from Cu and O spectra independently of a two-electrode tunneling calculation. With normal resistance determined at +350 mV, the first harmonic of the normalized signal favors maximum apical distance at both 0.12 and 0.21 holes per planar Cu. The calculated fractional amplitudes are +0.144 and +0.188. Holding the local charge uniform gives +0.130 and +0.153. Imposing the original charge pattern on an undistorted bilayer gives only +0.011 and +0.038. A competing fit predicts a reversal but overestimates the reference junction resistance by a factor of 44. For fixed spectral shapes, a continuous bound excludes reversal across five contact parameters subject to a resistance constraint. The prediction depends on the definition of normal resistance. Switching to −350 mV changes both signs. These results distinguish structural contrast in a calibrated microscope from a local response to doping.

## Significance

A ripple in the crystal lattice moves oxygen atoms and redistributes holes between layers. Both effects can change pair tunneling. We separated them computationally by moving the atoms at fixed charge and by reproducing the charge wave alone. Most of the calculated Josephson contrast survives the first intervention and disappears in the second. We also found that a measured resistance can distinguish models that agree on the signal near optimal doping but predict different signs elsewhere.

## Which sign is at issue?

O’Mahony et al. (1) found enhanced pair tunneling near the largest Cu–apical O distance at $p≈0.17$ holes per planar Cu. Slezak et al. (2) tracked a spectral gap across doping. Its maxima need not coincide with maxima of pair tunneling. Oxygen defects correlate with structural phase (3), and electronic structure calculations predict charge redistribution as apical oxygen moves (4, 5). A local charge wave could then produce a reversal if the uniform pair signal passes through a maximum between the two dopings.

We set $x=-\cos\Phi$, where $\Phi=0$ is the topographic crest. The apical distance is $2.44+0.14x$ Å (1). Let $P=g_0R_N^2$ with $g_0$ the excess zero-bias slope and $R_N$ the local normal resistance. For equally sampled phases the signed contrast is

$$ A=2\sum_i x_iP_i / \sum_i P_i. $$

Positive $A$ favors $\Phi=\pi$. Reversing its sign exchanges the preferred structural phases of the first harmonic. It implies no phase shift of the superconducting wavefunction. We use the reported distance derivative to calibrate $A=0.119±0.031$ at 0.17. Reconstructing the product of the published slope and resistance images gives 0.117 on their common mask. Both estimates concern the same experiment.

<!-- PAGE -->

## Local charge and the computational doping series

We integrated the Cu and O spectra of four calculated structures (5). A separate charge calculation fixes the mean filling and includes the cost of redistributing electrons across the bilayer. We pass the resulting site densities to a superconducting calculation through local potentials. No Josephson measurement enters the occupation solver. We then solve for pairing and bond amplitudes in a projected bilayer (6) and compute tunneling against a superconducting Bi-2212 tip (Fig. 1).

![](results/prediction.png){width=6.05in}

**Fig. 1. Separating the effects of charge and structure.** (A) Contributions to the signed hole harmonic $D$. The dashed line includes nonlinear changes in band motion. (B) Predictions for two modulation periods and a fit to gap contrast at each doping. The star shows the calibration with propagated slope uncertainty. (C) Charge held uniform, charge imposed without the structural drive, and the prediction from uniform solutions evaluated at the local filling. (D) Estimator recovery in synthetic scans. Points represent simulated crystals. Bars show 97.5% intervals under the assumed noise model.

At the largest apical distance both Cu and O gain electrons. The total hole harmonic $D=2\langle xp_i\rangle$ changes from −0.00786 at 0.12 to −0.01443 at 0.21. A nonlinear charge calculation gives −0.00799 and −0.01464 and changes the pair harmonics by less than 0.001. The normalized pair harmonics at $p=0.12,0.14,0.16,0.17,0.19,0.21$ are +0.144, +0.126, +0.118, +0.119, +0.140 and +0.188. The sine component vanishes by reflection symmetry. A longer cell with two periods in 19 sites gives +0.146 and +0.204 at the endpoints.

Holding charge fixed leaves +0.130 and +0.153. Replaying the complete charge profile with the structural drive removed gives +0.011 and +0.038. In every group the two responses sum to within 0.003 of the full contrast. The charge wave alone is insufficient in this model.

<!-- PAGE -->

## What distinguishes a reversing solution?

Our junction includes incoherent spectral weight (7) and direct and neighboring tunneling paths (8). We fit a representative conductance spectrum and the reference pair contrast (1). Allowing a free conductance scale gave a solution with $A=+0.525$ at 0.12 and $-0.118$ at 0.21. This fit makes a further prediction. Once the current is fixed at 100 pA at +15 mV, its mean resistance at +350 mV is 791 MΩ. The published resistance image averages 18.1 MΩ (Fig. 2). Changing the spectral overlap window leaves the reversing fit above 270 MΩ.

![](results/junction.png){width=6.05in}

**Fig. 2. The role of conductance calibration.** (A) Published spectrum from ref. 1, Fig. S6c, and the phase-averaged prediction. Gray intervals were omitted from the spectral fit. (B) Mean resistance at 0.17 after imposing the same current setpoint on both fits. Shading spans the middle 90% of pixels in Fig. S8a. (C) Both fits use the same calculated charge. (D) The same Josephson numerator normalized at opposite biases.

Including the setpoint and resistance during fitting gives 18.2 MΩ. We varied the high-energy spectral transfer and the fraction of nodal broadening separately on each electrode, together with the relative weight of two tunneling channels. For fixed spectral shapes and either of two tip dopings, the five-parameter calculation gives $A(0.12)>0$ and $A(0.21)>0.05$ whenever conductances are positive and the reference mean resistance is at most 28.25 MΩ. Requiring $A(0.17)≥0.0882$ strengthens the bounds to 0.07 and 0.12. These inequalities hold for the stored response coefficients on two numerical grids (SI Appendix).

At five positive normalization voltages from 300 to 400 mV the endpoint contrasts lie in 0.144–0.147 and 0.177–0.198. At −350 mV they are −0.265 and −0.231. The inversion with bias arises in the conductance denominator. The absolute sign therefore depends on how the microscope samples the occupied and empty spectra.

<!-- PAGE -->

## How the microscope weights a pair

In the calculation, the projected equal-time pair amplitude and the microscope signal can favor opposite structural phases. The square of the equal-time anomalous amplitude in the tunneling channel has harmonics −0.098 and −0.004 at the endpoints. Each virtual pair transfer instead weights the two excitation energies by $1/(E_s+E_t)$. Applying this kernel to the same signed spectral weights gives +0.071 and +0.112 before conductance normalization (Fig. 3A). Broadening the pair spectra and including thermal occupations gives normalized contrasts of +0.142 and +0.192.

![](results/mechanism.png){width=6.05in}

**Fig. 3. How the model produces and loses the sign.** (A) Squared equal-time amplitude, squared pair current at fixed transmission, and normalized proxy. (B) Mean incremental contributions over all six orders of turning on three perturbations. (C) A varying ratio of contact amplitudes can reverse the prediction. Shading spans the microscopic filter calculations that match both reference constraints. (D) Each point is one filter calculation. The 13 reversing cases all fall outside those constraints.

At 0.12 the spatial modulation of the effective pairing interaction contributes +0.135 to the total +0.144. At 0.21 changes in hopping contribute +0.093 of +0.188. These assignments describe the fitted Hamiltonian. The large interaction modulation required by the spectral calibration has no unique interpretation as a change in magnetic exchange.

A contact can evade the five-parameter bound if its two tunneling amplitudes vary differently with position. Multiplying their ratio by $\exp[2(p-0.17)x]$ gives −0.056 and +0.344 while preserving the reference exactly. To test a physical origin for such variation, we calculated transmission through Bi and apical O orbitals (9). In a static model of these levels the chemical potential shift is too small to reverse either sign. Of 486 energy-dependent variants, 148 match the reference contrast and resistance. All 148 give positive signs, with minima of +0.102 and +0.160.

<!-- PAGE -->

## Discussion

The doping-only hypothesis makes a quantitative prediction. On a common scale, the uniform pair proxy $F(p)$ peaks near 0.138. Evaluating $F(p_i)$ site by site gives −0.006 and +0.044 at the endpoints. The derivative estimate $D\,d\ln F/dp$ agrees within 0.00021 across all six groups. Neither endpoint reaches a fractional magnitude of 0.05 in this local test. A same-sign observation alone would have little power against such a weak reversal. The stronger evidence comes from the size of the response at fixed charge and the direct calculation of charge redistribution at the structural wavelength.

The calibration has visible shortcomings. Relative spectral errors are 18% on fitted intervals and 38% on omitted intervals. The model gives separate slope and resistance harmonics of +0.100 and +0.010 at 0.17, compared with +0.252 and −0.052 from the digitized field. A matched-composition tip with spatially varying linewidth improves the channel contrast. Withholding the Josephson datum in that fit yields the correct reference sign but about three times the amplitude. The model also overestimates gap modulation near the endpoints. Matching the gap contrast separately at each doping gives +0.116 and +0.172.

A separate transfer test misses the underdoped enhancement of the critical-current–resistance product in break junctions (10). This limits the use of the predicted uniform scale outside the calibrated geometry. Our prediction of **no reversal at +350 mV** assumes a common contact and a superconducting branch without competing order. It does not fix the behavior of arbitrary contacts or establish the actual endpoint values in crystals.

## Materials and methods

We fitted a projected bilayer Hamiltonian (4–6) to normal-tip gap data (2), folded momenta along the structural wavevector and solved the local equations at 2.1 K. A simulated pilot led to 24 complete blocks of six crystals, two fields each. The estimator recovered +0.152 (0.134–0.170) and +0.188 (0.168–0.208). These intervals describe synthetic noise only. Equations, calibration and checks appear in the SI Appendix.

**Data and code.** The archive contains code, data derived from figures, input retrieval, predictions and proof checks. OpenAI Codex (GPT-6) was used for literature analysis, model development, coding, computation and drafting. Matplotlib generated the plots directly from numerical tables.

## References

1. S. M. O’Mahony et al., On the electron pairing mechanism of copper-oxide high temperature superconductivity. *Proc. Natl. Acad. Sci. U.S.A.* **119**, e2207449119 (2022). [Article](https://doi.org/10.1073/pnas.2207449119) and [preprint with supplementary figures](https://arxiv.org/pdf/2108.03655).
2. J. A. Slezak et al., Imaging the impact on cuprate superconductivity of varying the interatomic distances within individual crystal unit cells. *Proc. Natl. Acad. Sci. U.S.A.* **105**, 3203–3208 (2008). [Article](https://doi.org/10.1073/pnas.0706795105).
3. I. Zeljkovic et al., Nanoscale interplay of strain and doping in a high-temperature superconductor. *Nano Lett.* **14**, 6749–6753 (2014). [Article](https://doi.org/10.1021/nl501890k).
4. S. Vadnais et al., Role of the apical oxygen in cuprate high-temperature superconductors. *Phys. Rev. Lett.* **137**, 146502 (2026). [Article](https://doi.org/10.1103/d9cc-jnst) and [preprint](https://arxiv.org/abs/2601.16017v4).
5. S. Vadnais et al., [Calculation archive and analysis notebook](https://osf.io/62fsa/), Open Science Framework, project 62fsa.
6. F. C. Zhang, C. Gros, T. M. Rice, H. Shiba, [A renormalised Hamiltonian approach to a resonant valence bond wavefunction](https://hub.hku.hk/handle/10722/174664). *Supercond. Sci. Technol.* **1**, 36–46 (1988).
7. M. Randeria, R. Sensarma, N. Trivedi, F.-C. Zhang, [Particle-hole asymmetry in doped Mott insulators](https://arxiv.org/abs/cond-mat/0412096) (2005).
8. I. Martin, A. V. Balatsky, J. Zaanen, [Impurity states and interlayer tunneling in high temperature superconductors](https://arxiv.org/abs/cond-mat/0012446) (2002).
9. J. Nieminen, I. Suominen, R. S. Markiewicz, H. Lin, A. Bansil, [Spectral decomposition and matrix element effects in scanning tunneling spectroscopy of Bi₂Sr₂CaCu₂O₈₊δ](https://doi.org/10.1103/PhysRevB.80.134509). *Phys. Rev. B* **80**, 134509 (2009). [Preprint, Table I](https://arxiv.org/pdf/1106.4517).
10. N. Miyakawa et al., [Predominantly superconducting origin of large energy gaps in underdoped Bi₂Sr₂CaCu₂O₈₊δ from tunneling spectroscopy](https://doi.org/10.1103/PhysRevLett.83.1018). *Phys. Rev. Lett.* **83**, 1018–1021 (1999). [Preprint, Table I](https://arxiv.org/pdf/cond-mat/9809398).
