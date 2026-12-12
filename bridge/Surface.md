# From two surface orbitals to the junction

**The coherent projected bilayer fails a normal-state test before one can interpret a Josephson sign.** With the signed surface transfer below, every nonzero nonnegative aperture in a specified 3 × 3 family gives negative differential conductance at +350 mV at p = 0.17. The same conclusion holds for three electronic inputs. The sign here concerns the voltage derivative of the current, not the structural harmonic. The experimental resistance construction requires a positive calibrated conductance.

This is an exploratory reduction following [Protocol.md](Protocol.md). It supplies signed boundary data independently of the superconducting contrast. Earlier results about the inverse problem in [Junction.md](Junction.md) explain why supplying these data matters. Neither agreement nor disagreement with the pair map selected the orbital or its scale.

## A signed microscopic matrix

The [experiment, supplement IV–V](https://arxiv.org/pdf/2108.03655) uses a Bi-2212 flake picked up from the sample. It does not give an atomic structure and wave functions for the attached tip. [Nieminen et al., Secs. II–IV](https://arxiv.org/pdf/1106.4517) describe multiorbital transfer through BiO and SrO, including interference and the apical oxygen channel, for a different tip. [Kreisel et al.](https://arxiv.org/pdf/1407.1846) and [Choubey et al.](https://arxiv.org/pdf/1706.10007) compute the continuum tails of a Cu-centered Wannier function. [Graham and Morr](https://arxiv.org/pdf/1812.00024) treat spatially extended d-wave tips. A [continuum Josephson calculation with an s-wave tip](https://arxiv.org/pdf/2406.09878) gives a useful symmetry comparison. None fixes the flake's azimuth, geometry, height or coupling to the supporting metal.

Use the [distributed surface orbital](inputs/README.md) on both sides of the vacuum. Face identical BiO terminations toward each other with aligned in-plane axes. The tip electrode spans a full plane but only its orbitals on a specified set of sites a tunnel. This approximates a finite contact without diagonalizing a small isolated flake. The tip and sample have separate BdG Hamiltonians. Treat the orbital shape as rigid over the modulation, across dopings and throughout the bias range.

For sample and tip orbitals separated laterally by r, take the real [Bardeen surface integral](https://academic.oup.com/book/36439/chapter-abstract/320876100). Write wₛ and wₜ for their translated tails on a common plane, with **outward** derivatives in each electrode's own coordinates. Up to a common sign the matrix element in the discrete model is

    T(r) = −(ℏ²/2m) (Δx)² ∑ [wₛ ∂out wₜ + wₜ ∂out wₛ] / ∑ w² (Δx)² Δz.

The waves are zero outside the supplied finite grid. Evaluate the full planar correlations by zero-padded FFT, with a centered fourth-order normal derivative. The small table is the lower theory's numerical input to the interval stage. The physically relevant matrix would require the actual wave functions under bias. Even exact numerical integration of this chosen orbital would leave that uncertainty.

| Facing Bi-plane spacing | ‖T‖₂ in meV | T(1,0)/T(0,0) | T(1,1)/T(0,0) | Norm fraction omitted beyond the first square |
|---:|---:|---:|---:|---:|
| 5.937 Å | 0.5170 | 0.221 | −0.303 | 56.0% |
| 7.790 Å | 0.2105 | 0.254 | −0.273 | 59.4% |
| 9.644 Å | 0.0580 | 0.284 | −0.231 | 62.8% |

The last column is the ratio of Euclidean norms, with the first square defined by max(|x|,|y|) ≤ 1. Omitting all terms beyond this square loses substantial weight. Even after a common scale is removed, moving the integration plane by 0.463 Å changes the matrix by about 1.1–1.7% in this norm. A change in a matrix norm is not an error bound on conductance. The three distances are vacuum-grid tests. The low-bias feedback has not selected any of them.

## Forward map

The electrode conventions are in [Bounds.md](Bounds.md). Restore the tip residue zₜ = 2pₜ/(1+pₜ) for the absolute scale. Let a index an active tip site and r a sample site relative to the scan center. Take a real coefficient uₐ at each tip site. The hopping from a to r on parity sheet ± is

    uₐ (1 ± dₐ) T(r−a),

where dₐ is the amplitude on the deeper sample layer relative to the exposed one. No phase-dependent residue or adjustment to the pair data enters this definition. Top-layer projection is already accounted for by the sheet average. The sign of T(r−a) is essential. A nonnegative u does not make the matrix element positive.

For the positive sample poles project both particle and hole rows through the same operator. Multiply SU and SV by the Fourier transform of T, Fourier transform the folded index to site i+aₓ+aᵧ, and include exp(i k₀·a). Call the resulting amplitudes Uᵢₐ and Vᵢₐ. Their normalization is the inverse unitary Fourier transform. In the uniform tip write ξ, Δ f and Eₜ for the dispersion, anomalous term and energy. Use d = a−b. Completing the tip mesh under the square symmetry gives

    C±(d,q) = [cos(dₓ qₓ) cos(dᵧ qᵧ) ± cos(dᵧ qₓ) cos(dₓ qᵧ)]/2.

The positive-bias current kernel at one sample and tip pole is Re(Uᵢₐ Uᵢᵦ*) C₊ (1−ξ/Eₜ)/2. For negative bias use −Re(Vᵢₐ Vᵢᵦ*) C₊ (1+ξ/Eₜ)/2. Place these lines at ±(Eₛ+Eₜ). The pair kernel is

    Re(Uᵢₐ Vᵢᵦ* + Vᵢₐ Uᵢᵦ*) C₋ Δ f / [2 Eₜ (Eₛ + Eₜ)].

Average over the two momentum meshes, sum sample positive bands, multiply by zₜ and contract with uₐuᵦ. For one contact site C₋(0,q) vanishes exactly. A nonzero Josephson amplitude requires cross terms in this class. These formulas are the same second-order reduction as [Junction.md](Junction.md), applied to translated orbitals. The finite-coupling error calculated for the earlier two-channel example does not apply here.

[aperture.py](aperture.py) computes the contributions for each displacement once. Reindexing the observation site then gives all tip pairs of that displacement. A discrete convolution gives the signed spectral current and a reversed convolution gives the pair denominator. The calculations use at most 960² modes per tip sheet and 320² per sample sheet. A 1 mV Gaussian gives a specified +15 mV current. The +350 mV derivative uses 10, 20, 30 and 40 mV widths. This is a model of bias resolution. The actual lock-in response, differential gain, background and experimental overlap procedure are separate.

In the three extended sweeps, every full-orbital geometry gives negative dI/dV throughout the scan. The check includes the two-by-two through five-by-five squares, cross and point, the 19-site repeat, narrower energy bins, changes to the charge, depth and orbital derivatives. The only rows with a positive endpoint use just a point and an onsite matrix. They have zero pair current. See [two orbitals](results/aperture_cas2Jpt_extended.csv), [fixed shared oxygen](results/aperture_ligand3_extended.csv) and [common natural orbitals](results/aperture_natural3_common_extended.csv). These rows are independent numerical checks. They do not prove the continuous statement below.

## Uniform conductance test

[aperture_bound.py](aperture_bound.py) starts from the finite electrode solution boxes at n = 160, nₜ = 640 in [Bounds.md](Bounds.md). It reads the signed hopping tables as dyadic inputs. Divide each of the three integral displacement stencils by its lattice 2-norm. Recompute the sample polar frame and use the reported distance to the self-consistent solution. For each tip displacement the occupied measure carries a factor C₊. Its total variation is at most one, so the same Gaussian moment construction and remainder apply. The absolute contribution omitted from negative transfers is bounded by the Gaussian derivative at V/σ as in [Junction.md](Junction.md). The width here is σ = 20 mV.

Write B for the maximum 1-norm of the unit stencils. The norm of each Fourier multiplier is at most B. A rank-one bilinear test then has Frobenius norm ≤ B² max z. The sample energy perturbation ρ is bounded per block by the frame residual plus the variation out to the solution. With gap g, the conductance error before tip residue is bounded by the block average of

    B² max z · ρ (1/σ + 1/(2g)) / σ².

The signed table includes the residue and keeps the two sheets separate. Off-diagonal matrix elements are needed because intensities add only after transfer amplitudes to a common final state have been summed.

For each of the nine tip sites a allow any nonnegative combination cₐₕ of the three **signed** unit stencils, independently at every site and every scan position. The relative deeper-layer amplitude dₐₕ may also vary independently in [−r,r]. The response between (a,h) and (b,k) is

    K = (1+dₐₕ)(1+dᵦₖ) K₊ + (1−dₐₕ)(1−dᵦₖ) K₋.

This is separately affine in the two depths. Upper-bound each entry by maximizing over the four corners, even when both depths are the same variable. Maximize also over both stencil indices. Replace negative off-diagonal upper bounds by zero, leaving the diagonal unchanged. Call the symmetric result M. For zₐ = Σₕ cₐₕ the full conductance is at most zᵀ M z. For a positive vector v verify Mv ≤ b v componentwise. Substituting zₐ = vₐ yₐ and using 2 yₐ yᵦ ≤ yₐ² + yᵦ² off the diagonal gives zᵀ M z ≤ b ‖z‖². [Aperture.lean](lean/Aperture.lean) proves these last two steps for arbitrary finite index sets. [aperture_cone.py](aperture_cone.py) proposes v numerically and checks every row with outward rounding.

The following bounds at p = 0.17 hold at every structural phase for r = 0.10. The derivative is in the reduced convention per squared hopping in eV. The current additionally assumes a bound on absolute amplitude. The [full table](results/aperture_cone.csv) includes the individual stencils and several depth ranges.

| Electronic input | Upper bound b in eV⁻² | Upper bound on +15 mV current |
|---|---:|---:|
| Two orbitals | −0.000294 | 48.13 pA |
| Fixed shared O | −0.01078 | 3.92 pA |
| Common natural orbitals | −0.01402 | 2.77 pA |

A negative b excludes a positive endpoint for **any nonzero** allowed envelope, independent of scale. A positive b in another row is inconclusive. Freely signed amplitudes between tip sites, twist, extra bands, substrate-induced tip states and an independently varying orbital per site are outside this statement. For example at the shortest spacing, the unrestricted three-by-three form has a positive eigenvalue at some phases. The bound also concerns the modeled derivative before an additive calibration offset.

### Separate bound on feedback

For the absolute-current test let the sum of absolute amplitudes on each tip site in eV be at most the largest lattice norm T₀ of the selected matrices. The current prefactor is 4πe/ℏ, using eV for energies and both spins. At +15 mV with 1 mV Gaussian width, transitions with either energy above 25 meV are at least ten widths away. For the remaining transitions bound the Gaussian by its peak. Let mₜ bound the occupied tip weight below 25 meV, mₛ the sum of the two sample-sheet bounds for the projected empty weight in this range. Cauchy–Schwarz on each transition vector and then the triangle inequality give

    I ≤ (4πe/ℏ) [N T₀(1+r)]² [mₛ mₜ + B² max z · zₜ exp(−50)] / (√(2π) σ).

Here N counts tip sites. Use the more conservative peak bound only on the low-energy mass. The reverse term reduces the current. This bound allows either sign of a tip envelope within its absolute budget.

For the sample use the center projector Q onto positive energies up to 26 meV. Let P be the true positive projector up to 25 meV. True selected poles and omitted center poles are separated by at least d = min(1 meV, 2g). In the mixed eigenbasis ‖P(1−Q)‖F ≤ ρ/d. For any positive eigenvalue λ of P−Q, multiplying the eigenvector equation by P gives P(1−Q)w = λPw. Equivalently for a normalized eigenvector, ‖Pw‖² = (1+λ)/2 and ‖(1−Q)w‖² = (1+λ)/2, by taking norms of Pw = λw+Qw. Hence λ ≤ ‖P(1−Q)‖. This bounds the excess weight over the center projector by B² max z · ρ/d. The tip uses a direct outer sum. The test fails the 100 pA setpoint under the assumed absolute matrix element. There is no attempt to compensate by increasing the coupling or invoking a fitted gain.

## What changes when the occupied sum is restored?

At pₜ = 0.17 the tip residue is zₜ = 2pₜ/(1+pₜ). Per spin, the coherent empty weight is pₜ, but the coherent occupied weight is only zₜ(1−pₜ)/2. Positive bias draws from this second measure. The projected removal sum leaves an unassigned mass

    R = (1−pₜ)(1−zₜ)/2 = 0.2944017…

[removal.py](removal.py) tests three explicit distributions of that mass. Each is an orthogonal occupied sector, with no anomalous matrix element to the quasiparticle vacuum. It therefore changes the normal probe while preserving the leading pair amplitude. Equivalently realize the positive spectral matrix as the Gram matrix of extra occupied orbitals. This construction enforces the integrated two-point sum. It does not derive the full projected electron operator algebra or bound higher-order corrections in a cuprate.

1. **Local projection.** Consider the part of n↓ c↑ that creates three quasiparticles from a singlet BdG vacuum. For displacement d let U, V and F denote the positive excitation measures with weights u², v² and uv respectively and the appropriate spatial Fourier factors. One spin occurs twice. Antisymmetrizing that pair gives the Gram density D = (U ∗ V − F ∗ F) ∗ V, with energy convolution ∗. At d = 0 the anomalous factor vanishes and the integrated mass is (1+pₜ)(1−pₜ)²/8. Normalize and give distinct sites orthogonal spectator labels. The use of only the removal component of this local projection is a modeling choice.
2. **Plaquette projection.** Keep D₀, D₁ and D₂ at onsite, axial neighbor and diagonal neighbor separations. The four-site matrix on a square has eigenvalue densities D₀+2D₁+D₂, D₀−D₂ (twice) and D₀−2D₁+D₂. Divide each by its positive integral. With the resulting densities A, B, C, transform back and average independent plaquette coverings over all four origins. The three translated measures are (A+2B+C)/4, (A−C)/8 and (A−2B+C)/16. The latter two integrate to zero. This preserves positivity of the full spectral matrix and identity integrated norm. The plaquette approximation discards longer-range correlations.
3. **Archived shape.** As a separate control, start from the onsite, nearest and diagonal Cu densities in the [published normal Green functions](https://osf.io/62fsa/) interpolated at 2.44 Å. Apply the same plaquette normalization below the chemical potential of the archived charge prescription. The data provide a candidate energy dependence. They do not uniquely separate coherent and incoherent spectral weight.

Each new measure is multiplied by R. The sample is unchanged. Only the positive endpoint and its low-bias setpoint are tested here. An interpretation of reverse-bias spectra would also need to complete the sample removal weight. In the archived-shape control none of the extended test contacts with a nonzero pair amplitude gives a valid conductance at every site. The three-creation models can give positive derivatives in some geometries. See [two orbitals](results/removal_cas2Jpt_extended.csv), [fixed shared oxygen](results/removal_ligand3_extended.csv) and [common natural orbitals](results/removal_natural3_common_extended.csv).
