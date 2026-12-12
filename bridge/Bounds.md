# What the nonlinear bounds establish

Each `results/bound_*.json` describes one finite, reflection-even sample and an independent uniform tip. Energies are in eV. The result proves that each electrode has a solution in the reported box and that this solution is unique **in that box**. It encloses an unbinned pair current and several ratios at those solutions. Mesh refinement, global branch selection, the exchange approximation, charge calculation and choice of normal conductance remain separate questions.

Use `bridge/run.sh nonlinear_bound.py --n 160 --nt 640` to repeat the main calculation. Run `bridge/run.sh test_bridge.py` for a small comparison against the FFT and direct spectral sum. The Python verifier needs assertions enabled. It restores the previous Arb precision on exit.

## Inputs

* The exact input decimals are `J`, `dJ`, `p` and `charges_before_centering` in the JSON. Reflect the latter onto all L sites and shift all entries by the same amount to recover the requested mean p. This avoids independent rounding of symmetry partners. The uniform tip uses p = 0.17 throughout. The binary64 centers in the output are interpreted as exact dyadic numbers.
* The charge modes follow [response_model.py](response_model.py). In replay mode the prescribed pattern remains and all structural forcing is zero. In fixed mode the charge is uniform. In band mode the input is the unpaired hopping calculation. Archive mode uses the deposited Cu and O spectra.
* [proofmath.py](proofmath.py) recomputes the hopping coefficients from integers and rational least squares. Both sheets use the original shifted mesh, with offsets 1/2 and 3/4. The sample has 2n²/L blocks, each of dimension 2L. The tip has 2 nt² modes. The trial solver, floating eigensystems and inverse Jacobian only propose numbers for independent checks.

## Equations and norm estimates

For each independent site j let Pⱼ have entries cos(2π(a−b)j/L)/L and mⱼ count reflection partners. The map M(v) = ∑ mⱼ vⱼ Pⱼ is the real Fourier representation of multiplication by an even profile. Thus its spectral norm is max |vⱼ| and its Frobenius norm is at most √L times that maximum. Each Pⱼ is positive semidefinite of trace one. Use brackets [d,A] for the **half anticommutator** of diag(d) and A. It contracts Frobenius norm for |d| ≤ 1.

Write xⱼ = −cos(2πhj/L), z = 2p/(1+p) sitewise, α = 3J(1+dJ x)/(2(1+p)²), S = M(√z). Set x to zero in the drive terms only for replay. The unknowns in order are the potential v (negative local chemical potential), bond χ and gap Δ. The particle block and anomalous block are

    D = [e,M(z)] + [de,M(z x)] + M(v + onsite x) + [hform,M(−4αχ)]
    B = [fform,M(Δ)]
    H = ((D, B), (B, −D)).

Here de excludes the separately driven onsite term. The form factors are half the sum and half the difference of the two cosines. The sample uses f(t) = tanh(βt), β = 1/(2 × 8.617333262 × 10⁻⁵ × 2.1). The three test matrices per site are

    A₀ = diag(Pⱼ,−Pⱼ)
    A₁ = diag([hform,Pⱼ],−[hform,Pⱼ])
    A₂ = ((0,[fform,Pⱼ]),([fform,Pⱼ],0)).

The odd function f preserves the block symmetry by conjugation with the quarter turn exchanging particles and holes. Consequently the three residuals are (−p,χ,Δ) plus the block means of tr(Aᵢ f(H)) multiplied by (1/2,1/2,−2α). The derivatives of H are Aᵢ multiplied by (m,−4αm,m). Every test matrix has Frobenius norm at most √2. An infinity ball of radius r moves H in Frobenius norm by at most

    v(r) = r √(2L ((1 + 4 max α)² + 1)).

For a real symmetric matrix the first derivative in its eigenbasis multiplies each entry of a direction E by the corresponding first divided difference. At equal nodes use f′. The second derivative sums over intermediate indices with second divided differences and both orders of the directions. These identities follow by differentiating powers, then using Hermite interpolation matching through the second derivative at every distinct eigenvalue. The scalar interpolation remainder is locally cubic in the distance to the spectrum, so the interpolating polynomial has the same matrix derivatives through order two. Since |f″| ≤ 2β², every second divided difference has magnitude ≤ β². Entrywise absolute values and Frobenius submultiplicativity give

    ‖D²f(H)[E,F]‖F ≤ 2β² ‖E‖F ‖F‖F.

After one polar Newton step V from the trial eigenvectors, η = ‖VᵀV−I‖F < 1. The exact polar factor Q is within η in Frobenius norm since |σ−1| ≤ |σ²−1| for each singular value. Arb encloses Q entrywise and computes a bound ρ on ‖QᵀH(center)Q−diag(λ)‖F. No gap between adjacent eigenvalues is needed. Correct f(diag(λ)) by the first derivative applied to this residual. The remaining error per test trace is at most √2 β²ρ². For the unscaled Jacobian entries the error throughout the ball is at most 4β²(ρ+v(r)). Use the largest ρ over all blocks before applying row and column factors.

With F the residual, Y a trial inverse and D the enclosed Jacobian, the two tests are

    q = ‖I−YD‖∞ < 1,     s = ‖YF(center)‖∞ < (1−q)r.

They imply Y is nonsingular and y ↦ y−YF(y) is a contraction into the box. The fixed point is at most s/(1−q) from its center. The tip uses its own three uniform zero-temperature equations with a directly evaluated interval Jacobian. Its nonzero gap and positive mode energies are checked.

## Unbinned current

Each tip mode contributes weight w = Δ fform²/(E × 2 nt²), with ∑w ≤ 1. Use the odd kernel

    K(t) = sign(t) ∑ w/(|t|+E).

The center approximation uses the particle-hole block of Q diag(K(λ)) Qᵀ contracted against S [fform,Pⱼ] S, then averaged over sample blocks. This is the cross term of [contact.py](../contact.py) with both poles and the original coherent residues. Its test norm is at most max z. The lower bound g = min |λ|−ρ−v(r) must be positive in each block. Divided differences of K on the two spectra are bounded by 1/(g(g+min E)), including opposite signs. For symmetric matrices A and B, express K(A)−K(B) and A−B in the mixed basis of left eigenvectors of A and right eigenvectors of B. The two matrices then differ entrywise by these divided differences, giving a Frobenius bound. Multiply by ρ+v(s/(1−q)) and the test norm for each block.

The tip grid is streamed into four outward-rounded binary64 endpoints per mode. For each |λ| choose a dyadic center a so that t = |a−|λ||/(a+min E) < 1/5. Cache the first 20 positive moments ∑ w/(a+E)ᵏ, k = 1,…,20. Horner evaluation in Arb uses a−|λ| and adds a symmetric error of at most the first moment times t²⁰/(1−t). This avoids a sample-by-tip array.

The moment endpoints assume ordinary round-to-nearest IEEE binary64 operations. With N ≤ 10⁶ modes and b = floor √N, each term passes through at most 40 denominator additions and divisions and at most b + floor(N/b) + 1 positive additions. Bounds on weights and energies keep all intermediates normal and finite. Multiplication by 1 ± (b + floor(N/b) + 48) 2⁻⁵¹ covers these operations and final rounding, using the product bound (1 ± 2⁻⁵³)ᵏ. All other enclosure calculations use Arb at the precision stored in the result. The final floating endpoints are checked against the Arb balls.

## Interpretation of the sign

Use H(y) = 2 ∑ xⱼyⱼ / ∑ yⱼ with full site multiplicities. For current j the reported `A_pair` is H(j²). The exploratory empty-weight assumption G ∝ p yields `A` = H((j/p)²). The additional local nodal feedback assumption I ∝ p/Δ gives `raw` = H((jΔ/p)²) and `AR` = H(1/Δ). These assumptions do not predict an absolute resistance.

For a multiplicative perturbation Gᵢ ↦ Gᵢuᵢ with |uᵢ−1| ≤ ε < 1, put wᵢ = xᵢ(jᵢ/Gᵢ)². Let P and N be the positive and negative masses of w. The worst numerator is P/(1+ε)² − N/(1−ε)². Hence strict positivity for every admissible perturbation is equivalent to

    ε < critical = (√P−√N)/(√P+√N).

At equality the worst case has zero numerator. A negative threshold indicates an already negative nominal harmonic. [Conductance.lean](lean/Conductance.lean) checks the extremizer and equivalence for arbitrary finite weights with P,N positive. The Lean proof concerns the conductance inequality. The numerical interval verification is separate.

For **known** positive ratios rᵢ = Gᵢ/pᵢ start at the nominal weights wᵢ = xᵢ(jᵢ/pᵢ)², including multiplicities. Define u₊² = P / ∑_{w>0} wᵢ/rᵢ² and u₋² = N / ∑_{w<0} |wᵢ|/rᵢ². The numerator has the sign of P/u₊² − N/u₋². The theorem `signed_gain` gives the exact test

    A > 0  ⇔  (u₊−u₋)/(u₊+u₋) < critical.

Both effective gains lie between the smallest and largest rᵢ. Thus the magnitude of this signed imbalance is at most (max r−min r)/(max r+min r), the minimum pointwise relative error after one common gain. For the smooth family rᵢ = 1+a xᵢ, the derivative of ∑ wᵢ/rᵢ² is −2∑ wᵢ xᵢ/rᵢ³ < 0. [sign_audit.py](sign_audit.py) brackets the unique zero by bisection with definite Arb signs. It reports bounds from JSON endpoints rounded outward, with the same fields and centered charge as in the original solve.

## Differential conductance

The `--sigma-mv` option encloses one specified resolution experiment. Let φ be the standard normal density and V = 0.35. For N = 2 nt² tip modes with normal dispersion v, energy E and form factor f, use weights b = (1−v/E)/(2N) for the direct channel and b f² for the filtered channel. Each positive measure has mass at most one. For a sample pole s the kernel is

    K(s) = 1_{s>0} ∑ b φ′((V−s−E)/σ) / σ².

This differentiates the convolution of the **positive-bias current** with a Gaussian. The current is extended by zero on negative bias. σ is a specified numerical width in volts. The calculation uses the zero-temperature tunneling occupations and the same tip solution as the pair kernel. The common tip scale cancels. No instrumental or lifetime fit is implicit.

Let U be the particle rows of Q restricted to positive eigenvalues. Average tr(Pⱼ X diag(K) Xᵀ) over blocks, with X = SU for direct tunneling and X = diag(fform) SU for filtered tunneling. The empty mass Mⱼ uses X = SU and K = 1 on the positive spectrum. To impose the proposed sum rule exactly, multiply the direct conductance by pⱼ/Mⱼ. The filtered operator has its own spectral weight. [sign_audit.py](sign_audit.py) also tests the original direct conductance without this correction.

[differential_bound.py](differential_bound.py) centers s and E on a grid of spacing σ/20. Each dimensionless deviation is checked to be at most 0.025001. If d is their sum and y the centered argument, use

    φ′(y−d) = −φ(y) ∑_{k=0}^6 He_{k+1}(y) dᵏ/k! + R.

The polynomials are the probabilists' Hermite polynomials. Fourier inversion bounds the eighth derivative by the eighth absolute Gaussian moment divided by √(2π). The kernel remainder is therefore at most 105 × 0.050002⁷ / (√(2π) σ² 7!). Expand dᵏ by the binomial theorem, accumulate each tip moment per bin, then convolve the reversed moments with the derivative coefficients using Arb polynomials. Evaluate the resulting polynomial at the sample deviation. There is no assumption that the mass lies at the bin center.

For the positive spectral projector the divided differences are bounded by 1/(2g). For the differential kernel the same-side bound is σ⁻³ and the opposite-side bound is σ⁻²/(2g), using |φ′|, |φ″| ≤ 1. As above, multiply by max z and by max ρ + v(s₀/(1−q)), where s₀ is the contraction step. The code uses the mean of 1/(2g) over blocks and adds both bounds conservatively. Positivity is checked before any division by the measured channel.

## All channel intensities

Let Dᵢ and Fᵢ denote the direct and filtered derivatives. For Gᵢ = (1−u) Dᵢ + u Fᵢ and Dᵢ > 0, the positive domain in [0,1] ends at the smaller of 1 and the Dᵢ/(Dᵢ−Fᵢ) for Fᵢ < 0. Exclude any endpoint at which a conductance vanishes. Use an upper enclosure U of the endpoint and substitute u = U t/(1+t). With all denominators positive the sign is the sign of

    ∑ᵢ mᵢ xᵢ jᵢ² ∏_{k≠i} [Dₖ + t (Dₖ + U(Fₖ−Dₖ))]².

If all coefficients have one strict sign, it holds on the whole admissible interval, including the limit at infinity when defined. If initial coefficients are positive and the rest negative, divide by the power of t of the last positive term. The resulting function is strictly decreasing on t > 0. Bisection with interval signs isolates the one crossing after checking it is inside the admissible domain. Other patterns are left inconclusive. This test covers incoherent intensity mixing at fixed relative channel weights across sites. The normalized pair harmonic at pure-channel endpoints is a limit when the overall cross-channel pair amplitude vanishes.
