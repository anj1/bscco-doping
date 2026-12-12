# What information determines a Josephson harmonic?

**For a reflection-symmetric bilayer with two short-range tunnelling paths, the missing information is one interference sign once the four path intensities are known.** The sign is determined if both paths couple more strongly to the same layer. A layer-exchange operation on just one path reverses it while preserving every second-order normal spectrum. This statement concerns the contact Hamiltonian. It still holds with exact knowledge of the empty spectral weight and the high-bias conductance.

The purpose of this calculation is to test a reduction between theories. We specify the lower theory, construct its reduced response, check where the reduction works, and give an explicit counterexample to dropping one coefficient. The normal spectrum and the Josephson calculation use the same electron operator. No Josephson data enter either. The two contacts below are deliberately constructed tests of identifiability. Neither is an inferred geometry of the experimental tip.

## The result in the two-path class

Let p be the mean hole density and x = −cos Φ the structural coordinate. The target is A = 2 Σ xᵢ Pᵢ / Σ Pᵢ. Positive A favors Φ = π. The lower theory has two paired quadratic electrodes and a real spin-preserving tunnelling Hamiltonian, with a finite pulse for the normal probe and a thermal phase readout for the pair probe. The reduced theory gives Pᵢ = (jᵢ/Gᵢ)² up to common scale. The following results cover the finite model defined below at couplings 0 < λ ≤ 10⁻⁹ eV. The numerical width is σ = 20 mV. Each table entry is rounded to four decimal places. The linked JSON files give the enclosures.

| p | Two orbitals, same layer preference | Two orbitals, exchanged | Fixed shared O, same preference | Fixed shared O, exchanged |
|---:|---:|---:|---:|---:|
| [0.12](results/junction_cas2Jpt_12.json) | −0.0398 | +0.1722 | +0.1177 | +0.1956 |
| [0.14](results/junction_cas2Jpt_14.json) | −0.0354 | +0.2450 | +0.0545 | +0.1463 |
| [0.16](results/junction_cas2Jpt_16.json) | −0.0316 | +0.3071 | +0.0269 | +0.1205 |
| [0.17](results/junction_cas2Jpt_17.json) | −0.0290 | +0.3249 | +0.0187 | +0.1050 |
| [0.19](results/junction_cas2Jpt_19.json) | −0.0199 | +0.2924 | +0.0101 | +0.0539 |
| [0.21](results/junction_cas2Jpt_21.json) | −0.0028 | +0.0450 | +0.0087 | −0.0488 |

The last two columns use the three-orbital calculation with the shared ligand retained and a common active projector during the dynamical corrections. At [p = 0.17](results/junction_ligand3_17.json) both signs are positive. At [p = 0.21](results/junction_ligand3_21.json) the contacts predict different signs. This is one way a reference sign can fail to resolve a doping trend. The result depends on the electronic reduction as well as the contact.

The fixed-ligand exchanged result at 0.17 lies near the retrospective target +0.119 ± 0.031. The separate feedback calculation gives only 7.47 MΩ against about 18.1 MΩ. The two-orbital calculation gives 16.78 MΩ but misses the reference pair contrast for both contacts. No agreement on the complete device follows from the pair amplitude. These feedback figures use the +15 mV current and a numerical high-bias derivative. They do not calibrate λ or the dynamics of the device.

## Lower theory and its boundary data

Use the finite Hamiltonians and local solution boxes in [Bounds.md](Bounds.md) with 160 × 160 sample and 640 × 640 tip meshes per sheet, ten structural sites, and the archived charge prescription. Complete each mesh with its reflection exchanging the in-plane axes, with equal weights, and include the time-reversed partners. The resulting even sums equal those already computed. Reflection changes the sign of the d-wave form f and of the gap. This completion matters because the shifted quadrature grid alone lacks exact reflection symmetry. The sample modulation runs along the diagonal. Its real site projections are the reflection-even Fourier matrices of the bound calculation.

Freeze the paired quadratic Hamiltonians at their isolated solutions. The sample gap equation uses 2.1 K and the uniform tip equation uses zero temperature. Use the quasiparticle vacuum for the two probes. The thermal phase degree of freedom is separate. The tip population is fixed at p = 0.17. No readjustment of the gap under tunnelling, phase-dependent environment, disorder, surface-induced layer splitting or extra conducting band is assumed. These restrictions define a finite candidate lower theory and remain substantive uncertainties for the material.

For each site i let Wᵢ transfer one electron from tip to sample with both spin projections. In parity sheet s = +,− its two amplitudes are

    Tₛ(k,q) = aₛ + bₛ f(k) f(q),     f(k) = (cos kₓ − cos kᵧ)/2.

Here k labels the outgoing folded sample component and q the tip mode. The local sample electron has the coherent √z projection before applying the form factor, as in the matrices SU and diag(f) SU. Equal sheet projections are included in the measure. The common tip residue is absorbed in λ. The two contact rows are finite linear combinations of normalized fermion annihilators. Their one-particle norms are at most one before multiplying by the maximum sheet amplitude of the relevant path.

In the layer basis a± = d₀ ± d₁ and b± = h₀ ± h₁, where 0 is the exposed layer. The test contacts have a₊ = a₋ = 1, b₊ = 1/4 and b₋ = ±3/8. They exchange the two real coefficients of the filtered path, (5/16, −1/16) and (−1/16, 5/16). They are fixed across site and doping. A common change of orbital basis would act on both paths and the electrodes. Here only the filtered hopping is exchanged.

### Derivation of the small response

A single transfer acting on the vacuum creates one quasiparticle in each electrode. Write Aₙ and Bₙ for the corresponding matrix elements of W and W†, Dₙ = Eₛ + Eₜ for their excitation energy. A reflected tip partner reverses the filtered amplitude in each matrix element. The anomalous product has an additional minus sign from the tip gap. Thus for a normal transition with direct and filtered components u,f the reflection average is

    ((a u+b f)² + (a u−b f)²)/2 = a²u² + b²f².

For an anomalous transition with reverse components v,h the corresponding difference is

    ((a u+b f)(a v+b h) − (a u−b f)(a v−b h))/2 = ab(uh+fv).

Complex overlaps are contracted using the real part of a product with its conjugate. The real and imaginary components obey the same identities. Summing over all modes yields three numbers per sheet and site at a specified bias,

    G = Σₛ (aₛ² Dₛ + bₛ² Fₛ),       j = Σₛ aₛ bₛ Jₛ.

D and F are the two differential kernels in [Bounds.md](Bounds.md) **before** any normalization by local empty weight. J includes both sample poles. It contracts the positive sample anomalous cross term against Δₜ fₜ²/[Eₜ(Eₛ+Eₜ)]. In spin-summed notation the cosine coefficient of the second-order energy is −2λ² j. This factor follows from the two opposite spin excitations and uₜvₜ = Δₜ fₜ/(2Eₜ). The same hopping amplitudes enter the normal transition probabilities below.

[lean/Junction.lean](lean/Junction.lean) proves the finite-sum reduction for arbitrary real spectral weights. Once the expensive sums are available, changing a contact takes O(number of sites) operations. Directly enumerating every positive sample and tip pole for one site would take 51,200 × 819,200 pairs on this mesh before symmetry completion. The independent moment and polynomial methods avoid this product.

## Identifiability and recovery

The four normal powers are a₊², a₋², b₊², b₋². The cross term in j² depends on one further product,

    (a₊a₋)(b₊b₋) = (d₀²−d₁²)(h₀²−h₁²).

Its absolute value is already fixed by the powers. Its sign is positive when the same layer dominates both paths, negative when different layers dominate, and immaterial if the product vanishes. A microscopic calculation bounding each deeper-layer matrix element below its surface counterpart therefore suffices to remove the discrete ambiguity. An independent normal response to controlled parity mixing would also be sufficient. The difference of intensities (c a₊ + s a₋)² − (c a₊ − s a₋)² equals 4cs a₊a₋. Repeat for the filtered path. This is an observability result, with no claim that this control was performed.

For known magnitudes put uᵢ = |a₊b₊| J₊ᵢ, vᵢ = |a₋b₋| J₋ᵢ and wᵢ = mᵢ xᵢ/Gᵢ² with mᵢ counting symmetry partners. Set H = Σ wᵢ(uᵢ²+vᵢ²) and C = 2Σ wᵢuᵢvᵢ. Both allowable maps have the same strict sign exactly when |H| > |C|. At equality a sign can vanish. If |H| < |C| the two signs differ. This is an exact decision for the reduced model even if every normal datum is known perfectly. Finite-coupling corrections can distinguish the normal traces at higher order. The finite-coupling analysis below bounds their size.

The inverse problem for the four powers has a separate numerical difficulty. [observability.py](observability.py) uses the known electrode response columns at the stated test contact. Scale each column by its power and each row by 1/|G|. The largest possible relative power error for one unit of componentwise relative data error is the infinity norm of the inverse on the column space. For each target coordinate a linear program proposes a row of a left inverse with minimum 1-norm. For the proposed matrix Y and exact design M, verify ‖I−YM‖∞ < 1 using Arb and enclose (YM)⁻¹Y. A dual vector v gives the independent lower bound |vₖ|/‖Mv‖∞. An optional constant column accounts for a common additive offset. A common multiplicative scale is irrelevant for the harmonic.

At p = 0.17, six site values at precisely +350 mV amplify errors by a factor between 16,451 and 16,459. A joint nine-bias, six-site design from +150 to +350 mV in 25 mV steps reduces the factor to about 296. A common unknown offset raises the latter to about 348. Per-site traces are included separately for site-dependent gains and offsets. These are conditional synthetic sensitivities near positive reference powers, with exact electrode columns. No measured spectra were inverted. See [observable_powers.csv](results/observable_powers.csv).

There is a cheaper test if only the sign matters. For the ratio r = |a₋b₋|/|a₊b₊|, bound the signed numerator Σ wᵢ(J₊ᵢ ± r J₋ᵢ)² over the allowed interval. The worst componentwise denominator errors have the same endpoints for every r. Checking a quadratic at its endpoints and possible interior minimum suffices. With the benchmark normalizer at 0.12 and like preferences the sign is negative for every r ≥ 0, even allowing 0.539% independent errors. Restricting r to [0,2] allows 1.377%. See [observable_sign.csv](results/observable_sign.csv). Allowing the denominator and r to vary independently here is conservative.

## A conditional barrier calculation

One sufficient microscopic boundary condition is a decaying transverse tip mode on a finite chain. Let the detuning at each internal site be at least 5/2 in absolute value in units of an upper bound on each hopping magnitude. Its stationary equation implies 5|vᵢ| ≤ 2|vᵢ₋₁| + 2|vᵢ₊₁|. A terminating hard wall vₙ₊₁ = 0 suffices. Backward induction gives 2|vᵢ| ≤ |vᵢ₋₁|, hence |vₙ| ≤ 2⁻ⁿ |v₀|. The Lean proof allows either sign at each link. If sampling the same transverse mode at both planes gives the hopping coefficients, both paths favor the surface. Five such steps imply at most 1/32 leakage. The chain and the number of steps are hypotheses on a boundary mode. The deposited crystal structures do not specify them.

For a continuous family write a± = 1 ± d, b± = c(1 ± h), |d|, |h| ≤ r, 1/4 ≤ c ≤ 1/2. Substitute d = r(s−1)/(s+1), h = r(t−1)/(t+1), c² = (1/16 + u/4)/(1+u) with s,t,u ≥ 0. Clear denominators. With six independent sites the weights mᵢ jᵢ² ∏ₖ≠ᵢ Gₖ² become polynomials after a common positive factor is removed. Degrees are at most (22,22,10). [junction_law.py](junction_law.py) uses one Arb polynomial with exponent i+23j+23²k. All 5,819 coefficients of the total weight must be strictly positive. The harmonic is a weighted average of ratios of numerator and denominator coefficients, including boundary limits. The same argument bounds minimum G and j before the final error allowance.

For the [two-orbital model](results/layer_boxes_cas2Jpt.csv) the full 5% depth box is negative through p = 0.19. At 0.21 a 0.5% box still certifies negativity. For the [fixed shared oxygen](results/layer_boxes_ligand3.csv) the 5% box is positive at 0.12 and 0.14. The signs cannot be transferred between these electronic Hamiltonians. Neither the depth bound nor the surface amplitude ratio is a measurement of the device.

## Can an entire reference pair map determine the missing sign?

In a larger short-range class, **even the full signed leading pair amplitude at a reference doping can agree exactly** for two contacts giving opposite predictions at another doping. This is stronger than agreement on the sign of one harmonic. The construction is a test designed after inspecting the model. It uses no experimental pair or resistance values.

Replace bₛ f(k) by Σ cₛ,ₘₙ ψₘₙ(k) with

    ψₘₙ = f(k) [cos(m kₓ) cos(n kᵧ) + cos(n kₓ) cos(m kᵧ)] / 2,
    0 ≤ n ≤ m ≤ 3.

Keep a₊ = a₋ = 1 and the factor f(q) on the tip. This is a real space contact extending at most four lattice steps in either coordinate. All ten functions are bounded in magnitude by one. Tip reflection makes the filtered normal contribution a quadratic form in each vector cₛ. Hence reversing the entire odd-sheet vector leaves *every* leading normal spectrum invariant, for either bias and arbitrary common linear energy resolution. The pair contribution is linear in each vector.

[form_bound.py](form_bound.py) computes the six-by-ten signed response and six symmetric ten-by-ten conductance matrices for each sheet. In the notation of [Bounds.md](Bounds.md), let B have the ten functions as rows, A be the symmetrized anomalous kernel after applying S on both sides, and T = SU diag(K) UᵀS the unfiltered sample matrix with filtered tip kernel K. Per block the pair row is B diag(A Pᵢ), where diag extracts a vector. The normal matrix is B (Pᵢ ⊙ T) Bᵀ, with entrywise multiplication. The per-entry error bounds from the original calculations apply because multiplication by each function is a contraction. Entry 00 is checked against the old calculation.

Let M and N be the odd-sheet pair responses at p = 0.17 and 0.12. Use a numerical pseudoinverse Y of M's midpoint and a seed b given by projecting the first coordinate onto its approximate null space and scaling to unit 1-norm divided by two. Freeze the resulting floats as exact dyadics. Define

    v = b − Y (M Y)⁻¹ M b.

The interval bound ‖I−MY‖∞ < 0.000052 proves the inverse exists. Thus Mv = 0 **exactly**, by algebra, without rounding a small residual to zero. The 1-norm of v is within 0.000026 of 1/2. Use c₊ = e₃₃/32 and c₋ = ±v. [hidden_path.py](hidden_path.py) records Y, b, enclosures of v, all site values and the finite bounds in [hidden_path.json](results/hidden_path.json).

| p | Finite A with +v | Finite A with −v |
|---:|---:|---:|
| 0.12 | [0.52255, 0.52681] | [−0.01144, −0.01096] |
| 0.17 | [0.20067, 0.20136] | [0.20067, 0.20136] |
| 0.21 | [0.40293, 0.40358] | [0.84086, 0.84248] |

The exact equality is for the two leading maps. The common finite interval at 0.17 makes no assertion of exact equality at nonzero λ. The normal traces are also equal only at leading order in this argument. This example addresses identifiability over the stated class of contacts. It does not match the measured reference amplitude and is unlikely to be a generic contact.

The criterion for a linear reference map M to determine a new linear profile N on all amplitudes is ker M ⊆ ker N. For **each** sheet the reference rank is six and stacking the two dopings gives rank ten. Therefore all four missing dimensions matter for the new profile. Four extra independent signed linear inputs per sheet are necessary for recovery from these six signed constraints alone. Fixing the coefficients (1,1), (2,0), (3,0) and (3,2) suffices, verified by appending the four coordinate rows. These statements count *linear* constraints without using the quadratic normal data.

If only the sum over sheets is known, the joint signed responses at 0.17 and 0.12 have rank twelve on the twenty unknowns. The reference alone permits arbitrary changes of the other signed profile in this unrestricted linear problem. Stacking 0.17, 0.12, 0.14 and 0.21 gives full column rank. These are synthetic observability tests, not a proposal to fit the Josephson maps. Each rank check multiplies by a trial left or right inverse and verifies that the identity defect in infinity norm is below one. The numerical conditioning remains poor. See the rank checks in the JSON and the general criterion in [Junction.lean](lean/Junction.lean).

## Finite coupling, two defined probes and their error

This section defines an explicit lower theory for testing the weak-tunnelling step. The normal probe is a phase-averaged voltage pulse. The pair probe uses a periodic equilibrium energy and a fixed thermal readout. They give a well-posed finite model. The microscope uses a voltage sweep, feedback, separate spectral fits and a dissipative electromagnetic environment. Equating the two experiments would require further bounds. In particular 10⁻⁹ eV is a deliberately small mathematical coupling. It has **no calibration to the experimental current**.

Set ℏ = e = 1 and shift the ground energy of the decoupled BdG system H₀ to zero. Let g > 0 be the minimum quasiparticle energy of either electrode. Put n = maxₛ |aₛ| + maxₛ ‖cₛ‖₁, using |bₛ| for the one-function case, and B = 2n. Both W and V(φ) = exp(iφ/2) W + h.c. have norm at most B. For one spin and one separable hopping term between normalized modes, the Hermitian hopping acts on the singly occupied subspace with norm one and annihilates its complement. The triangle inequality accounts for both channels and spins. All coefficients multiply the coherent projected modes.

### Static energy

Let E(φ) be the lowest eigenvalue of H₀ + λV. Use Q for the complement of the vacuum and D = QH₀Q on that subspace. The trial vacuum gives E ≤ 0. For t = λB/g < 1 the Q block is positive and the ground state is isolated. For w = D⁻¹ᐟ² QV|0⟩ use

    ‖w‖² ≤ C = 2 n² mean_tip(1/Eₜ).

Every intermediate state has one excitation on each side. Bound its denominator below by Eₜ. For a fixed tip mode the two transfer directions have a combined sample norm bounded by Cauchy–Schwarz on the particle and hole amplitudes, with |uₜ|² + |vₜ|² = 1 and sample squared norms summing to at most the squared channel norm. Sum the channels by the triangle inequality and the two orthogonal spin sectors in squares.

Schur elimination of Q gives |E| ≤ s = λ² C/(1−t) and

    A = D⁻¹ᐟ² (λ QVQ − E) D⁻¹ᐟ²,     ‖A‖ ≤ u = t + s/g,
    E = −λ² ⟨w,(1+A)⁻¹w⟩.

Sample fermion parity is reversed by V and preserved by D. It kills the V term in ⟨w,Aw⟩. For u < 1 the first-order correction is at most Cs/g and the rest is bounded by Cu²/(1−u). Consequently

    | E/λ² − (constant − 2 j cos φ) | ≤ R = C [s/g + u²/(1−u)].

Take Θ = 2.1 × 8.617333262 × 10⁻⁵ eV and define the dimensionless phase readout Z = ⟨exp(E/Θ)⟩ ⟨exp(−E/Θ)⟩ − 1, with uniform phase average. This is the excess inverse mobility of an overdamped phase in a periodic potential with constant shunt. In the stationary drift-diffusion equation a constant small force F changes the equilibrium density ρ to first order. Writing ρ = ρ₀(1 + Fh), the flux divided by the bare mobility and F is ρ₀(1−Θh′). Integrating its quotient by ρ₀ over a period eliminates h′ and gives the inverse of the product of the two averages for the relative mobility.

Equivalently Z averages cosh((E−E′)/Θ)−1 over two independent phases. The second derivative of cosh then gives Var(E) ≤ Θ²Z ≤ cosh(2s/Θ) Var(E). Subtraction of the mean contracts the root mean square norm, so √Var(E)/λ² is within R of √2 |j|.

### Voltage pulse

Drive H₀ by λ exp(−σ²t²) [exp(iθ−iVt) W + h.c.] from the quasiparticle vacuum. Let Sₙ be the Fourier coefficient of the outgoing interaction-picture state at exp(inθ). Use the phase-averaged transferred charge Q(V) = Σ n ‖Sₙ‖², counting positive transfers into the sample. With L = √π/σ the conductance convention is

    Gλ = Q′(V) / (2 λ² L² √(2π) σ),     V = 0.35 eV.

The Fourier transform of the envelope has squared magnitude L² exp(−ω²/(2σ²)). The spin factor two cancels. The leading term is the Gaussian derivative in [Bounds.md](Bounds.md) minus the reverse transfer derivative. For y = V/σ ≥ 1 the absolute reverse contribution is at most B² y exp(−y²/2)/(σ²√(2π)).

At Dyson order k the sum of Fourier component norms is at most qᵏ/k! with q = 2λLB. Inserting the derivative costs at most k/(√π σ) in this bound, by integrating the sum of the absolute insertion times over the ordered simplex. Fourier order n has the parity of k and |n| ≤ k. Thus cross terms in the charge have even total order r. Summing over the split of r, the derivative is bounded at that order by r²(2q)ʳ/(r! √π σ). This majorant also justifies differentiation and integration termwise. For 2q ≤ 1/2 its successive ratio from r = 4 is at most 1/3. The first coefficient is 2/3. Even including the unused odd orders the tail is at most (2q)⁴/(√π σ). Divide by the normalization of Gλ and add the reverse contribution to obtain δ bounding |Gλ−G|.

### From errors to the observable

Use P = Θ² Z/(2 λ⁴ Gλ²). Put eⱼ = R/(√2 min |j|) and eɢ = δ/min G. For both below one the ratio √P / |j/G| lies in

    [(1−eⱼ)/(1+eɢ), (1+eⱼ) √cosh(2s/Θ)/(1−eɢ)].

Let ε < 1 bound the departure of this ratio from one. The change of A is at most 4ε/(1−ε)². To see this, use the nominal normalized proxy as a probability measure. Subtract the common value 1+ε² from the squared ratio inside its covariance with x. The residual is bounded by 2ε, the mean absolute deviation of x is at most one and the new normalization is at least (1−ε)². These estimates apply uniformly down to arbitrarily small positive couplings, even with a different λ at each site if shared by both probes.

[Weak.lean](lean/Weak.lean) proves the Schur remainder from the norm and parity hypotheses, a tail estimate and the rational propagation step. [Certified.lean](lean/Certified.lean) uses [Replay.lean](../microscopic/lean/Replay.lean) to check explicit inequalities for the finite harmonics conditional on site and error boxes. The trigonometric weights are exact. The rational box calculation can be tighter than the uniform covariance estimate. The interval eigensystems, identification of the probes, operator norm hypotheses and thermal and Dyson arguments above remain outside these Lean statements.

An independent check in [finite_gate.py](finite_gate.py) uses 70 Fock states in the zero spin-projection sector of a four-orbital junction. It diagonalizes the coupled system and integrates the pulse and its derivatives directly. The relative error of the squared proxy at λ = 1, 0.5, 0.25 meV is 0.00419, 0.00105, 0.000261, respectively. This quadratic decrease checks signs and factors for that example. The [ODE results](results/finite_gate.csv) supply no bound for the large mesh.
