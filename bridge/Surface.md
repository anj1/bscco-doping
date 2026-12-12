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
